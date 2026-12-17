/*
 * driver.c - kudacc: nvcc-compatible device compiler driver (M1).
 *
 * Pipeline (mirrors nvcc's phase design; backends are separate executables
 * because nvcompiler, adrenocompiler and v3dcompiler each define the pglc_*
 * contract):
 *
 *   .cu -> host cc -E -nostdinc (stub headers in ../include)
 *       -> kfe parse -> GLSL ES 3.10 + kmeta sidecar
 *       -> bin/kudacc-nv <sidecar> -o <cubin>   (sm_87 SASS -> cubin)
 *       -> bin/kudacc-qc <sidecar> -o <q8b>     (ir3 -> Adreno image)
 *       -> bin/kudacc-v3d <sidecar> -o <v3d>    (QPU -> v3d image)
 *       -> kfatbin pack (default) / plain cubin (-cubin) / fatbin (-fatbin)
 *
 * M1 is device compilation only: -c / default host link mode is M2, -ptx is
 * declined (the NVIDIA path emits SASS directly, no PTX stage exists).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>
#include <limits.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/stat.h>

#include "kfe/kfe.h"
#include "codegen/glsl.h"
#include "codegen/rv_c.h"
#include "kfatbin_pack.h"
#include "kfatbin.h"

#define KUDACC_VERSION "0.1.0"
#define ARCH_NV 87
#define ARCH_QC 690
#define ARCH_V3D 71
#define ARCH_RV KUDA_ARCH_RV64

enum mode { MODE_KFATBIN, MODE_CUBIN, MODE_FATBIN, MODE_RVK, MODE_E };

#define MAX_EXTRA 256

struct opts {
    const char *input;
    const char *output;
    const char *rv_target;
    const char *rv_march;
    int mode;
    int want_nv, want_qc, want_rv, want_v3d, target_set;
    int strict_fp32;
    int keep, verbose, dryrun;
    const char *std;
    const char *extra[MAX_EXTRA];   /* forwarded to cpp: -I/-D/-U/-Xcompiler */
    int nextra;
};

static void die(const char *fmt, ...)
{
    va_list ap;
    fprintf(stderr, "kudacc: error: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    exit(1);
}

static void warn(const char *fmt, ...)
{
    va_list ap;
    fprintf(stderr, "kudacc: warning: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
}

static void usage(FILE *out)
{
    fprintf(out,
"Usage: kudacc [options] <file.cu>\n"
"\n"
"Device compilation of the KUDA CUDA subset to per-target binaries.\n"
"Default output is a .kfatbin holding sm_87 (NVIDIA), adreno (Qualcomm) and\n"
"v3d (VideoCore VII) images; libkuda selects the entry matching the active\n"
"backend.\n"
"\n"
"Options:\n"
"  -o <file>            output path (default: input base + mode extension)\n"
"  -cubin               emit sm_87 cubin only\n"
"  -fatbin              emit NVIDIA fatbin (sm_87-only builds)\n"
"  --rvk                emit RISC-V RV64+RVV .rvk image only\n"
"  --kfatbin            emit KUDA multi-arch container (default)\n"
"  -E                   preprocess only (like nvcc -E)\n"
"  --target <t>         qcom8gen3 | orin.nano | raspi5 | riscv64 | spacemit.k3 | all\n"
"  --rv-march=<isa>     override RISC-V -march for kudacc-rv\n"
"  -arch=sm_87          accepted; other architectures are declined\n"
"  -gencode arch=compute_87,code=sm_87   accepted (sm_87 only)\n"
"  -I<dir> -D<def> -U<def>   forwarded to the preprocessor\n"
"  -std=c++11|14|17     preprocessor language mode\n"
"  -O0..3               accepted (fixed optimization pipeline in M1)\n"
"  -Xcompiler <opt>     forwarded to the preprocessor/host cc\n"
"  -keep                retain intermediates (.i/.kmeta/.glsl/.cubin/.q8b/.v3d)\n"
"  --trace-passes       trace per-kernel RV64 pass match/reject decisions\n"
"  -v / --dryrun        trace phases / print commands without running\n"
"  --version            print version\n"
"\n"
"M1 scope: extern \"C\" C-style CUDA kernels (no templates/WMMA/double).\n"
"-c, -ptx, -rdc=true, -use_fast_math and friends are declined.\n");
}

/* ---- small utilities ------------------------------------------------------ */

static void push_extra(struct opts *o, const char *s)
{
    if (o->nextra >= MAX_EXTRA) die("too many preprocessor options");
    o->extra[o->nextra++] = s;
}

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    uint8_t *buf;
    long n;
    if (!f) die("cannot read %s: %s", path, strerror(errno));
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) die("cannot size %s", path);
    buf = (uint8_t *)malloc((size_t)n + 1);
    if (!buf) die("out of memory");
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) die("short read: %s", path);
    buf[n] = 0;
    fclose(f);
    *size = (size_t)n;
    return buf;
}

static void write_file(const char *path, const void *data, size_t size)
{
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write %s: %s", path, strerror(errno));
    if (fwrite(data, 1, size, f) != size) die("short write: %s", path);
    fclose(f);
}

/* input base name without directory/extension */
static void base_name(const char *path, char *out, size_t outsz)
{
    const char *s = strrchr(path, '/');
    const char *dot;
    size_t n;
    s = s ? s + 1 : path;
    dot = strrchr(s, '.');
    n = dot ? (size_t)(dot - s) : strlen(s);
    if (n >= outsz) n = outsz - 1;
    memcpy(out, s, n);
    out[n] = 0;
}

/* directory of this executable (argv[0] path or PATH search) */
static const char *exe_dir(const char *argv0)
{
    static char dir[PATH_MAX];
    char path[PATH_MAX];
    const char *p;
    size_t n;

    if (strchr(argv0, '/')) {
        if (!realpath(argv0, path)) return NULL;
    } else {
        const char *env = getenv("PATH");
        char cand[PATH_MAX];
        const char *s;
        int found = 0;
        if (!env) return NULL;
        for (s = env; ; s = p + 1) {
            p = strchr(s, ':');
            n = p ? (size_t)(p - s) : strlen(s);
            if (n == 0) { cand[0] = '.'; cand[1] = 0; n = 1; }
            else { if (n >= sizeof cand - 16) n = sizeof cand - 16; memcpy(cand, s, n); cand[n] = 0; }
            snprintf(cand + strlen(cand), sizeof cand - strlen(cand), "/%s", argv0);
            if (access(cand, X_OK) == 0 && realpath(cand, path)) { found = 1; break; }
            if (!p) break;
        }
        if (!found) return NULL;
    }
    p = strrchr(path, '/');
    if (!p) return NULL;
    n = (size_t)(p - path);
    if (n == 0) n = 1;
    if (n >= sizeof dir) return NULL;
    memcpy(dir, path, n);
    dir[n] = 0;
    return dir;
}

/* print (and optionally run) a phase command; returns exit status, -1 spawn
 * failure, 0 for --dryrun */
static int run_cmd(char *const argv[], const struct opts *o)
{
    pid_t pid;
    int st, i;
    if (o->verbose || o->dryrun) {
        fprintf(stderr, "#$");
        for (i = 0; argv[i]; i++) fprintf(stderr, " %s", argv[i]);
        fprintf(stderr, "\n");
    }
    if (o->dryrun) return 0;
    pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        execvp(argv[0], argv);
        _exit(127);
    }
    if (waitpid(pid, &st, 0) < 0) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

/* ---- argument parsing ------------------------------------------------------ */

static int in_list(const char *s, const char *const *list)
{
    int i;
    for (i = 0; list[i]; i++)
        if (!strcmp(s, list[i])) return 1;
    return 0;
}

/* flags nvcc accepts that do not change device semantics for our subset */
static const char *const benign_flags[] = {
    "-lineinfo", "-G", "--generate-line-info", "-w", "--disable-warnings",
    "-Wno-deprecated-gpu-targets", "-Wno-deprecated-declarations",
    "--expt-relaxed-constexpr", "--expt-extended-lambda",
    "-default-stream=legacy", "--default-stream=legacy", NULL
};
/* flags that consume a value we ignore */
static const char *const benign_val_flags[] = {
    "-Xptxas", "-Xcicc", "-Xnvlink", "-ccbin", "--compiler-bindir",
    "--threads", "-t", "--split-compile", NULL
};
/* semantics-changing or host-phase flags: hard error in M1 */
static const char *const declined_flags[] = {
    "-ptx", "-c", "-dc", "--device-c", "-dlto", "--device-link",
    "-rdc=true", "--relocatable-device-code=true", "-shared", "-lib",
    "-use_fast_math", "--use_fast_math", "--fmad=false", "-ftz=true",
    "-prec-div=false", "-prec-sqrt=false", NULL
};

static void parse_arch(const char *v)
{
    if (strcmp(v, "sm_87") && strcmp(v, "compute_87"))
        die("unsupported architecture '%s' (M1 targets sm_87 only)", v);
}

static void parse_gencode(const char *v)
{
    if (!strstr(v, "compute_87") || !strstr(v, "sm_87"))
        die("unsupported -gencode '%s' (M1: arch=compute_87,code=sm_87)", v);
}

static void parse_target(struct opts *o, const char *v)
{
    o->target_set = 1;
    if (!strcmp(v, "orin.nano")) {
        o->want_nv = 1; o->want_qc = 0; o->want_rv = 0; o->want_v3d = 0;
    } else if (!strcmp(v, "qcom8gen3")) {
        o->want_nv = 0; o->want_qc = 1; o->want_rv = 0; o->want_v3d = 0;
    } else if (!strcmp(v, "raspi5")) {
        o->want_nv = 0; o->want_qc = 0; o->want_rv = 0; o->want_v3d = 1;
    } else if (!strcmp(v, "riscv64")) {
        o->want_nv = 0; o->want_qc = 0; o->want_rv = 1; o->want_v3d = 0;
        o->rv_target = "riscv64";
    } else if (!strcmp(v, "spacemit.k3") || !strcmp(v, "k3")) {
        o->want_nv = 0; o->want_qc = 0; o->want_rv = 1; o->want_v3d = 0;
        o->rv_target = "spacemit.k3";
    } else if (!strcmp(v, "all")) {
        o->want_nv = 1; o->want_qc = 1; o->want_rv = 1; o->want_v3d = 1;
        o->rv_target = "spacemit.k3";
    } else {
        die("unknown --target '%s' (qcom8gen3 | orin.nano | raspi5 | riscv64 | spacemit.k3 | all)", v);
    }
}

static void parse_args(int argc, char **argv, struct opts *o)
{
    int i;
    memset(o, 0, sizeof *o);
    o->mode = MODE_KFATBIN;
    o->want_nv = o->want_qc = 1;
    o->want_rv = 0;
    o->want_v3d = 0;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val;
        if (!strcmp(a, "--version")) {
            printf("kudacc %s (device compiler: kfe -> GLSL/rv_c -> "
                   "sm_87 cubin / Adreno / V3D v3d / RV64 rvk -> kfatbin)\n", KUDACC_VERSION);
            exit(0);
        }
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) { usage(stdout); exit(0); }
        if (!strcmp(a, "-v")) { o->verbose = 1; continue; }
        if (!strcmp(a, "--dryrun")) { o->dryrun = o->verbose = 1; continue; }
        if (!strcmp(a, "-keep")) { o->keep = 1; continue; }
        if (!strcmp(a, "-E")) { o->mode = MODE_E; continue; }
        if (!strcmp(a, "-cubin")) { o->mode = MODE_CUBIN; continue; }
        if (!strcmp(a, "-fatbin")) { o->mode = MODE_FATBIN; continue; }
        if (!strcmp(a, "--rvk") || !strcmp(a, "-rvk")) { o->mode = MODE_RVK; continue; }
        if (!strcmp(a, "--kfatbin")) { o->mode = MODE_KFATBIN; continue; }
        if (!strcmp(a, "--strict-fp32")) { o->strict_fp32 = 1; kudacc_rv_set_strict_fp32(1); continue; }
        if (!strcmp(a, "--fast-quant"))  { o->strict_fp32 = 0; kudacc_rv_set_strict_fp32(0); continue; }
        if (!strcmp(a, "--trace-passes")) { kudacc_rv_set_trace(1); continue; }
        if (!strncmp(a, "--rv-march=", 11)) { o->rv_march = a + 11; continue; }
        if (!strncmp(a, "-o", 2)) {
            o->output = a[2] ? a + 2 : (i + 1 < argc ? argv[++i] : NULL);
            if (!o->output) die("-o needs a path");
            continue;
        }
        if (a[0] == '-' && (a[1] == 'I' || a[1] == 'D' || a[1] == 'U')) {
            if (a[2]) push_extra(o, a);
            else {
                if (i + 1 >= argc) die("%s needs a value", a);
                push_extra(o, a);
                push_extra(o, argv[++i]);
            }
            continue;
        }
        if (!strncmp(a, "-O", 2) && a[2] >= '0' && a[2] <= '3' && !a[3])
            continue;   /* accepted; M1 pipeline optimization is fixed */
        if (!strncmp(a, "-std=", 5)) {
            if (strcmp(a + 5, "c++11") && strcmp(a + 5, "c++14") &&
                strcmp(a + 5, "c++17"))
                die("unsupported -std '%s' (c++11/14/17)", a + 5);
            o->std = a;
            continue;
        }
        if (!strncmp(a, "-arch=", 6)) { parse_arch(a + 6); continue; }
        if (!strcmp(a, "-arch") || !strcmp(a, "--gpu-architecture")) {
            if (i + 1 >= argc) die("%s needs a value", a);
            parse_arch(argv[++i]);
            continue;
        }
        if (!strncmp(a, "--gpu-architecture=", 19)) { parse_arch(a + 19); continue; }
        if (!strncmp(a, "-gencode", 8)) {
            val = a[8] == '=' ? a + 9 : (i + 1 < argc ? argv[++i] : NULL);
            if (!val) die("-gencode needs arch=...,code=...");
            parse_gencode(val);
            continue;
        }
        if (!strncmp(a, "--target", 8)) {
            val = a[8] == '=' ? a + 9 : (i + 1 < argc ? argv[++i] : NULL);
            if (!val) die("--target needs qcom8gen3 | orin.nano | raspi5 | all");
            parse_target(o, val);
            continue;
        }
        if (!strcmp(a, "-Xcompiler") || !strcmp(a, "--compiler-options")) {
            if (i + 1 >= argc) die("%s needs a value", a);
            val = argv[++i];
            /* nvcc comma-separated option list */
            while (*val) {
                const char *c = strchr(val, ',');
                size_t n = c ? (size_t)(c - val) : strlen(val);
                char *tok = (char *)malloc(n + 1);
                if (!tok) die("out of memory");
                memcpy(tok, val, n);
                tok[n] = 0;
                push_extra(o, tok);
                if (!c) break;
                val = c + 1;
            }
            continue;
        }
        if (in_list(a, declined_flags))
            die("%s is not supported in M1 (device compilation only)", a);
        if (in_list(a, benign_flags)) {
            warn("ignoring %s (no effect on the M1 device pipeline)", a);
            continue;
        }
        if (in_list(a, benign_val_flags)) {
            warn("ignoring %s and its value", a);
            if (i + 1 < argc) i++;
            continue;
        }
        if (a[0] == '-') {
            warn("unknown option '%s' ignored", a);
            continue;
        }
        if (o->input) die("M1 supports one input file per invocation");
        o->input = a;
    }
    if (!o->input) { usage(stderr); exit(1); }
    if ((o->mode == MODE_CUBIN || o->mode == MODE_FATBIN)) {
        if (o->target_set && !o->want_nv)
            die("-cubin/-fatbin require the orin.nano (sm_87) target");
        o->want_nv = 1;
        o->want_qc = 0;
        o->want_rv = 0;
        o->want_v3d = 0;
    }
    if (o->mode == MODE_RVK) {
        if (o->target_set && !o->want_rv)
            die("--rvk requires the riscv64 / spacemit.k3 target");
        o->want_nv = 0;
        o->want_qc = 0;
        o->want_rv = 1;
        o->want_v3d = 0;
    }
}

/* ---- phases ---------------------------------------------------------------- */

/* -keep: extract per-kernel .glsl from the sidecar for inspection */
static void keep_glsl(const uint8_t *sc, size_t n)
{
    struct kmeta_header h;
    struct kmeta_kernel r;
    const char *payload;
    unsigned i;
    char path[256];
    if (n < sizeof h) return;
    memcpy(&h, sc, sizeof h);
    payload = (const char *)sc + sizeof h + (size_t)h.kernel_count * sizeof r;
    for (i = 0; i < h.kernel_count; i++) {
        memcpy(&r, sc + sizeof h + (size_t)i * sizeof r, sizeof r);
        snprintf(path, sizeof path, "%s.glsl", r.name);
        write_file(path, payload + r.glsl_offset, r.glsl_bytes);
    }
}

static void run_preprocess(const struct opts *o, const char *incdir,
                           const char *out_path, int define_rv, int define_qc)
{
    const char *av[MAX_EXTRA + 26];
    static char incflag[PATH_MAX + 4];
    int n = 0, j, st;
    struct opts run_o = *o;

    av[n++] = "cc";
    av[n++] = "-E";
    /* -C keeps comments: the frontend lexes them away, but scan_pragmas
     * reads launch-shaping pragmas (q8b_rows_per_group / v3d_grid_stride)
     * from the preprocessed text, so they must survive preprocessing. */
    av[n++] = "-C";
    av[n++] = "-nostdinc";
    av[n++] = "-x";
    av[n++] = "c++";
    av[n++] = "-D__CUDACC__";
    av[n++] = "-DKUDACC";
    /* ops sources gate their tensor-core (mma.sync) fast path on this.
     * KUDACC_TENSOR=1 opts into the IMMA lowering instead. */
    if (!getenv("KUDACC_TENSOR"))
        av[n++] = "-DKUDACC_PORTABLE";
    /* QC (Adreno) target: ops sources gate the workgroup-cooperative GEMV
     * (shared digit table + barrier reduction, the generate.c .comp form)
     * on this, instead of the one-thread-per-row scalar portable body. */
    if (define_qc)
        av[n++] = "-DKUDACC_QC";
    /* Distinguish the RV64+RVV/IME2 target from V3D-only portable workarounds
     * (e.g. V3D lacks warp shuffle / __shared__ and uses 212B Q6_K word-loads). */
    if (define_rv)
        av[n++] = "-DKUDACC_RV";
    snprintf(incflag, sizeof incflag, "-I%s", incdir);
    av[n++] = incflag;
    for (j = 0; j < o->nextra; j++) av[n++] = o->extra[j];
    if (o->std) av[n++] = o->std;
    av[n++] = o->input;
    if (out_path) {
        av[n++] = "-o";
        av[n++] = out_path;
    }
    av[n] = NULL;
    /* --dryrun still preprocesses (read-only analysis) so the frontend
     * phases can run and the backend commands can be traced */
    run_o.dryrun = 0;
    st = run_cmd((char *const *)av, &run_o);
    if (st != 0) die("preprocessing failed (%s -E)", "cc");
}

static kfe_program *parse_preprocessed(const struct opts *o, const char *pp_path,
                                       uint8_t **src_out, size_t *src_n_out)
{
    char err[512];
    kfe_program *prog;
    *src_out = read_file(pp_path, src_n_out);
    prog = kfe_parse((const char *)*src_out, err, sizeof err);
    if (!prog)
        die("%s: %s", o->input, err);
    if (prog->warnings) {
        size_t wl = strlen(prog->warnings);
        fprintf(stderr, "kudacc: %s: warnings (line numbers in preprocessed TU):\n%s%s",
                o->input, prog->warnings, (wl > 0 && prog->warnings[wl - 1] == '\n') ? "" : "\n");
    }
    if (o->verbose)
        fprintf(stderr, "# kfe: %d functions parsed\n", prog->nfuncs);
    return prog;
}

int main(int argc, char **argv)
{
    struct opts o;
    const char *dir;
    char incdir[PATH_MAX], rvincdir[PATH_MAX + 16], kudasrc[PATH_MAX];
    char nvpath[PATH_MAX], qcpath[PATH_MAX], rvpath[PATH_MAX + 16];
    char v3dpath[PATH_MAX];
    char work[PATH_MAX], base[128];
    char pp[PATH_MAX], rvpp[PATH_MAX + 160], kmeta[PATH_MAX], rvmeta[PATH_MAX + 160];
    char v3dpp[PATH_MAX + 160], v3dkmeta[PATH_MAX + 160];
    char cubin[PATH_MAX], q8b[PATH_MAX], rvk[PATH_MAX + 160], v3d[PATH_MAX];
    char defout[256];
    uint8_t *src = NULL, *rv_src = NULL, *sc = NULL, *rvsc = NULL;
    uint8_t *v3d_src = NULL, *v3dsc = NULL;
    uint8_t *nv_img = NULL, *qc_img = NULL, *rv_img = NULL, *v3d_img = NULL;
    size_t src_n = 0, rv_src_n = 0, sc_n = 0, rvsc_n = 0, nv_n = 0, qc_n = 0, rv_n = 0, v3d_n = 0;
    size_t v3d_src_n = 0, v3dsc_n = 0;
    kfe_program *prog = NULL, *rv_prog = NULL, *v3d_prog = NULL;
    char err[512];
    int st, want_gpu, has_rvpp = 0, has_v3dpp = 0;

    parse_args(argc, argv, &o);

    dir = exe_dir(argv[0]);
    if (!dir) die("cannot locate kudacc executable directory");
    snprintf(incdir, sizeof incdir, "%s/../include", dir);
    snprintf(rvincdir, sizeof rvincdir, "%s/rv", incdir);
    snprintf(kudasrc, sizeof kudasrc, "%s/../../kuda/libs/kuda/src", dir);
    snprintf(nvpath, sizeof nvpath, "%s/kudacc-nv", dir);
    snprintf(qcpath, sizeof qcpath, "%s/kudacc-qc", dir);
    snprintf(rvpath, sizeof rvpath, "%s/kudacc-rv", dir);
    snprintf(v3dpath, sizeof v3dpath, "%s/kudacc-v3d", dir);

    /* When --target was not explicitly set, also include RV64 / V3D if their
     * backends are built alongside kudacc. */
    if (!o.target_set && o.mode == MODE_KFATBIN && access(rvpath, X_OK) == 0)
        o.want_rv = 1;
    if (!o.target_set && o.mode == MODE_KFATBIN && access(v3dpath, X_OK) == 0)
        o.want_v3d = 1;

    base_name(o.input, base, sizeof base);
    if (o.keep) snprintf(work, sizeof work, ".");
    else {
        snprintf(work, sizeof work, "/tmp/kudacc.XXXXXX");
        if (!mkdtemp(work)) die("mkdtemp: %s", strerror(errno));
    }
    snprintf(pp, sizeof pp, "%s/%s.i", work, base);
    snprintf(rvpp, sizeof rvpp, "%s/%s.rv.i", work, base);
    snprintf(kmeta, sizeof kmeta, "%s/%s.kmeta", work, base);
    snprintf(rvmeta, sizeof rvmeta, "%s/%s.rvmeta", work, base);
    snprintf(v3dpp, sizeof v3dpp, "%s/%s.v3d.i", work, base);
    snprintf(v3dkmeta, sizeof v3dkmeta, "%s/%s.v3dmeta", work, base);
    snprintf(cubin, sizeof cubin, "%s/%s.cubin", work, base);
    snprintf(q8b, sizeof q8b, "%s/%s.q8b", work, base);
    snprintf(rvk, sizeof rvk, "%s/%s.rvk", work, base);
    snprintf(v3d, sizeof v3d, "%s/%s.v3d", work, base);

    want_gpu = o.want_nv || o.want_qc || o.want_v3d;

    /* phase 1: preprocess with the freestanding stub headers.  KUDA_SIM is
     * deliberately NOT defined: kudacc always compiles the GPU/device branch. */
    if (o.mode == MODE_E) {
        run_preprocess(&o, incdir, o.output, o.want_rv && !want_gpu, o.want_qc);
        return 0;
    }

    /* phase 2 + 3a: GPU targets (nv / qc / v3d) preprocess without KUDACC_RV */
    if (want_gpu) {
        run_preprocess(&o, incdir, pp, 0, o.want_qc);
        prog = parse_preprocessed(&o, pp, &src, &src_n);
        sc = kudacc_glsl_sidecar(prog, &sc_n, err, sizeof err);
        if (!sc)
            die("%s: %s", o.input, err);
        {
            struct kmeta_header h;
            memcpy(&h, sc, sizeof h);
            if (h.kernel_count == 0) die("%s: no compilable kernels", o.input);
            if (o.verbose)
                fprintf(stderr, "# codegen(glsl): %u kernels, %zu bytes sidecar\n",
                        h.kernel_count, sc_n);
        }
        write_file(kmeta, sc, sc_n);   /* dryrun: temp file, removed by cleanup */
        if (o.keep && !o.dryrun) keep_glsl(sc, sc_n);
    }

    /* phase 2 + 3b: RV64 C/RVV + rvmeta sidecar (preprocessed with KUDACC_RV) */
    if (o.want_rv) {
        const char *rv_pp_path = want_gpu ? rvpp : pp;
        char rvwarn[4096];
        rvwarn[0] = 0;
        /* RV always preprocesses + parses its own TU (with KUDACC_RV): the
         * GLSL pass lowers device calls by rewriting the shared AST in
         * place, so the RV pipeline must never consume the GPU tree. */
        run_preprocess(&o, incdir, rv_pp_path, 1, o.want_qc);
        if (want_gpu) has_rvpp = 1;
        rv_prog = parse_preprocessed(&o, rv_pp_path, &rv_src, &rv_src_n);
        kudacc_rv_set_target(o.rv_target ? o.rv_target : "riscv64");
        rvsc = kudacc_rv_sidecar(rv_prog, &rvsc_n, err, sizeof err, rvwarn, sizeof rvwarn);
        if (!rvsc)
            die("%s: %s", o.input, err);
        if (rvwarn[0])
            fprintf(stderr, "kudacc: %s: rv_c notices:\n%s", o.input, rvwarn);
        {
            struct rvmeta_header rh;
            memcpy(&rh, rvsc, sizeof rh);
            if (o.verbose)
                fprintf(stderr, "# codegen(rv_c): %u kernels, %u bytes C, %zu bytes sidecar\n",
                        rh.kernel_count, rh.c_bytes, rvsc_n);
        }
        write_file(rvmeta, rvsc, rvsc_n);
    }

    /* phase 3c: V3D gets its own TU without KUDACC_QC.  The QC cooperative
     * bodies use __shared__, which the V3D CSD CL route declines; sharing
     * the QC sidecar would silently drop kernels (e.g. rmsnorm) that V3D
     * otherwise compiles from the scalar portable bodies. */
    if (o.want_v3d && o.want_qc) {
        run_preprocess(&o, incdir, v3dpp, 0, 0);
        has_v3dpp = 1;
        v3d_prog = parse_preprocessed(&o, v3dpp, &v3d_src, &v3d_src_n);
        v3dsc = kudacc_glsl_sidecar(v3d_prog, &v3dsc_n, err, sizeof err);
        if (!v3dsc)
            die("%s: %s", o.input, err);
        {
            struct kmeta_header h;
            memcpy(&h, v3dsc, sizeof h);
            if (h.kernel_count == 0) die("%s: no compilable kernels (v3d)", o.input);
        }
        write_file(v3dkmeta, v3dsc, v3dsc_n);
    }

    /* phase 4: per-target backends */
    if (o.want_nv) {
        const char *av[5];
        if (!o.dryrun && access(nvpath, X_OK) != 0)
            die("backend %s not found (build it: make -C projects/kudacc)", nvpath);
        av[0] = nvpath; av[1] = kmeta; av[2] = "-o"; av[3] = cubin; av[4] = NULL;
        st = run_cmd((char *const *)av, &o);
        if (st != 0) die("kudacc-nv failed (status %d)", st);
        if (!o.dryrun) nv_img = read_file(cubin, &nv_n);
    }
    if (o.want_qc) {
        const char *av[5];
        if (!o.dryrun && access(qcpath, X_OK) != 0)
            die("backend %s not found (build it: make -C projects/kudacc)", qcpath);
        av[0] = qcpath; av[1] = kmeta; av[2] = "-o"; av[3] = q8b; av[4] = NULL;
        st = run_cmd((char *const *)av, &o);
        if (st != 0) die("kudacc-qc failed (status %d)", st);
        if (!o.dryrun) qc_img = read_file(q8b, &qc_n);
    }
    if (o.want_v3d) {
        const char *av[5];
        if (!o.dryrun && access(v3dpath, X_OK) != 0)
            die("backend %s not found (build it: make -C projects/kudacc)", v3dpath);
        av[0] = v3dpath; av[1] = v3dsc ? v3dkmeta : kmeta; av[2] = "-o"; av[3] = v3d; av[4] = NULL;
        st = run_cmd((char *const *)av, &o);
        if (st != 0) die("kudacc-v3d failed (status %d)", st);
        if (!o.dryrun) v3d_img = read_file(v3d, &v3d_n);
    }
    if (o.want_rv) {
        const char *av[20];
        int n = 0;
        if (!o.dryrun && access(rvpath, X_OK) != 0)
            die("backend %s not found (build it: make -C projects/kudacc bin/kudacc-rv)", rvpath);
        av[n++] = rvpath;
        av[n++] = rvmeta;
        av[n++] = "-o";
        av[n++] = rvk;
        av[n++] = "-I";
        av[n++] = kudasrc;
        av[n++] = "-I";
        av[n++] = rvincdir;
        if (o.rv_march) {
            av[n++] = "--march";
            av[n++] = o.rv_march;
        } else if (kudacc_rv_default_march()) {
            av[n++] = "--march";
            av[n++] = kudacc_rv_default_march();
        }
        if (o.strict_fp32) av[n++] = "--strict-fp32";
        if (o.verbose) av[n++] = "-v";
        if (o.keep)    av[n++] = "-keep";
        av[n] = NULL;
        st = run_cmd((char *const *)av, &o);
        if (st != 0) die("kudacc-rv failed (status %d)", st);
        if (!o.dryrun) rv_img = read_file(rvk, &rv_n);
    }

    /* phase 5: container + output */
    if (!o.output) {
        const char *ext = o.mode == MODE_CUBIN  ? ".cubin"  :
                          o.mode == MODE_FATBIN ? ".fatbin" :
                          o.mode == MODE_RVK    ? ".rvk"    : ".kfatbin";
        snprintf(defout, sizeof defout, "%s%s", base, ext);
        o.output = defout;
    }
    if (!o.dryrun) {
        if (o.mode == MODE_CUBIN) {
            write_file(o.output, nv_img, nv_n);
        } else if (o.mode == MODE_RVK) {
            write_file(o.output, rv_img, rv_n);
        } else if (o.mode == MODE_FATBIN) {
            size_t wn = 0;
            uint8_t *w = kudacc_fatbin_wrap(nv_img, nv_n, ARCH_NV, &wn);
            if (!w) die("fatbin wrap failed");
            write_file(o.output, w, wn);
            free(w);
        } else {
            struct kudacc_image images[4];
            size_t pn = 0;
            uint8_t *packed;
            int ni = 0;
            if (nv_img) {
                images[ni].arch = ARCH_NV;
                images[ni].kind = KFATBIN_KIND_CUBIN;
                images[ni].data = nv_img;
                images[ni].size = nv_n;
                ni++;
            }
            if (qc_img) {
                images[ni].arch = ARCH_QC;
                images[ni].kind = KFATBIN_KIND_Q8B;
                images[ni].data = qc_img;
                images[ni].size = qc_n;
                ni++;
            }
            if (rv_img) {
                images[ni].arch = ARCH_RV;
                images[ni].kind = KFATBIN_KIND_RV64;
                images[ni].data = rv_img;
                images[ni].size = rv_n;
                ni++;
            }
            if (v3d_img) {
                images[ni].arch = ARCH_V3D;
                images[ni].kind = KFATBIN_KIND_V3D;
                images[ni].data = v3d_img;
                images[ni].size = v3d_n;
                ni++;
            }
            packed = kudacc_kfatbin_pack(images, ni, &pn);
            if (!packed) die("kfatbin pack failed");
            write_file(o.output, packed, pn);
            free(packed);
        }
        if (o.verbose)
            fprintf(stderr, "# output: %s\n", o.output);
    }

    /* cleanup */
    if (!o.keep) {
        unlink(pp);
        if (has_rvpp) unlink(rvpp);
        if (has_v3dpp) unlink(v3dpp);
        if (sc) unlink(kmeta);
        if (rvsc) unlink(rvmeta);
        if (v3dsc) unlink(v3dkmeta);
        if (nv_img) unlink(cubin);
        if (qc_img) unlink(q8b);
        if (rv_img) unlink(rvk);
        if (v3d_img) unlink(v3d);
        rmdir(work);
    } else if (o.keep && !o.dryrun && o.verbose) {
        fprintf(stderr, "# intermediates kept in %s\n", work);
    }
    free(src);
    free(rv_src);
    free(sc);
    free(rvsc);
    free(v3d_src);
    free(v3dsc);
    free(nv_img);
    free(qc_img);
    free(rv_img);
    free(v3d_img);
    if (prog) kfe_program_free(prog);
    if (rv_prog) kfe_program_free(rv_prog);
    if (v3d_prog) kfe_program_free(v3d_prog);
    return 0;
}