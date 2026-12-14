/*
 * driver.c - kudacc: nvcc-compatible device compiler driver (M1).
 *
 * Pipeline (mirrors nvcc's phase design; backends are separate executables
 * because nvcompiler and adrenocompiler both define the pglc_* contract):
 *
 *   .cu -> host cc -E -nostdinc (stub headers in ../include)
 *       -> kfe parse -> GLSL ES 3.10 + kmeta sidecar
 *       -> bin/kudacc-nv <sidecar> -o <cubin>   (sm_87 SASS -> cubin)
 *       -> bin/kudacc-qc <sidecar> -o <q8b>     (ir3 -> q8b image)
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
#include "kfatbin_pack.h"
#include "kfatbin.h"

#define KUDACC_VERSION "0.1.0"
#define ARCH_NV 87
#define ARCH_QC 690

enum mode { MODE_KFATBIN, MODE_CUBIN, MODE_FATBIN, MODE_E };

#define MAX_EXTRA 256

struct opts {
    const char *input;
    const char *output;
    int mode;
    int want_nv, want_qc, target_set;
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
"Default output is a .kfatbin holding both sm_87 (NVIDIA) and q8b (Adreno)\n"
"images; libkuda selects the entry matching the active backend.\n"
"\n"
"Options:\n"
"  -o <file>            output path (default: input base + mode extension)\n"
"  -cubin               emit sm_87 cubin only\n"
"  -fatbin              emit NVIDIA fatbin (sm_87-only builds)\n"
"  --kfatbin            emit KUDA multi-arch container (default)\n"
"  -E                   preprocess only (like nvcc -E)\n"
"  --target <t>         qcom8gen3 | orin.nano | all (default all)\n"
"  -arch=sm_87          accepted; other architectures are declined\n"
"  -gencode arch=compute_87,code=sm_87   accepted (sm_87 only)\n"
"  -I<dir> -D<def> -U<def>   forwarded to the preprocessor\n"
"  -std=c++11|14|17     preprocessor language mode\n"
"  -O0..3               accepted (fixed optimization pipeline in M1)\n"
"  -Xcompiler <opt>     forwarded to the preprocessor/host cc\n"
"  -keep                retain intermediates (.i/.kmeta/.glsl/.cubin/.q8b)\n"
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
    if (!strcmp(v, "orin.nano"))      { o->want_nv = 1; o->want_qc = 0; }
    else if (!strcmp(v, "qcom8gen3")) { o->want_nv = 0; o->want_qc = 1; }
    else if (!strcmp(v, "all"))       { o->want_nv = 1; o->want_qc = 1; }
    else die("unknown --target '%s' (qcom8gen3 | orin.nano | all)", v);
}

static void parse_args(int argc, char **argv, struct opts *o)
{
    int i;
    memset(o, 0, sizeof *o);
    o->mode = MODE_KFATBIN;
    o->want_nv = o->want_qc = 1;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val;
        if (!strcmp(a, "--version")) {
            printf("kudacc %s (M1 device compiler: kfe -> GLSL ES 3.10 -> "
                   "sm_87 cubin / Adreno q8b -> kfatbin)\n", KUDACC_VERSION);
            exit(0);
        }
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) { usage(stdout); exit(0); }
        if (!strcmp(a, "-v")) { o->verbose = 1; continue; }
        if (!strcmp(a, "--dryrun")) { o->dryrun = o->verbose = 1; continue; }
        if (!strcmp(a, "-keep")) { o->keep = 1; continue; }
        if (!strcmp(a, "-E")) { o->mode = MODE_E; continue; }
        if (!strcmp(a, "-cubin")) { o->mode = MODE_CUBIN; continue; }
        if (!strcmp(a, "-fatbin")) { o->mode = MODE_FATBIN; continue; }
        if (!strcmp(a, "--kfatbin")) { o->mode = MODE_KFATBIN; continue; }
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
            if (!val) die("--target needs qcom8gen3 | orin.nano | all");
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

int main(int argc, char **argv)
{
    struct opts o;
    const char *dir;
    char incdir[PATH_MAX], nvpath[PATH_MAX], qcpath[PATH_MAX];
    char work[PATH_MAX], base[128];
    char pp[PATH_MAX], kmeta[PATH_MAX], cubin[PATH_MAX], q8b[PATH_MAX];
    char defout[256];
    uint8_t *src, *sc, *nv_img = NULL, *qc_img = NULL;
    size_t src_n = 0, sc_n = 0, nv_n = 0, qc_n = 0;
    kfe_program *prog;
    char err[512];
    int st;

    parse_args(argc, argv, &o);

    dir = exe_dir(argv[0]);
    if (!dir) die("cannot locate kudacc executable directory");
    snprintf(incdir, sizeof incdir, "%s/../include", dir);
    snprintf(nvpath, sizeof nvpath, "%s/kudacc-nv", dir);
    snprintf(qcpath, sizeof qcpath, "%s/kudacc-qc", dir);

    base_name(o.input, base, sizeof base);
    if (o.keep) snprintf(work, sizeof work, ".");
    else {
        snprintf(work, sizeof work, "/tmp/kudacc.XXXXXX");
        if (!mkdtemp(work)) die("mkdtemp: %s", strerror(errno));
    }
    snprintf(pp, sizeof pp, "%s/%s.i", work, base);
    snprintf(kmeta, sizeof kmeta, "%s/%s.kmeta", work, base);
    snprintf(cubin, sizeof cubin, "%s/%s.cubin", work, base);
    snprintf(q8b, sizeof q8b, "%s/%s.q8b", work, base);

    /* phase 1: preprocess with the freestanding stub headers.  KUDA_SIM is
     * deliberately NOT defined: kudacc always compiles the GPU branch. */
    {
        const char *av[MAX_EXTRA + 24];
        int n = 0, j;
        av[n++] = "cc";
        av[n++] = "-E";
        av[n++] = "-nostdinc";
        av[n++] = "-x";
        av[n++] = "c++";
        av[n++] = "-D__CUDACC__";
        av[n++] = "-DKUDACC";
        /* ops sources gate their tensor-core (mma.sync) fast path on this.
         * KUDACC_TENSOR=1 opts into the IMMA lowering instead. */
        if (!getenv("KUDACC_TENSOR"))
            av[n++] = "-DKUDACC_PORTABLE";
        {
            static char incflag[PATH_MAX + 4];
            snprintf(incflag, sizeof incflag, "-I%s", incdir);
            av[n++] = incflag;
        }
        for (j = 0; j < o.nextra; j++) av[n++] = o.extra[j];
        if (o.std) av[n++] = o.std;
        av[n++] = o.input;
        if (o.mode == MODE_E) {
            if (o.output) { av[n++] = "-o"; av[n++] = o.output; }
        } else {
            av[n++] = "-o";
            av[n++] = pp;
        }
        av[n] = NULL;
        /* --dryrun still preprocesses (read-only analysis) so the frontend
         * phases can run and the backend commands can be traced */
        {
            struct opts run_o = o;
            run_o.dryrun = 0;
            st = run_cmd((char *const *)av, &run_o);
        }
        if (st != 0) die("preprocessing failed (%s -E)", "cc");
        if (o.mode == MODE_E) return 0;
    }

    /* phase 2: CUDA frontend */
    src = read_file(pp, &src_n);
    prog = kfe_parse((const char *)src, err, sizeof err);
    if (!prog)
        die("%s: %s", o.input, err);
    if (prog->warnings)
        fprintf(stderr, "kudacc: %s: warnings (line numbers in preprocessed TU):\n%s",
                o.input, prog->warnings);
    if (o.verbose)
        fprintf(stderr, "# kfe: %d functions parsed\n", prog->nfuncs);

    /* phase 3: GLSL + metadata sidecar */
    sc = kudacc_glsl_sidecar(prog, &sc_n, err, sizeof err);
    if (!sc)
        die("%s: %s", o.input, err);
    {
        struct kmeta_header h;
        memcpy(&h, sc, sizeof h);
        if (h.kernel_count == 0) die("%s: no compilable kernels", o.input);
        if (o.verbose)
            fprintf(stderr, "# codegen: %u kernels, %zu bytes sidecar\n",
                    h.kernel_count, sc_n);
    }
    write_file(kmeta, sc, sc_n);   /* dryrun: temp file, removed by cleanup */
    if (o.keep && !o.dryrun) keep_glsl(sc, sc_n);

    /* phase 4: per-target backends (sidecar embeds the GLSL text) */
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

    /* phase 5: container + output */
    if (!o.output) {
        const char *ext = o.mode == MODE_CUBIN ? ".cubin" :
                          o.mode == MODE_FATBIN ? ".fatbin" : ".kfatbin";
        snprintf(defout, sizeof defout, "%s%s", base, ext);
        o.output = defout;
    }
    if (!o.dryrun) {
        if (o.mode == MODE_CUBIN) {
            write_file(o.output, nv_img, nv_n);
        } else if (o.mode == MODE_FATBIN) {
            size_t wn = 0;
            uint8_t *w = kudacc_fatbin_wrap(nv_img, nv_n, ARCH_NV, &wn);
            if (!w) die("fatbin wrap failed");
            write_file(o.output, w, wn);
            free(w);
        } else {
            struct kudacc_image images[2];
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
        unlink(kmeta);
        if (nv_img) unlink(cubin);
        if (qc_img) unlink(q8b);
        rmdir(work);
    } else if (o.keep && !o.dryrun && o.verbose) {
        fprintf(stderr, "# intermediates kept in %s\n", work);
    }
    free(src);
    free(sc);
    free(nv_img);
    free(qc_img);
    kfe_program_free(prog);
    return 0;
}