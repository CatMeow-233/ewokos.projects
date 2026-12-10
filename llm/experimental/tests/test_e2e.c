/*
 * test_e2e.c - EXPERIMENTAL end-to-end test (DESIGN 3.6): the "speed"
 * primitives against the STABLE engine on the CPU sim.
 *
 * Binary = this file (which #includes the experimental CLI
 * bin/llm_x/llm_x.c with its main renamed, so the exact `llm_x ce` code path
 * is tested) + llm_ext_unit.c (engine + accessors, its own TU) + cli_unit.c
 * (synthetic GGUF writers, its own TU) + the speed library + tok/gguf + kuda
 * sim + the experimental kernels.  This TU sees only llm.h, llm_ext.h,
 * llmx_speed.h, kuda.h and syn_models.h.
 *
 * Usage:  test_e2e <ops.cubin | dir holding ops.cubin>
 * Writes temporary GGUF files (e2e_*.gguf) into the CURRENT directory and
 * deletes them: run it from a scratch directory.
 *
 * What is covered (test_ext.c already covers head rows x hidden == logits,
 * KV bookkeeping, the sticky greedy state and the llm_ext refusals, so they
 * are not repeated here):
 *   (b) chunked device CE over the model head (llm_x's x_ce_engine:
 *       llm_ext_hidden rows copied device-to-device, head uploaded as f32,
 *       llmx_dev_ce) == CE computed from the STABLE llm_step logits, for
 *       llama, mistral, qwen2 (the untied head), qwen3 and phi3, F32 and
 *       quantised, chunk in {1, 7, 64, V-1, V, V+11}; tolerance
 *       1e-5*max(1,CE) for F32 heads, 1e-4*max(1,CE) for quantised heads.
 *       Also the CE gradient gH against (softmax - onehot)/N of the llm_step
 *       logits times the head rows.
 *   KL: llmx_dev_kl_tail on the student's hidden states and head vs
 *       llmx_ref_kl_tail_logits on the student's llm_step logits, with the
 *       payload built by llmx_topk_from_logits from a TEACHER's llm_step
 *       logits (teacher = the other precision of the same family: same
 *       vocabulary), K in {1, 8, V}; teacher == student gives ~0 loss and
 *       ~0 gradient.
 *   (d) fold: F32 models of llama/mistral/qwen2/qwen3/phi3 -> llmx_fold_gguf
 *       -> the folded model's logits equal the original's through the
 *       engine's double reference (llm_ref_forward, max|dz|/max|z| <= 1e-6)
 *       and through the device forward (llm_step, <= 1e-5), argmax equal
 *       whenever the top-2 margin exceeds 1e-4*max|z|; report counters;
 *       folding the folded file again changes nothing (byte-identical);
 *       quantised models: nothing folded, byte-identical output, identical
 *       logits; gemma/gemma2/gemma4 refused without an output file.
 *   (e) refusals of the CE path: final softcap (gemma, gemma2),
 *       architecture outside the allowlist (gemma4), ids out of range, too
 *       few ids, more positions than the KV length; the engine keeps working.
 * The engine is a singleton: models are loaded and freed one at a time.
 * Prints one line per check and "e2e: N passed, M failed"; exit 1 on any
 * failure, 2 on a setup error.
 */
#define main llm_x_main
#include "../bin/llm_x/llm_x.c"
#undef main

#include "syn_models.h"

#include <dirent.h>
#include <stdarg.h>

#define E2E_CTX 16
#define E2E_NIDS 16

/* tolerances (DESIGN 3.1 / 3.6) */
#define TOL_FOLD_REF 1e-6
#define TOL_FOLD_DEV 1e-5
#define TOL_MARGIN 1e-4
#define TOL_KL_ZERO 1e-5
/* Gradient comparisons against the llm_step logits (norm-wise,
 * max|dev - ref| / max|ref|).  The device runs the f32 GEMM over the
 * f32-dequantised head, the stable path runs the engine's GEMV kernels: the
 * two logit sets differ by ~1e-6 (F32 heads) and, for quantised heads, by
 * the difference between the device GEMV on the Q4_K/Q6_K blocks and the
 * host dequantisation (test_ext measured up to ~2e-4 absolute per logit on
 * these models).  F32 heads use the DESIGN 3.2 device metric 3e-5.  For
 * quantised heads the measured gradient error on the sim was <= 3.2e-6
 * (gcc and clang); 1e-4 keeps a 30x margin while still catching a wrong
 * gradient (which is O(1) off). */
#define TOL_GRAD_F32 3e-5
#define TOL_GRAD_QUANT 1e-4

static int n_pass, n_fail;
static const char *cubin;

/* DESIGN 3.6(b): CE tolerance, F32 head 1e-5*max(1,CE), quantised 1e-4
 * relative.  Kept independent of llm_x's own x_ce_tol (which is checked
 * against this one). */
static double ce_tol(uint32_t head_type, double ce)
{
    double scale = fabs(ce) > 1.0 ? fabs(ce) : 1.0;
    return (head_type == 0 ? 1e-5 : 1e-4) * scale;
}

static void check(int ok, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

static void check(int ok, const char *fmt, ...)
{
    va_list ap;

    if (ok)
        n_pass++;
    else
        n_fail++;
    printf("%s ", ok ? "PASS" : "FAIL");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
}

static const int base_ids[E2E_NIDS] = {1, 7, 42, 3, 99, 200, 5, 17, 250, 0, 128, 64, 33, 255, 11, 77};

static double max_abs(const double *a, size_t n)
{
    double m = 0.0;

    for (size_t i = 0; i < n; i++)
        if (fabs(a[i]) > m)
            m = fabs(a[i]);
    return m;
}

/* max|a - b| / max|b| (absolute when max|b| == 0; NaN counts as huge) */
static double rel_err(const double *a, const double *b, size_t n)
{
    double md = 0.0, mb = max_abs(b, n);

    for (size_t i = 0; i < n; i++) {
        double d = fabs(a[i] - b[i]);
        if (!(d <= md))
            md = d;
    }
    if (md != md)
        return INFINITY;
    return mb > 0.0 ? md / mb : md;
}

static size_t argmax(const double *z, size_t n, double *margin)
{
    size_t a = 0, b = n > 1 ? 1 : 0;

    if (n > 1 && z[1] > z[0]) {
        a = 1;
        b = 0;
    }
    for (size_t i = 2; i < n; i++) {
        if (z[i] > z[a]) {
            b = a;
            a = i;
        } else if (z[i] > z[b]) {
            b = i;
        }
    }
    *margin = n > 1 ? z[a] - z[b] : INFINITY;
    return a;
}

static llm_engine *load(const char *path)
{
    llm_engine *e = llm_load(path, cubin, E2E_CTX);

    check(e != NULL, "load %s", path);
    return e;
}

/* llm_step logits of positions 0..N-1 (fresh decode state), as doubles. */
static int step_logits(llm_engine *e, const int *ids, size_t N, size_t V, double *z)
{
    float *f = (float *)malloc(V * sizeof(float));

    if (!f)
        return -1;
    llm_ext_reset_decode_state(e);
    for (size_t p = 0; p < N; p++) {
        if (llm_step(e, ids[p], (int)p, f) != 0) {
            free(f);
            return -1;
        }
        for (size_t v = 0; v < V; v++)
            z[p * V + v] = f[v];
    }
    free(f);
    return 0;
}

/* mean next-token CE of ids[1..N] from logits z[N*V] (independent of llm_x) */
static double ce_from_logits(const double *z, const int *ids, size_t N, size_t V)
{
    double sum = 0.0;

    for (size_t n = 0; n < N; n++) {
        double m = -INFINITY, s = 0.0;
        for (size_t v = 0; v < V; v++)
            if (z[n * V + v] > m)
                m = z[n * V + v];
        for (size_t v = 0; v < V; v++)
            s += exp(z[n * V + v] - m);
        sum += m + log(s) - z[n * V + (size_t)ids[n + 1]];
    }
    return sum / (double)N;
}

/* gH_ref[n,:] = sum_v gz[n,v] * W[v,:] */
static void grad_h(const double *gz, const float *W, size_t N, size_t V, size_t E, double *gH)
{
    for (size_t n = 0; n < N; n++)
        for (size_t k = 0; k < E; k++) {
            double s = 0.0;
            for (size_t v = 0; v < V; v++)
                s += gz[n * V + v] * (double)W[v * E + k];
            gH[n * E + k] = s;
        }
}

static int read_dev(CUdeviceptr src, size_t n, double *dst)
{
    float *f = (float *)malloc(n * sizeof(float));
    int rc = -1;

    if (f && kuMemcpyDtoH(f, src, n * sizeof(float)) == KUDA_SUCCESS) {
        for (size_t i = 0; i < n; i++)
            dst[i] = f[i];
        rc = 0;
    }
    free(f);
    return rc;
}

static int files_equal(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int eq = fa && fb, ca, cb;

    while (eq) {
        ca = fgetc(fa);
        cb = fgetc(fb);
        if (ca != cb)
            eq = 0;
        if (ca == EOF || cb == EOF)
            break;
    }
    if (fa)
        fclose(fa);
    if (fb)
        fclose(fb);
    return eq;
}

static int file_exists(const char *p)
{
    FILE *f = fopen(p, "rb");

    if (!f)
        return 0;
    fclose(f);
    return 1;
}

/* ------------------------------------------------------------------ */
/* (b) CE and KL on one loaded student model                           */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *arch;
    const char *prec;     /* "f32" / "quant" */
    size_t n;             /* ids used (N = n - 1 positions) */
    size_t V, E;
    const double *z_self;     /* this model's llm_step logits [N*V] */
    const double *z_teacher;  /* the other precision's logits [N*V] */
} student;

static void ce_checks(llm_engine *e, const student *s)
{
    static const size_t extra[] = {1, 7, 64};
    size_t N = s->n - 1, V = s->V;
    size_t chunks[6];
    double ce_st = ce_from_logits(s->z_self, base_ids, N, V);
    x_ce_result r;
    int rc;

    chunks[0] = extra[0];
    chunks[1] = extra[1];
    chunks[2] = extra[2];
    chunks[3] = V - 1;
    chunks[4] = V;
    chunks[5] = V + 11;
    for (size_t c = 0; c < 6; c++) {
        /* odd runs upload the head in ragged 3-row blocks (V = 256 = 85*3+1) */
        x_head_block_bytes = c & 1 ? 3 * s->E * sizeof(float) + 1 : X_HEAD_BLOCK_BYTES;
        rc = x_ce_engine(e, NULL, base_ids, s->n, chunks[c], 0, &r);
        x_head_block_bytes = X_HEAD_BLOCK_BYTES;
        if (rc != 0) {
            check(0, "(b) %s %s chunk=%zu: x_ce_engine rc=%d", s->arch, s->prec, chunks[c], rc);
            continue;
        }
        double tol = ce_tol(r.hi.ggml_type, ce_st), d = fabs(r.ce - ce_st);
        check(d <= tol,
              "(b) %s %s chunk=%zu%s: device CE %.9f vs llm_step CE %.9f |d|=%.2e (tol %.1e)",
              s->arch, s->prec, chunks[c], c & 1 ? " (head in 3-row blocks)" : "", r.ce, ce_st,
              d, tol);
        size_t cw = chunks[c] < V ? chunks[c] : V;
        check(r.N == N && r.V == V && r.st.peak_logit_bytes == N * cw * 4 &&
                  r.st.full_logit_bytes == N * V * 4 && r.st.chunks == (V + cw - 1) / cw &&
                  r.st.passes == 1,
              "(b) %s %s chunk=%zu: stats N=%zu peak=%zu full=%zu chunks=%zu passes=%zu",
              s->arch, s->prec, chunks[c], r.N, r.st.peak_logit_bytes, r.st.full_logit_bytes,
              r.st.chunks, r.st.passes);
    }
    /* the CLI's --check path agrees with this test's own computation */
    rc = x_ce_engine(e, NULL, base_ids, s->n, 64, 1, &r);
    check(rc == 0 && r.have_ref && fabs(r.ce_ref - ce_st) <= 1e-9 * (1.0 + fabs(ce_st)) &&
              r.tol == ce_tol(r.hi.ggml_type, r.ce_ref) && fabs(r.ce - r.ce_ref) <= r.tol,
          "(b) %s %s: llm_x --check reference %.9f == %.9f, |device - ref| %.2e <= %.1e", s->arch,
          s->prec, r.ce_ref, ce_st, fabs(r.ce - r.ce_ref), r.tol);
}

/* Device gradients/losses for CE and KL on the trunk of this student. */
static void grad_kl_checks(llm_engine *e, const student *s)
{
    size_t N = s->n - 1, V = s->V, E = s->E, NV = N * V;
    double *gz = NULL, *gH_ref = NULL, *gH_dev = NULL, *zT_logit = NULL;
    double *lz = NULL, *lpt = NULL;
    float *W = NULL;
    int *ids = NULL;
    CUdeviceptr gH = 0;
    CUcontext ctx;
    CUstream st;
    llmx_dev *d = NULL;
    llm_ext_head_info hi;
    x_trunk t;
    int have_trunk = 0, quant, rc;
    double tol_g;

    memset(&t, 0, sizeof(t));
    gz = (double *)malloc(NV * sizeof(double));
    gH_ref = (double *)malloc(N * E * sizeof(double));
    gH_dev = (double *)malloc(N * E * sizeof(double));
    zT_logit = (double *)malloc(NV * sizeof(double));
    lz = (double *)malloc(N * sizeof(double));
    lpt = (double *)malloc(N * sizeof(double));
    W = (float *)malloc(V * E * sizeof(float));
    ids = (int *)malloc(NV * sizeof(int));
    if (!gz || !gH_ref || !gH_dev || !zT_logit || !lz || !lpt || !W || !ids) {
        check(0, "%s %s: host memory", s->arch, s->prec);
        goto out;
    }
    if (x_head_probe(e, &hi) != 0 || llm_ext_device(e, &ctx, &st) != 0 ||
        llm_ext_head_rows_f32(e, 0, V, W) != 0) {
        check(0, "%s %s: head probe / device / head rows", s->arch, s->prec);
        goto out;
    }
    quant = hi.ggml_type != 0;
    tol_g = quant ? TOL_GRAD_QUANT : TOL_GRAD_F32;
    x_head_block_bytes = 7 * E * sizeof(float);   /* 37 blocks, ragged last one */
    rc = x_trunk_build(e, &hi, base_ids, N, &t);
    x_head_block_bytes = X_HEAD_BLOCK_BYTES;
    if (rc != 0) {
        check(0, "%s %s: x_trunk_build", s->arch, s->prec);
        goto out;
    }
    have_trunk = 1;
    d = llmx_dev_open(ctx, st, NULL);
    if (!d || x_alloc(&gH, N * E * sizeof(float), "gH") != 0) {
        check(0, "%s %s: llmx_dev_open / gH", s->arch, s->prec);
        goto out;
    }

    /* CE gradient vs (softmax(z) - onehot)/N of the llm_step logits */
    {
        double loss = 0.0, ce_st = ce_from_logits(s->z_self, base_ids, N, V), err;
        int rce = llmx_dev_ce(d, t.H, t.W, base_ids + 1, N, V, E, 7, &loss, gH, NULL, NULL, NULL);

        for (size_t n = 0; n < N; n++) {
            const double *z = s->z_self + n * V;
            double m = -INFINITY, sum = 0.0;
            for (size_t v = 0; v < V; v++)
                if (z[v] > m)
                    m = z[v];
            for (size_t v = 0; v < V; v++)
                sum += exp(z[v] - m);
            for (size_t v = 0; v < V; v++)
                gz[n * V + v] = (exp(z[v] - m) / sum - (v == (size_t)base_ids[n + 1])) / (double)N;
        }
        grad_h(gz, W, N, V, E, gH_ref);
        err = rce == 0 && read_dev(gH, N * E, gH_dev) == 0 ? rel_err(gH_dev, gH_ref, N * E) : INFINITY;
        check(rce == 0 && fabs(loss - ce_st) <= ce_tol(hi.ggml_type, ce_st) && err <= tol_g,
              "(b) %s %s: CE with gH (chunk 7): |dL| %.2e, gH rel %.2e (tol %.1e)", s->arch,
              s->prec, fabs(loss - ce_st), err, tol_g);
    }

    /* KL: teacher = other precision (K = 1, 8, V) and teacher == student */
    for (int which = 0; which < 2; which++) {
        const double *zT = which == 0 ? s->z_teacher : s->z_self;
        static const size_t ks[3] = {1, 8, 0};

        for (size_t ki = 0; ki < 3; ki++) {
            size_t K = ks[ki] ? ks[ki] : V;
            llmx_topk tk;
            double lref = 0.0, ldev = 0.0, err;
            int rr, rd;

            if (which == 1 && ki != 1)
                continue;   /* teacher == student: one K is enough */
            if (llmx_topk_from_logits(zT, N, V, K, ids, zT_logit, lz, lpt) != 0) {
                check(0, "%s %s: llmx_topk_from_logits K=%zu", s->arch, s->prec, K);
                continue;
            }
            tk.K = K;
            tk.ids = ids;
            tk.logit = zT_logit;
            tk.logZ = lz;
            tk.log_ptail = lpt;
            rr = llmx_ref_kl_tail_logits(s->z_self, &tk, N, V, &lref, gz);
            rd = llmx_dev_kl_tail(d, t.H, t.W, &tk, N, V, E, 64, &ldev, gH, NULL, NULL, NULL);
            if (rr != 0 || rd != 0) {
                check(0, "KL %s %s %s K=%zu: ref rc %d, device rc %d (%s)", s->arch, s->prec,
                      which ? "teacher==student" : "teacher=other", K, rr, rd, llmx_dev_error(d));
                continue;
            }
            grad_h(gz, W, N, V, E, gH_ref);
            err = read_dev(gH, N * E, gH_dev) == 0 ? rel_err(gH_dev, gH_ref, N * E) : INFINITY;
            if (which == 0) {
                double tl = ce_tol(hi.ggml_type, lref);
                check(fabs(ldev - lref) <= tl && err <= tol_g && lref > 0.0,
                      "KL %s %s teacher=%s K=%zu: device %.9f ref(llm_step logits) %.9f |d| %.2e "
                      "(tol %.1e), gH rel %.2e (tol %.1e)",
                      s->arch, s->prec, quant ? "f32" : "quant", K, ldev, lref, fabs(ldev - lref),
                      tl, err, tol_g);
            } else {
                double gmax = max_abs(gH_dev, N * E);
                check(fabs(lref) <= 1e-12 && fabs(ldev) <= TOL_KL_ZERO && gmax <= 1e-4,
                      "KL %s %s teacher==student K=%zu: ref %.2e device %.2e (tol %.0e), "
                      "max|gH| %.2e (tol 1e-4)",
                      s->arch, s->prec, K, lref, ldev, TOL_KL_ZERO, gmax);
            }
        }
    }

out:
    if (d)
        llmx_dev_close(d);
    x_free(&gH);
    if (have_trunk)
        x_trunk_free(&t);
    free(gz);
    free(gH_ref);
    free(gH_dev);
    free(zT_logit);
    free(lz);
    free(lpt);
    free(W);
    free(ids);
}

static void section_b(void)
{
    static const char *const archs[] = {"llama", "mistral", "qwen2", "qwen3", "phi3"};

    for (size_t a = 0; a < sizeof(archs) / sizeof(archs[0]); a++) {
        const char *arch = archs[a];
        int idx = syn_find(arch);
        char pf[96], pq[96];
        double *zf = NULL, *zq = NULL;
        llm_engine *e;
        size_t n = E2E_NIDS, V = 0, E = 0;

        if (idx < 0) {
            check(0, "(b) synthetic family %s exists", arch);
            continue;
        }
        snprintf(pf, sizeof(pf), "e2e_%s_f32.gguf", arch);
        snprintf(pq, sizeof(pq), "e2e_%s_quant.gguf", arch);
        if (syn_write_model(idx, pf, 0, E2E_CTX) != 0 || syn_write_model(idx, pq, 1, E2E_CTX) != 0) {
            check(0, "(b) write %s models", arch);
            remove(pf);
            remove(pq);
            continue;
        }
        /* pass 1: logits of both precisions (teacher material) */
        for (int q = 0; q < 2; q++) {
            double **z = q ? &zq : &zf;

            e = load(q ? pq : pf);
            if (!e)
                continue;
            V = (size_t)llm_config(e)->n_vocab;
            E = (size_t)llm_config(e)->n_embd;
            /* sliding-window models clamp the KV length (mistral: 8) */
            if ((size_t)llm_ctx(e) + 1 < n)
                n = (size_t)llm_ctx(e) + 1;
            *z = (double *)malloc((E2E_NIDS - 1) * V * sizeof(double));
            if (!*z || step_logits(e, base_ids, n - 1, V, *z) != 0) {
                check(0, "(b) %s %s llm_step logits", arch, q ? "quant" : "f32");
                free(*z);
                *z = NULL;
            }
            llm_free(e);
        }
        if (zf && zq) {
            /* pass 2: device CE / KL on each precision as the student */
            for (int q = 0; q < 2; q++) {
                student s;

                s.arch = arch;
                s.prec = q ? "quant" : "f32";
                s.n = n;
                s.V = V;
                s.E = E;
                s.z_self = q ? zq : zf;
                s.z_teacher = q ? zf : zq;
                e = load(q ? pq : pf);
                if (!e)
                    continue;
                ce_checks(e, &s);
                grad_kl_checks(e, &s);
                llm_free(e);
            }
        }
        free(zf);
        free(zq);
        remove(pf);
        remove(pq);
    }
}

/* ------------------------------------------------------------------ */
/* (d) fold through the engine                                         */
/* ------------------------------------------------------------------ */

typedef struct {
    double ref[256 * 4];   /* llm_ref_forward: last-position logits (V <= 1024) */
    double *dev;           /* llm_step logits [N*V] */
    size_t N, V;
    int ok;
} fwd;

static void forward(const char *path, size_t T, fwd *f)
{
    llm_engine *e = load(path);

    f->ok = 0;
    f->dev = NULL;
    if (!e)
        return;
    f->V = (size_t)llm_config(e)->n_vocab;
    if ((size_t)llm_ctx(e) < T)
        T = (size_t)llm_ctx(e);
    f->N = T;
    if (f->V > sizeof(f->ref) / sizeof(f->ref[0])) {
        check(0, "fold: vocabulary %zu too large for the test buffers", f->V);
        llm_free(e);
        return;
    }
    f->dev = (double *)malloc(T * f->V * sizeof(double));
    if (f->dev && llm_ref_forward(e, base_ids, (int)T, f->ref) == 0 &&
        step_logits(e, base_ids, T, f->V, f->dev) == 0)
        f->ok = 1;
    check(f->ok, "fold: forward passes of %s (T=%zu)", path, T);
    llm_free(e);
}

static void cmp_logits(const char *arch, const fwd *a, const fwd *b)
{
    double r = rel_err(b->ref, a->ref, a->V), dmax = 0.0, margin;
    size_t am, bm, bad = 0;
    double sc = max_abs(a->dev, a->N * a->V);

    check(r <= TOL_FOLD_REF, "(d) %s fold: double reference max|dz|/max|z| = %.2e (tol %.0e)", arch,
          r, TOL_FOLD_REF);
    am = argmax(a->ref, a->V, &margin);
    bm = argmax(b->ref, b->V, &dmax);
    check(margin <= TOL_MARGIN * max_abs(a->ref, a->V) || am == bm,
          "(d) %s fold: reference argmax %zu == %zu (margin %.2e)", arch, am, bm, margin);
    dmax = 0.0;
    for (size_t i = 0; i < a->N * a->V; i++)
        if (!(fabs(a->dev[i] - b->dev[i]) <= dmax))
            dmax = fabs(a->dev[i] - b->dev[i]);
    check(sc > 0 && dmax / sc <= TOL_FOLD_DEV,
          "(d) %s fold: device logits (%zu positions) max|dz|/max|z| = %.2e (tol %.0e)", arch,
          a->N, dmax / sc, TOL_FOLD_DEV);
    for (size_t p = 0; p < a->N; p++) {
        double m2;
        am = argmax(a->dev + p * a->V, a->V, &margin);
        bm = argmax(b->dev + p * a->V, a->V, &m2);
        if (am != bm && margin > TOL_MARGIN * max_abs(a->dev + p * a->V, a->V))
            bad++;
    }
    check(bad == 0, "(d) %s fold: device argmax equal at every position with margin > 1e-4*max|z| "
          "(%zu mismatches)", arch, bad);
}

static void section_d(void)
{
    static const char *const archs[] = {"llama", "mistral", "qwen2", "qwen3", "phi3"};
    static const char *const refused[] = {"gemma", "gemma2", "gemma4"};
    static fwd fo, ff;

    for (size_t a = 0; a < sizeof(archs) / sizeof(archs[0]); a++) {
        const char *arch = archs[a];
        int idx = syn_find(arch), untied = syn_untied(idx), fused = strcmp(arch, "phi3") == 0;
        char po[96], pf[96], pf2[96];
        llmx_fold_report rep, rep2;
        int rc;

        if (idx < 0) {
            check(0, "(d) synthetic family %s exists", arch);
            continue;
        }
        snprintf(po, sizeof(po), "e2e_fold_%s.gguf", arch);
        snprintf(pf, sizeof(pf), "e2e_fold_%s.folded.gguf", arch);
        snprintf(pf2, sizeof(pf2), "e2e_fold_%s.folded2.gguf", arch);

        /* F32: everything eligible is folded */
        if (syn_write_model(idx, po, 0, E2E_CTX) != 0) {
            check(0, "(d) write %s", po);
            continue;
        }
        memset(&rep, 0, sizeof(rep));
        rc = llmx_fold_gguf(po, pf, &rep, NULL, NULL);
        {
            int L = rep.n_layers;
            int want_norms = 2 * L + (untied == 1);
            int want_lin = (fused ? 2 : 5) * L + (untied == 1);
            check(rc == 0 && !rep.refused && L > 0 && rep.norms_folded == want_norms &&
                      rep.linears_folded == want_lin && strcmp(rep.arch, arch) == 0,
                  "(d) %s F32 fold: rc %d, %d layers, norms %d (want %d), linears %d (want %d), "
                  "skipped %d",
                  arch, rc, L, rep.norms_folded, want_norms, rep.linears_folded, want_lin,
                  rep.norms_skipped);
        }
        if (rc == 0) {
            forward(po, E2E_NIDS, &fo);
            forward(pf, E2E_NIDS, &ff);
            if (fo.ok && ff.ok && fo.N == ff.N && fo.V == ff.V)
                cmp_logits(arch, &fo, &ff);
            else
                check(0, "(d) %s fold: forward passes", arch);
            free(fo.dev);
            free(ff.dev);
            /* folding the folded file again is a no-op */
            memset(&rep2, 0, sizeof(rep2));
            rc = llmx_fold_gguf(pf, pf2, &rep2, NULL, NULL);
            check(rc == 0 && rep2.norms_folded == 0 && rep2.linears_folded == 0 &&
                      files_equal(pf, pf2),
                  "(d) %s fold twice: rc %d, norms %d, linears %d, byte-identical %d", arch, rc,
                  rep2.norms_folded, rep2.linears_folded, files_equal(pf, pf2));
        }
        remove(po);
        remove(pf);
        remove(pf2);

        /* quantised mix: consumers are Q4_K/Q6_K -> nothing folded */
        if (syn_write_model(idx, po, 1, E2E_CTX) != 0) {
            check(0, "(d) write %s (quant)", po);
            continue;
        }
        memset(&rep, 0, sizeof(rep));
        rc = llmx_fold_gguf(po, pf, &rep, NULL, NULL);
        check(rc == 0 && !rep.refused && rep.norms_folded == 0 && rep.linears_folded == 0 &&
                  rep.norms_skipped >= 2 * rep.n_layers && files_equal(po, pf),
              "(d) %s quant fold: rc %d, norms %d, linears %d, skipped %d, byte-identical %d", arch,
              rc, rep.norms_folded, rep.linears_folded, rep.norms_skipped, files_equal(po, pf));
        if (rc == 0) {
            forward(po, E2E_NIDS, &fo);
            forward(pf, E2E_NIDS, &ff);
            check(fo.ok && ff.ok && fo.N == ff.N && fo.V == ff.V &&
                      memcmp(fo.dev, ff.dev, fo.N * fo.V * sizeof(double)) == 0 &&
                      memcmp(fo.ref, ff.ref, fo.V * sizeof(double)) == 0,
                  "(d) %s quant fold: copy loads and gives identical logits", arch);
            free(fo.dev);
            free(ff.dev);
        }
        remove(po);
        remove(pf);
    }

    for (size_t a = 0; a < sizeof(refused) / sizeof(refused[0]); a++) {
        int idx = syn_find(refused[a]);
        char po[96], pf[96];
        llmx_fold_report rep;
        int rc;

        if (idx < 0) {
            check(0, "(d) synthetic family %s exists", refused[a]);
            continue;
        }
        snprintf(po, sizeof(po), "e2e_fold_%s.gguf", refused[a]);
        snprintf(pf, sizeof(pf), "e2e_fold_%s.folded.gguf", refused[a]);
        remove(pf);
        if (syn_write_model(idx, po, 0, 0) != 0) {
            check(0, "(d) write %s", po);
            continue;
        }
        memset(&rep, 0, sizeof(rep));
        rc = llmx_fold_gguf(po, pf, &rep, NULL, NULL);
        check(rc == -1 && rep.refused == 1 && !file_exists(pf),
              "(d) %s fold refused: rc %d, refused %d, no output file", refused[a], rc,
              rep.refused);
        remove(po);
        remove(pf);
    }
}

/* ------------------------------------------------------------------ */
/* (e) refusals of the CE path                                         */
/* ------------------------------------------------------------------ */

static void section_e(void)
{
    static const char *const softcapped[] = {"gemma", "gemma2"};
    x_ce_result r;
    int rc;

    for (size_t a = 0; a < 3; a++) {
        const char *arch = a < 2 ? softcapped[a] : "gemma4";
        int idx = syn_find(arch);
        char p[96];
        llm_engine *e;

        if (idx < 0) {
            check(0, "(e) synthetic family %s exists", arch);
            continue;
        }
        snprintf(p, sizeof(p), "e2e_ref_%s.gguf", arch);
        if (syn_write_model(idx, p, a < 2 ? 0 : 1, 0) != 0) {
            check(0, "(e) write %s", p);
            continue;
        }
        e = load(p);
        if (e) {
            llm_ext_head_info hi;
            float lg[1024];

            if (a < 2) {
                int hr = llm_ext_head(e, &hi);

                check(hr == 0 && hi.final_softcap > 0.0f,
                      "(e) %s: llm_ext_head reports final softcap %g", arch,
                      hr == 0 ? (double)hi.final_softcap : -1.0);
            }
            rc = x_ce_engine(e, NULL, base_ids, 4, 64, 1, &r);
            check(rc == X_REFUSED, "(e) %s: CE path refused (%s), rc %d", arch,
                  a < 2 ? "final softcap" : "architecture outside the allowlist", rc);
            check(llm_config(e)->n_vocab <= 1024 && llm_step(e, 1, 0, lg) == 0,
                  "(e) %s: engine still works after the refusal", arch);
            llm_free(e);
        }
        remove(p);
    }

    /* bounds on an allowlisted model */
    {
        int idx = syn_find("llama");
        const char *p = "e2e_ref_llama.gguf";
        llm_engine *e;

        if (idx < 0 || syn_write_model(idx, p, 0, 0) != 0) {
            check(0, "(e) write %s", p);
            return;
        }
        e = load(p);
        if (e) {
            int V = llm_config(e)->n_vocab, ctx = llm_ctx(e);
            int bad_hi[3] = {1, V, 2}, bad_lo[3] = {1, -1, 2};
            int *many = (int *)calloc((size_t)ctx + 2, sizeof(int));
            float lg[1024];

            rc = x_ce_engine(e, NULL, bad_hi, 3, 64, 0, &r);
            check(rc == -1, "(e) id == V refused, rc %d", rc);
            rc = x_ce_engine(e, NULL, bad_lo, 3, 64, 0, &r);
            check(rc == -1, "(e) negative id refused, rc %d", rc);
            rc = x_ce_engine(e, NULL, base_ids, 1, 64, 0, &r);
            check(rc == -1, "(e) a single id refused, rc %d", rc);
            if (many) {
                rc = x_ce_engine(e, NULL, many, (size_t)ctx + 2, 64, 0, &r);
                check(rc == -1, "(e) %d positions with KV length %d refused, rc %d", ctx + 1, ctx,
                      rc);
                rc = x_ce_engine(e, NULL, many, (size_t)ctx + 1, 64, 0, &r);
                check(rc == 0 && r.N == (size_t)ctx, "(e) exactly %d positions accepted, rc %d",
                      ctx, rc);
            }
            free(many);
            check(V <= 1024 && llm_step(e, 1, 0, lg) == 0, "(e) engine still works afterwards");
            llm_free(e);
        }
        remove(p);
    }
}

/* temporary files of this test still in the working directory */
static int leftovers(void)
{
    DIR *dir = opendir(".");
    struct dirent *de;
    int n = 0;

    if (!dir)
        return -1;
    while ((de = readdir(dir)) != NULL)
        if (strncmp(de->d_name, "e2e_", 4) == 0) {
            printf("leftover: %s\n", de->d_name);
            n++;
        }
    closedir(dir);
    return n;
}

/* x_stable_head_ok: the head types the stable llm_step path handles
 * (F32 0, BF16 30, Q8_0 8, Q4_K 12, Q6_K 14) and a few it does not. */
static void section_heads(void)
{
    static const uint32_t ok_t[] = {0, 30, 8, 12, 14};
    static const uint32_t bad_t[] = {1, 2, 6, 13};

    for (size_t i = 0; i < sizeof(ok_t) / sizeof(ok_t[0]); i++)
        check(x_stable_head_ok(ok_t[i]) == 1, "head type %u accepted for the stable CE path",
              (unsigned)ok_t[i]);
    for (size_t i = 0; i < sizeof(bad_t) / sizeof(bad_t[0]); i++)
        check(x_stable_head_ok(bad_t[i]) == 0, "head type %u refused for the stable CE path",
              (unsigned)bad_t[i]);
}

int main(int argc, char **argv)
{
    char *cubin_buf = NULL;
    int rc;

    if (argc != 2) {
        printf("usage: test_e2e <ops.cubin | dir holding ops.cubin>\n");
        return 2;
    }
    cubin = x_cubin_file(argv[1], &cubin_buf);
    if (!cubin)
        return 2;
    setvbuf(stdout, NULL, _IOLBF, 0);

    printf("== (b) chunked device CE / KL over the model head vs stable llm_step logits ==\n");
    section_b();
    printf("== (d) RMSNorm fold through the engine ==\n");
    section_d();
    printf("== (e) refusals of the CE path ==\n");
    section_e();
    printf("== (f) head types the stable CE path accepts ==\n");
    section_heads();
    check(leftovers() == 0, "no temporary GGUF left in the working directory");

    printf("e2e: %d passed, %d failed\n", n_pass, n_fail);
    rc = n_fail ? 1 : 0;
    free(cubin_buf);
    return rc;
}
