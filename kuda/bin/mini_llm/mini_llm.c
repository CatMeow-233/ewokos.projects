/*
 * mini_llm.c - hardware-independent minimal transformer inference runtime on
 * the libkuda driver API (M4 of the Orin LLM route).
 *
 * Model: llama-style decoder, DIM=64, 2 layers, 4 heads (hd=16), SwiGLU FFN
 * (FF=128), vocab 32, context SEQ=8.  Weights are deterministic (LCG) and
 * persisted in a simple fp32 weight file (header + raw tensors); the file is
 * generated on first run and reloaded afterwards.
 *
 * Decode graph per token (all kernels from the nvcc sm_87 ops.cubin module):
 *   emb row -> [rmsnorm -> qkv gemv -> rope(pos0=p) -> KV cache write ->
 *   attention_decode(plen=p+1) -> o gemv -> residual -> rmsnorm ->
 *   gate/up gemv -> silu -> vec_mul -> down gemv -> residual] x layers ->
 *   rmsnorm -> vocab gemv -> argmax.
 * The KV cache lives in kuMemAlloc device memory ([SEQ,heads,hd] per layer),
 * written with kuMemcpyDtoD at the decode position - the same layout the GPU
 * backend will use.
 *
 * Self-checks (no hardware needed, sim backend runs the C twins):
 *   1. every decode step's logits vs a double-precision full-graph reference
 *   2. generated tokens vs the reference argmax
 *   3. incremental decode (KV cache) vs full-sequence batch recompute
 *      (batched rmsnorm/rope/silu/mul/add, fresh KV each call) equivalence
 *
 * Usage: mini_llm [weights.bin] [cubin-dir | image.cubin | image.fatbin]
 *        (defaults: mini_llm.bin, cubin; on target: /lib/cubin)
 * Exit code 0 = all checks pass.
 */
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

enum {
    DIM = 64, NL = 2, NH = 4, HD = DIM / NH,
    VOC = 32, SEQ = 8, FF = 128, PROMPT = 3,
    EMB_SZ = VOC * DIM,
    /* per layer: rms1 + Wq/Wk/Wv/Wo + rms2 + Wgate/Wup/Wdown */
    LSZ = DIM + 4 * DIM * DIM + DIM + 3 * FF * DIM,
    WTOTAL = EMB_SZ + NL * LSZ + DIM + VOC * DIM
};
#define EPS   1e-5f
#define BASE  10000.0f
#define SCALE (1.0f / sqrtf((float)HD))

static int checks, failures;

#define CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != KUDA_SUCCESS) { \
        const char *_s = NULL; \
        kuGetErrorString(_r, &_s); \
        printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, \
               _s ? _s : "?"); \
        exit(1); \
    } \
} while (0)

#define OCHECK(x) do { \
    checks++; \
    if (!(x)) { \
        failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
    } \
} while (0)

static void report(const char *name, double max_err, double tol)
{
    checks++;
    int ok = max_err <= tol;
    if (!ok)
        failures++;
    printf("  %-28s max_err=%.3g tol=%.1g  %s\n",
           name, max_err, tol, ok ? "PASS" : "FAIL");
}

static double max_diff(const float *a, const double *b, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - b[i]);
        if (d > m)
            m = d;
    }
    return m;
}

static int argmax(const float *x, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

/* ---------------- deterministic weights + weight file ---------------- */

static uint32_t lcg_state = 42;
static float frand(void)
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / 16777216.0f - 0.5f;
}
static void fill(float *p, int n, float scale)
{
    for (int i = 0; i < n; i++)
        p[i] = frand() * scale;
}

static float wbuf[WTOTAL];

/* tensor offsets (floats) inside wbuf / the weight file */
static size_t off_rms1(int l) { return EMB_SZ + (size_t)l * LSZ; }
static size_t off_wq(int l)   { return off_rms1(l) + DIM; }
static size_t off_wk(int l)   { return off_wq(l) + DIM * DIM; }
static size_t off_wv(int l)   { return off_wk(l) + DIM * DIM; }
static size_t off_wo(int l)   { return off_wv(l) + DIM * DIM; }
static size_t off_rms2(int l) { return off_wo(l) + DIM * DIM; }
static size_t off_wg(int l)   { return off_rms2(l) + DIM; }
static size_t off_wu(int l)   { return off_wg(l) + FF * DIM; }
static size_t off_wd(int l)   { return off_wu(l) + FF * DIM; }
static size_t off_rmsf(void)  { return EMB_SZ + NL * LSZ; }
static size_t off_wout(void)  { return off_rmsf() + DIM; }

static void gen_weights(void)
{
    lcg_state = 42;
    fill(wbuf, EMB_SZ, 1.0f);
    for (int l = 0; l < NL; l++) {
        fill(wbuf + off_rms1(l), DIM, 0.2f);
        for (int i = 0; i < DIM; i++)
            wbuf[off_rms1(l) + i] += 1.0f;
        fill(wbuf + off_wq(l), 4 * DIM * DIM, 0.2f);
        fill(wbuf + off_rms2(l), DIM, 0.2f);
        for (int i = 0; i < DIM; i++)
            wbuf[off_rms2(l) + i] += 1.0f;
        fill(wbuf + off_wg(l), 3 * FF * DIM, 0.2f);
    }
    fill(wbuf + off_rmsf(), DIM, 0.2f);
    for (int i = 0; i < DIM; i++)
        wbuf[off_rmsf() + i] += 1.0f;
    fill(wbuf + off_wout(), VOC * DIM, 0.2f);
}

#define WFILE_MAGIC   0x4D4C4C4Du /* "MLLM" */
#define WFILE_VERSION 1u

struct wfile_hdr {
    uint32_t magic, version;
    uint32_t dim, layers, heads, vocab, seq, ff;
};

static int weights_save(const char *path)
{
    struct wfile_hdr h = { WFILE_MAGIC, WFILE_VERSION,
                           DIM, NL, NH, VOC, SEQ, FF };
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    int ok = fwrite(&h, sizeof(h), 1, f) == 1 &&
             fwrite(wbuf, sizeof(float), WTOTAL, f) == WTOTAL;
    fclose(f);
    return ok;
}

static int weights_load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    struct wfile_hdr h;
    int ok = fread(&h, sizeof(h), 1, f) == 1 &&
             h.magic == WFILE_MAGIC && h.version == WFILE_VERSION &&
             h.dim == DIM && h.layers == NL && h.heads == NH &&
             h.vocab == VOC && h.seq == SEQ && h.ff == FF &&
             fread(wbuf, sizeof(float), WTOTAL, f) == WTOTAL;
    fclose(f);
    return ok;
}

/* ---------------- device state ---------------- */

static CUstream stream;
static CUfunction f_rms, f_gemv, f_rope, f_att, f_add, f_mul, f_silu;
static CUdeviceptr dW;
static CUdeviceptr dw_emb, dw_rms1[NL], dw_wq[NL], dw_wk[NL], dw_wv[NL],
    dw_wo[NL], dw_rms2[NL], dw_wg[NL], dw_wu[NL], dw_wd[NL], dw_rmsf, dw_wout;
static CUdeviceptr dK[NL], dV[NL];
/* single-token decode scratch */
static CUdeviceptr dxn, dq, dk, dv, dao, dao2, dx2, dxn2, dgate, dup, dhid,
    dff, dxa, dxb, dlogits;
/* batch recompute scratch (sized for SEQ tokens) */
static CUdeviceptr bx, bxn, bq, bk, bv, bao, bx2, bxn2, bg, bu, bh, bf, bl;

#define DPTR(off) (dW + (CUdeviceptr)(off) * sizeof(float))

static void bind_weight_ptrs(void)
{
    dw_emb = DPTR(0);
    for (int l = 0; l < NL; l++) {
        dw_rms1[l] = DPTR(off_rms1(l));
        dw_wq[l] = DPTR(off_wq(l));
        dw_wk[l] = DPTR(off_wk(l));
        dw_wv[l] = DPTR(off_wv(l));
        dw_wo[l] = DPTR(off_wo(l));
        dw_rms2[l] = DPTR(off_rms2(l));
        dw_wg[l] = DPTR(off_wg(l));
        dw_wu[l] = DPTR(off_wu(l));
        dw_wd[l] = DPTR(off_wd(l));
    }
    dw_rmsf = DPTR(off_rmsf());
    dw_wout = DPTR(off_wout());
}

static CUdeviceptr allocf(int nfloats)
{
    CUdeviceptr p;
    CHECK(kuMemAlloc(&p, (size_t)nfloats * sizeof(float)));
    return p;
}

/* ---------------- kernel launch wrappers ---------------- */

static void launch1d(CUfunction f, int n, int block, void **p)
{
    CHECK(kuLaunchKernel(f, (n + block - 1) / block, 1, 1,
                         block, 1, 1, 0, stream, p, NULL));
}

static void k_rms(CUdeviceptr x, CUdeviceptr g, CUdeviceptr y, int rows)
{
    int cols = DIM;
    float eps = EPS;
    void *p[6] = { &x, &g, &y, &rows, &cols, &eps };
    CHECK(kuLaunchKernel(f_rms, (unsigned)rows, 1, 1, 64, 1, 1, 0, stream,
                         p, NULL));
}

static void k_gemv(CUdeviceptr W, CUdeviceptr x, CUdeviceptr y, int N, int K)
{
    CUdeviceptr nullbias = 0;
    void *p[6] = { &W, &x, &nullbias, &y, &N, &K };
    launch1d(f_gemv, N, 64, p);
}

static void k_rope(CUdeviceptr x, int rows, int pos0)
{
    int cols = HD, heads = NH;
    float base = BASE;
    void *p[6] = { &x, &rows, &cols, &heads, &pos0, &base };
    launch1d(f_rope, rows * (HD / 2), 64, p);
}

static void k_att(CUdeviceptr q, CUdeviceptr Kc, CUdeviceptr Vc,
                  CUdeviceptr out, int plen)
{
    int heads = NH, hd = HD, maxpos = SEQ;
    float scale = SCALE;
    void *p[9] = { &q, &Kc, &Vc, &out, &heads, &hd, &plen, &maxpos, &scale };
    CHECK(kuLaunchKernel(f_att, NH, 1, 1, 256, 1, 1, 0, stream, p, NULL));
}

static void k_add(CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n)
{
    void *p[4] = { &a, &b, &c, &n };
    launch1d(f_add, n, 128, p);
}

static void k_mul(CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n)
{
    void *p[4] = { &a, &b, &c, &n };
    launch1d(f_mul, n, 128, p);
}

static void k_silu(CUdeviceptr x, int n)
{
    void *p[2] = { &x, &n };
    launch1d(f_silu, n, 128, p);
}

/* ---------------- incremental decode (KV cache) ---------------- */

static void step(int tok, int pos, float *logits)
{
    CUdeviceptr xs = dw_emb + (CUdeviceptr)(tok * DIM) * sizeof(float);
    for (int l = 0; l < NL; l++) {
        k_rms(xs, dw_rms1[l], dxn, 1);
        k_gemv(dw_wq[l], dxn, dq, DIM, DIM);
        k_gemv(dw_wk[l], dxn, dk, DIM, DIM);
        k_gemv(dw_wv[l], dxn, dv, DIM, DIM);
        k_rope(dq, NH, pos);
        k_rope(dk, NH, pos);
        CHECK(kuMemcpyDtoD(dK[l] + (CUdeviceptr)(pos * DIM) * sizeof(float),
                           dk, DIM * sizeof(float)));
        CHECK(kuMemcpyDtoD(dV[l] + (CUdeviceptr)(pos * DIM) * sizeof(float),
                           dv, DIM * sizeof(float)));
        k_att(dq, dK[l], dV[l], dao, pos + 1);
        k_gemv(dw_wo[l], dao, dao2, DIM, DIM);
        k_add(xs, dao2, dx2, DIM);
        k_rms(dx2, dw_rms2[l], dxn2, 1);
        k_gemv(dw_wg[l], dxn2, dgate, FF, DIM);
        k_gemv(dw_wu[l], dxn2, dup, FF, DIM);
        k_silu(dgate, FF);
        k_mul(dgate, dup, dhid, FF);
        k_gemv(dw_wd[l], dhid, dff, DIM, FF);
        CUdeviceptr xo = (l & 1) ? dxb : dxa;
        k_add(dx2, dff, xo, DIM);
        xs = xo;
    }
    k_rms(xs, dw_rmsf, dxn, 1);
    k_gemv(dw_wout, dxn, dlogits, VOC, DIM);
    CHECK(kuStreamSynchronize(stream));
    CHECK(kuMemcpyDtoH(logits, dlogits, VOC * sizeof(float)));
}

/* ---------------- full-sequence batch recompute ----------------
 * Structurally different from step(): batched rmsnorm/rope/silu/mul/add over
 * T rows, KV rebuilt from scratch each call, no persistent cache state. */

static void forward_batch(const int *toks, int T, float *logits)
{
    static float hemb[SEQ * DIM];
    for (int t = 0; t < T; t++)
        memcpy(hemb + t * DIM, wbuf + toks[t] * DIM, DIM * sizeof(float));
    CHECK(kuMemcpyHtoD(bx, hemb, (size_t)T * DIM * sizeof(float)));
    for (int l = 0; l < NL; l++) {
        k_rms(bx, dw_rms1[l], bxn, T);
        for (int t = 0; t < T; t++) {
            CUdeviceptr off = (CUdeviceptr)(t * DIM) * sizeof(float);
            k_gemv(dw_wq[l], bxn + off, bq + off, DIM, DIM);
            k_gemv(dw_wk[l], bxn + off, bk + off, DIM, DIM);
            k_gemv(dw_wv[l], bxn + off, bv + off, DIM, DIM);
        }
        k_rope(bq, T * NH, 0);
        k_rope(bk, T * NH, 0);
        CHECK(kuMemcpyDtoD(dK[l], bk, (size_t)T * DIM * sizeof(float)));
        CHECK(kuMemcpyDtoD(dV[l], bv, (size_t)T * DIM * sizeof(float)));
        for (int t = 0; t < T; t++) {
            CUdeviceptr off = (CUdeviceptr)(t * DIM) * sizeof(float);
            k_att(bq + off, dK[l], dV[l], bao + off, t + 1);
            k_gemv(dw_wo[l], bao + off, bx2 + off, DIM, DIM);
        }
        /* elementwise residual: c aliasing a is safe (per-index read/write) */
        k_add(bx, bx2, bx, T * DIM);
        k_rms(bx, dw_rms2[l], bxn2, T);
        for (int t = 0; t < T; t++) {
            CUdeviceptr ix = (CUdeviceptr)(t * DIM) * sizeof(float);
            CUdeviceptr fx = (CUdeviceptr)(t * FF) * sizeof(float);
            k_gemv(dw_wg[l], bxn2 + ix, bg + fx, FF, DIM);
            k_gemv(dw_wu[l], bxn2 + ix, bu + fx, FF, DIM);
        }
        k_silu(bg, T * FF);
        k_mul(bg, bu, bh, T * FF);
        for (int t = 0; t < T; t++) {
            CUdeviceptr ix = (CUdeviceptr)(t * DIM) * sizeof(float);
            CUdeviceptr fx = (CUdeviceptr)(t * FF) * sizeof(float);
            k_gemv(dw_wd[l], bh + fx, bf + ix, DIM, FF);
        }
        k_add(bx, bf, bx, T * DIM);
    }
    k_rms(bx, dw_rmsf, bxn, T);
    for (int t = 0; t < T; t++) {
        CUdeviceptr ix = (CUdeviceptr)(t * DIM) * sizeof(float);
        CUdeviceptr vx = (CUdeviceptr)(t * VOC) * sizeof(float);
        k_gemv(dw_wout, bxn + ix, bl + vx, VOC, DIM);
    }
    CHECK(kuStreamSynchronize(stream));
    CHECK(kuMemcpyDtoH(logits, bl + (CUdeviceptr)((T - 1) * VOC) * sizeof(float),
                       VOC * sizeof(float)));
}

/* ---------------- double-precision reference ---------------- */

static void ref_rms_row(const double *x, const float *g, double *y)
{
    double ss = 0.0;
    for (int j = 0; j < DIM; j++)
        ss += x[j] * x[j];
    double inv = 1.0 / sqrt(ss / DIM + (double)EPS);
    for (int j = 0; j < DIM; j++)
        y[j] = (double)g[j] * x[j] * inv;
}

static void ref_gemv(const float *W, const double *x, double *y, int N, int K)
{
    for (int i = 0; i < N; i++) {
        double acc = 0.0;
        for (int k = 0; k < K; k++)
            acc += (double)W[i * K + k] * x[k];
        y[i] = acc;
    }
}

static void ref_rope_row(double *x, int pos)
{
    for (int h = 0; h < NH; h++) {
        double *xh = x + h * HD;
        for (int j = 0; j < HD / 2; j++) {
            double freq = pow((double)BASE, -(double)(2 * j) / HD);
            double ang = (double)pos * freq;
            double c = cos(ang), s = sin(ang);
            double x0 = xh[2 * j], x1 = xh[2 * j + 1];
            xh[2 * j] = x0 * c - x1 * s;
            xh[2 * j + 1] = x0 * s + x1 * c;
        }
    }
}

static void ref_att(const double *q, const double *Kc, const double *Vc,
                    double *out, int plen)
{
    for (int h = 0; h < NH; h++) {
        const double *qh = q + h * HD;
        double scores[SEQ], m = -1e300, sum = 0.0;
        for (int p = 0; p < plen; p++) {
            const double *kp = Kc + (p * NH + h) * HD;
            double s = 0.0;
            for (int d = 0; d < HD; d++)
                s += kp[d] * qh[d];
            scores[p] = s * (double)SCALE;
            if (scores[p] > m)
                m = scores[p];
        }
        for (int p = 0; p < plen; p++) {
            scores[p] = exp(scores[p] - m);
            sum += scores[p];
        }
        for (int d = 0; d < HD; d++) {
            double acc = 0.0;
            for (int p = 0; p < plen; p++)
                acc += scores[p] / sum * Vc[(p * NH + h) * HD + d];
            out[h * HD + d] = acc;
        }
    }
}

static void ref_forward(const int *toks, int T, double *logits)
{
    static double rx[SEQ * DIM], rn[SEQ * DIM], rn2[SEQ * DIM];
    static double rq[SEQ * DIM], rk[SEQ * DIM], rv[SEQ * DIM];
    static double rK[NL][SEQ * DIM], rV[NL][SEQ * DIM];
    static double ra[SEQ * DIM], rx2[SEQ * DIM];
    static double rg[SEQ * FF], ru[SEQ * FF], rh[SEQ * FF], rf[SEQ * DIM];
    static double rl[SEQ * VOC];

    for (int t = 0; t < T; t++)
        for (int j = 0; j < DIM; j++)
            rx[t * DIM + j] = wbuf[toks[t] * DIM + j];
    for (int l = 0; l < NL; l++) {
        const float *rms1 = wbuf + off_rms1(l), *rms2 = wbuf + off_rms2(l);
        const float *wq = wbuf + off_wq(l), *wk = wbuf + off_wk(l);
        const float *wv = wbuf + off_wv(l), *wo = wbuf + off_wo(l);
        const float *wg = wbuf + off_wg(l), *wu = wbuf + off_wu(l);
        const float *wd = wbuf + off_wd(l);
        for (int t = 0; t < T; t++) {
            ref_rms_row(rx + t * DIM, rms1, rn + t * DIM);
            ref_gemv(wq, rn + t * DIM, rq + t * DIM, DIM, DIM);
            ref_gemv(wk, rn + t * DIM, rk + t * DIM, DIM, DIM);
            ref_gemv(wv, rn + t * DIM, rv + t * DIM, DIM, DIM);
            ref_rope_row(rq + t * DIM, t);
            ref_rope_row(rk + t * DIM, t);
            memcpy(rK[l] + t * DIM, rk + t * DIM, DIM * sizeof(double));
            memcpy(rV[l] + t * DIM, rv + t * DIM, DIM * sizeof(double));
            ref_att(rq + t * DIM, rK[l], rV[l], ra + t * DIM, t + 1);
            ref_gemv(wo, ra + t * DIM, rx2 + t * DIM, DIM, DIM);
            for (int j = 0; j < DIM; j++)
                rx[t * DIM + j] += rx2[t * DIM + j];
            ref_rms_row(rx + t * DIM, rms2, rn2 + t * DIM);
            ref_gemv(wg, rn2 + t * DIM, rg + t * FF, FF, DIM);
            ref_gemv(wu, rn2 + t * DIM, ru + t * FF, FF, DIM);
            for (int j = 0; j < FF; j++) {
                double g = rg[t * FF + j];
                rh[t * FF + j] = g / (1.0 + exp(-g)) * ru[t * FF + j];
            }
            ref_gemv(wd, rh + t * FF, rf + t * DIM, DIM, FF);
            for (int j = 0; j < DIM; j++)
                rx[t * DIM + j] += rf[t * DIM + j];
        }
    }
    for (int t = 0; t < T; t++) {
        ref_rms_row(rx + t * DIM, wbuf + off_rmsf(), rn + t * DIM);
        ref_gemv(wbuf + off_wout(), rn + t * DIM, rl + t * VOC, VOC, DIM);
    }
    memcpy(logits, rl + (T - 1) * VOC, VOC * sizeof(double));
}

int main(int argc, char **argv)
{
    const char *wpath = argc > 1 ? argv[1] : "mini_llm.bin";
    const char *arg = argc > 2 ? argv[2] : "cubin";
    char path[256];
    size_t alen = strlen(arg);
    if ((alen > 6 && strcmp(arg + alen - 6, ".cubin") == 0) ||
        (alen > 7 && strcmp(arg + alen - 7, ".fatbin") == 0))
        snprintf(path, sizeof(path), "%s", arg);
    else
        snprintf(path, sizeof(path), "%s/ops.cubin", arg);

    if (!weights_load(wpath)) {
        gen_weights();
        if (!weights_save(wpath)) {
            printf("cannot write weight file %s\n", wpath);
            return 1;
        }
        static float re[WTOTAL];
        memcpy(re, wbuf, sizeof(wbuf));
        OCHECK(weights_load(wpath));
        OCHECK(memcmp(re, wbuf, sizeof(wbuf)) == 0);
        printf("weights: generated %s (%d floats)\n", wpath, WTOTAL);
    } else {
        printf("weights: loaded %s\n", wpath);
    }

    CHECK(kuInit(0));
    int ndev = 0;
    CHECK(kuDeviceGetCount(&ndev));
    if (ndev == 0) {
        printf("no device\n");
        return 1;
    }
    CUdevice dev;
    CHECK(kuDeviceGet(&dev, 0));
    char name[128];
    CHECK(kuDeviceGetName(name, sizeof(name), dev));
    printf("device 0: %s\n", name);
    CUcontext ctx;
    CHECK(kuCtxCreate(&ctx, 0, dev));
    CHECK(kuStreamCreate(&stream, KU_STREAM_DEFAULT));

    CUmodule mod;
    CHECK(kuModuleLoad(&mod, path));
    printf("module: %s\n", path);
    CHECK(kuModuleGetFunction(&f_rms, mod, "rmsnorm"));
    CHECK(kuModuleGetFunction(&f_gemv, mod, "gemv"));
    CHECK(kuModuleGetFunction(&f_rope, mod, "rope"));
    CHECK(kuModuleGetFunction(&f_att, mod, "attention_decode"));
    CHECK(kuModuleGetFunction(&f_add, mod, "vec_add"));
    CHECK(kuModuleGetFunction(&f_mul, mod, "vec_mul"));
    CHECK(kuModuleGetFunction(&f_silu, mod, "silu"));

    CHECK(kuMemAlloc(&dW, sizeof(wbuf)));
    CHECK(kuMemcpyHtoD(dW, wbuf, sizeof(wbuf)));
    bind_weight_ptrs();
    for (int l = 0; l < NL; l++) {
        dK[l] = allocf(SEQ * DIM);
        dV[l] = allocf(SEQ * DIM);
        CHECK(kuMemsetD32(dK[l], 0, SEQ * DIM));
        CHECK(kuMemsetD32(dV[l], 0, SEQ * DIM));
    }
    dxn = allocf(DIM); dq = allocf(DIM); dk = allocf(DIM); dv = allocf(DIM);
    dao = allocf(DIM); dao2 = allocf(DIM); dx2 = allocf(DIM); dxn2 = allocf(DIM);
    dgate = allocf(FF); dup = allocf(FF); dhid = allocf(FF); dff = allocf(DIM);
    dxa = allocf(DIM); dxb = allocf(DIM); dlogits = allocf(VOC);
    bx = allocf(SEQ * DIM); bxn = allocf(SEQ * DIM);
    bq = allocf(SEQ * DIM); bk = allocf(SEQ * DIM); bv = allocf(SEQ * DIM);
    bao = allocf(SEQ * DIM); bx2 = allocf(SEQ * DIM); bxn2 = allocf(SEQ * DIM);
    bg = allocf(SEQ * FF); bu = allocf(SEQ * FF); bh = allocf(SEQ * FF);
    bf = allocf(SEQ * DIM); bl = allocf(SEQ * VOC);

    printf("decode (dim=%d layers=%d heads=%d vocab=%d seq=%d):\n",
           DIM, NL, NH, VOC, SEQ);
    int tokens[SEQ] = { 1, 5, 9 };
    int ref_token[SEQ];
    static float logits_inc[SEQ][VOC];
    static double logits_ref[VOC];
    static float logits_batch[VOC];

    for (int p = 0; p < SEQ; p++) {
        if (p >= PROMPT)
            tokens[p] = argmax(logits_inc[p - 1], VOC);
        step(tokens[p], p, logits_inc[p]);
        ref_forward(tokens, p + 1, logits_ref);
        char label[40];
        snprintf(label, sizeof(label), "logits pos %d vs double ref", p);
        report(label, max_diff(logits_inc[p], logits_ref, VOC), 2e-4);
        ref_token[p] = 0;
        for (int i = 1; i < VOC; i++)
            if (logits_ref[i] > logits_ref[ref_token[p]])
                ref_token[p] = i;
        if (p >= PROMPT) {
            /* token at p was sampled from position p-1's logits */
            snprintf(label, sizeof(label), "token pos %d vs ref argmax", p);
            OCHECK(tokens[p] == ref_token[p - 1]);
            if (tokens[p] == ref_token[p - 1])
                printf("  %-28s token=%d  PASS\n", label, tokens[p]);
        }
    }
    printf("sequence:");
    for (int p = 0; p < SEQ; p++)
        printf(" %d", tokens[p]);
    printf("\n");

    printf("incremental (KV cache) vs batch recompute:\n");
    for (int p = 0; p < SEQ; p++) {
        forward_batch(tokens, p + 1, logits_batch);
        char label[40];
        snprintf(label, sizeof(label), "batch==incr pos %d", p);
        double m = 0.0;
        for (int i = 0; i < VOC; i++) {
            double d = fabs((double)logits_batch[i] - logits_inc[p][i]);
            if (d > m)
                m = d;
        }
        report(label, m, 1e-5);
    }

    CHECK(kuMemFree(dW));
    for (int l = 0; l < NL; l++) {
        CHECK(kuMemFree(dK[l]));
        CHECK(kuMemFree(dV[l]));
    }
    CUdeviceptr scratch[] = { dxn, dq, dk, dv, dao, dao2, dx2, dxn2, dgate,
        dup, dhid, dff, dxa, dxb, dlogits, bx, bxn, bq, bk, bv, bao, bx2,
        bxn2, bg, bu, bh, bf, bl };
    for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); i++)
        CHECK(kuMemFree(scratch[i]));
    CHECK(kuModuleUnload(mod));
    CHECK(kuStreamDestroy(stream));
    CHECK(kuCtxDestroy(ctx));

    printf("mini_llm: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}