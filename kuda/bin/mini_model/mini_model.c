/*
 * mini_model.c - hardware-independent simulation test of the libkuda operator
 * set through the standard KUDA driver API.
 *
 * Runs a small MLP classifier block (T tokens, H hidden, FF feed-forward,
 * V vocab):
 *   LN1 -> gemm(H->FF)+bias -> GELU -> gemm(FF->H)+bias -> residual add
 *       -> LN2 -> gemm(H->V)+bias -> softmax
 * Every operator is first checked individually against a double-precision
 * reference, then the full pipeline output (softmax probabilities) is compared
 * end-to-end.  Kernels are loaded from a real nvcc -arch=sm_87 cubin
 * (cubin/ops.cubin) via kuModuleLoad -- the same module path the GPU backend
 * will use.  Without /dev/nvgpu, kuInit routes to the CPU sim backend, which
 * binds each cubin kernel to its C twin (same single-source ops .cu file) and
 * packs parameters with the cubin's nvcc-generated KPARAM layout.
 *
 * Usage: mini_model [cubin-dir | image.cubin | image.fatbin]
 *        (default: cubin; on target: /lib/cubin)
 * Exit code 0 = all checks pass.
 */
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "fp16.h"

#define T  4    /* tokens */
#define H  64   /* hidden */
#define FF 128  /* feed-forward */
#define V  32   /* vocab */
#define EPS 1e-5f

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

static void report(const char *name, double max_err, double tol)
{
    checks++;
    int ok = max_err <= tol;
    if (!ok)
        failures++;
    printf("  %-28s max_err=%.3g tol=%.1g  %s\n",
           name, max_err, tol, ok ? "PASS" : "FAIL");
}

/* Deterministic weight/input generation (LCG), values in [-0.5, 0.5). */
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

/* ---------------- double-precision reference ---------------- */

static void ref_gemm(const float *A, const float *B, const float *bias,
                     double *C, int M, int N, int K)
{
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double acc = bias ? (double)bias[j] : 0.0;
            for (int k = 0; k < K; k++)
                acc += (double)A[i * K + k] * (double)B[k * N + j];
            C[i * N + j] = acc;
        }
}

static void ref_layernorm(const float *x, const float *g, const float *b,
                          double *y, int rows, int cols)
{
    for (int i = 0; i < rows; i++) {
        const float *xr = x + i * cols;
        double mean = 0.0;
        for (int j = 0; j < cols; j++)
            mean += xr[j];
        mean /= cols;
        double var = 0.0;
        for (int j = 0; j < cols; j++) {
            double d = xr[j] - mean;
            var += d * d;
        }
        var /= cols;
        double inv = 1.0 / sqrt(var + (double)EPS);
        for (int j = 0; j < cols; j++)
            y[i * cols + j] = (double)g[j] * (xr[j] - mean) * inv + (double)b[j];
    }
}

static void ref_gelu(const float *x, double *y, int n)
{
    for (int i = 0; i < n; i++) {
        double v = x[i];
        y[i] = 0.5 * v * (1.0 + tanh(0.7978845608028654 *
                                     (v + 0.044715 * v * v * v)));
    }
}

static void ref_softmax(const float *x, double *y, int rows, int cols)
{
    for (int i = 0; i < rows; i++) {
        const float *xr = x + i * cols;
        double max = xr[0];
        for (int j = 1; j < cols; j++)
            if (xr[j] > max)
                max = xr[j];
        double sum = 0.0;
        for (int j = 0; j < cols; j++) {
            y[i * cols + j] = exp(xr[j] - max);
            sum += y[i * cols + j];
        }
        for (int j = 0; j < cols; j++)
            y[i * cols + j] /= sum;
    }
}

static double max_diff(const float *got, const double *want, int n)
{
    double e = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)got[i] - want[i]);
        if (d > e)
            e = d;
    }
    return e;
}

/* ---------------- KUDA helpers ---------------- */

static CUstream stream;

static CUdeviceptr dev_upload(const float *host, int nfloats)
{
    CUdeviceptr d;
    CHECK(kuMemAlloc(&d, (size_t)nfloats * sizeof(float)));
    CHECK(kuMemcpyHtoD(d, host, (size_t)nfloats * sizeof(float)));
    return d;
}

static CUdeviceptr dev_alloc(int nfloats)
{
    CUdeviceptr d;
    CHECK(kuMemAlloc(&d, (size_t)nfloats * sizeof(float)));
    return d;
}

static void run1d(CUfunction f, int n, int block, void **params)
{
    unsigned grid = (unsigned)((n + block - 1) / block);
    CHECK(kuLaunchKernel(f, grid, 1, 1, (unsigned)block, 1, 1, 0, stream,
                         params, NULL));
}

/* block-per-row launch for the norm/softmax kernels (gridDim.x == rows) */
static void run_rows(CUfunction f, int rows, int block, void **params)
{
    CHECK(kuLaunchKernel(f, (unsigned)rows, 1, 1, (unsigned)block, 1, 1, 0,
                         stream, params, NULL));
}

static void run2d(CUfunction f, unsigned gx, unsigned gy, unsigned bx,
                  unsigned by, void **params)
{
    CHECK(kuLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, stream, params, NULL));
}

static void download(CUdeviceptr d, float *host, int nfloats)
{
    CHECK(kuMemcpyDtoH(host, d, (size_t)nfloats * sizeof(float)));
}

/* ---------------- operator unit checks ---------------- */

static void test_ops(CUfunction f_add, CUfunction f_gemm, CUfunction f_ln,
                     CUfunction f_sm, CUfunction f_gelu)
{
    enum { N = 1000, M = 7, NN = 13, K = 11, R = 5, C = 33 };
    static float a[N], b[N], c[N];
    static float A[M * K], B[K * NN], bias[NN], Cc[M * NN];
    static float x[R * C], g[C], bt[C], y[R * C];
    static float sx[R * C], sy[R * C];
    static float gx[N];
    static double ref[N > M * NN ? N : M * NN];

    fill(a, N, 1.0f); fill(b, N, 1.0f);
    fill(A, M * K, 0.2f); fill(B, K * NN, 0.2f); fill(bias, NN, 0.1f);
    fill(x, R * C, 1.0f); fill(g, C, 0.2f); fill(bt, C, 0.1f);
    fill(sx, R * C, 2.0f);
    fill(gx, N, 2.0f);

    for (int i = 0; i < C; i++)
        g[i] += 1.0f; /* gamma around 1 */

    CUdeviceptr da = dev_upload(a, N), db = dev_upload(b, N), dc = dev_alloc(N);
    CUdeviceptr dA = dev_upload(A, M * K), dB = dev_upload(B, K * NN);
    CUdeviceptr d_bias = dev_upload(bias, NN), dC = dev_alloc(M * NN);
    CUdeviceptr dx = dev_upload(x, R * C), dg = dev_upload(g, C);
    CUdeviceptr dbt = dev_upload(bt, C), dy = dev_alloc(R * C);
    CUdeviceptr dsx = dev_upload(sx, R * C), dsy = dev_alloc(R * C);
    CUdeviceptr dgx = dev_upload(gx, N);

    int n;
    void *p[7];

    p[0] = &da; p[1] = &db; p[2] = &dc; n = N; p[3] = &n;
    run1d(f_add, N, 256, p);
    CHECK(kuStreamSynchronize(stream));
    download(dc, c, N);
    for (int i = 0; i < N; i++)
        ref[i] = (double)a[i] + (double)b[i];
    report("vec_add", max_diff(c, ref, N), 1e-6);

    int Mv = M, Nv = NN, Kv = K;
    p[0] = &dA; p[1] = &dB; p[2] = &d_bias; p[3] = &dC;
    p[4] = &Mv; p[5] = &Nv; p[6] = &Kv;
    run1d(f_gemm, M * NN, 64, p);
    CHECK(kuStreamSynchronize(stream));
    download(dC, Cc, M * NN);
    ref_gemm(A, B, bias, ref, M, NN, K);
    report("gemm+bias", max_diff(Cc, ref, M * NN), 2e-5);

    int rows = R, cols = C;
    float eps = EPS;
    p[0] = &dx; p[1] = &dg; p[2] = &dbt; p[3] = &dy;
    p[4] = &rows; p[5] = &cols; p[6] = &eps;
    run_rows(f_ln, R, 64, p);
    CHECK(kuStreamSynchronize(stream));
    download(dy, y, R * C);
    ref_layernorm(x, g, bt, ref, R, C);
    report("layernorm", max_diff(y, ref, R * C), 2e-5);

    p[0] = &dsx; p[1] = &dsy; p[2] = &rows; p[3] = &cols;
    run_rows(f_sm, R, 64, p);
    CHECK(kuStreamSynchronize(stream));
    download(dsy, sy, R * C);
    ref_softmax(sx, ref, R, C);
    report("softmax", max_diff(sy, ref, R * C), 1e-6);

    static float gin[N];
    memcpy(gin, gx, (size_t)N * sizeof(float)); /* pre-GELU input for the reference */
    p[0] = &dgx; p[1] = &n;
    run1d(f_gelu, N, 256, p);
    CHECK(kuStreamSynchronize(stream));
    download(dgx, gx, N);
    ref_gelu(gin, ref, N);
    report("gelu", max_diff(gx, ref, N), 1e-6);

    CHECK(kuMemFree(da)); CHECK(kuMemFree(db)); CHECK(kuMemFree(dc));
    CHECK(kuMemFree(dA)); CHECK(kuMemFree(dB)); CHECK(kuMemFree(d_bias));
    CHECK(kuMemFree(dC)); CHECK(kuMemFree(dx)); CHECK(kuMemFree(dg));
    CHECK(kuMemFree(dbt)); CHECK(kuMemFree(dy)); CHECK(kuMemFree(dsx));
    CHECK(kuMemFree(dsy)); CHECK(kuMemFree(dgx));
}

/* ---------------- transformer operator unit checks ---------------- */

static void ref_rmsnorm(const float *x, const float *g, double *y,
                        int rows, int cols)
{
    for (int i = 0; i < rows; i++) {
        const float *xr = x + i * cols;
        double ss = 0.0;
        for (int j = 0; j < cols; j++)
            ss += (double)xr[j] * xr[j];
        double inv = 1.0 / sqrt(ss / cols + (double)EPS);
        for (int j = 0; j < cols; j++)
            y[i * cols + j] = (double)g[j] * xr[j] * inv;
    }
}

static void ref_rope(const float *x, double *y, int rows, int cols,
                     int heads, int pos0, double base)
{
    int half = cols / 2;
    for (int r = 0; r < rows; r++) {
        int pos = pos0 + r / heads;
        for (int j = 0; j < half; j++) {
            double freq = pow(base, -(double)(2 * j) / cols);
            double ang = (double)pos * freq;
            double c = cos(ang), s = sin(ang);
            double x0 = x[r * cols + 2 * j], x1 = x[r * cols + 2 * j + 1];
            y[r * cols + 2 * j] = x0 * c - x1 * s;
            y[r * cols + 2 * j + 1] = x0 * s + x1 * c;
        }
    }
}

static void ref_gemv(const float *W, const float *x, const float *bias,
                     double *y, int N, int K)
{
    for (int i = 0; i < N; i++) {
        double acc = bias ? (double)bias[i] : 0.0;
        for (int k = 0; k < K; k++)
            acc += (double)W[i * K + k] * x[k];
        y[i] = acc;
    }
}

static void ref_attention(const float *q, const float *kc, const float *vc,
                          double *out, int heads, int hd, int plen,
                          double scale)
{
    for (int h = 0; h < heads; h++) {
        const float *qh = q + h * hd;
        double scores[64], m = -1e300, sum = 0.0;
        for (int p = 0; p < plen; p++) {
            const float *kp = kc + (p * heads + h) * hd;
            double s = 0.0;
            for (int d = 0; d < hd; d++)
                s += (double)kp[d] * qh[d];
            scores[p] = s * scale;
            if (scores[p] > m)
                m = scores[p];
        }
        for (int p = 0; p < plen; p++) {
            scores[p] = exp(scores[p] - m);
            sum += scores[p];
        }
        for (int d = 0; d < hd; d++) {
            double acc = 0.0;
            for (int p = 0; p < plen; p++)
                acc += scores[p] / sum * vc[(p * heads + h) * hd + d];
            out[h * hd + d] = acc;
        }
    }
}

static void test_transformer_ops(CUfunction f_rms, CUfunction f_rope,
                                 CUfunction f_silu, CUfunction f_gemv,
                                 CUfunction f_att, CUfunction f_mul)
{
    enum { R = 5, C = 32, NH = 4, HD = 8, TP = 3, PLEN = 6, MAXPOS = 8,
           N = 257, GN = 13, GK = 11 };
    static float x[R * C], g[C], y[R * C];
    static float rx[TP * NH * HD], ry[TP * NH * HD];
    static float sx[N], sy[N];
    static float W[GN * GK], vx[GK], bias[GN], vy[GN];
    static float q[NH * HD], kc[MAXPOS * NH * HD], vc[MAXPOS * NH * HD];
    static float ao[NH * HD];
    static double ref[N];

    fill(x, R * C, 1.0f); fill(g, C, 0.2f);
    for (int i = 0; i < C; i++)
        g[i] += 1.0f;
    fill(rx, TP * NH * HD, 1.0f);
    fill(sx, N, 2.0f);
    fill(W, GN * GK, 0.2f); fill(vx, GK, 1.0f); fill(bias, GN, 0.1f);
    fill(q, NH * HD, 1.0f);
    /* non-uniform KV: uniform caches would hide position-indexing bugs */
    fill(kc, MAXPOS * NH * HD, 1.0f);
    fill(vc, MAXPOS * NH * HD, 1.0f);

    CUdeviceptr dx = dev_upload(x, R * C), dg = dev_upload(g, C);
    CUdeviceptr dy = dev_alloc(R * C);
    CUdeviceptr drx = dev_upload(rx, TP * NH * HD);
    CUdeviceptr dsx = dev_upload(sx, N);
    CUdeviceptr dW = dev_upload(W, GN * GK), dvx = dev_upload(vx, GK);
    CUdeviceptr dbias = dev_upload(bias, GN), dvy = dev_alloc(GN);
    CUdeviceptr dq = dev_upload(q, NH * HD);
    CUdeviceptr dK = dev_upload(kc, MAXPOS * NH * HD);
    CUdeviceptr dV = dev_upload(vc, MAXPOS * NH * HD);
    CUdeviceptr dao = dev_alloc(NH * HD);

    int rows = R, cols = C;
    float eps = EPS;
    void *p[9];

    p[0] = &dx; p[1] = &dg; p[2] = &dy;
    p[3] = &rows; p[4] = &cols; p[5] = &eps;
    run_rows(f_rms, R, 64, p);
    CHECK(kuStreamSynchronize(stream));
    download(dy, y, R * C);
    ref_rmsnorm(x, g, ref, R, C);
    report("rmsnorm", max_diff(y, ref, R * C), 2e-5);

    int mn = C;
    p[0] = &dx; p[1] = &dg; p[2] = &dy; p[3] = &mn;
    run1d(f_mul, C, 128, p);
    CHECK(kuStreamSynchronize(stream));
    download(dy, y, C);
    for (int i = 0; i < C; i++)
        ref[i] = (double)x[i] * g[i];
    report("vec_mul", max_diff(y, ref, C), 1e-6);

    int rrows = TP * NH, rcols = HD, heads = NH;
    int pos0 = 3;
    float base = 10000.0f;
    p[0] = &drx; p[1] = &rrows; p[2] = &rcols; p[3] = &heads;
    p[4] = &pos0; p[5] = &base;
    run1d(f_rope, TP * NH * (HD / 2), 64, p);
    CHECK(kuStreamSynchronize(stream));
    download(drx, ry, TP * NH * HD);
    ref_rope(rx, ref, TP * NH, HD, NH, pos0, (double)base);
    report("rope", max_diff(ry, ref, TP * NH * HD), 2e-5);

    int n = N;
    p[0] = &dsx; p[1] = &n;
    run1d(f_silu, N, 256, p);
    CHECK(kuStreamSynchronize(stream));
    download(dsx, sy, N);
    for (int i = 0; i < N; i++)
        ref[i] = (double)sx[i] / (1.0 + exp(-(double)sx[i]));
    report("silu", max_diff(sy, ref, N), 1e-6);

    int gn = GN, gk = GK;
    p[0] = &dW; p[1] = &dvx; p[2] = &dbias; p[3] = &dvy;
    p[4] = &gn; p[5] = &gk;
    run1d(f_gemv, GN, 64, p);
    CHECK(kuStreamSynchronize(stream));
    download(dvy, vy, GN);
    ref_gemv(W, vx, bias, ref, GN, GK);
    report("gemv+bias", max_diff(vy, ref, GN), 2e-5);

    CUdeviceptr dnull = 0;
    p[2] = &dnull;
    run1d(f_gemv, GN, 64, p);
    CHECK(kuStreamSynchronize(stream));
    download(dvy, vy, GN);
    ref_gemv(W, vx, NULL, ref, GN, GK);
    report("gemv (no bias)", max_diff(vy, ref, GN), 2e-5);

    int hd = HD, plen = PLEN, maxpos = MAXPOS;
    float scale = 1.0f / sqrtf((float)HD);
    p[0] = &dq; p[1] = &dK; p[2] = &dV; p[3] = &dao;
    p[4] = &heads; p[5] = &hd; p[6] = &plen; p[7] = &maxpos; p[8] = &scale;
    run_rows(f_att, NH, 256, p);
    CHECK(kuStreamSynchronize(stream));
    download(dao, ao, NH * HD);
    ref_attention(q, kc, vc, ref, NH, HD, PLEN, (double)scale);
    report("attention_decode", max_diff(ao, ref, NH * HD), 2e-5);

    CHECK(kuMemFree(dx)); CHECK(kuMemFree(dg)); CHECK(kuMemFree(dy));
    CHECK(kuMemFree(drx)); CHECK(kuMemFree(dsx));
    CHECK(kuMemFree(dW)); CHECK(kuMemFree(dvx));
    CHECK(kuMemFree(dbias)); CHECK(kuMemFree(dvy));
    CHECK(kuMemFree(dq)); CHECK(kuMemFree(dK)); CHECK(kuMemFree(dV));
    CHECK(kuMemFree(dao));
}

/* ---------------- performance kernel checks (tiled / WMMA twins) ---------------- */

static void test_perf_ops(CUfunction f_tiled, CUfunction f_wmma)
{
    enum { TM = 13, TN = 17, TK = 11, WM = 32, WN = 48, WK = 32 };
    static float A[TM * TK], B[TK * TN], bias[TN], C[TM * TN];
    static float WA[WM * WK], WB[WK * WN], wbias[WN], WC[WM * WN];
    static uint16_t Ah[WM * WK], Bh[WK * WN];
    static float Ar[WM * WK], Br[WK * WN];
    static double ref[WM * WN];

    fill(A, TM * TK, 0.2f); fill(B, TK * TN, 0.2f); fill(bias, TN, 0.1f);
    fill(WA, WM * WK, 0.2f); fill(WB, WK * WN, 0.2f); fill(wbias, WN, 0.1f);
    for (int i = 0; i < WM * WK; i++) {
        Ah[i] = f2h(WA[i]);
        Ar[i] = h2f(Ah[i]);
    }
    for (int i = 0; i < WK * WN; i++) {
        Bh[i] = f2h(WB[i]);
        Br[i] = h2f(Bh[i]);
    }

    CUdeviceptr dA = dev_upload(A, TM * TK), dB = dev_upload(B, TK * TN);
    CUdeviceptr dbias = dev_upload(bias, TN), dC = dev_alloc(TM * TN);
    CUdeviceptr dAh = dev_upload((const float *)Ah, WM * WK / 2);
    CUdeviceptr dBh = dev_upload((const float *)Bh, WK * WN / 2);
    CUdeviceptr dwbias = dev_upload(wbias, WN), dWC = dev_alloc(WM * WN);

    int M = TM, N = TN, K = TK;
    void *p[7];
    p[0] = &dA; p[1] = &dB; p[2] = &dbias; p[3] = &dC;
    p[4] = &M; p[5] = &N; p[6] = &K;
    run2d(f_tiled, (TN + 15) / 16, (TM + 15) / 16, 16, 16, p);
    CHECK(kuStreamSynchronize(stream));
    download(dC, C, TM * TN);
    ref_gemm(A, B, bias, ref, TM, TN, TK);
    report("tiled_gemm (ragged)", max_diff(C, ref, TM * TN), 2e-5);

    M = WM; N = WN; K = WK;
    p[0] = &dAh; p[1] = &dBh; p[2] = &dwbias; p[3] = &dWC;
    p[4] = &M; p[5] = &N; p[6] = &K;
    run2d(f_wmma, WN / 16, WM / 16, 32, 1, p);
    CHECK(kuStreamSynchronize(stream));
    download(dWC, WC, WM * WN);
    /* reference consumes the fp16-rounded inputs, fp32 accumulation order
     * differences stay far below the tolerance */
    ref_gemm(Ar, Br, wbias, ref, WM, WN, WK);
    report("wmma_gemm (fp16)", max_diff(WC, ref, WM * WN), 2e-5);

    CHECK(kuMemFree(dA)); CHECK(kuMemFree(dB));
    CHECK(kuMemFree(dbias)); CHECK(kuMemFree(dC));
    CHECK(kuMemFree(dAh)); CHECK(kuMemFree(dBh));
    CHECK(kuMemFree(dwbias)); CHECK(kuMemFree(dWC));
}

/* Occupancy model checks (NVIDIA occupancy-calculator sm_8x rules: regs per
 * warp -> 256, smem = static + 1KB reserved + dynamic -> 128).  vec_add: 12
 * regs; gemm: 40 regs.  sm_87: 48 warps, 64K regs, 164KB smem, 16 blocks per
 * SM, 8 SMs. */
#define OCHECK(cond) do { \
    checks++; \
    if (!(cond)) { \
        failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

static void test_occupancy(CUfunction f_add, CUfunction f_gemm)
{
    int before = failures;
    int n = -1;
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_add, 256, 0));
    OCHECK(n == 6);   /* warp-limited: 48/8 */
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_add, 1024, 0));
    OCHECK(n == 1);   /* 48/32 warps */
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_gemm, 256, 0));
    OCHECK(n == 6);   /* regs 1280/warp -> 48 warps/SM, warps 6 */
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_gemm, 256, 64 * 1024));
    OCHECK(n == 0);   /* 64KB dynamic exceeds the default 48KB limit */
    int dyn = -1;
    CHECK(kuFuncGetAttribute(&dyn, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, f_gemm));
    OCHECK(dyn == 48 * 1024);
    CHECK(kuFuncSetAttribute(f_gemm, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 64 * 1024));
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_gemm, 256, 64 * 1024));
    OCHECK(n == 2);   /* opted in: 164KB / (64KB + 1KB reserved) */
    OCHECK(kuFuncSetAttribute(f_gemm, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                              164 * 1024) == KUDA_ERROR_INVALID_VALUE);
    CHECK(kuFuncSetAttribute(f_gemm, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 48 * 1024));
    OCHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_add, 0, 0) == KUDA_ERROR_INVALID_VALUE);
    OCHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, NULL, 256, 0) == KUDA_ERROR_INVALID_VALUE);

    int grid = -1, block = -1;
    CHECK(kuOccupancyMaxPotentialBlockSize(&grid, &block, f_add, NULL, 0, 0));
    OCHECK(block == 768);  /* largest block size reaching 1536 resident threads */
    OCHECK(grid == 16);    /* 2 blocks/SM * 8 SMs */
    CHECK(kuOccupancyMaxPotentialBlockSize(NULL, &block, f_add, NULL, 0, 64));
    OCHECK(block == 64);   /* blockSizeLimit honored */
    if (failures == before)
        printf("  occupancy (model)            blocks/SM and block-size picks  PASS\n");
}

int main(int argc, char **argv)
{
    const char *arg = argc > 1 ? argv[1] : "cubin";
    char path[256];
    size_t alen = strlen(arg);
    if ((alen > 6 && strcmp(arg + alen - 6, ".cubin") == 0) ||
        (alen > 7 && strcmp(arg + alen - 7, ".fatbin") == 0))
        snprintf(path, sizeof(path), "%s", arg);
    else
        snprintf(path, sizeof(path), "%s/ops.cubin", arg);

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
    int cc_major = 0, cc_minor = 0;
    CHECK(kuDeviceComputeCapability(&cc_major, &cc_minor, dev));
    printf("device 0: %s (sm_%d%d)\n", name, cc_major, cc_minor);

    CUcontext ctx;
    CHECK(kuCtxCreate(&ctx, 0, dev));
    CHECK(kuStreamCreate(&stream, KU_STREAM_DEFAULT));

    CUmodule mod;
    CHECK(kuModuleLoad(&mod, path));
    printf("module: %s\n", path);
    CUfunction f_add, f_gemm, f_ln, f_sm, f_gelu;
    CUfunction f_rms, f_rope, f_silu, f_gemv, f_att, f_mul;
    CUfunction f_tiled, f_wmma;
    CHECK(kuModuleGetFunction(&f_add, mod, "vec_add"));
    CHECK(kuModuleGetFunction(&f_gemm, mod, "gemm"));
    CHECK(kuModuleGetFunction(&f_ln, mod, "layernorm"));
    CHECK(kuModuleGetFunction(&f_sm, mod, "softmax"));
    CHECK(kuModuleGetFunction(&f_gelu, mod, "gelu"));
    CHECK(kuModuleGetFunction(&f_rms, mod, "rmsnorm"));
    CHECK(kuModuleGetFunction(&f_rope, mod, "rope"));
    CHECK(kuModuleGetFunction(&f_silu, mod, "silu"));
    CHECK(kuModuleGetFunction(&f_gemv, mod, "gemv"));
    CHECK(kuModuleGetFunction(&f_att, mod, "attention_decode"));
    CHECK(kuModuleGetFunction(&f_mul, mod, "vec_mul"));
    CHECK(kuModuleGetFunction(&f_tiled, mod, "tiled_gemm"));
    CHECK(kuModuleGetFunction(&f_wmma, mod, "wmma_gemm"));

    printf("operator checks:\n");
    test_ops(f_add, f_gemm, f_ln, f_sm, f_gelu);
    test_transformer_ops(f_rms, f_rope, f_silu, f_gemv, f_att, f_mul);
    test_perf_ops(f_tiled, f_wmma);
    test_occupancy(f_add, f_gemm);

    printf("mini model (T=%d H=%d FF=%d V=%d):\n", T, H, FF, V);

    /* weights + input */
    static float x[T * H], g1[H], b1[H], g2[H], b2[H];
    static float W1[H * FF], B1[FF], W2[FF * H], B2[H], Wv[H * V], Bv[V];
    fill(x, T * H, 1.0f);
    fill(g1, H, 0.2f); fill(b1, H, 0.1f);
    fill(g2, H, 0.2f); fill(b2, H, 0.1f);
    for (int i = 0; i < H; i++) { g1[i] += 1.0f; g2[i] += 1.0f; }
    fill(W1, H * FF, 0.1f); fill(B1, FF, 0.05f);
    fill(W2, FF * H, 0.1f); fill(B2, H, 0.05f);
    fill(Wv, H * V, 0.1f); fill(Bv, V, 0.05f);

    CUdeviceptr dx = dev_upload(x, T * H);
    CUdeviceptr dg1 = dev_upload(g1, H), db1 = dev_upload(b1, H);
    CUdeviceptr dg2 = dev_upload(g2, H), db2 = dev_upload(b2, H);
    CUdeviceptr dW1 = dev_upload(W1, H * FF), dB1 = dev_upload(B1, FF);
    CUdeviceptr dW2 = dev_upload(W2, FF * H), dB2 = dev_upload(B2, H);
    CUdeviceptr dWv = dev_upload(Wv, H * V), dBv = dev_upload(Bv, V);
    CUdeviceptr d_ln1 = dev_alloc(T * H), d_h1 = dev_alloc(T * FF);
    CUdeviceptr d_h2 = dev_alloc(T * H), d_x2 = dev_alloc(T * H);
    CUdeviceptr d_ln2 = dev_alloc(T * H), d_logits = dev_alloc(T * V);
    CUdeviceptr d_probs = dev_alloc(T * V);

    size_t free_b = 0, total_b = 0;
    CHECK(kuMemGetInfo(&free_b, &total_b));
    printf("  device mem: %lu KB used of %lu MB\n",
           (unsigned long)((total_b - free_b) / 1024),
           (unsigned long)(total_b / (1024 * 1024)));

    CUevent ev0, ev1;
    CHECK(kuEventCreate(&ev0, KU_EVENT_DEFAULT));
    CHECK(kuEventCreate(&ev1, KU_EVENT_DEFAULT));
    CHECK(kuEventRecord(ev0, stream));

    int rows = T, cols = H, n;
    float eps = EPS;
    void *p[7];

    p[0] = &dx; p[1] = &dg1; p[2] = &db1; p[3] = &d_ln1;
    p[4] = &rows; p[5] = &cols; p[6] = &eps;
    run_rows(f_ln, T, 64, p);

    int M = T, N = FF, K = H;
    p[0] = &d_ln1; p[1] = &dW1; p[2] = &dB1; p[3] = &d_h1;
    p[4] = &M; p[5] = &N; p[6] = &K;
    run1d(f_gemm, T * FF, 256, p);

    n = T * FF;
    p[0] = &d_h1; p[1] = &n;
    run1d(f_gelu, T * FF, 256, p);

    M = T; N = H; K = FF;
    p[0] = &d_h1; p[1] = &dW2; p[2] = &dB2; p[3] = &d_h2;
    p[4] = &M; p[5] = &N; p[6] = &K;
    run1d(f_gemm, T * H, 256, p);

    n = T * H;
    p[0] = &dx; p[1] = &d_h2; p[2] = &d_x2; p[3] = &n;
    run1d(f_add, T * H, 256, p);

    p[0] = &d_x2; p[1] = &dg2; p[2] = &db2; p[3] = &d_ln2;
    p[4] = &rows; p[5] = &cols; p[6] = &eps;
    run_rows(f_ln, T, 64, p);

    M = T; N = V; K = H;
    p[0] = &d_ln2; p[1] = &dWv; p[2] = &dBv; p[3] = &d_logits;
    p[4] = &M; p[5] = &N; p[6] = &K;
    run1d(f_gemm, T * V, 128, p);

    cols = V;
    p[0] = &d_logits; p[1] = &d_probs; p[2] = &rows; p[3] = &cols;
    run_rows(f_sm, T, 64, p);

    CHECK(kuEventRecord(ev1, stream));
    CHECK(kuStreamWaitEvent(stream, ev1, 0));
    OCHECK(kuStreamWaitEvent(stream, ev1, 1) == KUDA_ERROR_INVALID_VALUE);
    CHECK(kuStreamSynchronize(stream));
    float ms = 0.0f;
    CHECK(kuEventElapsedTime(&ms, ev0, ev1));

    static float probs[T * V];
    download(d_probs, probs, T * V);

    /* double reference pipeline */
    static double ln1[T * H], h1[T * FF], gh1[T * FF], h2[T * H];
    static double x2[T * H], ln2[T * H], logits[T * V], rprobs[T * V];
    ref_layernorm(x, g1, b1, ln1, T, H);
    /* gemm consumes ln1 (float); keep a float copy of the reference LN output */
    static float ln1f[T * H], h1f[T * FF], x2f[T * H], ln2f[T * H];
    static float logitsf[T * V];
    for (int i = 0; i < T * H; i++) ln1f[i] = (float)ln1[i];
    ref_gemm(ln1f, W1, B1, h1, T, FF, H);
    for (int i = 0; i < T * FF; i++) h1f[i] = (float)h1[i];
    ref_gelu(h1f, gh1, T * FF);
    for (int i = 0; i < T * FF; i++) h1f[i] = (float)gh1[i];
    ref_gemm(h1f, W2, B2, h2, T, H, FF);
    for (int i = 0; i < T * H; i++) {
        x2[i] = (double)x[i] + h2[i];
        x2f[i] = (float)x2[i];
    }
    ref_layernorm(x2f, g2, b2, ln2, T, H);
    for (int i = 0; i < T * H; i++) ln2f[i] = (float)ln2[i];
    ref_gemm(ln2f, Wv, Bv, logits, T, V, H);
    for (int i = 0; i < T * V; i++) logitsf[i] = (float)logits[i];
    ref_softmax(logitsf, rprobs, T, V);

    report("model probs (end-to-end)", max_diff(probs, rprobs, T * V), 2e-4);

    double sum = 0.0;
    for (int j = 0; j < V; j++)
        sum += probs[j];
    printf("  token0 probs[0..3]: %.5f %.5f %.5f %.5f (row sum %.5f)\n",
           probs[0], probs[1], probs[2], probs[3], sum);
    printf("  pipeline time: %.3f ms (sim, synchronous)\n", (double)ms);

    CHECK(kuEventDestroy(ev0));
    CHECK(kuEventDestroy(ev1));
    CUdeviceptr all[] = { dx, dg1, db1, dg2, db2, dW1, dB1, dW2, dB2, dWv, dBv,
                          d_ln1, d_h1, d_h2, d_x2, d_ln2, d_logits, d_probs };
    for (unsigned i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        CHECK(kuMemFree(all[i]));
    CHECK(kuModuleUnload(mod));
    CHECK(kuStreamDestroy(stream));
    CHECK(kuCtxDestroy(ctx));

    printf("%s: %d checks, %d failures\n",
           failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}