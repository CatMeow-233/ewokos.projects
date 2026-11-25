/*
 * board_probe.c - GA10B launch-stall bisection probe (real hardware only).
 *
 * Modes (argv[2]):
 *   vadd50   50 vec_add launches, verified each time (launch-count sanity)
 *   rms2     rmsnorm twice on the same buffers
 *   rmsfree  rmsnorm, free+realloc buffers, rmsnorm (unmap-churn check)
 *   rope1    one rope launch (first kernel with per-thread local memory)
 *   tiled1   one tiled_gemm launch (first kernel with static shared memory)
 */
#include <kuda.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "fp16.h"

#define CHECK(call) do { \
    CUresult r_ = (call); \
    if (r_ != KUDA_SUCCESS) { \
        const char *s_ = NULL; \
        kuGetErrorString(r_, &s_); \
        printf("PROBE FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #call, \
               s_ ? s_ : "?"); \
        exit(1); \
    } \
} while (0)

static CUcontext ctx;
static CUstream stream;
static CUmodule mod;

static CUfunction func(const char *name)
{
    CUfunction f;
    CHECK(kuModuleGetFunction(&f, mod, name));
    return f;
}

static CUdeviceptr upload(const float *h, int n)
{
    CUdeviceptr d;
    CHECK(kuMemAlloc(&d, (size_t)n * sizeof(float)));
    CHECK(kuMemcpyHtoD(d, h, (size_t)n * sizeof(float)));
    return d;
}

static int verify(CUdeviceptr d, const float *ref, int n)
{
    float *got = (float *)malloc((size_t)n * sizeof(float));
    CHECK(kuMemcpyDtoH(got, d, (size_t)n * sizeof(float)));
    int bad = 0;
    for (int i = 0; i < n; i++)
        if (fabsf(got[i] - ref[i]) > 1e-4f)
            bad++;
    free(got);
    return bad;
}

static void mode_vadd50(void)
{
    enum { N = 1024 };
    float a[N], b[N], ref[N];
    for (int i = 0; i < N; i++) {
        a[i] = (float)i;
        b[i] = (float)(2 * i) + 0.5f;
        ref[i] = a[i] + b[i];
    }
    CUdeviceptr da = upload(a, N), db = upload(b, N), dc;
    CHECK(kuMemAlloc(&dc, sizeof(float) * N));
    CUfunction f = func("vec_add");
    int n = N;
    void *p[] = { &da, &db, &dc, &n };
    for (int it = 0; it < 50; it++) {
        CHECK(kuLaunchKernel(f, 4, 1, 1, 256, 1, 1, 0, stream, p, NULL));
        int bad = verify(dc, ref, N);
        printf("PROBE vadd50 it=%d bad=%d\n", it, bad);
        if (bad)
            exit(1);
    }
    printf("PROBE vadd50 PASS\n");
}

static void rms_once(CUfunction f, CUdeviceptr dx, CUdeviceptr dg,
                     CUdeviceptr dy, int rows)
{
    int cols = 32;
    float eps = 1e-5f;
    void *p[] = { &dx, &dg, &dy, &rows, &cols, &eps };
    CHECK(kuLaunchKernel(f, (rows + 63) / 64, 1, 1, 64, 1, 1, 0, stream,
                         p, NULL));
}

static void mode_rms(int with_free)
{
    enum { R = 5, C = 32 };
    float x[R * C], g[C], ref[R * C];
    for (int i = 0; i < R * C; i++)
        x[i] = (float)(i % 7) - 3.0f;
    for (int i = 0; i < C; i++)
        g[i] = 1.0f + (float)i / C;
    for (int r = 0; r < R; r++) {
        double ss = 0;
        for (int j = 0; j < C; j++)
            ss += (double)x[r * C + j] * x[r * C + j];
        double inv = 1.0 / sqrt(ss / C + 1e-5);
        for (int j = 0; j < C; j++)
            ref[r * C + j] = (float)((double)x[r * C + j] * inv * g[j]);
    }
    CUfunction f = func("rmsnorm");
    CUdeviceptr dx = upload(x, R * C), dg = upload(g, C), dy;
    CHECK(kuMemAlloc(&dy, sizeof(float) * R * C));
    rms_once(f, dx, dg, dy, R);
    printf("PROBE rms launch1 bad=%d\n", verify(dy, ref, R * C));
    if (with_free) {
        CHECK(kuMemFree(dx));
        CHECK(kuMemFree(dg));
        CHECK(kuMemFree(dy));
        dx = upload(x, R * C);
        dg = upload(g, C);
        CHECK(kuMemAlloc(&dy, sizeof(float) * R * C));
        printf("PROBE rms free+realloc done\n");
    }
    rms_once(f, dx, dg, dy, R);
    printf("PROBE rms launch2 bad=%d\n", verify(dy, ref, R * C));
    printf("PROBE rms%s PASS\n", with_free ? "free" : "2");
}

static void mode_rope1(void)
{
    enum { ROWS = 12, COLS = 8, HEADS = 4 };
    float x[ROWS * COLS], ref[ROWS * COLS];
    for (int i = 0; i < ROWS * COLS; i++)
        x[i] = (float)(i % 5) - 2.0f;
    memcpy(ref, x, sizeof(x));
    int half = COLS / 2;
    for (int r = 0; r < ROWS; r++) {
        int pos = 3 + r / HEADS;
        for (int j = 0; j < half; j++) {
            double freq = pow(10000.0, -(double)(2 * j) / COLS);
            double ang = (double)pos * freq;
            double c = cos(ang), s = sin(ang);
            float x0 = x[r * COLS + 2 * j], x1 = x[r * COLS + 2 * j + 1];
            ref[r * COLS + 2 * j] = (float)(x0 * c - x1 * s);
            ref[r * COLS + 2 * j + 1] = (float)(x0 * s + x1 * c);
        }
    }
    CUdeviceptr dx = upload(x, ROWS * COLS);
    CUfunction f = func("rope");
    int rows = ROWS, cols = COLS, heads = HEADS, pos0 = 3;
    float base = 10000.0f;
    void *p[] = { &dx, &rows, &cols, &heads, &pos0, &base };
    CHECK(kuLaunchKernel(f, 1, 1, 1, 64, 1, 1, 0, stream, p, NULL));
    printf("PROBE rope1 launched\n");
    float *got = (float *)malloc(sizeof(x));
    CHECK(kuMemcpyDtoH(got, dx, sizeof(x)));
    int bad = 0;
    for (int i = 0; i < ROWS * COLS; i++)
        if (fabsf(got[i] - ref[i]) > 1e-4f)
            bad++;
    printf("PROBE rope1 bad=%d\n", bad);
    printf("PROBE rope1 %s\n", bad ? "FAIL" : "PASS");
}

static void mode_tiled1(void)
{
    enum { M = 32, N = 32, K = 32 };
    float A[M * K], B[K * N], bias[N], ref[M * N];
    for (int i = 0; i < M * K; i++)
        A[i] = (float)(i % 3) * 0.25f;
    for (int i = 0; i < K * N; i++)
        B[i] = (float)(i % 4) * 0.25f;
    for (int i = 0; i < N; i++)
        bias[i] = 0.1f;
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            double acc = bias[c];
            for (int k = 0; k < K; k++)
                acc += (double)A[r * K + k] * B[k * N + c];
            ref[r * N + c] = (float)acc;
        }
    CUdeviceptr dA = upload(A, M * K), dB = upload(B, K * N);
    CUdeviceptr dbias = upload(bias, N), dC;
    CHECK(kuMemAlloc(&dC, sizeof(float) * M * N));
    CHECK(kuMemsetD32(dC, 0, M * N));
    CUfunction f = func("tiled_gemm");
    int m = M, n = N, k = K;
    void *p[] = { &dA, &dB, &dbias, &dC, &m, &n, &k };
    CHECK(kuLaunchKernel(f, N / 16, M / 16, 1, 16, 16, 1, 0, stream, p, NULL));
    printf("PROBE tiled1 launched\n");
    float *got = (float *)malloc(sizeof(ref));
    CHECK(kuMemcpyDtoH(got, dC, sizeof(ref)));
    int bad = 0;
    for (int i = 0; i < M * N; i++)
        if (fabsf(got[i] - ref[i]) > 1e-3f)
            bad++;
    printf("PROBE tiled1 bad=%d\n", bad);
    printf("PROBE tiled1 %s\n", bad ? "FAIL" : "PASS");
}

static void mode_wmma256(int pre_vec)
{
    enum { M = 256, N = 256, K = 256 };
    static float A[M * K], B[K * N], bias[N], ref[M * N];
    static uint16_t Ah[M * K], Bh[K * N];
    for (int i = 0; i < M * K; i++)
        A[i] = (float)(i % 3) * 0.25f;
    for (int i = 0; i < K * N; i++)
        B[i] = (float)(i % 4) * 0.25f;
    for (int i = 0; i < N; i++)
        bias[i] = 0.1f;
    for (int i = 0; i < M * K; i++) {
        Ah[i] = f2h(A[i]);
        A[i] = h2f(Ah[i]);
    }
    for (int i = 0; i < K * N; i++) {
        Bh[i] = f2h(B[i]);
        B[i] = h2f(Bh[i]);
    }
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            double acc = bias[c];
            for (int k = 0; k < K; k++)
                acc += (double)A[r * K + k] * B[k * N + c];
            ref[r * N + c] = (float)acc;
        }
    if (pre_vec) {
        /* mimic kudabench's preceding float4 elementwise benches */
        enum { VN = 262144 };
        static float va[VN], vb[VN];
        for (int i = 0; i < VN; i++) {
            va[i] = (float)i;
            vb[i] = (float)(2 * i);
        }
        CUdeviceptr da = upload(va, VN), db = upload(vb, VN), dc;
        CHECK(kuMemAlloc(&dc, sizeof(float) * VN));
        CUfunction fv = func("vec_add");
        int n = VN;
        void *pv[] = { &da, &db, &dc, &n };
        for (int it = 0; it < 100; it++)
            CHECK(kuLaunchKernel(fv, 1024, 1, 1, 256, 1, 1, 0, stream, pv, NULL));
        float *got = (float *)malloc(sizeof(float) * VN);
        CHECK(kuMemcpyDtoH(got, dc, sizeof(float) * VN));
        printf("PROBE wmma256 pre_vec done c[0]=%f\n", got[0]);
        free(got);
        CHECK(kuMemFree(da));
        CHECK(kuMemFree(db));
        CHECK(kuMemFree(dc));
    }
    CUdeviceptr dAh = upload((const float *)Ah, M * K / 2);
    CUdeviceptr dBh = upload((const float *)Bh, K * N / 2);
    CUdeviceptr dbias = upload(bias, N), dC;
    CHECK(kuMemAlloc(&dC, sizeof(float) * M * N));
    CHECK(kuMemsetD32(dC, 0, M * N));
    CUfunction f = func("wmma_gemm");
    int m = M, n = N, k = K;
    void *p[] = { &dAh, &dBh, &dbias, &dC, &m, &n, &k };
    CHECK(kuLaunchKernel(f, N / 128, M / 128, 1, 256, 1, 1, 0, stream, p, NULL));
    CHECK(kuLaunchKernel(f, N / 128, M / 128, 1, 256, 1, 1, 0, stream, p, NULL));
    float *got = (float *)malloc(sizeof(ref));
    CHECK(kuMemcpyDtoH(got, dC, sizeof(ref)));
    int bad = 0;
    float worst = 0;
    int wi = -1;
    for (int i = 0; i < M * N; i++) {
        float e = fabsf(got[i] - ref[i]);
        if (e > 1e-3f) {
            bad++;
            if (e > worst) {
                worst = e;
                wi = i;
            }
        }
    }
    printf("PROBE wmma256 bad=%d worst=%f at=%d got=%f ref=%f\n", bad, worst,
           wi, wi >= 0 ? got[wi] : 0.0f, wi >= 0 ? ref[wi] : 0.0f);
    printf("PROBE wmma256%s %s\n", pre_vec ? "v" : "", bad ? "FAIL" : "PASS");
}

/* replica of kudabench bench_gemm: naive -> tiled -> wmma on a shared dC */
static void mode_gemmseq(void)
{
    enum { M = 256, N = 256, K = 256 };
    static float A[M * K], B[K * N], bias[N], ref[M * N];
    static uint16_t Ah[M * K], Bh[K * N];
    for (int i = 0; i < M * K; i++)
        A[i] = (float)(i % 3) * 0.25f;
    for (int i = 0; i < K * N; i++)
        B[i] = (float)(i % 4) * 0.25f;
    for (int i = 0; i < N; i++)
        bias[i] = 0.1f;
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            double acc = bias[c];
            for (int k = 0; k < K; k++)
                acc += (double)A[r * K + k] * B[k * N + c];
            ref[r * N + c] = (float)acc;
        }
    CUdeviceptr dA = upload(A, M * K), dB = upload(B, K * N);
    CUdeviceptr dbias = upload(bias, N), dC;
    CHECK(kuMemAlloc(&dC, sizeof(float) * M * N));
    int m = M, n = N, k = K;
    void *p[] = { &dA, &dB, &dbias, &dC, &m, &n, &k };
    float *got = (float *)malloc(sizeof(ref));

    CUfunction f_naive = func("gemm");
    CHECK(kuLaunchKernel(f_naive, (M * N + 255) / 256, 1, 1, 256, 1, 1, 0,
                         stream, p, NULL));
    CHECK(kuMemcpyDtoH(got, dC, sizeof(ref)));
    int bad = 0;
    for (int i = 0; i < M * N; i++)
        if (fabsf(got[i] - ref[i]) > 1e-3f)
            bad++;
    printf("PROBE gemmseq naive bad=%d\n", bad);

    CHECK(kuMemsetD32(dC, 0, M * N));
    CUfunction f_tiled = func("tiled_gemm");
    CHECK(kuLaunchKernel(f_tiled, N / 16, M / 16, 1, 16, 16, 1, 0, stream,
                         p, NULL));
    CHECK(kuMemcpyDtoH(got, dC, sizeof(ref)));
    bad = 0;
    for (int i = 0; i < M * N; i++)
        if (fabsf(got[i] - ref[i]) > 1e-3f)
            bad++;
    printf("PROBE gemmseq tiled bad=%d\n", bad);

    for (int i = 0; i < M * K; i++) {
        Ah[i] = f2h(A[i]);
        A[i] = h2f(Ah[i]);
    }
    for (int i = 0; i < K * N; i++) {
        Bh[i] = f2h(B[i]);
        B[i] = h2f(Bh[i]);
    }
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            double acc = bias[c];
            for (int k = 0; k < K; k++)
                acc += (double)A[r * K + k] * B[k * N + c];
            ref[r * N + c] = (float)acc;
        }
    CUdeviceptr dAh = upload((const float *)Ah, M * K / 2);
    CUdeviceptr dBh = upload((const float *)Bh, K * N / 2);
    CHECK(kuMemsetD32(dC, 0, M * N));
    void *ph[] = { &dAh, &dBh, &dbias, &dC, &m, &n, &k };
    CUfunction f_wmma = func("wmma_gemm");
    CHECK(kuLaunchKernel(f_wmma, N / 16, M / 16, 1, 32, 1, 1, 0, stream,
                         ph, NULL));
    CHECK(kuMemcpyDtoH(got, dC, sizeof(ref)));
    bad = 0;
    float worst = 0;
    int wi = -1;
    for (int i = 0; i < M * N; i++) {
        float e = fabsf(got[i] - ref[i]);
        if (e > 1e-3f) {
            bad++;
            if (e > worst) {
                worst = e;
                wi = i;
            }
        }
    }
    printf("PROBE gemmseq wmma bad=%d worst=%f at=%d got=%f ref=%f\n", bad,
           worst, wi, wi >= 0 ? got[wi] : 0.0f, wi >= 0 ? ref[wi] : 0.0f);
    printf("PROBE gemmseq %s\n", bad ? "FAIL" : "PASS");
}

static void mode_tf32rate(void)
{
    enum { M = 1024, N = 1024, K = 1024 };
    static float A[M * K], B[K * N], bias[N];
    for (int i = 0; i < M * K; i++) A[i] = (float)(i % 3) * 0.25f;
    for (int i = 0; i < K * N; i++) B[i] = (float)(i % 4) * 0.25f;
    for (int i = 0; i < N; i++) bias[i] = 0.1f;
    CUdeviceptr dA = upload(A, M * K), dB = upload(B, K * N);
    CUdeviceptr dbias = upload(bias, N), dC;
    CHECK(kuMemAlloc(&dC, sizeof(float) * M * N));
    CUfunction f = func("tf32rate_gemm");
    int m = M, n = N, k = K;
    void *p[] = { &dA, &dB, &dbias, &dC, &m, &n, &k };
    for (int w = 0; w < 3; w++)
        CHECK(kuLaunchKernel(f, N / 128, M / 128, 1, 256, 1, 1, 0, stream, p, NULL));
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int reps = 50;
    for (int i = 0; i < reps; i++)
        CHECK(kuLaunchKernel(f, N / 128, M / 128, 1, 256, 1, 1, 0, stream, p, NULL));
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    double gf = 2.0 * M * N * K / (ms / reps) / 1e6;
    printf("PROBE tf32rate %.1f GFLOP/s (%.4f ms/launch, lossy research probe)\n", gf, ms / reps);
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/lib/cubin/ops.cubin";
    const char *mode = argc > 2 ? argv[2] : "vadd50";
    CHECK(kuInit(0));
    CUdevice dev;
    CHECK(kuDeviceGet(&dev, 0));
    CHECK(kuCtxCreate(&ctx, 0, dev));
    CHECK(kuStreamCreate(&stream, KU_STREAM_DEFAULT));
    CHECK(kuModuleLoad(&mod, path));
    printf("PROBE mode=%s\n", mode);
    if (!strcmp(mode, "vadd50"))
        mode_vadd50();
    else if (!strcmp(mode, "rms2"))
        mode_rms(0);
    else if (!strcmp(mode, "rmsfree"))
        mode_rms(1);
    else if (!strcmp(mode, "rope1"))
        mode_rope1();
    else if (!strcmp(mode, "tiled1"))
        mode_tiled1();
    else if (!strcmp(mode, "wmma256"))
        mode_wmma256(0);
    else if (!strcmp(mode, "wmma256v"))
        mode_wmma256(1);
    else if (!strcmp(mode, "gemmseq"))
        mode_gemmseq();
    else if (!strcmp(mode, "tf32rate"))
        mode_tf32rate();
    else {
        printf("PROBE unknown mode\n");
        return 1;
    }
    CHECK(kuCtxDestroy(ctx));
    return 0;
}