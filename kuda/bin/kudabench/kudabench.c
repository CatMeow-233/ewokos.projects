/*
 * kudabench.c - KUDA driver-API benchmark demo.
 *
 * Measures host<->device transfers, launch overhead and every operator of the
 * built-in sm_87 kernel set (cubin/ops.cubin) through the standard driver API
 * only, so the same binary benchmarks whichever backend kuInit selects: the
 * CPU simulator today, the GA10B GPU once its backend lands.
 *
 * Each kernel row reports the time per launch (kuEvent pair around a batch of
 * launches, batch grown until it fills the time budget), a single-thread C
 * implementation of the same operator on this CPU as baseline, the speedup
 * and the throughput.  The baseline doubles as the reference: every result is
 * compared against it, and a mismatch fails the run.
 *
 * Usage: kudabench [-q] [-t ms] [cubin-dir | image.cubin | image.fatbin]
 *   -q     quick: small problems, one launch per measurement (smoke test)
 *   -t ms  time budget per measurement (default 100)
 *   path   default: cubin, then /lib/cubin
 * Exit code 0 = all results verified.
 */
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "fp16.h"

#define MAX_REPS 1000000
#define EPS 1e-5f

struct sizes {
    int elems;                  /* elementwise operators */
    int dim;                    /* GEMM M = N = K (multiple of 16) */
    int gemv_n, gemv_k;
    int rows, cols;             /* normalization / softmax */
    int tokens, heads, hd;      /* rope */
    int att_heads, att_hd, att_len;
    int xfer_bytes;
};

static const struct sizes sizes_full  = { 1 << 18, 1024, 1024, 1024, 1024, 256,
                                          256, 8, 64, 16, 64, 512, 4 << 20 };
static const struct sizes sizes_quick = { 4096, 32, 64, 64, 32, 32,
                                          8, 4, 16, 4, 16, 16, 64 << 10 };

static struct sizes sz;
static double budget_ms = 100.0;
static CUstream stream;
static CUevent ev0, ev1;
static int nbench, nbad;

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

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* Repeat stmt until min_ms has elapsed; ms = time per repetition. */
#define TIME_LOOP(ms, reps, min_ms, stmt) do { \
    double t0_ = now_ms(), t1_; \
    (reps) = 0; \
    do { \
        stmt; \
        (reps)++; \
        t1_ = now_ms(); \
    } while (t1_ - t0_ < (min_ms) && (reps) < MAX_REPS); \
    (ms) = (t1_ - t0_) / (reps); \
} while (0)

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (!p) {
        printf("kudabench: out of host memory (%lu bytes)\n", (unsigned long)n);
        exit(1);
    }
    return p;
}

static uint32_t lcg_state = 12345;
static float frand(void)
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / 16777216.0f - 0.5f;
}

static float *rand_floats(int n, float scale, float offset)
{
    float *p = (float *)xmalloc((size_t)n * sizeof(float));
    for (int i = 0; i < n; i++)
        p[i] = frand() * scale + offset;
    return p;
}

static CUdeviceptr dev_alloc(size_t bytes)
{
    CUdeviceptr d;
    CHECK(kuMemAlloc(&d, bytes));
    return d;
}

static CUdeviceptr dev_floats(const float *host, int n)
{
    CUdeviceptr d = dev_alloc((size_t)n * sizeof(float));
    CHECK(kuMemcpyHtoD(d, host, (size_t)n * sizeof(float)));
    return d;
}

static float *download(CUdeviceptr d, int n)
{
    float *host = (float *)xmalloc((size_t)n * sizeof(float));
    CHECK(kuMemcpyDtoH(host, d, (size_t)n * sizeof(float)));
    return host;
}

/* NaN-propagating, so a broken result can never pass the tolerance check. */
static void dump_bad(const char *tag, const float *got, const float *want,
                     int n, int cols, double tol)
{
    int nb = 0;
    for (int i = 0; i < n && nb < 6; i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (d > tol) {
            printf("BAD %s [%d] r=%d c=%d got=%.6f want=%.6f\n", tag, i,
                   cols ? i / cols : -1, cols ? i % cols : -1, got[i], want[i]);
            nb++;
        }
    }
}

static double max_err(const float *got, const float *want, int n)
{
    double e = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)got[i] - (double)want[i]);
        if (!(d <= e))
            e = d;
    }
    return e;
}

static void fmt_rate(char *buf, size_t len, double per_sec, const char *unit)
{
    const char *prefix = "";
    if (per_sec >= 1e9) {
        per_sec /= 1e9;
        prefix = "G";
    } else if (per_sec >= 1e6) {
        per_sec /= 1e6;
        prefix = "M";
    } else if (per_sec >= 1e3) {
        per_sec /= 1e3;
        prefix = "k";
    }
    snprintf(buf, len, "%.1f %s%s/s", per_sec, prefix, unit);
}

/* ---------------- launch timing ---------------- */

struct launch {
    CUfunction f;
    unsigned gx, gy, bx, by;
    void **params;
    unsigned smem;   /* dynamic shared bytes (0 for most kernels) */
};

static void launch_once(const struct launch *l)
{
    CHECK(kuLaunchKernel(l->f, l->gx, l->gy, 1, l->bx, l->by, 1, l->smem,
                         stream, l->params, NULL));
}

static void launch_sync(const struct launch *l)
{
    launch_once(l);
    CHECK(kuStreamSynchronize(stream));
}

/* Milliseconds per launch.  One untimed launch first (code upload and cache
 * warm-up), then batches bracketed by an event pair, grown until a batch
 * fills the time budget so coarse timers still resolve short kernels. */
static double time_launch(const struct launch *l, int *reps)
{
    launch_sync(l);
    int n = 1;
    for (;;) {
        float ms = 0.0f;
        CHECK(kuEventRecord(ev0, stream));
        for (int i = 0; i < n; i++)
            launch_once(l);
        CHECK(kuEventRecord(ev1, stream));
        CHECK(kuEventSynchronize(ev1));
        CHECK(kuEventElapsedTime(&ms, ev0, ev1));
        if ((double)ms >= budget_ms || n >= MAX_REPS) {
            *reps = n;
            return (double)ms / n;
        }
        double grow = (double)ms > budget_ms / 10 ? 1.2 * budget_ms / (double)ms
                                                  : 10.0;
        n = (int)(n * grow) + 1;
        if (n > MAX_REPS)
            n = MAX_REPS;
    }
}

static void kernel_header(void)
{
    printf("\n%-17s %-15s %-17s %7s %10s %9s %8s  %-15s %s\n", "kernel",
           "problem", "grid/block", "reps", "ms/launch", "cpu ms", "speedup",
           "throughput", "check");
}

/* cpu_ms < 0: no CPU baseline for this row.  err < 0: nothing to verify. */
static void report(const char *name, const char *problem, const struct launch *l,
                   int reps, double ms, double cpu_ms, double work,
                   const char *unit, double err, double tol)
{
    char geo[32], rate[32], cpu[16], speed[16], check[32];
    snprintf(geo, sizeof(geo), "%ux%u/%ux%u", l->gx, l->gy, l->bx, l->by);
    if (ms > 0.0)
        fmt_rate(rate, sizeof(rate), work / (ms * 1e-3), unit);
    else
        snprintf(rate, sizeof(rate), "(below timer)");
    if (cpu_ms >= 0.0) {
        snprintf(cpu, sizeof(cpu), "%.4f", cpu_ms);
        if (ms > 0.0 && cpu_ms > 0.0)
            snprintf(speed, sizeof(speed), "%.2fx", cpu_ms / ms);
        else
            snprintf(speed, sizeof(speed), "-");
    } else {
        snprintf(cpu, sizeof(cpu), "-");
        snprintf(speed, sizeof(speed), "-");
    }
    nbench++;
    if (err < 0.0) {
        snprintf(check, sizeof(check), "-");
    } else if (err <= tol) {
        snprintf(check, sizeof(check), "ok (%.1g)", err);
    } else {
        nbad++;
        snprintf(check, sizeof(check), "BAD (%.3g > %.1g)", err, tol);
    }
    printf("%-17s %-15s %-17s %7d %10.4f %9s %8s  %-15s %s\n", name, problem,
           geo, reps, ms, cpu, speed, rate, check);
}

/* ---------------- single-thread CPU baselines ---------------- */

static void cpu_gemm(const float *A, const float *B, const float *bias,
                     float *C, int M, int N, int K)
{
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++)
                acc += A[i * K + k] * B[k * N + j];
            C[i * N + j] = acc + bias[j];
        }
}

static void cpu_gemv(const float *W, const float *x, const float *bias,
                     float *y, int N, int K)
{
    for (int i = 0; i < N; i++) {
        float acc = bias[i];
        for (int k = 0; k < K; k++)
            acc += W[(size_t)i * K + k] * x[k];
        y[i] = acc;
    }
}

static void cpu_layernorm(const float *x, const float *g, const float *b,
                          float *y, int rows, int cols)
{
    for (int r = 0; r < rows; r++) {
        const float *xr = x + r * cols;
        float mean = 0.0f, var = 0.0f;
        for (int j = 0; j < cols; j++)
            mean += xr[j];
        mean /= (float)cols;
        for (int j = 0; j < cols; j++)
            var += (xr[j] - mean) * (xr[j] - mean);
        float inv = 1.0f / sqrtf(var / (float)cols + EPS);
        for (int j = 0; j < cols; j++)
            y[r * cols + j] = g[j] * (xr[j] - mean) * inv + b[j];
    }
}

static void cpu_rmsnorm(const float *x, const float *g, float *y, int rows,
                        int cols)
{
    for (int r = 0; r < rows; r++) {
        const float *xr = x + r * cols;
        float ss = 0.0f;
        for (int j = 0; j < cols; j++)
            ss += xr[j] * xr[j];
        float inv = 1.0f / sqrtf(ss / (float)cols + EPS);
        for (int j = 0; j < cols; j++)
            y[r * cols + j] = g[j] * xr[j] * inv;
    }
}

static void cpu_softmax(const float *x, float *y, int rows, int cols)
{
    for (int r = 0; r < rows; r++) {
        const float *xr = x + r * cols;
        float *yr = y + r * cols;
        float max = xr[0], sum = 0.0f;
        for (int j = 1; j < cols; j++)
            if (xr[j] > max)
                max = xr[j];
        for (int j = 0; j < cols; j++) {
            yr[j] = expf(xr[j] - max);
            sum += yr[j];
        }
        for (int j = 0; j < cols; j++)
            yr[j] /= sum;
    }
}

static void cpu_rope(const float *x, float *y, int rows, int cols, int heads,
                     int pos0, float base)
{
    for (int r = 0; r < rows; r++) {
        int pos = pos0 + r / heads;
        for (int j = 0; j < cols / 2; j++) {
            float ang = (float)pos * powf(base, -(float)(2 * j) / (float)cols);
            float c = cosf(ang), s = sinf(ang);
            float x0 = x[r * cols + 2 * j], x1 = x[r * cols + 2 * j + 1];
            y[r * cols + 2 * j] = x0 * c - x1 * s;
            y[r * cols + 2 * j + 1] = x0 * s + x1 * c;
        }
    }
}

static void cpu_attention(const float *q, const float *kc, const float *vc,
                          float *out, float *scores, int heads, int hd,
                          int plen, float scale)
{
    for (int h = 0; h < heads; h++) {
        float m = -3.402823466e38f, sum = 0.0f;
        for (int p = 0; p < plen; p++) {
            const float *kp = kc + ((size_t)p * heads + h) * hd;
            float s = 0.0f;
            for (int d = 0; d < hd; d++)
                s += kp[d] * q[h * hd + d];
            scores[p] = s * scale;
            if (scores[p] > m)
                m = scores[p];
        }
        for (int p = 0; p < plen; p++) {
            scores[p] = expf(scores[p] - m);
            sum += scores[p];
        }
        for (int d = 0; d < hd; d++)
            out[h * hd + d] = 0.0f;
        for (int p = 0; p < plen; p++) {
            const float *vp = vc + ((size_t)p * heads + h) * hd;
            float w = scores[p] / sum;
            for (int d = 0; d < hd; d++)
                out[h * hd + d] += w * vp[d];
        }
    }
}

/* ---------------- transfers ---------------- */

static void xfer_row(const char *name, int bytes, int reps, double ms, int ok)
{
    char rate[32];
    if (ms > 0.0)
        fmt_rate(rate, sizeof(rate), (double)bytes / (ms * 1e-3), "B");
    else
        snprintf(rate, sizeof(rate), "(below timer)");
    nbench++;
    if (!ok)
        nbad++;
    printf("%-17s %7d KB %25d %10.4f  %-15s %s\n", name, bytes / 1024, reps,
           ms, rate, ok ? "ok" : "BAD");
}

static void bench_transfers(void)
{
    int bytes = sz.xfer_bytes, words = bytes / 4, reps;
    double ms;
    uint32_t *src = (uint32_t *)xmalloc((size_t)bytes);
    uint32_t *back = (uint32_t *)xmalloc((size_t)bytes);
    for (int i = 0; i < words; i++)
        src[i] = (uint32_t)i * 2654435761u;
    CUdeviceptr da = dev_alloc((size_t)bytes), db = dev_alloc((size_t)bytes);

    printf("\n%-17s %10s %25s %10s  %-15s %s\n", "transfer", "size", "reps",
           "ms/op", "throughput", "check");

    TIME_LOOP(ms, reps, budget_ms, CHECK(kuMemcpyHtoD(da, src, (size_t)bytes)));
    memset(back, 0, (size_t)bytes);
    CHECK(kuMemcpyDtoH(back, da, (size_t)bytes));
    xfer_row("memcpy HtoD", bytes, reps, ms, memcmp(src, back, (size_t)bytes) == 0);

    TIME_LOOP(ms, reps, budget_ms, CHECK(kuMemcpyDtoH(back, da, (size_t)bytes)));
    xfer_row("memcpy DtoH", bytes, reps, ms, memcmp(src, back, (size_t)bytes) == 0);

    TIME_LOOP(ms, reps, budget_ms, CHECK(kuMemcpyDtoD(db, da, (size_t)bytes)));
    memset(back, 0, (size_t)bytes);
    CHECK(kuMemcpyDtoH(back, db, (size_t)bytes));
    xfer_row("memcpy DtoD", bytes, reps, ms, memcmp(src, back, (size_t)bytes) == 0);

    TIME_LOOP(ms, reps, budget_ms,
              CHECK(kuMemsetD32(db, 0xa5a55a5au, (size_t)words)));
    CHECK(kuMemcpyDtoH(back, db, (size_t)bytes));
    int ok = 1;
    for (int i = 0; i < words; i++)
        ok &= back[i] == 0xa5a55a5au;
    xfer_row("memset D32", bytes, reps, ms, ok);

    CHECK(kuMemFree(da));
    CHECK(kuMemFree(db));
    free(src);
    free(back);
}

/* ---------------- kernels ---------------- */

static unsigned blocks_for(int n, int block)
{
    return (unsigned)((n + block - 1) / block);
}

/* One-thread launch of vec_add: what a launch costs with no work in it. */
static void bench_launch_overhead(CUfunction f_add)
{
    float a = 1.0f, b = 2.0f, *c;
    CUdeviceptr da = dev_floats(&a, 1), db = dev_floats(&b, 1);
    CUdeviceptr dc = dev_alloc(sizeof(float));
    int n = 1, reps;
    void *p[] = { &da, &db, &dc, &n };
    struct launch l = { f_add, 1, 1, 1, 1, p, 0 };

    double ms = time_launch(&l, &reps);
    c = download(dc, 1);
    report("launch overhead", "1 thread", &l, reps, ms, -1.0, 1.0, "launch",
           fabs((double)c[0] - 3.0), 0.0);
    free(c);
    CHECK(kuMemFree(da)); CHECK(kuMemFree(db)); CHECK(kuMemFree(dc));
}

static void bench_binary(const char *name, CUfunction f, int mul)
{
    int n = sz.elems, reps, cpu_reps;
    float *a = rand_floats(n, 2.0f, 0.0f), *b = rand_floats(n, 2.0f, 0.0f);
    float *ref = (float *)xmalloc((size_t)n * sizeof(float));
    CUdeviceptr da = dev_floats(a, n), db = dev_floats(b, n);
    CUdeviceptr dc = dev_alloc((size_t)n * sizeof(float));
    void *p[] = { &da, &db, &dc, &n };
    struct launch l = { f, blocks_for(n, 256), 1, 256, 1, p, 0 };
    char problem[32];
    double cpu_ms;

    double ms = time_launch(&l, &reps);
    float *got = download(dc, n);
    TIME_LOOP(cpu_ms, cpu_reps, budget_ms / 2,
              for (int i = 0; i < n; i++)
                  ref[i] = mul ? a[i] * b[i] : a[i] + b[i]);
    snprintf(problem, sizeof(problem), "n=%d", n);
    report(name, problem, &l, reps, ms, cpu_ms, (double)n, "elem",
           max_err(got, ref, n), 1e-6);

    CHECK(kuMemFree(da)); CHECK(kuMemFree(db)); CHECK(kuMemFree(dc));
    free(a); free(b); free(ref); free(got);
}

/* In-place activation: the timed launches keep transforming the buffer, so
 * the input is uploaded again for the verified launch. */
static void bench_unary(const char *name, CUfunction f, int silu)
{
    int n = sz.elems, reps, cpu_reps;
    float *x = rand_floats(n, 4.0f, 0.0f);
    float *ref = (float *)xmalloc((size_t)n * sizeof(float));
    CUdeviceptr dx = dev_floats(x, n);
    void *p[] = { &dx, &n };
    struct launch l = { f, blocks_for(n, 256), 1, 256, 1, p, 0 };
    char problem[32];
    double cpu_ms;

    double ms = time_launch(&l, &reps);
    CHECK(kuMemcpyHtoD(dx, x, (size_t)n * sizeof(float)));
    launch_sync(&l);
    float *got = download(dx, n);
    TIME_LOOP(cpu_ms, cpu_reps, budget_ms / 2,
              for (int i = 0; i < n; i++) {
                  float v = x[i];
                  ref[i] = silu ? v / (1.0f + expf(-v))
                                : 0.5f * v * (1.0f + tanhf(0.7978845608f *
                                      (v + 0.044715f * v * v * v)));
              });
    snprintf(problem, sizeof(problem), "n=%d", n);
    report(name, problem, &l, reps, ms, cpu_ms, (double)n, "elem",
           max_err(got, ref, n), 1e-5);

    CHECK(kuMemFree(dx));
    free(x); free(ref); free(got);
}

/* The three GEMM kernels on one problem: one thread per element, 16x16
 * shared-memory tiles, and fp16 tensor-core (WMMA) tiles. */
static void bench_gemm(CUfunction f_gemm, CUfunction f_tiled, CUfunction f_wmma)
{
    int D = sz.dim, M = D, N = D, K = D, reps, cpu_reps;
    float *A = rand_floats(M * K, 0.2f, 0.0f), *B = rand_floats(K * N, 0.2f, 0.0f);
    float *bias = rand_floats(N, 0.1f, 0.0f);
    float *ref = (float *)xmalloc((size_t)M * N * sizeof(float));
    uint16_t *Ah = (uint16_t *)xmalloc((size_t)M * K * sizeof(uint16_t));
    uint16_t *Bh = (uint16_t *)xmalloc((size_t)K * N * sizeof(uint16_t));
    CUdeviceptr dA = dev_floats(A, M * K), dB = dev_floats(B, K * N);
    CUdeviceptr dbias = dev_floats(bias, N);
    CUdeviceptr dC = dev_alloc((size_t)M * N * sizeof(float));
    void *p[] = { &dA, &dB, &dbias, &dC, &M, &N, &K };
    double flops = 2.0 * M * N * K, cpu_ms, ms;
    char problem[32];
    float *got;

    snprintf(problem, sizeof(problem), "%dx%dx%d", M, N, K);
    TIME_LOOP(cpu_ms, cpu_reps, budget_ms / 2, cpu_gemm(A, B, bias, ref, M, N, K));

    struct launch naive = { f_gemm, blocks_for(M * N, 256), 1, 256, 1, p, 0 };
    ms = time_launch(&naive, &reps);
    got = download(dC, M * N);
    report("gemm", problem, &naive, reps, ms, cpu_ms, flops, "FLOP",
           max_err(got, ref, M * N), 1e-4);
    free(got);

    CHECK(kuMemsetD32(dC, 0, (size_t)M * N));
    int rb_ok = (M % 64 == 0) && (N % 64 == 0) && (K % 16 == 0);
    int rb2_ok = (M % 128 == 0) && (N % 128 == 0) && (K % 16 == 0);
    struct launch tiled = rb2_ok
        ? (struct launch){ f_tiled, (unsigned)(N / 128), (unsigned)(M / 128), 256, 1, p, 0 }
        : rb_ok
        ? (struct launch){ f_tiled, (unsigned)(N / 64), (unsigned)(M / 64), 64, 1, p, 0 }
        : (struct launch){ f_tiled, blocks_for(N, 16), blocks_for(M, 16), 16, 16, p, 0 };
    ms = time_launch(&tiled, &reps);
    got = download(dC, M * N);
    if (max_err(got, ref, M * N) > 1e-4)
        dump_bad("tiled", got, ref, M * N, N, 1e-4);
    report("tiled_gemm", problem, &tiled, reps, ms, cpu_ms, flops, "FLOP",
           max_err(got, ref, M * N), 1e-4);
    free(got);

    /* fp16 inputs: the reference consumes the same rounded values */
    for (int i = 0; i < M * K; i++) {
        Ah[i] = f2h(A[i]);
        A[i] = h2f(Ah[i]);
    }
    for (int i = 0; i < K * N; i++) {
        Bh[i] = f2h(B[i]);
        B[i] = h2f(Bh[i]);
    }
    cpu_gemm(A, B, bias, ref, M, N, K);
    CUdeviceptr dAh = dev_alloc((size_t)M * K * sizeof(uint16_t));
    CUdeviceptr dBh = dev_alloc((size_t)K * N * sizeof(uint16_t));
    CHECK(kuMemcpyHtoD(dAh, Ah, (size_t)M * K * sizeof(uint16_t)));
    CHECK(kuMemcpyHtoD(dBh, Bh, (size_t)K * N * sizeof(uint16_t)));
    CHECK(kuMemsetD32(dC, 0, (size_t)M * N));
    void *ph[] = { &dAh, &dBh, &dbias, &dC, &M, &N, &K };
    int wm_ok = (M % 64 == 0) && (N % 64 == 0) && (K % 32 == 0);
    int wm2_ok = (M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0);
    struct launch wmma = wm2_ok
        ? (struct launch){ f_wmma, (unsigned)(N / 128), (unsigned)(M / 128), 256, 1, ph, 0 }
        : wm_ok
        ? (struct launch){ f_wmma, (unsigned)(N / 64), (unsigned)(M / 64), 128, 1, ph, 0 }
        : (struct launch){ f_wmma, (unsigned)(N / 16), (unsigned)(M / 16), 32, 1, ph, 0 };
    unsigned wdyn = wm2_ok ? 36864 : wm_ok ? 37888 : 0;
    if (wdyn)
        CHECK(kuFuncSetAttribute(f_wmma,
              KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)wdyn));
    wmma.smem = wdyn;
    ms = time_launch(&wmma, &reps);
    got = download(dC, M * N);
    if (max_err(got, ref, M * N) > 1e-4)
        dump_bad("wmma", got, ref, M * N, N, 1e-4);
    report("wmma_gemm (fp16)", problem, &wmma, reps, ms, cpu_ms, flops, "FLOP",
           max_err(got, ref, M * N), 1e-4);
    free(got);

    CHECK(kuMemFree(dA)); CHECK(kuMemFree(dB)); CHECK(kuMemFree(dbias));
    CHECK(kuMemFree(dC)); CHECK(kuMemFree(dAh)); CHECK(kuMemFree(dBh));
    free(A); free(B); free(bias); free(ref); free(Ah); free(Bh);
}

static void bench_gemv(CUfunction f)
{
    int N = sz.gemv_n, K = sz.gemv_k, reps, cpu_reps;
    float *W = rand_floats(N * K, 0.2f, 0.0f), *x = rand_floats(K, 1.0f, 0.0f);
    float *bias = rand_floats(N, 0.1f, 0.0f);
    float *ref = (float *)xmalloc((size_t)N * sizeof(float));
    CUdeviceptr dW = dev_floats(W, N * K), dx = dev_floats(x, K);
    CUdeviceptr dbias = dev_floats(bias, N);
    CUdeviceptr dy = dev_alloc((size_t)N * sizeof(float));
    void *p[] = { &dW, &dx, &dbias, &dy, &N, &K };
    struct launch l = { f, blocks_for(N, 8), 1, 256, 1, p, 0 }; /* warp-per-row: fill all SM warp slots */
    char problem[32];
    double cpu_ms;

    double ms = time_launch(&l, &reps);
    float *got = download(dy, N);
    TIME_LOOP(cpu_ms, cpu_reps, budget_ms / 2, cpu_gemv(W, x, bias, ref, N, K));
    snprintf(problem, sizeof(problem), "%dx%d", N, K);
    report("gemv", problem, &l, reps, ms, cpu_ms, 2.0 * N * K, "FLOP",
           max_err(got, ref, N), 1e-4);

    CHECK(kuMemFree(dW)); CHECK(kuMemFree(dx)); CHECK(kuMemFree(dbias));
    CHECK(kuMemFree(dy));
    free(W); free(x); free(bias); free(ref); free(got);
}

/* Row-wise operators, one thread per row: layernorm, rmsnorm, softmax. */
static void bench_rows(CUfunction f_ln, CUfunction f_rms, CUfunction f_sm)
{
    int rows = sz.rows, cols = sz.cols, n = rows * cols, reps, cpu_reps;
    float eps = EPS;
    float *x = rand_floats(n, 4.0f, 0.0f);
    float *g = rand_floats(cols, 0.2f, 1.0f), *b = rand_floats(cols, 0.1f, 0.0f);
    float *ref = (float *)xmalloc((size_t)n * sizeof(float));
    CUdeviceptr dx = dev_floats(x, n), dg = dev_floats(g, cols);
    CUdeviceptr db = dev_floats(b, cols);
    CUdeviceptr dy = dev_alloc((size_t)n * sizeof(float));
    unsigned grid = (unsigned)rows; /* block-per-row norm/softmax */
    char problem[32];
    double cpu_ms, ms;
    float *got;

    snprintf(problem, sizeof(problem), "%dx%d", rows, cols);

    void *pl[] = { &dx, &dg, &db, &dy, &rows, &cols, &eps };
    struct launch ln = { f_ln, grid, 1, 64, 1, pl, 0 };
    ms = time_launch(&ln, &reps);
    got = download(dy, n);
    TIME_LOOP(cpu_ms, cpu_reps, budget_ms / 2, cpu_layernorm(x, g, b, ref, rows, cols));
    report("layernorm", problem, &ln, reps, ms, cpu_ms, (double)n, "elem",
           max_err(got, ref, n), 1e-4);
    free(got);

    void *pr[] = { &dx, &dg, &dy, &rows, &cols, &eps };
    struct launch rms = { f_rms, grid, 1, 64, 1, pr, 0 };
    ms = time_launch(&rms, &reps);
    got = download(dy, n);
    TIME_LOOP(cpu_ms, cpu_reps, budget_ms / 2, cpu_rmsnorm(x, g, ref, rows, cols));
    report("rmsnorm", problem, &rms, reps, ms, cpu_ms, (double)n, "elem",
           max_err(got, ref, n), 1e-4);
    free(got);

    void *ps[] = { &dx, &dy, &rows, &cols };
    struct launch sm = { f_sm, grid, 1, 64, 1, ps, 0 };
    ms = time_launch(&sm, &reps);
    got = download(dy, n);
    TIME_LOOP(cpu_ms, cpu_reps, budget_ms / 2, cpu_softmax(x, ref, rows, cols));
    report("softmax", problem, &sm, reps, ms, cpu_ms, (double)n, "elem",
           max_err(got, ref, n), 1e-5);
    free(got);

    CHECK(kuMemFree(dx)); CHECK(kuMemFree(dg)); CHECK(kuMemFree(db));
    CHECK(kuMemFree(dy));
    free(x); free(g); free(b); free(ref);
}

static void bench_rope(CUfunction f)
{
    int heads = sz.heads, cols = sz.hd, rows = sz.tokens * heads;
    int n = rows * cols, pos0 = 0, reps, cpu_reps;
    float base = 10000.0f;
    float *x = rand_floats(n, 1.0f, 0.0f);
    float *ref = (float *)xmalloc((size_t)n * sizeof(float));
    CUdeviceptr dx = dev_floats(x, n);
    void *p[] = { &dx, &rows, &cols, &heads, &pos0, &base };
    struct launch l = { f, blocks_for(n / 2, 256), 1, 256, 1, p, 0 };
    char problem[32];
    double cpu_ms;

    double ms = time_launch(&l, &reps);
    CHECK(kuMemcpyHtoD(dx, x, (size_t)n * sizeof(float))); /* in-place kernel */
    launch_sync(&l);
    float *got = download(dx, n);
    TIME_LOOP(cpu_ms, cpu_reps, budget_ms / 2,
              cpu_rope(x, ref, rows, cols, heads, pos0, base));
    if (max_err(got, ref, n) > 1e-4)
        dump_bad("rope", got, ref, n, cols, 1e-4);
    snprintf(problem, sizeof(problem), "%dx%dx%d", sz.tokens, heads, cols);
    report("rope", problem, &l, reps, ms, cpu_ms, (double)n, "elem",
           max_err(got, ref, n), 1e-4);

    CHECK(kuMemFree(dx));
    free(x); free(ref); free(got);
}

static void bench_attention(CUfunction f)
{
    int heads = sz.att_heads, hd = sz.att_hd, plen = sz.att_len, maxpos = plen;
    int kv = plen * heads * hd, reps, cpu_reps;
    float scale = 1.0f / sqrtf((float)hd);
    float *q = rand_floats(heads * hd, 1.0f, 0.0f);
    float *kc = rand_floats(kv, 1.0f, 0.0f), *vc = rand_floats(kv, 1.0f, 0.0f);
    float *ref = (float *)xmalloc((size_t)heads * hd * sizeof(float));
    float *scores = (float *)xmalloc((size_t)plen * sizeof(float));
    CUdeviceptr dq = dev_floats(q, heads * hd);
    CUdeviceptr dK = dev_floats(kc, kv), dV = dev_floats(vc, kv);
    CUdeviceptr dout = dev_alloc((size_t)heads * hd * sizeof(float));
    void *p[] = { &dq, &dK, &dV, &dout, &heads, &hd, &plen, &maxpos, &scale };
    int par = (plen <= 1024) && (hd <= 64) && (256 % hd == 0);
    struct launch l = par
        ? (struct launch){ f, (unsigned)heads, 1, 256, 1, p, 0 }
        : (struct launch){ f, 1, 1, (unsigned)heads, 1, p, 0 };
    char problem[32];
    double cpu_ms;

    double ms = time_launch(&l, &reps);
    float *got = download(dout, heads * hd);
    TIME_LOOP(cpu_ms, cpu_reps, budget_ms / 2,
              cpu_attention(q, kc, vc, ref, scores, heads, hd, plen, scale));
    snprintf(problem, sizeof(problem), "%dh x%d x%dpos", heads, hd, plen);
    /* work = cached K/V elements attended over per launch */
    report("attention_decode", problem, &l, reps, ms, cpu_ms, 2.0 * kv, "elem",
           max_err(got, ref, heads * hd), 1e-4);

    CHECK(kuMemFree(dq)); CHECK(kuMemFree(dK)); CHECK(kuMemFree(dV));
    CHECK(kuMemFree(dout));
    free(q); free(kc); free(vc); free(ref); free(scores); free(got);
}

/* ---------------- main ---------------- */

static int has_suffix(const char *s, const char *suffix)
{
    size_t n = strlen(s), m = strlen(suffix);
    return n > m && strcmp(s + n - m, suffix) == 0;
}

static CUresult load_module(CUmodule *mod, const char *arg, char *path, size_t len)
{
    if (has_suffix(arg, ".cubin") || has_suffix(arg, ".fatbin"))
        snprintf(path, len, "%s", arg);
    else
        snprintf(path, len, "%s/ops.cubin", arg);
    return kuModuleLoad(mod, path);
}

static void usage(void)
{
    printf("usage: kudabench [-q] [-t ms] [cubin-dir | image.cubin | image.fatbin]\n"
           "  -q     quick: small problems, one launch per measurement\n"
           "  -t ms  time budget per measurement (default 100)\n");
}

int main(int argc, char **argv)
{
    const char *arg = NULL;
    int quick = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-q") == 0) {
            quick = 1;
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            budget_ms = atof(argv[++i]);
            if (budget_ms < 0.0)
                budget_ms = 0.0;
        } else if (argv[i][0] == '-' || arg) {
            usage();
            return 2;
        } else {
            arg = argv[i];
        }
    }
    sz = quick ? sizes_quick : sizes_full;
    if (quick)
        budget_ms = 0.0;

    CHECK(kuInit(0));
    int ndev = 0;
    CHECK(kuDeviceGetCount(&ndev));
    if (ndev == 0) {
        printf("kudabench: no KUDA device\n");
        return 1;
    }
    CUdevice dev;
    CHECK(kuDeviceGet(&dev, 0));
    char name[128];
    CHECK(kuDeviceGetName(name, sizeof(name), dev));
    int major = 0, minor = 0, sms = 0;
    size_t total = 0;
    CHECK(kuDeviceComputeCapability(&major, &minor, dev));
    CHECK(kuDeviceGetAttribute(&sms, KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CHECK(kuDeviceTotalMem(&total, dev));

    CUcontext ctx;
    CHECK(kuCtxCreate(&ctx, 0, dev));
    CHECK(kuStreamCreate(&stream, KU_STREAM_DEFAULT));
    CHECK(kuEventCreate(&ev0, KU_EVENT_DEFAULT));
    CHECK(kuEventCreate(&ev1, KU_EVENT_DEFAULT));

    CUmodule mod;
    char path[256];
    CUresult r = load_module(&mod, arg ? arg : "cubin", path, sizeof(path));
    if (r == KUDA_ERROR_FILE_NOT_FOUND && !arg)
        r = load_module(&mod, "/lib/cubin", path, sizeof(path));
    if (r != KUDA_SUCCESS) {
        const char *s = NULL;
        kuGetErrorString(r, &s);
        printf("kudabench: cannot load %s: %s\n", path, s ? s : "?");
        return 1;
    }

    static const char *const names[] = {
        "vec_add", "vec_mul", "gelu", "silu", "gemm", "tiled_gemm", "wmma_gemm",
        "gemv", "layernorm", "rmsnorm", "softmax", "rope", "attention_decode",
    };
    enum { ADD, MUL, GELU, SILU, GEMM, TILED, WMMA, GEMV, LN, RMS, SM, ROPE, ATT,
           NFUNC };
    CUfunction f[NFUNC];
    for (int i = 0; i < NFUNC; i++)
        CHECK(kuModuleGetFunction(&f[i], mod, names[i]));

    printf("kudabench: %s (sm_%d%d, %d SMs, %lu MB)\n", name, major, minor, sms,
           (unsigned long)(total >> 20));
    printf("module: %s, %s mode, %.0f ms budget per measurement\n", path,
           quick ? "quick" : "full", budget_ms);
    printf("cpu = single-thread C baseline on this CPU; check = max abs error "
           "against it\n");

    double t0 = now_ms();
    bench_transfers();
    kernel_header();
    bench_launch_overhead(f[ADD]);
    bench_binary("vec_add", f[ADD], 0);
    bench_binary("vec_mul", f[MUL], 1);
    bench_unary("gelu", f[GELU], 0);
    bench_unary("silu", f[SILU], 1);
    bench_gemm(f[GEMM], f[TILED], f[WMMA]);
    bench_gemv(f[GEMV]);
    bench_rows(f[LN], f[RMS], f[SM]);
    bench_rope(f[ROPE]);
    bench_attention(f[ATT]);
    double elapsed = now_ms() - t0;

    size_t free_b = 0, total_b = 0;
    CHECK(kuMemGetInfo(&free_b, &total_b));
    int leaked = free_b != total_b;

    CHECK(kuEventDestroy(ev0));
    CHECK(kuEventDestroy(ev1));
    CHECK(kuModuleUnload(mod));
    CHECK(kuStreamDestroy(stream));
    CHECK(kuCtxDestroy(ctx));

    if (leaked)
        printf("kudabench: device memory not fully released\n");
    printf("\nkudabench: %s: %d measurements, %d failed verification, %.1f s\n",
           nbad || leaked ? "FAIL" : "PASS", nbench, nbad, elapsed / 1e3);
    return nbad || leaked ? 1 : 0;
}
