/*
 * test_xkernels.c - CPU-sim test of the EXPERIMENTAL kernel module ops_x
 * (kuda/experimental/ops/x_*.cu through the descriptor sim_xkernels.c).
 *
 * The program owns its context and stream (kuCtxCreate / kuCtxDestroy; never
 * run it inside a process that also loads an engine).  It checks:
 *   - the stable module image kuda/cubin/ops.cubin (path from argv[1]) and
 *     the descriptor module ops_x coexist in ONE context, interleaved
 *     launches work, kernel names do not leak between the modules, ops_x can
 *     be unloaded (stale handles refused, stable module unaffected) and
 *     reloaded;
 *   - descriptor sanity: the kernel set, nparams and param_size[] of DESIGN
 *     3.4, every size in {4,8}, kuda limits (<= 64 kernels, <= 32 params);
 *   - every x_ kernel against a straightforward double-precision host
 *     reference with fp32 error bounds, on shapes that are not multiples of
 *     256, size-1 dimensions, k = 1 and k > 1, off != 0 with ids below /
 *     inside / above the chunk window, -inf entries, all -inf rows, multi-
 *     chunk LSE == single-shot LSE, no-op launches (zero dims) and guard
 *     zones behind every output (threads past the end must not write).
 *
 * Only ku* calls of DESIGN C6 are used, plus kuModuleLoadData (sim only) and
 * kuCtxCreate / kuCtxDestroy.  Output: one line per check ("ok" / "FAIL")
 * and a final "xkernels: N passed, M failed"; exit status 1 on any failure,
 * 2 on usage errors.
 *
 * Build and run (POSIX sh; scratch output dir; the image-loading glue is
 * kuda/backends/sim_host/sim_image_host.c, DESIGN 1.2):
 *
 *   P=/path/to/ewokos/projects; K=$P/kuda; X=$K/experimental/ops
 *   OUT=$P/llm/build/x_test; mkdir -p "$OUT"
 *   KSRC=$(ls "$K"/libs/kuda/src/[a-z]*.c |
 *          grep -v -e '/backend_ga10b\.c$' -e '/backend_orin\.c$' -e '/ga10b\.c$')
 *   cc -std=gnu99 -Wall -Wextra -O2 -DKUDA_SIM \
 *      -I"$K/include" -I"$K/libs/kuda/src" -I"$K/libs/kuda/ops" -I"$X" \
 *      -x c "$K"/libs/kuda/ops/[a-z]*.cu "$X"/x_*.cu -x none \
 *      $KSRC "$K"/libs/kuda/ops/sim_kernels.c "$K"/libs/kuda/ops/sim_perf.c \
 *      "$K"/backends/sim_host/sim_image_host.c "$X"/sim_xkernels.c \
 *      "$X"/tests/test_xkernels.c \
 *      -lm -lpthread -o "$OUT/test_xkernels"
 *   "$OUT/test_xkernels" "$K/cubin/ops.cubin"
 *
 * The test needs the host glue only for the stable image module; ops_x
 * itself is always a descriptor module on the sim.  Add
 * -fsanitize=address,undefined -fno-omit-frame-pointer -g (gcc) to check
 * memory / UB / leaks: the test frees everything it allocates.
 */
#include <kuda.h>
#include <kuda_sim.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xkernels.h"
#include "x_attn_ref.h"

#define NAN_BITS  0x7fc00000u  /* quiet NaN sentinel */
#define NINF_BITS 0xff800000u  /* -inf */
#define GUARD     67           /* sentinel floats behind every output */
#define EPS32     ((double)FLT_EPSILON)

static int g_pass, g_fail;
static CUstream g_st;
static CUmodule g_mx;      /* ops_x descriptor module */

/* ------------------------------------------------------------------ util */

static void report(int ok, const char *fmt, ...)
{
    va_list ap;
    printf(ok ? "ok    " : "FAIL  ");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
    if (ok)
        g_pass++;
    else
        g_fail++;
}

static void summary_exit(void)
{
    printf("xkernels: %d passed, %d failed\n", g_pass, g_fail);
    exit(g_fail ? 1 : 0);
}

static void ck(CUresult r, const char *what, int line)
{
    if (r == KUDA_SUCCESS)
        return;
    const char *s = NULL;
    if (kuGetErrorString(r, &s) != KUDA_SUCCESS || !s)
        s = "?";
    printf("FAIL  %s -> %d (%s) at line %d\n", what, (int)r, s, line);
    g_fail++;
    summary_exit();
}
#define CK(call) ck((call), #call, __LINE__)

static void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) {
        printf("FAIL  out of host memory (%zu bytes)\n", n);
        g_fail++;
        summary_exit();
    }
    return p;
}

/* xorshift64*: deterministic data independent of libc rand() */
static uint64_t g_rs = 0x9e3779b97f4a7c15ull;
static double urand(void)
{
    g_rs ^= g_rs >> 12;
    g_rs ^= g_rs << 25;
    g_rs ^= g_rs >> 27;
    return (double)((g_rs * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
}
static float frand(float lo, float hi) { return lo + (float)urand() * (hi - lo); }
static int irand(int n) { return (int)(urand() * n); }

static uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static float bitsf(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* -------------------------------------------------------- device helpers */

#define MAX_BUFS 64
static CUdeviceptr g_bufs[MAX_BUFS];
static int g_nbufs;

static CUdeviceptr dalloc(size_t bytes)
{
    CUdeviceptr d;
    if (g_nbufs == MAX_BUFS) {
        printf("FAIL  test bug: too many device buffers\n");
        g_fail++;
        summary_exit();
    }
    CK(kuMemAlloc(&d, bytes ? bytes : 4));
    g_bufs[g_nbufs++] = d;
    return d;
}

static void dfree_all(void)
{
    CK(kuStreamSynchronize(g_st));
    while (g_nbufs > 0)
        CK(kuMemFree(g_bufs[--g_nbufs]));
}

static CUdeviceptr dup_h(const void *h, size_t bytes)
{
    CUdeviceptr d = dalloc(bytes);
    if (bytes)
        CK(kuMemcpyHtoD(d, h, bytes));
    return d;
}

/* n floats of data followed by GUARD NaN sentinels */
static CUdeviceptr dup_guarded(const float *h, size_t n)
{
    CUdeviceptr d = dalloc((n + GUARD) * 4);
    CK(kuMemsetD32(d, NAN_BITS, n + GUARD));
    if (n)
        CK(kuMemcpyHtoD(d, h, n * 4));
    return d;
}

static void down(void *h, CUdeviceptr d, size_t bytes)
{
    CK(kuStreamSynchronize(g_st));
    CK(kuMemcpyDtoH(h, d, bytes));
}

/* read n floats + guard; returns 1 when every guard float is still NaN_BITS */
static int down_guarded(float *h, CUdeviceptr d, size_t n)
{
    float *t = (float *)xmalloc((n + GUARD) * 4);
    down(t, d, (n + GUARD) * 4);
    memcpy(h, t, n * 4);
    int ok = 1;
    for (size_t i = 0; i < GUARD; i++)
        ok &= fbits(t[n + i]) == NAN_BITS;
    free(t);
    return ok;
}

static CUfunction xfn(const char *name)
{
    CUfunction f;
    CK(kuModuleGetFunction(&f, g_mx, name));
    return f;
}

/* 1-D launch, block 256; threads computed in 64 bits; a launch with no work
 * still runs one block so the kernels' own bounds checks are exercised. */
static CUresult launch(CUfunction f, long long threads, void **params)
{
    long long blocks = threads > 0 ? (threads + 255) / 256 : 1;
    if (blocks > 0x7fffffffLL)
        return KUDA_ERROR_INVALID_VALUE;
    return kuLaunchKernel(f, (unsigned)blocks, 1, 1, 256, 1, 1, 0, g_st,
                          params, NULL);
}

static long long count2(int a, int b)
{
    return (a > 0 && b > 0) ? (long long)a * b : 0;
}

/* Typed launch wrappers: every params[] element points at an object of
 * exactly the parameter's type (CUdeviceptr for pointers, int for int). */
static void k_gemm(const char *name, CUdeviceptr A, CUdeviceptr B,
                   CUdeviceptr C, int M, int N, int K)
{
    void *p[] = { &A, &B, &C, &M, &N, &K };
    CK(launch(xfn(name), count2(M, N), p));
}

static void k_lse(CUdeviceptr Z, int rows, int cols, CUdeviceptr mx,
                  CUdeviceptr s)
{
    void *p[] = { &Z, &rows, &cols, &mx, &s };
    CK(launch(xfn("x_lse_acc"), count2(rows, 1), p));
}

static void k_gather(CUdeviceptr Z, int rows, int cols, CUdeviceptr idx,
                     int k, int off, CUdeviceptr out)
{
    void *p[] = { &Z, &rows, &cols, &idx, &k, &off, &out };
    CK(launch(xfn("x_gather"), count2(rows, k), p));
}

static void k_softmax(CUdeviceptr Z, int rows, int cols, CUdeviceptr lse,
                      CUdeviceptr coef)
{
    void *p[] = { &Z, &rows, &cols, &lse, &coef };
    CK(launch(xfn("x_softmax_scale"), count2(rows, cols), p));
}

static void k_scatter(const char *name, CUdeviceptr Z, int rows, int cols,
                      CUdeviceptr idx, int k, int off, CUdeviceptr val)
{
    void *p[] = { &Z, &rows, &cols, &idx, &k, &off, &val };
    CK(launch(xfn(name), count2(rows, 1), p));
}

/* --------------------------------------------------- descriptor sanity */

struct expect_kernel {
    const char *name;
    unsigned nparams;
    unsigned short size[16];
};

static const struct expect_kernel g_expect[] = {   /* DESIGN 3.4 */
    { "x_gemm_nt",       6, { 8, 8, 8, 4, 4, 4 } },
    { "x_gemm_nn_acc",   6, { 8, 8, 8, 4, 4, 4 } },
    { "x_gemm_tn",       6, { 8, 8, 8, 4, 4, 4 } },
    { "x_lse_acc",       5, { 8, 4, 4, 8, 8 } },
    { "x_gather",        7, { 8, 4, 4, 8, 4, 4, 8 } },
    { "x_softmax_scale", 5, { 8, 4, 4, 8, 8 } },
    { "x_scatter_add",   7, { 8, 4, 4, 8, 4, 4, 8 } },
    { "x_scatter_set",   7, { 8, 4, 4, 8, 4, 4, 8 } },
    { "x_attn_split",   13, { 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 8, 4, 8 } },
    { "x_q4k_mv",       15, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4, 4, 4, 8, 4 } },
    { "x_q6k_mv",       15, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4, 4, 4, 8, 4 } },
    { "x_argmax",        4, { 8, 4, 8, 8 } },
    { "x_gemm_nt_tile",  6, { 8, 8, 8, 4, 4, 4 } },
    { "x_gemm_nn_acc_tile", 6, { 8, 8, 8, 4, 4, 4 } },
    { "x_gemm_tn_tile",  6, { 8, 8, 8, 4, 4, 4 } },
    { "x_xquant",        4, { 8, 8, 4, 4 } },
    { "x_q4k_gemm",      8, { 8, 8, 8, 8, 4, 4, 4, 4 } },
    { "x_q6k_gemm",      8, { 8, 8, 8, 8, 4, 4, 4, 4 } },
    { "x_ce_p1_tile",   10, { 8, 8, 8, 4, 4, 4, 8, 4, 8, 8 } },
    { "x_lse_fold",      6, { 8, 4, 4, 8, 8, 8 } },
};
#define NEXPECT ((int)(sizeof(g_expect) / sizeof(g_expect[0])))

static void test_descriptor(void)
{
    const struct kuda_sim_module *m = &kuda_sim_module_ops_x;
    report(m->magic == KUDA_SIM_MODULE_MAGIC, "descriptor: magic");
    /* A count mismatch is what a contributor hits first after adding a
     * kernel: say on the FAIL line itself (the test runner shows only those)
     * which table to extend. */
    report((int)m->nkernels == NEXPECT && m->nkernels <= 64,
           "descriptor: %u kernels (expected %d, kuda limit 64)%s",
           m->nkernels, NEXPECT,
           (int)m->nkernels == NEXPECT ? "" :
           "；新增或移除核心時，要在 kuda/experimental/ops/tests/test_xkernels.c"
           " 的 g_expect[] 加上或刪掉那一列（名稱、參數個數、各參數大小）");
    for (unsigned i = 0; i < m->nkernels; i++) {
        const struct kuda_sim_kernel *k = &m->kernels[i];
        int sizes_ok = k->nparams <= KUDA_SIM_MAX_PARAMS && k->invoke;
        for (unsigned p = 0; p < k->nparams && p < KUDA_SIM_MAX_PARAMS; p++)
            sizes_ok &= k->param_size[p] == 4 || k->param_size[p] == 8;
        for (unsigned p = k->nparams; p < KUDA_SIM_MAX_PARAMS; p++)
            sizes_ok &= k->param_size[p] == 0;
        report(sizes_ok, "descriptor: %s param sizes in {4,8}, nparams %u <= 32",
               k->name, k->nparams);
    }
    for (int e = 0; e < NEXPECT; e++) {
        const struct kuda_sim_kernel *k = NULL;
        for (unsigned i = 0; i < m->nkernels; i++)
            if (strcmp(m->kernels[i].name, g_expect[e].name) == 0)
                k = &m->kernels[i];
        int ok = k && k->nparams == g_expect[e].nparams && k->flags == 0;
        for (unsigned p = 0; ok && p < g_expect[e].nparams; p++)
            ok &= k->param_size[p] == g_expect[e].size[p];
        report(ok, "descriptor: %s matches DESIGN 3.4 (%u params)",
               g_expect[e].name, g_expect[e].nparams);
    }
    /* no x_ name collides with the stable descriptor (names must not leak) */
    int clash = 0;
    for (unsigned i = 0; i < m->nkernels; i++)
        for (unsigned j = 0; j < kuda_sim_module_ops.nkernels; j++)
            clash |= strcmp(m->kernels[i].name,
                            kuda_sim_module_ops.kernels[j].name) == 0;
    report(!clash, "descriptor: no ops_x name exists in the stable module");
}

/* ------------------------------------------------------------- gemms */

/* rigorous bound for a K-term fp32 dot product (+ one accumulation) */
static double dot_tol(int K, double absdot)
{
    return (K + 2) * EPS32 * absdot + 1e-30;
}

enum gemm_kind { G_NT, G_NN_ACC, G_TN };

/* [tiled][kind]: the untiled kernels and their _tile forms (x_gemm_tile.h) */
static const char *const g_gemm_names[2][3] = {
    { "x_gemm_nt", "x_gemm_nn_acc", "x_gemm_tn" },
    { "x_gemm_nt_tile", "x_gemm_nn_acc_tile", "x_gemm_tn_tile" },
};

static void test_gemm_shape(enum gemm_kind kind, int tiled, int M, int N, int K)
{
    const char *name = g_gemm_names[tiled][kind];
    size_t nA = (size_t)(M > 0 ? M : 0) * (size_t)(K > 0 ? K : 0);
    size_t nB = (size_t)(N > 0 ? N : 0) * (size_t)(K > 0 ? K : 0);
    size_t nC = (size_t)count2(M, N);
    float *A = (float *)xmalloc(nA * 4), *B = (float *)xmalloc(nB * 4);
    float *C0 = (float *)xmalloc(nC * 4), *C = (float *)xmalloc(nC * 4);
    for (size_t i = 0; i < nA; i++)
        A[i] = frand(-1, 1);
    for (size_t i = 0; i < nB; i++)
        B[i] = frand(-1, 1);
    for (size_t i = 0; i < nC; i++)
        C0[i] = kind == G_NN_ACC ? frand(-2, 2) : bitsf(NAN_BITS);
    CUdeviceptr dA = dup_h(A, nA * 4), dB = dup_h(B, nB * 4);
    CUdeviceptr dC = dup_guarded(C0, nC);

    int reps = kind == G_NN_ACC ? 2 : 1;  /* nn_acc: accumulate twice */
    for (int r = 0; r < reps; r++)
        k_gemm(name, dA, dB, dC, M, N, K);
    int guard_ok = down_guarded(C, dC, nC);

    double maxerr = 0, worst = 0;
    int ok = guard_ok;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0, sa = 0;
            for (int k = 0; k < K; k++) {
                double a, b;
                if (kind == G_NT) {
                    a = A[(size_t)m * K + k];
                    b = B[(size_t)n * K + k];
                } else if (kind == G_NN_ACC) {
                    a = A[(size_t)m * K + k];
                    b = B[(size_t)k * N + n];
                } else {
                    a = A[(size_t)k * M + m];
                    b = B[(size_t)k * N + n];
                }
                s += a * b;
                sa += fabs(a * b);
            }
            size_t i = (size_t)m * N + n;
            double want = s, tol;
            if (kind == G_NN_ACC) {
                want = (double)C0[i] + reps * s;
                tol = dot_tol(K, reps * sa + fabs((double)C0[i])) * reps;
            } else {
                tol = dot_tol(K, sa);
            }
            double err = fabs((double)C[i] - want);
            if (!(err <= tol))
                ok = 0;
            if (err > maxerr)
                maxerr = err;
            if (tol > 0 && err / tol > worst)
                worst = err / tol;
        }
    report(ok, "%s M=%d N=%d K=%d%s: max|err| %.2e (%.2f of fp32 bound), guard %s",
           name, M, N, K, kind == G_NN_ACC ? " (accumulated twice)" : "",
           maxerr, worst, guard_ok ? "intact" : "OVERWRITTEN");
    free(A);
    free(B);
    free(C0);
    free(C);
    dfree_all();
}

/* M or N <= 0: nothing may be written (C stays sentinel) */
static void test_gemm_noop(enum gemm_kind kind, int tiled)
{
    const char *const *names = g_gemm_names[tiled];
    float A[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    CUdeviceptr dA = dup_h(A, sizeof A), dB = dup_h(A, sizeof A);
    CUdeviceptr dC = dup_guarded(NULL, 0);
    float dummy;
    k_gemm(names[kind], dA, dB, dC, 0, 4, 2);
    k_gemm(names[kind], dA, dB, dC, 4, 0, 2);
    k_gemm(names[kind], dA, dB, dC, -2, -3, 2); /* product would be +6 */
    int ok = down_guarded(&dummy, dC, 0);
    report(ok, "%s M=0 / N=0 / M=N<0: no element written", names[kind]);
    dfree_all();
}

/* K = 0: nt/tn write zeros, nn_acc leaves C unchanged */
static void test_gemm_k0(enum gemm_kind kind, int tiled)
{
    const char *const *names = g_gemm_names[tiled];
    int M = 3, N = 5;
    float C0[15], C[15];
    for (int i = 0; i < 15; i++)
        C0[i] = (float)(i + 1);
    CUdeviceptr dA = dalloc(4), dB = dalloc(4), dC = dup_guarded(C0, 15);
    k_gemm(names[kind], dA, dB, dC, M, N, 0);
    int ok = down_guarded(C, dC, 15);
    for (int i = 0; i < 15; i++)
        ok &= C[i] == (kind == G_NN_ACC ? C0[i] : 0.0f);
    report(ok, "%s K=0: %s", names[kind],
           kind == G_NN_ACC ? "C unchanged" : "C = 0");
    dfree_all();
}

/* The _tile form under the geometry llmx_dev uses (one CTA of 256 per
 * tile) and under a 3-CTA grid (grid-stride) gives the untiled kernel's
 * result bit for bit in the sim (its twin is the same scalar loop); the
 * GPU body's own rule is checked in the emulator (test_x_gemm_tile_emu). */
static void test_gemm_tile_bits(enum gemm_kind kind, int M, int N, int K)
{
    static const int bm[3] = { 64, 32, 64 }, bn[3] = { 32, 32, 64 };
    size_t nA = (size_t)M * (size_t)K, nB = (size_t)N * (size_t)K;
    size_t nC = (size_t)count2(M, N);
    float *A = (float *)xmalloc(nA * 4), *B = (float *)xmalloc(nB * 4);
    float *C0 = (float *)xmalloc(nC * 4), *R = (float *)xmalloc(nC * 4);
    float *T = (float *)xmalloc(nC * 4);
    unsigned tiles = (unsigned)(((M + bm[kind] - 1) / bm[kind]) *
                                ((N + bn[kind] - 1) / bn[kind]));
    for (size_t i = 0; i < nA; i++)
        A[i] = frand(-1, 1);
    for (size_t i = 0; i < nB; i++)
        B[i] = frand(-1, 1);
    for (size_t i = 0; i < nC; i++)
        C0[i] = kind == G_NN_ACC ? frand(-2, 2) : bitsf(NAN_BITS);
    CUdeviceptr dA = dup_h(A, nA * 4), dB = dup_h(B, nB * 4);
    CUdeviceptr dR = dup_guarded(C0, nC);
    k_gemm(g_gemm_names[0][kind], dA, dB, dR, M, N, K);
    int ok = down_guarded(R, dR, nC);
    for (int g = 0; g < 2; g++) {
        unsigned grid = g == 0 ? tiles : 3u;
        CUdeviceptr dT = dup_guarded(C0, nC);
        void *p[] = { &dA, &dB, &dT, &M, &N, &K };
        CK(kuLaunchKernel(xfn(g_gemm_names[1][kind]), grid, 1, 1, 256, 1, 1, 0, g_st, p,
                          NULL));
        int gok = down_guarded(T, dT, nC);
        report(gok && ok && memcmp(T, R, nC * 4) == 0,
               "%s M=%d N=%d K=%d, grid %u: bit-identical to %s in the sim", g_gemm_names[1][kind],
               M, N, K, grid, g_gemm_names[0][kind]);
    }
    free(A);
    free(B);
    free(C0);
    free(R);
    free(T);
    dfree_all();
}

static void test_gemms(void)
{
    static const int shapes[][3] = {
        { 37, 301, 19 }, { 1, 1, 1 }, { 1, 257, 1 }, { 300, 1, 7 },
        { 3, 85, 64 }, { 13, 20, 1 }, { 2, 129, 300 },
    };
    for (int tiled = 0; tiled < 2; tiled++)
        for (int kind = G_NT; kind <= G_TN; kind++) {
            for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
                test_gemm_shape((enum gemm_kind)kind, tiled, shapes[s][0],
                                shapes[s][1], shapes[s][2]);
            test_gemm_noop((enum gemm_kind)kind, tiled);
            test_gemm_k0((enum gemm_kind)kind, tiled);
        }
    for (int kind = G_NT; kind <= G_TN; kind++)
        for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
            test_gemm_tile_bits((enum gemm_kind)kind, shapes[s][0], shapes[s][1],
                                shapes[s][2]);
}

/* ------------------------------------------------------------ x_lse_acc */

/* double LSE of n floats, -inf entries skipped; -inf for an empty row */
static double ref_lse(const float *z, int n)
{
    double m = -INFINITY, s = 0;
    for (int i = 0; i < n; i++)
        if (z[i] > m)
            m = z[i];
    if (m == -INFINITY)
        return -INFINITY;
    for (int i = 0; i < n; i++)
        s += exp((double)z[i] - m);
    return m + log(s);
}

static double state_lse(float m, float s)
{
    return s > 0 ? (double)m + log((double)s) : -INFINITY;
}

/* ------------------------------------------- x_ce_p1_tile + x_lse_fold */

/* n NaN floats followed by GUARD NaN sentinels */
static CUdeviceptr dnan_guarded(size_t n)
{
    CUdeviceptr d = dalloc((n + GUARD) * 4);
    CK(kuMemsetD32(d, NAN_BITS, n + GUARD));
    return d;
}

/*
 * Fused CE pass 1 over V columns in chunks of ch: per chunk x_ce_p1_tile
 * (logits into Zst + M*v0 when store, partial table, target gather) and
 * x_lse_fold into (mx, s, fin).  Checks against double: the LSE of every
 * row (fp32 rounding only), zy = the x_gemm_nt logit of the target (bit for
 * bit), the stored logits = x_gemm_nt's chunk (bit for bit), fin = +0 for
 * finite rows and NaN for the rows that hold a non-finite logit, guards
 * behind every output intact.  bad_row >= 0 puts +inf into one H element of
 * that row.
 */
static void test_ce_p1_shape(int M, int V, int K, int ch, int bad_row)
{
    size_t nH = (size_t)M * K, nW = (size_t)V * K;
    float *H = (float *)xmalloc(nH * 4), *W = (float *)xmalloc(nW * 4);
    int *y = (int *)xmalloc((size_t)M * sizeof(int));
    float *Zr = (float *)xmalloc((size_t)M * V * 4), *Zs = (float *)xmalloc((size_t)M * V * 4);
    float *hm = (float *)xmalloc((size_t)M * 4), *hs = (float *)xmalloc((size_t)M * 4);
    float *hf = (float *)xmalloc((size_t)M * 4), *hz = (float *)xmalloc((size_t)M * 4);
    int C = ch < V ? ch : V, T = (C + 31) / 32;
    for (size_t i = 0; i < nH; i++)
        H[i] = frand(-1, 1);
    for (size_t i = 0; i < nW; i++)
        W[i] = frand(-1, 1);
    if (bad_row >= 0)
        H[(size_t)bad_row * K + (size_t)irand(K)] = INFINITY;
    for (int m = 0; m < M; m++)
        y[m] = irand(V);
    CUdeviceptr dH = dup_h(H, nH * 4), dW = dup_h(W, nW * 4);
    CUdeviceptr dy = dup_h(y, (size_t)M * sizeof(int));
    CUdeviceptr dZr = dnan_guarded((size_t)M * V), dZs = dnan_guarded((size_t)M * V);
    CUdeviceptr dP = dnan_guarded((size_t)3 * M * T);
    CUdeviceptr dmx = dnan_guarded((size_t)M), ds = dnan_guarded((size_t)M);
    CUdeviceptr dfin = dnan_guarded((size_t)M), dzy = dnan_guarded((size_t)M);
    CUfunction ft = xfn("x_ce_p1_tile"), ff = xfn("x_lse_fold");
    CK(kuMemsetD32(dmx, NINF_BITS, (size_t)M));
    CK(kuMemsetD32(ds, 0, (size_t)M));
    CK(kuMemsetD32(dfin, 0, (size_t)M));
    for (int v0 = 0; v0 < V; v0 += C) {
        int c = V - v0 < C ? V - v0 : C, Tc = (c + 31) / 32;
        unsigned tiles = (unsigned)(((M + 63) / 64) * Tc);
        CUdeviceptr Wb = dW + (CUdeviceptr)((size_t)v0 * K * 4);
        CUdeviceptr Zc = dZs + (CUdeviceptr)((size_t)M * v0 * 4), Zg = dZr + (CUdeviceptr)((size_t)M * v0 * 4);
        void *pt[] = { &dH, &Wb, &Zc, &M, &c, &K, &dy, &v0, &dP, &dzy };
        void *pf[] = { &dP, &M, &Tc, &dmx, &ds, &dfin };
        CK(kuLaunchKernel(ft, tiles, 1, 1, 256, 1, 1, 0, g_st, pt, NULL));
        CK(kuLaunchKernel(ff, (unsigned)M, 1, 1, 256, 1, 1, 0, g_st, pf, NULL));
        k_gemm("x_gemm_nt", dH, Wb, Zg, M, c, K);
    }
    int guard_ok = down_guarded(Zr, dZr, (size_t)M * V) & down_guarded(Zs, dZs, (size_t)M * V);
    guard_ok &= down_guarded(hm, dmx, (size_t)M) & down_guarded(hs, ds, (size_t)M);
    guard_ok &= down_guarded(hf, dfin, (size_t)M) & down_guarded(hz, dzy, (size_t)M);
    {
        float *Pt = (float *)xmalloc((size_t)3 * M * T * 4);
        guard_ok &= down_guarded(Pt, dP, (size_t)3 * M * T);
        free(Pt);
    }
    int zbits = memcmp(Zr, Zs, (size_t)M * V * 4) == 0, zyok = 1, finok = 1, lseok = 1;
    double maxerr = 0;
    for (int m = 0; m < M; m++) {
        /* the chunk-major stored layout: chunk b holds M x c at M*v0 */
        int v0 = (y[m] / C) * C, c = V - v0 < C ? V - v0 : C;
        float want = Zr[(size_t)M * v0 + (size_t)m * c + (y[m] - v0)];
        zyok &= fbits(hz[m]) == fbits(want);
        if (m == bad_row) {
            finok &= isnan(hf[m]);
            continue;
        }
        finok &= fbits(hf[m]) == 0u;
        double mx = -INFINITY, sum = 0, e;
        for (int v = 0; v < V; v++) {
            double a = 0;
            for (int k = 0; k < K; k++)
                a += (double)H[(size_t)m * K + k] * (double)W[(size_t)v * K + k];
            if (a > mx)
                mx = a;
        }
        for (int v = 0; v < V; v++) {
            double a = 0;
            for (int k = 0; k < K; k++)
                a += (double)H[(size_t)m * K + k] * (double)W[(size_t)v * K + k];
            sum += exp(a - mx);
        }
        e = fabs(state_lse(hm[m], hs[m]) - (mx + log(sum)));
        if (e > maxerr)
            maxerr = e;
        lseok &= e <= 1e-5 * (1.0 + fabs(mx + log(sum)));
    }
    report(guard_ok && zbits && zyok && finok && lseok,
           "x_ce_p1_tile + x_lse_fold M=%d V=%d K=%d chunk=%d%s: LSE max|err| %.2e, stored "
           "logits %s x_gemm_nt, zy %s, fin flags %s, guards %s", M, V, K, ch,
           bad_row >= 0 ? " (one +inf in H)" : "", maxerr, zbits ? "==" : "!=",
           zyok ? "bit-identical" : "WRONG", finok ? "right" : "WRONG",
           guard_ok ? "intact" : "OVERWRITTEN");
    free(H);
    free(W);
    free(y);
    free(Zr);
    free(Zs);
    free(hm);
    free(hs);
    free(hf);
    free(hz);
    dfree_all();
}

static void test_ce_p1(void)
{
    static const int shapes[][5] = {   /* M, V, K, chunk, bad row */
        { 1, 1, 1, 1, -1 },   { 3, 33, 5, 7, -1 },    { 67, 300, 19, 64, -1 },
        { 64, 257, 16, 1000, -1 }, { 5, 100, 0, 37, -1 }, { 9, 77, 12, 40, 4 },
        { 130, 65, 3, 65, 129 },
    };
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
        test_ce_p1_shape(shapes[i][0], shapes[i][1], shapes[i][2], shapes[i][3], shapes[i][4]);
    {
        /* T = 0 and rows = 0 leave (mx, s, fin) untouched; block 128 too */
        float st[3] = { 1.5f, 2.0f, 0.0f }, back[3];
        CUdeviceptr d = dup_guarded(st, 3), P = dnan_guarded(3);
        CUdeviceptr mx = d, s = d + 4, fin = d + 8;
        int rows = 1, T0 = 0, rows0 = 0, T1 = 1;
        void *p0[] = { &P, &rows, &T0, &mx, &s, &fin };
        void *p1[] = { &P, &rows0, &T1, &mx, &s, &fin };
        void *p2[] = { &P, &rows, &T1, &mx, &s, &fin };
        CK(kuLaunchKernel(xfn("x_lse_fold"), 1, 1, 1, 256, 1, 1, 0, g_st, p0, NULL));
        CK(kuLaunchKernel(xfn("x_lse_fold"), 1, 1, 1, 256, 1, 1, 0, g_st, p1, NULL));
        int ok = down_guarded(back, d, 3) && memcmp(back, st, sizeof(st)) == 0;
        report(ok, "x_lse_fold T=0 / rows=0: state bit-identical");
        CK(kuMemsetD32(P, NINF_BITS, 1));
        CK(kuMemsetD32(P + 4, 0, 2));
        CK(kuLaunchKernel(xfn("x_lse_fold"), 1, 1, 1, 256, 1, 1, 0, g_st, p2, NULL));
        ok = down_guarded(back, d, 3) && memcmp(back, st, sizeof(st)) == 0;
        report(ok, "x_lse_fold a partial with max -inf: state bit-identical");
        dfree_all();
    }
}

/* Run x_lse_acc over Z (rows x V) in chunks of 'ch' columns; returns the
 * final (mx, s) in hm/hs. */
static void lse_chunked(const float *Z, int rows, int V, int ch,
                        float *hm, float *hs)
{
    CUdeviceptr dmx = dalloc((size_t)rows * 4), ds = dalloc((size_t)rows * 4);
    CUdeviceptr dZ = dalloc((size_t)rows * ch * 4);
    float *Zc = (float *)xmalloc((size_t)rows * ch * 4);
    CK(kuMemsetD32(dmx, NINF_BITS, (size_t)rows));
    CK(kuMemsetD32(ds, 0, (size_t)rows));
    for (int v0 = 0; v0 < V; v0 += ch) {
        int cols = V - v0 < ch ? V - v0 : ch;
        for (int r = 0; r < rows; r++)
            memcpy(Zc + (size_t)r * cols, Z + (size_t)r * V + v0,
                   (size_t)cols * 4);
        CK(kuStreamSynchronize(g_st)); /* Zc / dZ reused across chunks */
        CK(kuMemcpyHtoD(dZ, Zc, (size_t)rows * cols * 4));
        k_lse(dZ, rows, cols, dmx, ds);
    }
    down(hm, dmx, (size_t)rows * 4);
    down(hs, ds, (size_t)rows * 4);
    free(Zc);
    dfree_all();
}

static void test_lse(void)
{
    const int rows = 261, V = 700;
    float *Z = (float *)xmalloc((size_t)rows * V * 4);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < V; c++) {
            float *z = &Z[(size_t)r * V + c];
            switch (r % 6) {
            case 0: *z = frand(-8, 8); break;                       /* plain */
            case 1: *z = irand(4) == 0 ? -INFINITY : frand(-8, 8); break;
            case 2: *z = -INFINITY; break;                     /* all masked */
            case 3: *z = c < 300 ? -INFINITY : frand(-3, 3); break; /* masked head */
            case 4: *z = frand(85, 95); break;      /* exp would overflow fp32 */
            default: *z = c == V - 1 ? 40.0f : frand(-60, -50); break; /* max last */
            }
        }
    static const int chunks[] = { 700, 256, 1, 333, 699, 1000 };
    float *hm1 = (float *)xmalloc(rows * 4), *hs1 = (float *)xmalloc(rows * 4);
    float *hm = (float *)xmalloc(rows * 4), *hs = (float *)xmalloc(rows * 4);
    lse_chunked(Z, rows, V, V, hm1, hs1); /* single shot */
    for (size_t t = 0; t < sizeof(chunks) / sizeof(chunks[0]); t++) {
        int ch = chunks[t];
        lse_chunked(Z, rows, V, ch, hm, hs);
        double maxerr = 0, maxdiff = 0;
        int ok = 1, masked_ok = 1;
        for (int r = 0; r < rows; r++) {
            double want = ref_lse(Z + (size_t)r * V, V);
            double got = state_lse(hm[r], hs[r]);
            if (want == -INFINITY) {
                /* all -inf row: state stays exactly (-inf, 0), never NaN */
                masked_ok &= fbits(hm[r]) == NINF_BITS && fbits(hs[r]) == 0;
                continue;
            }
            double err = fabs(got - want);
            double diff = fabs(got - state_lse(hm1[r], hs1[r]));
            ok &= err <= 1e-5 * fmax(1.0, fabs(want));
            ok &= diff <= 1e-5 * fmax(1.0, fabs(want));
            maxerr = fmax(maxerr, err);
            maxdiff = fmax(maxdiff, diff);
            ok &= !isnan(hm[r]) && !isnan(hs[r]) && hs[r] >= 1.0f;
        }
        report(ok, "x_lse_acc rows=%d V=%d chunk=%d: max|LSE err| %.2e, "
               "max|chunked - single-shot| %.2e", rows, V, ch, maxerr, maxdiff);
        report(masked_ok, "x_lse_acc chunk=%d: all -inf rows stay (-inf, 0), no NaN",
               ch);
    }
    free(hm1);
    free(hs1);
    free(hm);
    free(hs);
    free(Z);
}

/* state init, empty chunk (cols = 0), rows = 0 and an all -inf chunk on a
 * live state leave the state bit-identical; rows = 1 / cols = 1 works */
static void test_lse_edges(void)
{
    const int rows = 3;
    float m0[3], s0[3], m1[3], s1[3];
    CUdeviceptr dmx = dalloc(rows * 4 + GUARD * 4), ds = dalloc(rows * 4 + GUARD * 4);
    CK(kuMemsetD32(dmx, NAN_BITS, rows + GUARD));
    CK(kuMemsetD32(ds, NAN_BITS, rows + GUARD));
    CK(kuMemsetD32(dmx, NINF_BITS, rows));
    CK(kuMemsetD32(ds, 0, rows));
    down(m0, dmx, sizeof m0);
    down(s0, ds, sizeof s0);
    int ok = 1;
    for (int r = 0; r < rows; r++)
        ok &= m0[r] == -INFINITY && s0[r] == 0.0f;
    report(ok, "x_lse_acc state init via kuMemsetD32: (m, s) = (-inf, 0)");

    /* first a real chunk, so the state is live */
    float z1[3 * 2] = { 1.0f, 2.0f, -INFINITY, 0.5f, -3.0f, -4.0f };
    CUdeviceptr dz1 = dup_h(z1, sizeof z1);
    k_lse(dz1, rows, 2, dmx, ds);
    down(m0, dmx, sizeof m0);
    down(s0, ds, sizeof s0);
    ok = 1;
    for (int r = 0; r < rows; r++)
        ok &= fabs(state_lse(m0[r], s0[r]) - ref_lse(z1 + 2 * r, 2)) <= 1e-6;
    report(ok, "x_lse_acc rows=3 cols=2 incl. one -inf entry");

    float zm[3 * 4];
    for (int i = 0; i < 12; i++)
        zm[i] = -INFINITY;
    zm[4 + 2] = 7.0f; /* row 1 gets a value, rows 0 and 2 fully masked */
    CUdeviceptr dzm = dup_h(zm, sizeof zm);
    k_lse(dzm, rows, 4, dmx, ds);
    k_lse(dzm, rows, 0, dmx, ds);   /* empty chunk */
    k_lse(dzm, 0, 4, dmx, ds);      /* no rows */
    down(m1, dmx, sizeof m1);
    down(s1, ds, sizeof s1);
    ok = fbits(m1[0]) == fbits(m0[0]) && fbits(s1[0]) == fbits(s0[0]) &&
         fbits(m1[2]) == fbits(m0[2]) && fbits(s1[2]) == fbits(s0[2]);
    report(ok, "x_lse_acc all -inf chunk / cols=0 / rows=0: state bit-identical");
    double want1 = log(exp((double)state_lse(m0[1], s0[1])) + exp(7.0));
    ok = fabs(state_lse(m1[1], s1[1]) - want1) <= 1e-6 * fmax(1, fabs(want1));
    report(ok, "x_lse_acc mixed rows: unmasked row updated (%.7f vs %.7f)",
           state_lse(m1[1], s1[1]), want1);
    float g[GUARD];
    down(g, dmx + rows * 4, sizeof g);
    ok = 1;
    for (int i = 0; i < GUARD; i++)
        ok &= fbits(g[i]) == NAN_BITS;
    down(g, ds + rows * 4, sizeof g);
    for (int i = 0; i < GUARD; i++)
        ok &= fbits(g[i]) == NAN_BITS;
    report(ok, "x_lse_acc guard behind mx / s intact");

    /* rows = 1, cols = 1 */
    float one = -2.5f, hm, hs;
    CUdeviceptr d1 = dup_h(&one, 4), dm1 = dalloc(4), ds1 = dalloc(4);
    CK(kuMemsetD32(dm1, NINF_BITS, 1));
    CK(kuMemsetD32(ds1, 0, 1));
    k_lse(d1, 1, 1, dm1, ds1);
    down(&hm, dm1, 4);
    down(&hs, ds1, 4);
    report(hm == -2.5f && hs == 1.0f, "x_lse_acc rows=1 cols=1: (m, s) = (%g, %g)",
           hm, hs);
    dfree_all();
}

/* ------------------------------------------------------------- x_gather */

static void test_gather_case(int rows, int cols, int k, int off)
{
    size_t nZ = (size_t)rows * cols, nI = (size_t)rows * k;
    float *Z = (float *)xmalloc(nZ * 4), *out = (float *)xmalloc(nI * 4);
    int *idx = (int *)xmalloc(nI * 4);
    for (size_t i = 0; i < nZ; i++)
        Z[i] = frand(-5, 5);
    int nin = 0, nbelow = 0, nabove = 0;
    for (size_t i = 0; i < nI; i++) {
        switch (irand(8)) {
        case 0: idx[i] = off - 1 - irand(5); break;          /* just below */
        case 1: idx[i] = off + cols + irand(5); break;       /* just above */
        case 2: idx[i] = irand(2) ? INT32_MIN : INT32_MAX; break;
        case 3: idx[i] = off; break;                         /* first column */
        case 4: idx[i] = off + cols - 1; break;              /* last column */
        default: idx[i] = off + irand(cols); break;
        }
        long long c = (long long)idx[i] - off;
        if (c >= 0 && c < cols)
            nin++;
        else if (c < 0)
            nbelow++;
        else
            nabove++;
    }
    CUdeviceptr dZ = dup_h(Z, nZ * 4), dI = dup_h(idx, nI * 4);
    CUdeviceptr dO = dalloc((nI + GUARD) * 4);
    CK(kuMemsetD32(dO, NAN_BITS, nI + GUARD));  /* NaN sentinel everywhere */
    k_gather(dZ, rows, cols, dI, k, off, dO);
    int ok = down_guarded(out, dO, nI);
    int guard_ok = ok;
    for (size_t i = 0; i < nI; i++) {
        long long c = (long long)idx[i] - off;
        size_t r = i / (size_t)k;
        if (c >= 0 && c < cols)
            ok &= fbits(out[i]) == fbits(Z[r * cols + (size_t)c]);
        else
            ok &= fbits(out[i]) == NAN_BITS;     /* untouched slot */
    }
    report(ok, "x_gather rows=%d cols=%d k=%d off=%d: %d in window exact, "
           "%d below / %d above untouched (NaN survives), guard %s",
           rows, cols, k, off, nin, nbelow, nabove, guard_ok ? "intact" : "OVERWRITTEN");
    free(Z);
    free(out);
    free(idx);
    dfree_all();
}

/* gather over all chunks of a V-wide row fills every slot exactly once */
static void test_gather_chunks(void)
{
    const int rows = 5, V = 700, ch = 256, k = 3;
    float *Z = (float *)xmalloc((size_t)rows * V * 4), Zc[5 * 256], out[15];
    int idx[15];
    for (int i = 0; i < rows * V; i++)
        Z[i] = frand(-1, 1);
    for (int i = 0; i < rows * k; i++)
        idx[i] = irand(V);
    idx[0] = 0;
    idx[1] = V - 1;
    idx[2] = 255;
    idx[3] = 256;
    CUdeviceptr dZ = dalloc(sizeof Zc), dI = dup_h(idx, sizeof idx);
    CUdeviceptr dO = dalloc(sizeof out);
    CK(kuMemsetD32(dO, NAN_BITS, rows * k));
    for (int v0 = 0; v0 < V; v0 += ch) {
        int cols = V - v0 < ch ? V - v0 : ch;
        for (int r = 0; r < rows; r++)
            memcpy(Zc + r * cols, Z + r * V + v0, (size_t)cols * 4);
        CK(kuStreamSynchronize(g_st));
        CK(kuMemcpyHtoD(dZ, Zc, (size_t)rows * cols * 4));
        k_gather(dZ, rows, cols, dI, k, v0, dO);
    }
    down(out, dO, sizeof out);
    int ok = 1;
    for (int i = 0; i < rows * k; i++)
        ok &= fbits(out[i]) == fbits(Z[(i / k) * V + idx[i]]);
    report(ok, "x_gather over 3 chunks (V=%d, chunk %d, off=v0): every slot filled, no NaN left",
           V, ch);
    free(Z);
    dfree_all();
}

/* idx - off must be formed in 64 bits: in 32 bits INT32_MIN - (INT32_MAX-1)
 * wraps to 2 and would land inside the window */
static void test_gather_extreme(void)
{
    float Z[4] = { 10, 11, 12, 13 }, out[3];
    int idx[3] = { INT32_MIN, INT32_MIN + 1, INT32_MAX };
    CUdeviceptr dZ = dup_h(Z, sizeof Z), dI = dup_h(idx, sizeof idx);
    CUdeviceptr dO = dalloc(sizeof out);
    CK(kuMemsetD32(dO, NAN_BITS, 3));
    k_gather(dZ, 1, 4, dI, 3, INT32_MAX - 1, dO);
    down(out, dO, sizeof out);
    report(fbits(out[0]) == NAN_BITS && fbits(out[1]) == NAN_BITS && out[2] == 11.0f,
           "x_gather off=INT32_MAX-1, ids INT32_MIN.. : no 32-bit wrap into the window");
    dfree_all();
}

static void test_gather(void)
{
    test_gather_extreme();
    test_gather_case(300, 257, 3, 1000);
    test_gather_case(7, 300, 1, 0);
    test_gather_case(1, 1, 1, 5);
    test_gather_case(1, 1, 4, -3);
    test_gather_case(33, 19, 11, -7);
    test_gather_chunks();
    /* rows = 0 / k = 0: no-op */
    float z = 1.0f;
    int id = 0;
    CUdeviceptr dZ = dup_h(&z, 4), dI = dup_h(&id, 4), dO = dalloc(4 * (1 + GUARD));
    CK(kuMemsetD32(dO, NAN_BITS, 1 + GUARD));
    k_gather(dZ, 0, 1, dI, 1, 0, dO);
    k_gather(dZ, 1, 1, dI, 0, 0, dO);
    float o;
    report(down_guarded(&o, dO, 1) && fbits(o) == NAN_BITS,
           "x_gather rows=0 / k=0: nothing written");
    dfree_all();
}

/* ----------------------------------------------------- x_softmax_scale */

static void test_softmax_case(int rows, int cols)
{
    size_t n = (size_t)rows * cols;
    float *Z = (float *)xmalloc(n * 4), *out = (float *)xmalloc(n * 4);
    float *lse = (float *)xmalloc((size_t)rows * 4), *coef = (float *)xmalloc((size_t)rows * 4);
    for (size_t i = 0; i < n; i++)
        Z[i] = irand(10) == 0 ? -INFINITY : frand(-5, 5);
    for (int r = 0; r < rows; r++) {
        Z[(size_t)r * cols] = frand(-5, 5);    /* every row has a finite entry */
        lse[r] = (float)ref_lse(Z + (size_t)r * cols, cols);
        switch (r % 4) {
        case 0: coef[r] = 1.0f; break;
        case 1: coef[r] = 1.0f / 37.0f; break;
        case 2: coef[r] = -frand(0.1f, 3.0f); break;
        default: coef[r] = 0.0f; break;
        }
    }
    CUdeviceptr dZ = dup_guarded(Z, n), dL = dup_h(lse, (size_t)rows * 4);
    CUdeviceptr dC = dup_h(coef, (size_t)rows * 4);
    k_softmax(dZ, rows, cols, dL, dC);
    int guard_ok = down_guarded(out, dZ, n);
    int ok = guard_ok, sum_ok = 1;
    double maxrel = 0;
    for (int r = 0; r < rows; r++) {
        double sum = 0;
        for (int c = 0; c < cols; c++) {
            size_t i = (size_t)r * cols + c;
            double want = exp((double)Z[i] - lse[r]) * coef[r];
            double got = out[i];
            if (Z[i] == -INFINITY || coef[r] == 0.0f) {
                ok &= got == 0.0;
                continue;
            }
            /* expf ulp + rounding of (z - lse) in fp32 */
            double tol = (4 + fabs((double)Z[i] - lse[r])) * EPS32 * fabs(want) + 1e-37;
            double err = fabs(got - want);
            ok &= err <= tol;
            if (want != 0)
                maxrel = fmax(maxrel, err / fabs(want));
            sum += got;
        }
        if (coef[r] == 1.0f)
            sum_ok &= fabs(sum - 1.0) <= 1e-5;
    }
    report(ok, "x_softmax_scale rows=%d cols=%d (-inf entries, coef 1, 1/37, <0, 0): "
           "max rel err %.2e, guard %s", rows, cols, maxrel, guard_ok ? "intact" : "OVERWRITTEN");
    report(sum_ok, "x_softmax_scale rows=%d cols=%d: coef=1 rows sum to 1 (1e-5)",
           rows, cols);
    free(Z);
    free(out);
    free(lse);
    free(coef);
    dfree_all();
}

static void test_softmax(void)
{
    test_softmax_case(300, 257);
    test_softmax_case(1, 1);
    test_softmax_case(5, 1);
    test_softmax_case(1, 700);
    /* rows = 0 / cols = 0: no-op */
    float z = 3.0f, l = 0.0f, c = 1.0f, o;
    CUdeviceptr dZ = dup_guarded(&z, 1), dL = dup_h(&l, 4), dC = dup_h(&c, 4);
    k_softmax(dZ, 0, 1, dL, dC);
    k_softmax(dZ, 1, 0, dL, dC);
    report(down_guarded(&o, dZ, 1) && o == 3.0f,
           "x_softmax_scale rows=0 / cols=0: nothing written");
    dfree_all();
}

/* ---------------------------------------------- x_scatter_add / _set */

static void test_scatter_case(int set, int rows, int cols, int k, int off)
{
    const char *name = set ? "x_scatter_set" : "x_scatter_add";
    size_t nZ = (size_t)rows * cols, nI = (size_t)rows * k;
    float *Z = (float *)xmalloc(nZ * 4), *want = (float *)xmalloc(nZ * 4);
    float *got = (float *)xmalloc(nZ * 4), *got2 = (float *)xmalloc(nZ * 4);
    float *val = (float *)xmalloc(nI * 4);
    int *idx = (int *)xmalloc(nI * 4);
    double *wd = (double *)xmalloc(nZ * 8);
    int ndup = 0;
    for (size_t i = 0; i < nZ; i++)
        Z[i] = frand(-1, 1);
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < k; i++) {
            size_t e = (size_t)r * k + i;
            switch (irand(6)) {
            case 0: idx[e] = off - 1 - irand(3); break;
            case 1: idx[e] = off + cols + irand(3); break;
            case 2:
                if (i > 0) {  /* duplicate of an earlier id in this row */
                    idx[e] = idx[e - 1 - irand(i)];
                    ndup++;
                    break;
                }
                /* fall through */
            default: idx[e] = off + irand(cols); break;
            }
            val[e] = frand(-1, 1) * 0.001f + (float)(i + 1);
        }
    if (k >= 3 && rows > 0) {   /* guarantee a triple duplicate in row 0 */
        idx[0] = idx[1] = idx[2] = off + cols / 2;
        ndup += 2;
    }
    /* host expectation in the kernel's documented order (serial over i) */
    memcpy(want, Z, nZ * 4);
    for (size_t i = 0; i < nZ; i++)
        wd[i] = Z[i];
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < k; i++) {
            size_t e = (size_t)r * k + i;
            long long c = (long long)idx[e] - off;
            if (c < 0 || c >= cols)
                continue;
            size_t z = (size_t)r * cols + (size_t)c;
            if (set) {
                want[z] = val[e];
                wd[z] = val[e];
            } else {
                want[z] += val[e];
                wd[z] += val[e];
            }
        }
    CUdeviceptr dZ = dup_guarded(Z, nZ), dI = dup_h(idx, nI * 4);
    CUdeviceptr dV = dup_h(val, nI * 4);
    k_scatter(name, dZ, rows, cols, dI, k, off, dV);
    int guard_ok = down_guarded(got, dZ, nZ);
    /* second run on fresh data: must be bit-identical (deterministic) */
    CK(kuMemcpyHtoD(dZ, Z, nZ * 4));
    k_scatter(name, dZ, rows, cols, dI, k, off, dV);
    guard_ok &= down_guarded(got2, dZ, nZ);
    int exact = 1, det = memcmp(got, got2, nZ * 4) == 0, near = 1;
    for (size_t i = 0; i < nZ; i++) {
        exact &= fbits(got[i]) == fbits(want[i]);
        near &= fabs((double)got[i] - wd[i]) <= 4 * (k + 1) * EPS32 * (fabs(wd[i]) + k + 1);
    }
    report(exact && near && guard_ok,
           "%s rows=%d cols=%d k=%d off=%d (%d duplicate ids): equals serial host "
           "order bit-exactly, double ref within fp32 bound, guard %s",
           name, rows, cols, k, off, ndup, guard_ok ? "intact" : "OVERWRITTEN");
    report(det, "%s rows=%d cols=%d k=%d: two runs bit-identical", name, rows, cols, k);
    free(Z);
    free(want);
    free(got);
    free(got2);
    free(val);
    free(idx);
    free(wd);
    dfree_all();
}

/* CE use: val = -1/N at the target column, one id per row (k = 1), with the
 * target outside this chunk for some rows */
static void test_scatter_ce(void)
{
    const int rows = 300, cols = 257, off = 4096, N = 300;
    float *Z = (float *)xmalloc((size_t)rows * cols * 4), *got = (float *)xmalloc((size_t)rows * cols * 4);
    int y[300];
    float val[300];
    for (int i = 0; i < rows * cols; i++)
        Z[i] = frand(0, 1);
    for (int r = 0; r < rows; r++) {
        y[r] = r % 3 == 0 ? off - 1 - r : off + irand(cols);
        val[r] = -1.0f / N;
    }
    CUdeviceptr dZ = dup_guarded(Z, (size_t)rows * cols), dY = dup_h(y, sizeof y);
    CUdeviceptr dV = dup_h(val, sizeof val);
    k_scatter("x_scatter_add", dZ, rows, cols, dY, 1, off, dV);
    int ok = down_guarded(got, dZ, (size_t)rows * cols);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            float w = Z[r * cols + c];
            if (y[r] - off == c)
                w += val[r];
            ok &= fbits(got[r * cols + c]) == fbits(w);
        }
    report(ok, "x_scatter_add k=1 off=%d val=-1/N (one-hot subtract, 1/3 of targets "
           "in other chunks)", off);
    free(Z);
    free(got);
    dfree_all();
}

/* KL-tail use: mask top-K ids with -inf, then x_lse_acc = LSE over v not in S */
static void test_scatter_set_mask_lse(void)
{
    const int rows = 9, cols = 300, k = 5, off = 0;
    float *Z = (float *)xmalloc((size_t)rows * cols * 4), ninf[45], hm[9], hs[9];
    int idx[45];
    for (int i = 0; i < rows * cols; i++)
        Z[i] = frand(-4, 4);
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < k; i++) {
            idx[r * k + i] = (r * 37 + i * 11) % cols;
            ninf[r * k + i] = -INFINITY;
        }
    for (int i = 0; i < k; i++)   /* row 0: the same id k times */
        idx[i] = idx[0];
    CUdeviceptr dZ = dup_h(Z, (size_t)rows * cols * 4), dI = dup_h(idx, sizeof idx);
    CUdeviceptr dV = dup_h(ninf, sizeof ninf);
    CUdeviceptr dmx = dalloc(rows * 4), ds = dalloc(rows * 4);
    CK(kuMemsetD32(dmx, NINF_BITS, rows));
    CK(kuMemsetD32(ds, 0, rows));
    k_scatter("x_scatter_set", dZ, rows, cols, dI, k, off, dV);
    k_lse(dZ, rows, cols, dmx, ds);
    down(hm, dmx, sizeof hm);
    down(hs, ds, sizeof hs);
    int ok = 1;
    double maxerr = 0;
    for (int r = 0; r < rows; r++) {
        double m = -INFINITY, s = 0;
        for (int c = 0; c < cols; c++) {
            int in = 0;
            for (int i = 0; i < k; i++)
                in |= idx[r * k + i] == c;
            if (!in && Z[r * cols + c] > m)
                m = Z[r * cols + c];
        }
        for (int c = 0; c < cols; c++) {
            int in = 0;
            for (int i = 0; i < k; i++)
                in |= idx[r * k + i] == c;
            if (!in)
                s += exp((double)Z[r * cols + c] - m);
        }
        double err = fabs(state_lse(hm[r], hs[r]) - (m + log(s)));
        maxerr = fmax(maxerr, err);
        ok &= err <= 1e-5 * fmax(1, fabs(m + log(s)));
    }
    report(ok, "x_scatter_set(-inf) + x_lse_acc = masked tail LSE: max|err| %.2e", maxerr);
    free(Z);
    dfree_all();
}

/* 64-bit idx - off in the scatters (see test_gather_extreme) */
static void test_scatter_extreme(int set)
{
    const char *name = set ? "x_scatter_set" : "x_scatter_add";
    float Z[4] = { 10, 11, 12, 13 }, got[4], val[3] = { 100, 200, 300 };
    int idx[3] = { INT32_MIN, INT32_MIN + 1, INT32_MAX };
    CUdeviceptr dZ = dup_h(Z, sizeof Z), dI = dup_h(idx, sizeof idx);
    CUdeviceptr dV = dup_h(val, sizeof val);
    k_scatter(name, dZ, 1, 4, dI, 3, INT32_MAX - 1, dV);
    down(got, dZ, sizeof got);
    float w1 = set ? 300.0f : 311.0f;
    report(got[0] == 10.0f && got[1] == w1 && got[2] == 12.0f && got[3] == 13.0f,
           "%s off=INT32_MAX-1, ids INT32_MIN.. : no 32-bit wrap into the window", name);
    dfree_all();
}

static void test_scatter(void)
{
    test_scatter_extreme(0);
    test_scatter_extreme(1);
    for (int set = 0; set <= 1; set++) {
        test_scatter_case(set, 300, 257, 4, 500);
        test_scatter_case(set, 7, 33, 1, 0);
        test_scatter_case(set, 1, 1, 1, 0);
        test_scatter_case(set, 1, 1, 6, -2);
        test_scatter_case(set, 261, 3, 9, 77);
        /* rows = 0 / k = 0: no-op */
        float z = 2.0f, v = 9.0f, o;
        int id = 0;
        const char *name = set ? "x_scatter_set" : "x_scatter_add";
        CUdeviceptr dZ = dup_guarded(&z, 1), dI = dup_h(&id, 4), dV = dup_h(&v, 4);
        k_scatter(name, dZ, 0, 1, dI, 1, 0, dV);
        k_scatter(name, dZ, 1, 1, dI, 0, 0, dV);
        report(down_guarded(&o, dZ, 1) && o == 2.0f, "%s rows=0 / k=0: nothing written",
               name);
        dfree_all();
    }
    test_scatter_ce();
    test_scatter_set_mask_lse();
}

/* ------------------------------------------------------ two modules */

static CUmodule g_core;
static CUfunction g_vadd;

/* ------------------------------------------------------ x_attn_split */

/* relative error of xar_exp measured by test_x_attn_emu.cpp over every float
 * of [-86, 0] (XA_EXP_ALL=1): at most 8.4e-8 (1.01 ulp); the bound uses 2e-7 */
#define XA_EPS_E 2.0e-7

static size_t xa_ws_floats(int kv, int G, int hd, int nsplit)
{
    return (size_t)((kv + 3) & ~3) + (size_t)kv * nsplit * ((size_t)G * hd + ((2 * G + 3) & ~3));
}

/* the twin through the descriptor module against xar_attn (bits), attention
 * in double (derived bound) and the stable attention_decode_gqa3 / gqa2
 * twins (1e-5 of the magnitude sum_i w_i |v_i| / Z); a second launch on the
 * same workspace checks the counter reset. */
static void test_attn_case(int kv, int G, int hd, int plen, int nsplit, int nw)
{
    int heads = kv * G;
    size_t nq = (size_t)heads * hd, nkv = (size_t)plen * kv * hd;
    float *q = (float *)xmalloc(nq * 4), *K = (float *)xmalloc(nkv * 4);
    float *V = (float *)xmalloc(nkv * 4), *o = (float *)xmalloc(nq * 4);
    float *ref = (float *)xmalloc(nq * 4), *st = (float *)xmalloc(nq * 4);
    double *dref = (double *)xmalloc(nq * 8), *bnd = (double *)xmalloc(nq * 8);
    double *mag = (double *)xmalloc(nq * 8);
    for (size_t i = 0; i < nq; i++)
        q[i] = frand(-1.7f, 1.7f);
    for (size_t i = 0; i < nkv; i++) {
        K[i] = frand(-1.7f, 1.7f);
        V[i] = frand(-1.0f, 1.0f) * (i % 11 == 0 ? 6.0f : 1.0f);
    }
    float scale = 1.0f / sqrtf((float)hd);
    CUdeviceptr dq = dup_h(q, nq * 4), dK = dup_h(K, nkv * 4), dV = dup_h(V, nkv * 4);
    CUdeviceptr dO = dup_guarded(q, nq);   /* overwritten; guard behind it */
    size_t wsn = xa_ws_floats(kv, G, hd, nsplit);
    CUdeviceptr dW = dalloc(wsn * 4);
    CK(kuMemsetD32(dW, 0, wsn));
    CUdeviceptr pdev = 0;
    int maxpos = plen;
    void *p[] = { &dq, &dK, &dV, &dO, &heads, &kv, &hd, &plen, &maxpos, &scale, &dW,
                  &nsplit, &pdev };
    CUfunction f = xfn("x_attn_split");
    xar_attn(q, K, V, ref, heads, kv, hd, plen, scale, nsplit, nw);
    xar_attn_double(q, K, V, dref, heads, kv, hd, plen, scale);
    xar_bound(q, K, V, dref, bnd, heads, kv, hd, plen, scale, nsplit, nw, XA_EPS_E);
    xar_scale(q, K, V, mag, heads, kv, hd, plen, scale);
    int same = 1, guard = 1, inb = 1, zero = 1;
    for (int rep = 0; rep < 2; rep++) {
        CK(kuMemsetD32(dO, NAN_BITS, nq));
        CK(kuLaunchKernel(f, (unsigned)(kv * nsplit), 1, 1, (unsigned)(32 * nw), 1, 1, 0,
                          g_st, p, NULL));
        guard &= down_guarded(o, dO, nq);
        same &= memcmp(o, ref, nq * 4) == 0;
        unsigned cnt[16];
        down(cnt, dW, 4 * (size_t)(kv < 16 ? kv : 16));
        for (int i = 0; i < kv && i < 16; i++)
            zero &= cnt[i] == 0;
    }
    double worst = 0.0;
    for (size_t i = 0; i < nq; i++) {
        double e = fabs((double)o[i] - dref[i]);
        inb &= e <= bnd[i];
        if (mag[i] > 0 && e / mag[i] > worst)
            worst = e / mag[i];
    }
    report(same && guard && zero,
           "x_attn_split kv %d G %d hd %d plen %d, %d splits, %d warps: twin == documented order "
           "(bits, twice on one workspace, counters back to 0, guard intact)",
           kv, G, hd, plen, nsplit, nw);
    report(inb, "x_attn_split kv %d G %d hd %d plen %d: within the derived bound of attention "
           "in double (error / magnitude %.2e)", kv, G, hd, plen, worst);
    /* stable kernels: gqa3 for G in {1,2,4}, gqa2 for every G */
    const char *names[2] = { "attention_decode_gqa3", "attention_decode_gqa2" };
    for (int k = 0; k < 2; k++) {
        if (k == 0 && !(G == 1 || G == 2 || G == 4))
            continue;
        CUfunction fs;
        CK(kuModuleGetFunction(&fs, g_core, names[k]));
        void *ps[] = { &dq, &dK, &dV, &dO, &heads, &kv, &hd, &plen, &maxpos, &scale };
        unsigned grid = k == 0 ? (unsigned)kv : (unsigned)heads;
        unsigned block = 256;
        if (k == 0) {
            int w = (10240 - 3) / (G * (hd + 3));
            if (w > 16)
                w = 16;
            block = (unsigned)(32 * w);
        }
        CK(kuMemsetD32(dO, NAN_BITS, nq));
        CK(kuLaunchKernel(fs, grid, 1, 1, block, 1, 1, 0, g_st, ps, NULL));
        down(st, dO, nq * 4);
        double w2 = 0.0;
        for (size_t i = 0; i < nq; i++) {
            double e = fabs((double)o[i] - (double)st[i]) / (mag[i] > 0 ? mag[i] : 1.0);
            if (!(e <= w2))
                w2 = e;
        }
        report(w2 <= 1e-5, "x_attn_split kv %d G %d hd %d plen %d vs stable %s twin: "
               "difference / magnitude %.2e <= 1e-5", kv, G, hd, plen, names[k], w2);
    }
    free(q);
    free(K);
    free(V);
    free(o);
    free(ref);
    free(st);
    free(dref);
    free(bnd);
    free(mag);
    dfree_all();
}

static void test_attn_split(void)
{
    static const int hds[4] = { 64, 80, 96, 128 };
    for (int G = 1; G <= 8; G++)
        test_attn_case(1 + G % 3, G, hds[G % 4], 37 + 61 * G, 1 + (G * 5) % 9, 1 + G % 8);
    test_attn_case(8, 4, 128, 512, 16, 8);
    test_attn_case(2, 4, 64, 4096, 42, 8);
    test_attn_case(1, 1, 128, 1, 1, 8);
    test_attn_case(1, 2, 128, 3, 64, 4);
    /* device plen: the plen argument says 1, *plen_dev says 300 */
    {
        int kv = 2, G = 3, hd = 96, plen = 300, nsplit = 5, nw = 4, heads = 6, one = 1;
        size_t nq = (size_t)heads * hd, nkv = (size_t)plen * kv * hd;
        float *q = (float *)xmalloc(nq * 4), *K = (float *)xmalloc(nkv * 4);
        float *V = (float *)xmalloc(nkv * 4), *o = (float *)xmalloc(nq * 4);
        float *ref = (float *)xmalloc(nq * 4);
        for (size_t i = 0; i < nq; i++)
            q[i] = frand(-1.0f, 1.0f);
        for (size_t i = 0; i < nkv; i++) {
            K[i] = frand(-1.0f, 1.0f);
            V[i] = frand(-1.0f, 1.0f);
        }
        float scale = 0.1f;
        CUdeviceptr dq = dup_h(q, nq * 4), dK = dup_h(K, nkv * 4), dV = dup_h(V, nkv * 4);
        CUdeviceptr dO = dup_guarded(q, nq), pdev = dup_h(&plen, 4);
        size_t wsn = xa_ws_floats(kv, G, hd, nsplit);
        CUdeviceptr dW = dalloc(wsn * 4);
        CK(kuMemsetD32(dW, 0, wsn));
        void *p[] = { &dq, &dK, &dV, &dO, &heads, &kv, &hd, &one, &plen, &scale, &dW,
                      &nsplit, &pdev };
        CK(kuLaunchKernel(xfn("x_attn_split"), (unsigned)(kv * nsplit), 1, 1,
                          (unsigned)(32 * nw), 1, 1, 0, g_st, p, NULL));
        int g = down_guarded(o, dO, nq);
        xar_attn(q, K, V, ref, heads, kv, hd, plen, scale, nsplit, nw);
        report(g && memcmp(o, ref, nq * 4) == 0,
               "x_attn_split plen_dev: position count read from device memory (300, argument 1)");
        free(q);
        free(K);
        free(V);
        free(o);
        free(ref);
        dfree_all();
    }
}

static int run_vec_add(int n)
{
    float *a = (float *)xmalloc((size_t)n * 4), *b = (float *)xmalloc((size_t)n * 4);
    float *c = (float *)xmalloc((size_t)n * 4);
    for (int i = 0; i < n; i++) {
        a[i] = (float)i;
        b[i] = 0.5f * (float)i;
    }
    CUdeviceptr da = dup_h(a, (size_t)n * 4), db = dup_h(b, (size_t)n * 4);
    CUdeviceptr dc = dalloc((size_t)n * 4);
    void *p[] = { &da, &db, &dc, &n };
    CUresult r = launch(g_vadd, n, p);
    int ok = r == KUDA_SUCCESS;
    if (ok) {
        down(c, dc, (size_t)n * 4);
        for (int i = 0; i < n; i++)
            ok &= c[i] == 1.5f * (float)i;
    }
    free(a);
    free(b);
    free(c);
    dfree_all();
    return ok;
}

/* a small x_gemm_nt check used between other operations */
static int run_x_small(void)
{
    float A[6] = { 1, 2, 3, 4, 5, 6 }, B[6] = { 1, 0, -1, 2, 1, 0 }, C[4];
    CUdeviceptr dA = dup_h(A, sizeof A), dB = dup_h(B, sizeof B), dC = dalloc(sizeof C);
    k_gemm("x_gemm_nt", dA, dB, dC, 2, 2, 3);
    down(C, dC, sizeof C);
    dfree_all();
    /* [1 2 3; 4 5 6] * [1 0 -1; 2 1 0]^T = [-2 4; -2 13] */
    return C[0] == -2.0f && C[1] == 4.0f && C[2] == -2.0f && C[3] == 13.0f;
}

/* ------------------------------------- x_q4k_mv / x_q6k_mv / x_argmax */

/* argmax_f32.cu's GPU rule (the twins follow it; the stable sim twin is a
 * plain first-maximum scan that differs only for NaN / -inf at index 0) */
static int xm_rule(const float *v, int n, int base)
{
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    for (int i = 0; i < n; i++)
        if (v[i] > bv || (v[i] == bv && base + i < bi)) {
            bv = v[i];
            bi = base + i;
        }
    return bi == 0x7fffffff ? 0 : bi;
}

static uint16_t xm_half(void)
{
    /* 2^-6 .. 2^-2, random mantissa and sign */
    return (uint16_t)(((9 + irand(5)) << 10) | irand(1024) | (irand(8) == 0 ? 0x8000 : 0));
}

static uint8_t *xm_weights(int q6, int N, int nb)
{
    size_t gb = q6 ? 3360 : 2304, n = (size_t)((N + 15) / 16) * nb * gb;
    uint8_t *W = (uint8_t *)xmalloc(n ? n : 16);
    for (size_t i = 0; i < n; i++)
        W[i] = (uint8_t)irand(256);
    for (int g = 0; g < (N + 15) / 16; g++)
        for (int b = 0; b < nb; b++) {
            uint8_t *G = W + ((size_t)g * nb + b) * gb;
            for (int r = 0; r < 16; r++) {
                uint16_t d = xm_half(), m = xm_half();
                if (q6) {
                    memcpy(G + 256 + 2 * r, &d, 2);
                } else {
                    memcpy(G + 16 * r, &d, 2);
                    memcpy(G + 16 * r + 2, &m, 2);
                }
            }
        }
    return W;
}

/* the twin through the descriptor module against the stable packed twin
 * (q4k_gemvr / q6k_gemvr of the stable module: same FP order, so bitwise),
 * for three matrices in one launch, plus the fused argmax over matrix 0 */
static void test_mv_case(int q6, const int N[3], int K, int row0)
{
    const char *xn = q6 ? "x_q6k_mv" : "x_q4k_mv", *sn = q6 ? "q6k_gemvr" : "q4k_gemvr";
    int nb = K / 256;
    float *x = (float *)xmalloc((size_t)(K ? K : 1) * 4);
    for (int k = 0; k < K; k++)
        x[k] = frand(-2.0f, 2.0f) * ((k / 256) % 3 == 1 ? 32.0f : 1.0f);
    CUdeviceptr dx = dup_h(x, (size_t)(K ? K : 1) * 4);
    uint8_t *W[3];
    CUdeviceptr dW[3], dy[3], ds[3];
    float *y[3], *ys[3];
    for (int m = 0; m < 3; m++) {
        int n = N[m] > 0 ? N[m] : 0;
        size_t wb = (size_t)((n + 15) / 16) * nb * (q6 ? 3360 : 2304);
        W[m] = xm_weights(q6, n, nb);
        dW[m] = n ? dup_h(W[m], wb ? wb : 16) : 0;
        y[m] = (float *)xmalloc((size_t)(n + 1) * 4);
        ys[m] = (float *)xmalloc((size_t)(n + 1) * 4);
        for (int i = 0; i < n; i++)
            y[m][i] = 0.0f;
        dy[m] = n ? dup_guarded(y[m], (size_t)n) : 0;
        ds[m] = n ? dalloc((size_t)n * 4) : 0;
    }
    unsigned long long amx_h[4] = { 0, 0, 0, 0 };
    CUdeviceptr damx = dup_h(amx_h, sizeof amx_h);
    int ks = 4, fin = 1;
    void *p[] = { &dW[0], &dy[0], (void *)&N[0], &dW[1], &dy[1], (void *)&N[1], &dW[2], &dy[2],
                  (void *)&N[2], &dx, &K, &ks, &row0, &damx, &fin };
    CK(kuLaunchKernel(xfn(xn), 3, 1, 1, 128, 1, 1, 0, g_st, p, NULL));
    int same = 1, guard = 1;
    for (int m = 0; m < 3; m++) {
        int n = N[m] > 0 ? N[m] : 0;
        if (!n)
            continue;
        guard &= down_guarded(y[m], dy[m], (size_t)n);
        CUfunction fs;
        CK(kuModuleGetFunction(&fs, g_core, sn));
        int nn = n;
        void *ps[] = { &dW[m], &dx, &ds[m], &nn, &K };
        CK(kuLaunchKernel(fs, 2, 1, 1, 256, 1, 1, 0, g_st, ps, NULL));
        down(ys[m], ds[m], (size_t)n * 4);
        for (int i = 0; i < n; i++)
            same &= fbits(y[m][i]) == fbits(ys[m][i]);
    }
    down(amx_h, damx, sizeof amx_h);
    int want = N[0] > 0 ? xm_rule(y[0], N[0], row0) : 0;
    report(same && guard, "%s N=%d/%d/%d K=%d: twin == stable %s twin bitwise, nothing written past N",
           xn, N[0], N[1], N[2], K, sn);
    report((int)(unsigned)amx_h[2] == want && amx_h[0] == 0 && amx_h[1] == 0,
           "%s N0=%d row0=%d: fused argmax token %d (expected %d), key and ticket reset",
           xn, N[0], row0, (int)(unsigned)amx_h[2], want);
    for (int m = 0; m < 3; m++) {
        free(W[m]);
        free(y[m]);
        free(ys[m]);
    }
    free(x);
    dfree_all();
}

static void test_argmax_case(int n, int special)
{
    float *v = (float *)xmalloc((size_t)(n ? n : 1) * 4);
    for (int i = 0; i < n; i++)
        v[i] = frand(-8.0f, 8.0f);
    if (special && n > 8) {
        v[0] = bitsf(NAN_BITS);
        v[1] = -INFINITY;
        v[n / 2] = 9.0f;
        v[n / 3] = 9.0f;                 /* tie: the lower index wins */
        v[n - 1] = bitsf(0xffc00000u);   /* -NaN */
    }
    CUdeviceptr dv = dup_h(v, (size_t)(n ? n : 1) * 4);
    CUdeviceptr dout = dalloc(16);
    unsigned long long ws[2] = { 0, 0 };
    CUdeviceptr dws = dup_h(ws, sizeof ws);
    int got = -1, gs = -1;
    for (int rep = 0; rep < 2; rep++) {   /* the second launch sees the reset ws */
        void *p[] = { &dv, &n, &dout, &dws };
        CK(kuLaunchKernel(xfn("x_argmax"), 4, 1, 1, 256, 1, 1, 0, g_st, p, NULL));
        down(&got, dout, 4);
    }
    down(ws, dws, sizeof ws);
    int want = xm_rule(v, n, 0);
    if (!special) {
        CUfunction fs;
        CK(kuModuleGetFunction(&fs, g_core, "argmax_f32"));
        CUdeviceptr ds = dalloc(16);
        void *ps[] = { &dv, &n, &ds };
        CK(kuLaunchKernel(fs, 1, 1, 1, 1024, 1, 1, 0, g_st, ps, NULL));
        down(&gs, ds, 4);
    }
    report(got == want && ws[0] == 0 && ws[1] == 0 && (special || gs == want),
           "x_argmax n=%d%s: %d (rule %d%s), ws reset", n, special ? " (NaN, -inf, tie)" : "",
           got, want, special ? "" : ", stable argmax_f32 twin agrees");
    free(v);
    dfree_all();
}

static void test_mv_argmax(void)
{
    static const int sh[][4] = {
        { 40, 17, 70, 512 }, { 16, 0, 0, 256 }, { 33, 0, 0, 1024 }, { 0, 0, 0, 256 },
        { 64, 32, 0, 768 },  { 21, 5, 0, 0 },
    };
    for (int q6 = 0; q6 < 2; q6++)
        for (size_t i = 0; i < sizeof(sh) / sizeof(sh[0]); i++) {
            int N[3] = { sh[i][0], sh[i][1], sh[i][2] };
            test_mv_case(q6, N, sh[i][3], i == 2 ? 65536 : 0);
        }
    static const int an[] = { 1, 5, 1000, 32000, 128256 };
    for (size_t i = 0; i < sizeof(an) / sizeof(an[0]); i++) {
        test_argmax_case(an[i], 0);
        test_argmax_case(an[i], 1);
    }
    test_argmax_case(0, 0);
}

/* x_q4k_gemm / x_q6k_gemm twins: column t equals the stable packed twin
 * (q4k_gemvr / q6k_gemvr) on column t of x, bitwise; nothing written past
 * T * N; T = 0 or N = 0 writes nothing.  x_xquant's twin writes only the
 * check tags (step at word 56, hash at word 0 of each slot); without them
 * (x_xquant launched for T - 1 columns, or with a grid of one block and
 * 64 threads, which leaves the items of warps 2 and 3 out) the columns
 * whose slots lack the tag are NaN. */
static void test_gemm_case(int q6, int T, int N, int K)
{
    const char *xn = q6 ? "x_q6k_gemm" : "x_q4k_gemm", *sn = q6 ? "q6k_gemvr" : "q4k_gemvr";
    int nb = K / 256;
    size_t nx = (size_t)(T > 0 ? T : 0) * (size_t)K, ny = (size_t)(T > 0 ? T : 0) * (size_t)N;
    float *x = (float *)xmalloc((nx ? nx : 1) * 4);
    for (size_t k = 0; k < nx; k++)
        x[k] = frand(-2.0f, 2.0f) * (((k % (size_t)K) / 256) % 3 == 1 ? 32.0f : 1.0f);
    CUdeviceptr dx = dup_h(x, (nx ? nx : 1) * 4);
    size_t wb = (size_t)((N + 15) / 16) * nb * (q6 ? 3360 : 2304);
    uint8_t *W = xm_weights(q6, N, nb);
    CUdeviceptr dW = dup_h(W, wb ? wb : 16);
    float *y = (float *)xmalloc((ny + 1) * 4);
    float *ys = (float *)xmalloc(((size_t)N + 1) * 4);
    for (size_t i = 0; i < ny; i++)
        y[i] = 0.0f;
    CUdeviceptr dy = dup_guarded(y, ny);
    /* the digit buffer: x_xquant's twin must leave it as it is */
    size_t ndig = (size_t)(T > 0 ? T : 0) * nb * 1280;
    uint8_t *dg = (uint8_t *)xmalloc(ndig + 16);
    for (size_t i = 0; i < ndig + 16; i++)
        dg[i] = (uint8_t)(i * 37u + 11u);
    CUdeviceptr ddig = dup_h(dg, ndig + 16);
    void *pq[] = { &dx, &ddig, &T, &K };
    CK(kuLaunchKernel(xfn("x_xquant"), 2, 1, 1, 128, 1, 1, 0, g_st, pq, NULL));
    int ks = 2;
    void *p[] = { &dW, &dx, &ddig, &dy, &T, &N, &K, &ks };
    CK(kuLaunchKernel(xfn(xn), 3, 1, 1, 128, 1, 1, 0, g_st, p, NULL));
    int guard = down_guarded(y, dy, ny), same = 1;
    /* only words 0 and 56 of each slot changed */
    uint8_t *dg2 = (uint8_t *)xmalloc(ndig + 16);
    down(dg2, ddig, ndig + 16);
    int untouched = 1;
    for (size_t i = 0; i < ndig + 16; i++) {
        size_t w = (i % 1280) / 4;
        if (i >= ndig || (w != 0 && w != 56))
            untouched &= dg[i] == dg2[i];
    }
    /* the tags missing: x_xquant for T - 1 columns, then a 64-thread
     * block (warps 2 and 3 absent) */
    int nan_ok = 1;
    if (T > 0 && N > 0) {
        for (int v = 0; v < 2; v++) {
            CUdeviceptr dd = dup_h(dg, ndig + 16);
            int Tq = v == 0 ? T - 1 : T;
            void *pq2[] = { &dx, &dd, &Tq, &K };
            CK(kuLaunchKernel(xfn("x_xquant"), 1, 1, 1, v == 0 ? 128 : 64, 1, 1, 0, g_st, pq2,
                              NULL));
            float *y2 = (float *)xmalloc((ny + 1) * 4);
            CUdeviceptr dy2 = dalloc((ny + 1) * 4);
            void *p2[] = { &dW, &dx, &dd, &dy2, &T, &N, &K, &ks };
            CK(kuLaunchKernel(xfn(xn), 3, 1, 1, 128, 1, 1, 0, g_st, p2, NULL));
            down(y2, dy2, ny * 4);
            for (int t = 0; t < T; t++) {
                /* v 1: items it = 4 b' + w of warps w = 2, 3 are missing */
                int miss = v == 0 ? t == T - 1 : 0;
                for (int b = 0; v == 1 && b < nb; b++) {
                    long long it = (long long)t * nb + b;
                    miss |= (it & 3) >= 2;
                }
                for (int i = 0; i < N; i++) {
                    float a = y2[(size_t)t * N + i];
                    nan_ok &= miss ? isnan(a) : fbits(a) == fbits(y[(size_t)t * N + i]);
                }
            }
            free(y2);
        }
    }
    CUfunction fs;
    CK(kuModuleGetFunction(&fs, g_core, sn));
    CUdeviceptr ds = dalloc(((size_t)N + 1) * 4);
    for (int t = 0; t < T && N > 0; t++) {
        CUdeviceptr xt = dx + (size_t)t * K * 4;
        int nn = N;
        void *ps[] = { &dW, &xt, &ds, &nn, &K };
        CK(kuLaunchKernel(fs, 2, 1, 1, 256, 1, 1, 0, g_st, ps, NULL));
        down(ys, ds, (size_t)N * 4);
        for (int i = 0; i < N; i++)
            same &= fbits(y[(size_t)t * N + i]) == fbits(ys[i]);
    }
    report(same && guard && untouched && nan_ok,
           "%s T=%d N=%d K=%d: column t == stable %s twin on x column t bitwise, nothing "
           "written past T*N, x_xquant twin writes only the tags, columns without them NaN",
           xn, T, N, K, sn);
    free(W);
    free(x);
    free(y);
    free(ys);
    free(dg);
    free(dg2);
    dfree_all();
}

static void test_gemm_twins(void)
{
    static const int sh[][3] = {
        { 3, 40, 512 }, { 9, 16, 256 }, { 1, 33, 1024 }, { 0, 16, 256 }, { 4, 0, 256 },
        { 17, 21, 768 },
    };
    for (int q6 = 0; q6 < 2; q6++)
        for (size_t i = 0; i < sizeof(sh) / sizeof(sh[0]); i++)
            test_gemm_case(q6, sh[i][0], sh[i][1], sh[i][2]);
    /* The adapter's empty launches (N = 0) pass the real T and K with a
     * digit scratch that may be smaller than T * nb slots: the twins must
     * not read it.  Run under -fsanitize=address to see a read past the
     * 16-byte buffer; without ASan the check covers the output guard. */
    for (int q6 = 0; q6 < 2; q6++) {
        int T = 3, N = 0, K = 2048, ks = 2;
        size_t nx = (size_t)T * K;
        float *x = (float *)xmalloc(nx * 4);
        for (size_t k = 0; k < nx; k++)
            x[k] = frand(-2.0f, 2.0f);
        CUdeviceptr dx = dup_h(x, nx * 4), dW = dalloc(16), ddig = dalloc(16);
        CK(kuMemsetD32(ddig, 0, 4));
        CUdeviceptr dy = dup_guarded(NULL, 0);
        void *p[] = { &dW, &dx, &ddig, &dy, &T, &N, &K, &ks };
        const char *xn = q6 ? "x_q6k_gemm" : "x_q4k_gemm";
        CK(kuLaunchKernel(xfn(xn), 3, 1, 1, 128, 1, 1, 0, g_st, p, NULL));
        float dummy;
        int guard = down_guarded(&dummy, dy, 0);
        report(guard, "%s T=3 N=0 K=2048 with a 16-byte digit buffer: nothing written, the "
                      "digit buffer is not read (ASan)", xn);
        free(x);
        dfree_all();
    }
}

static void test_modules_before(const char *cubin)
{
    CUresult r = kuModuleLoad(&g_core, cubin);
    report(r == KUDA_SUCCESS, "stable module image %s loaded (kuModuleLoad -> %d)",
           cubin, (int)r);
    if (r != KUDA_SUCCESS) {
        printf("      (the image path needs the host glue sim_image_host.c)\n");
        summary_exit();
    }
    CK(kuModuleGetFunction(&g_vadd, g_core, "vec_add"));
    CK(kuModuleLoadData(&g_mx, &kuda_sim_module_ops_x));
    report(1, "ops_x descriptor module loaded into the same context");

    CUfunction f;
    int leak = 0;
    for (int e = 0; e < NEXPECT; e++) {
        r = kuModuleGetFunction(&f, g_core, g_expect[e].name);
        leak |= r != KUDA_ERROR_NOT_FOUND;
        r = kuModuleGetFunction(&f, g_mx, g_expect[e].name);
        report(r == KUDA_SUCCESS, "ops_x: kuModuleGetFunction(%s) -> %d",
               g_expect[e].name, (int)r);
    }
    report(!leak, "no ops_x kernel is visible through the stable module");
    static const char *stable[] = { "vec_add", "gemm", "softmax", "rmsnorm" };
    leak = 0;
    for (size_t i = 0; i < sizeof(stable) / sizeof(stable[0]); i++) {
        r = kuModuleGetFunction(&f, g_mx, stable[i]);
        leak |= r != KUDA_ERROR_NOT_FOUND;
    }
    report(!leak, "no stable kernel (vec_add, gemm, softmax, rmsnorm) is visible through ops_x");

    int ok = run_vec_add(1000);
    ok &= run_x_small();
    ok &= run_vec_add(257);
    ok &= run_x_small();
    report(ok, "interleaved launches: vec_add (stable) / x_gemm_nt (ops_x) / vec_add / x_gemm_nt");
}

static void test_modules_after(void)
{
    CUfunction fx = xfn("x_gemm_nt");
    CK(kuStreamSynchronize(g_st));
    CK(kuModuleUnload(g_mx));
    float dummy = 0;
    CUdeviceptr d = dup_h(&dummy, 4);
    int one = 1;
    void *p[] = { &d, &d, &d, &one, &one, &one };
    CUresult r = launch(fx, 1, p);
    report(r == KUDA_ERROR_INVALID_HANDLE,
           "after kuModuleUnload(ops_x): stale x_gemm_nt handle refused (%d)", (int)r);
    CUfunction f;
    r = kuModuleGetFunction(&f, g_mx, "x_gemm_nt");
    report(r != KUDA_SUCCESS, "after kuModuleUnload(ops_x): lookup on the dead module refused (%d)",
           (int)r);
    dfree_all();
    report(run_vec_add(300), "stable vec_add still works after ops_x unload");
    CK(kuModuleLoadData(&g_mx, &kuda_sim_module_ops_x));
    report(run_x_small() && run_vec_add(31), "ops_x reloaded: x_gemm_nt and vec_add work");
    CK(kuStreamSynchronize(g_st));
    CK(kuModuleUnload(g_mx));
    CK(kuModuleUnload(g_core));
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s <path/to/kuda/cubin/ops.cubin>\n", argv[0]);
        return 2;
    }
    CUdevice dev;
    CUcontext ctx;
    CK(kuInit(0));
    CK(kuDeviceGet(&dev, 0));
    CK(kuCtxCreate(&ctx, 0, dev));
    CK(kuStreamCreate(&g_st, 0));

    test_descriptor();
    test_modules_before(argv[1]);
    test_attn_split();
    test_mv_argmax();
    test_gemm_twins();
    test_gemms();
    test_lse();
    test_lse_edges();
    test_ce_p1();
    test_gather();
    test_softmax();
    test_scatter();
    test_modules_after();

    CK(kuStreamDestroy(g_st));
    CK(kuCtxDestroy(ctx));
    summary_exit();
    return 0;
}
