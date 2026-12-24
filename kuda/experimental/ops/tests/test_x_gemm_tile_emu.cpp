/*
 * test_x_gemm_tile_emu.cpp - the GPU bodies of x_gemm_nt_tile.cu,
 * x_gemm_nn_acc_tile.cu and x_gemm_tn_tile.cu in the SIMT emulator, against
 * a host implementation of the rounding rule of x_gemm_tile.h:
 *
 *     acc = +0.0f;  for k = 0 .. K-1:  acc = fmaf(a(m,k), b(k,n), acc)
 *     C = acc (nt, tn)   or   C = C + acc (nn_acc, one rounded add)
 *
 * compared BIT FOR BIT.  On the card this host loop is what the untiled
 * x_gemm_* kernels compute once nvcc contracts their `acc += a[k] * b[k]`
 * (nvcc 13.5 for sm_120 emits FFMA and no FMUL for those loops), so the
 * comparison is the evidence for "tiled == untiled on the card"; not
 * verified on an RTX 5090.  A double reference with the bound
 * |C - exact| <= (K + 2) * eps * sum|a b| (+ |C0| for nn_acc) checks the
 * host rule itself.
 *
 * Shapes are ragged (M, N, K not multiples of the 64/32 tiles or of the
 * 16-wide k slice, sizes 1, K = 0) and include a case whose every product
 * underflows to -0 with K = 17 (a zero-padded slot fed to the fma would
 * turn the -0 accumulator into +0) and non-finite inputs.  Grids: one CTA
 * per tile (llmx_dev), 3 CTAs (grid-stride) and the untiled geometry
 * ceil(M*N / 256); several CTA orders, interleavings and preemption.  A
 * launch with block 128 must leave C untouched.  Guard floats behind C
 * stay intact.
 *
 * Mutants (X_GT_MUTANTS, runtime-selected): 1 padded k slots fed to the
 * fma, 2 nn_acc overwrites C, 3 k descending inside a slice, 4 the next
 * slice is stashed into the buffer being read (a race).
 */
#define X_GT_MUTANTS 1
#include "emu_test.h"

int g_x_gt_mut = 0;

#include "../x_gemm_nt_tile.cu"
#include "../x_gemm_nn_acc_tile.cu"
#include "../x_gemm_tn_tile.cu"

#include <float.h>
#include <string>

enum { F_NT, F_NN, F_TN };
static const char *const fname[] = {"x_gemm_nt_tile", "x_gemm_nn_acc_tile", "x_gemm_tn_tile"};
static const int tbm[] = {64, 32, 64}, tbn[] = {32, 32, 64};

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

static float ga(int form, const float *A, long long m, long long k, int M, int K)
{
    return form == F_TN ? A[k * M + m] : A[m * K + k];
}

static float gb(int form, const float *B, long long k, long long n, int N, int K)
{
    return form == F_NT ? B[n * K + k] : B[k * N + n];
}

/* the documented rule, on the host (std::fmaf is the correctly rounded fma) */
static void host_rule(int form, const float *A, const float *B, float *C, int M, int N, int K)
{
    for (long long m = 0; m < M; m++)
        for (long long n = 0; n < N; n++) {
            float acc = 0.0f;
            for (long long k = 0; k < K; k++)
                acc = std::fmaf(ga(form, A, m, k, M, K), gb(form, B, k, n, N, K), acc);
            float *c = C + m * N + n;
            *c = form == F_NN ? __fadd_rn(*c, acc) : acc;
        }
}

enum { V_RAND, V_NEGZERO, V_NONFINITE };

struct gcase {
    int form, M, N, K, vals;
};

static emu::Result run(int form, const float *A, const float *B, float *C, int M, int N, int K,
                       unsigned grid, unsigned block, uint64_t seed)
{
    emu::Config c;
    c.grid = dim3(grid);
    c.block = dim3(block);
    c.seed = seed;
    c.raw_shared = false;
    c.resident = 1 + (int)(seed % 3);
    c.preempt_ppm = (seed & 1) ? 2000 : 0;
    c.name = fname[form];
    if (form == F_NT)
        return emu::launch(c, x_gemm_nt_tile, A, B, C, M, N, K);
    if (form == F_NN)
        return emu::launch(c, x_gemm_nn_acc_tile, A, B, C, M, N, K);
    return emu::launch(c, x_gemm_tn_tile, A, B, C, M, N, K);
}

/* One case; returns 1 when every geometry matched the host rule bit for bit.
 * report: print one check per geometry. */
static int one_case(const gcase &g, bool report, std::string *why)
{
    const int M = g.M, N = g.N, K = g.K, form = g.form;
    const size_t nA = (size_t)M * (size_t)(K > 0 ? K : 0), nB = (size_t)N * (size_t)(K > 0 ? K : 0);
    const size_t nC = (size_t)M * (size_t)N;
    const size_t GUARD = 7;
    EmuRng r(1000003u * (unsigned)(form + 1) + 7919u * (unsigned)M + 131u * (unsigned)N + (unsigned)K +
             17u * (unsigned)g.vals);
    float *A = (float *)emu::galloc((nA ? nA : 1) * 4);
    float *B = (float *)emu::galloc((nB ? nB : 1) * 4);
    float *C = (float *)emu::galloc((nC + GUARD) * 4);
    float *C0 = (float *)malloc((nC + GUARD) * 4), *W = (float *)malloc((nC + GUARD) * 4);
    for (size_t i = 0; i < nA; i++)
        A[i] = g.vals == V_NEGZERO ? -1e-30f * (1.0f + (float)(r.u32() % 7)) : r.normal();
    for (size_t i = 0; i < nB; i++)
        B[i] = g.vals == V_NEGZERO ? 1e-20f * (1.0f + (float)(r.u32() % 5)) : r.normal();
    if (g.vals == V_NONFINITE && nA > 3 && nB > 3) {
        A[r.u32() % nA] = INFINITY;
        B[r.u32() % nB] = bitsf(0x7fc00000u);
        A[r.u32() % nA] = 0.0f;
    }
    for (size_t i = 0; i < nC; i++)
        C0[i] = form == F_NN ? (g.vals == V_NEGZERO ? -0.0f : r.normal()) : bitsf(0x7f800001u);
    for (size_t i = nC; i < nC + GUARD; i++)
        C0[i] = bitsf(0x7fc0beefu);
    memcpy(W, C0, (nC + GUARD) * 4);
    host_rule(form, A, B, W, M, N, K);

    int all = 1;
    const unsigned tiles = (unsigned)(((M + tbm[form] - 1) / tbm[form]) * ((N + tbn[form] - 1) / tbn[form]));
    const unsigned old_geo = (unsigned)((nC + 255) / 256);
    const unsigned grids[3] = {tiles ? tiles : 1u, 3u, old_geo ? old_geo : 1u};
    static const char *const gname[3] = {"每個分塊一個 CTA", "3 個 CTA（grid-stride）", "未分塊版的 grid"};
    for (int gi = 0; gi < 3; gi++) {
        memcpy(C, C0, (nC + GUARD) * 4);
        emu::Result res = run(form, A, B, C, M, N, K, grids[gi], 256, 31u * (unsigned)gi + (unsigned)K);
        int ok = res.ok && memcmp(C, W, (nC + GUARD) * 4) == 0;
        if (!ok && why && why->empty()) {
            if (!res.ok)
                *why = res.msg;
            else
                for (size_t i = 0; i < nC + GUARD; i++)
                    if (fbits(C[i]) != fbits(W[i])) {
                        char b[200];
                        snprintf(b, sizeof b, "第 %zu 個元素 %08x，應為 %08x%s", i, fbits(C[i]), fbits(W[i]),
                                 i >= nC ? "（保護區被寫入）" : "");
                        *why = b;
                        break;
                    }
        }
        if (report)
            emu_check(ok, "%s M=%d N=%d K=%d%s，%s（grid %u）：和主機上的規則逐位元相同%s%s", fname[form], M, N, K,
                      g.vals == V_NEGZERO ? "（乘積全部下溢成 -0）" : g.vals == V_NONFINITE ? "（含 inf、NaN）" : "",
                      gname[gi], grids[gi], ok ? "" : "；", why ? why->c_str() : "");
        all &= ok;
    }
    if (report) {
        /* block 128: documented no-op */
        memcpy(C, C0, (nC + GUARD) * 4);
        emu::Result res = run(form, A, B, C, M, N, K, grids[0], 128, 5);
        emu_check(res.ok && memcmp(C, C0, (nC + GUARD) * 4) == 0, "%s M=%d N=%d K=%d，block 128：什麼都不寫", fname[form],
                  M, N, K);
        /* the host rule against double, finite random cases only */
        if (g.vals == V_RAND) {
            int dok = 1;
            for (long long m = 0; m < M; m++)
                for (long long n = 0; n < N; n++) {
                    double s = 0, sa = 0;
                    for (long long k = 0; k < K; k++) {
                        double p = (double)ga(form, A, m, k, M, K) * (double)gb(form, B, k, n, N, K);
                        s += p;
                        sa += fabs(p);
                    }
                    size_t i = (size_t)(m * N + n);
                    double c0 = form == F_NN ? (double)C0[i] : 0.0;
                    double tol = (K + 2) * (double)FLT_EPSILON * (sa + fabs(c0)) + 1e-30;
                    if (!(fabs((double)W[i] - (c0 + s)) <= tol))
                        dok = 0;
                }
            emu_check(dok, "%s M=%d N=%d K=%d：主機規則在 fp32 誤差界 (K+2)·eps·Σ|ab| 之內", fname[form], M, N, K);
        }
    }
    emu::gfree(A);
    emu::gfree(B);
    emu::gfree(C);
    free(C0);
    free(W);
    return all;
}

static const gcase g_cases[] = {
    {F_NT, 1, 1, 1, V_RAND},       {F_NT, 64, 32, 16, V_RAND},     {F_NT, 67, 45, 37, V_RAND},
    {F_NT, 3, 129, 300, V_RAND},   {F_NT, 65, 33, 17, V_NEGZERO},  {F_NT, 5, 70, 0, V_RAND},
    {F_NT, 9, 40, 23, V_NONFINITE},
    {F_NN, 1, 1, 1, V_RAND},       {F_NN, 32, 32, 16, V_RAND},     {F_NN, 67, 45, 37, V_RAND},
    {F_NN, 2, 70, 300, V_RAND},    {F_NN, 33, 35, 17, V_NEGZERO},  {F_NN, 5, 70, 0, V_RAND},
    {F_NN, 9, 40, 23, V_NONFINITE}, {F_NN, 64, 1, 77, V_RAND},
    {F_TN, 1, 1, 1, V_RAND},       {F_TN, 64, 64, 16, V_RAND},     {F_TN, 67, 45, 37, V_RAND},
    {F_TN, 130, 3, 64, V_RAND},    {F_TN, 65, 66, 17, V_NEGZERO},  {F_TN, 5, 70, 0, V_RAND},
    {F_TN, 9, 40, 23, V_NONFINITE},
};
#define NCASES ((int)(sizeof g_cases / sizeof g_cases[0]))

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "-v") == 0)
        g_emu_verbose = 1;
    for (int i = 0; i < NCASES; i++)
        one_case(g_cases[i], true, nullptr);

    /* each mutant must be caught by at least one case */
    static const char *const mname[] = {"", "補零的 k 也送進 fma", "nn_acc 覆寫 C", "分段內 k 由大到小",
                                        "下一段寫進正在讀的緩衝區"};
    for (int mu = 1; mu <= 4; mu++) {
        g_x_gt_mut = mu;
        int caught = 0;
        std::string why;
        for (int i = 0; i < NCASES && !caught; i++)
            caught = !one_case(g_cases[i], false, &why);
        g_x_gt_mut = 0;
        emu_check(caught, "變異 %d（%s）被抓到%s%s", mu, mname[mu], caught ? "：" : "", why.c_str());
    }
    return emu_summary("x_gemm_tile_emu");
}
