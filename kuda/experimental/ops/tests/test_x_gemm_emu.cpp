/*
 * test_x_gemm_emu.cpp - the GPU bodies of x_xquant.cu, x_q4k_gemm.cu and
 * x_q6k_gemm.cu in the SIMT emulator (kuda/experimental/emu), against the
 * GPU bodies of x_q4k_mv.cu and x_q6k_mv.cu, also in the emulator:
 *
 *   1. bit identity: for every column t, x_xquant + x_q4k_gemm (x_q6k_gemm)
 *      gives exactly the y of x_q4k_mv (x_q6k_mv) launched on x column t
 *      with the same ks, for T in {1, 2, 3, 8, 9, 17} (partial token
 *      blocks), N not a multiple of 16, K from 256 to 2048, ks 1/2/4 (also
 *      ks > nb, where some splits are empty), grids smaller than the unit
 *      count (persistent loop) and larger, and several CTA orders
 *      (resident CTAs, interleaving, preemption).  x_q4k_mv / x_q6k_mv are
 *      themselves checked bit for bit against their documented order and
 *      against a double-precision reference within a derived bound in
 *      test_x_mv_emu.cpp, so the multi-column kernels inherit that bound;
 *   2. nothing is written past T * N (y is exactly T * N floats from
 *      emu::galloc, so a store past it is an emulator error) and T = 0 or
 *      N = 0 writes nothing;
 *   3. non-finite x in one column: that column's rows are NaN exactly
 *      where x_q4k_mv's are, the other columns unchanged.
 *
 * Mutants (runtime-selected under X_MV_MUTANTS, absent from real builds),
 * each must be caught: B of the wrong column of the pair (Q4_K) or of the
 * next column (Q6_K), the step of the pair's first column used for both,
 * no zero fill of the digit slot in x_xquant (uninitialised shared read),
 * no wait on the weight stage, no __syncwarp before the refill, and for the
 * Q6_K zero-point terms that x_xquant stores in place of x_q6k_mv's bias
 * MMA: the terms left out, the two columns of a pair swapped in x_xquant,
 * the term of the neighbouring sub-block read in x_q6k_gemm.
 *
 * Compiled by kuda/experimental/emu/emu_build.sh (C++17, -ffp-contract=off,
 * -DKUDA_EMU).
 */
#define X_MV_MUTANTS 1
#include "emu_test.h"
#include "x_gpu.h"

int g_x_mv_mut = 0;

#include "../x_q4k_mv.cu"
#include "../x_q6k_mv.cu"
#include "../x_xquant.cu"
#include "../x_q4k_gemm.cu"
#include "../x_q6k_gemm.cu"

#include <time.h>
#include <cmath>
#include <string>
#include <vector>

enum { KQ4 = 0, KQ6 = 1 };

static double now_s()
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static uint32_t fb(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static size_t gbytes(int kern) { return kern == KQ4 ? 2304 : 3360; }

static uint16_t rand_half(EmuRng &r, int e_lo, int e_hi)
{
    unsigned e = (unsigned)(e_lo + (int)(r.u32() % (unsigned)(e_hi - e_lo + 1)));
    return (uint16_t)((e << 10) | (r.u32() & 0x3ffu) | ((r.u32() & 7) == 0 ? 0x8000u : 0u));
}

static void fill_w(int kern, uint8_t *W, int groups, int nb, EmuRng &r)
{
    size_t gb = gbytes(kern), n = (size_t)groups * nb * gb;
    for (size_t i = 0; i < n; i++)
        W[i] = (uint8_t)r.u32();
    for (int g = 0; g < groups; g++)
        for (int b = 0; b < nb; b++) {
            uint8_t *G = W + ((size_t)g * nb + b) * gb;
            for (int row = 0; row < 16; row++) {
                if (kern == KQ4) {
                    uint16_t d = rand_half(r, 6, 8), dm = rand_half(r, 6, 8);
                    G[row * 16] = (uint8_t)d;
                    G[row * 16 + 1] = (uint8_t)(d >> 8);
                    G[row * 16 + 2] = (uint8_t)dm;
                    G[row * 16 + 3] = (uint8_t)(dm >> 8);
                } else {
                    uint16_t d = rand_half(r, 6, 8);
                    G[256 + row * 2] = (uint8_t)d;
                    G[257 + row * 2] = (uint8_t)(d >> 8);
                }
            }
        }
}

/* one column: N(0,1) with super-block scales 2^-6 .. 2^40, exact zeros, an
 * all-zero super-block and a tiny one (as test_x_mv_emu.cpp); column c
 * shifts the pattern so the columns differ */
static void fill_x(float *x, int K, int c, EmuRng &r)
{
    int nbk = K / 256 > 0 ? K / 256 : 1;
    for (int k = 0; k < K; k++) {
        float v = r.normal();
        int b = k / 256;
        int m = (b + c) % 5;
        if (m == 1)
            v *= 64.0f;
        else if (m == 2)
            v *= 1.0f / 64.0f;
        else if (m == 3)
            v *= 0x1p40f;
        if ((r.u32() & 63) == 0)
            v = 0.0f;
        if (b == (4 + c) % nbk && nbk > 1)
            v = 0.0f;
        if (b == (6 + c) % nbk && nbk > 2 && b != (4 + c) % nbk)
            v = (r.u32() & 1) ? v * 0x1p-130f : v * 0x1p-120f;
        x[k] = v;
    }
}

struct Case {
    int kern, T, N, K, ks, grid;
};

static emu::Config cfg_of(uint64_t seed, unsigned grid, const char *name)
{
    emu::Config c;
    c.grid = dim3(grid);
    c.block = dim3(128);
    c.seed = seed;
    c.raw_shared = false;
    c.resident = 1 + (int)(seed % 4);
    c.preempt_ppm = (seed % 3 == 0) ? 2000 : 0;
    c.name = name;
    return c;
}

/* the reference: x_q4k_mv / x_q6k_mv on each column (mutants off) */
static bool ref_cols(const Case &c, const uint8_t *W, const float *x, std::vector<float> &yr,
                     std::string &why)
{
    int saved = g_x_mv_mut;
    g_x_mv_mut = 0;
    yr.assign((size_t)c.T * (size_t)c.N, 0.0f);
    float *yc = (float *)emu::galloc((size_t)(c.N > 0 ? c.N : 1) * 4);
    bool ok = true;
    for (int t = 0; t < c.T && c.N > 0 && ok; t++) {
        emu::Config cf = cfg_of(1000u + (unsigned)t, 2, c.kern == KQ4 ? "x_q4k_mv" : "x_q6k_mv");
        const float *xt = x + (size_t)t * c.K;
        uint8_t *nw = nullptr;
        float *ny = nullptr;
        emu::Result r = c.kern == KQ4
            ? emu::launch(cf, x_q4k_mv, W, yc, c.N, (const uint8_t *)nw, ny, 0, (const uint8_t *)nw, ny,
                          0, xt, c.K, c.ks, 0, (unsigned long long *)nullptr, 0)
            : emu::launch(cf, x_q6k_mv, W, yc, c.N, (const uint8_t *)nw, ny, 0, (const uint8_t *)nw, ny,
                          0, xt, c.K, c.ks, 0, (unsigned long long *)nullptr, 0);
        if (!r.ok) {
            ok = false;
            why = "參考 GEMV：" + r.msg;
        }
        for (int i = 0; i < c.N; i++)
            yr[(size_t)t * c.N + i] = yc[i];
    }
    emu::gfree(yc);
    g_x_mv_mut = saved;
    return ok;
}

/* x_xquant then the multi-column kernel */
static emu::Result run_gemm(const Case &c, const uint8_t *W, const float *x, uint8_t *dig, float *y,
                            uint64_t seed)
{
    unsigned gq = 1 + (unsigned)(seed % 3);
    emu::Config cq = cfg_of(seed * 31u + 7u, gq, "x_xquant");
    emu::Result r = emu::launch(cq, x_xquant, x, dig, c.T, c.K);
    if (!r.ok)
        return r;
    emu::Config cg = cfg_of(seed, (unsigned)c.grid, c.kern == KQ4 ? "x_q4k_gemm" : "x_q6k_gemm");
    if (c.kern == KQ4)
        return emu::launch(cg, x_q4k_gemm, W, x, (const uint8_t *)dig, y, c.T, c.N, c.K, c.ks);
    return emu::launch(cg, x_q6k_gemm, W, x, (const uint8_t *)dig, y, c.T, c.N, c.K, c.ks);
}

/* bit identity over nseeds CTA orders; *err gets the first emulator error */
static int check_case(const Case &c, uint64_t seed, int nseeds, bool report, int nan_col = -1,
                      int *err = nullptr)
{
    EmuRng r(seed);
    int nb = c.K / 256, groups = (c.N + 15) / 16;
    size_t nx = (size_t)c.T * c.K, ny = (size_t)c.T * c.N;
    float *x = (float *)emu::galloc((nx ? nx : 1) * 4);
    for (int t = 0; t < c.T; t++)
        fill_x(x + (size_t)t * c.K, c.K, t, r);
    if (nan_col >= 0 && nan_col < c.T && c.K > 256)
        x[(size_t)nan_col * c.K + 256 + 77] = NAN;
    size_t wb = (size_t)groups * nb * gbytes(c.kern);
    uint8_t *W = (uint8_t *)emu::galloc(wb ? wb : 16);
    fill_w(c.kern, W, groups, nb, r);
    size_t ndig = (size_t)c.T * nb * 1280;
    uint8_t *dig = (uint8_t *)emu::galloc(ndig ? ndig : 16);
    float *y = (float *)emu::galloc((ny ? ny : 1) * 4);
    std::vector<float> yr;
    std::string why;
    int ok = ref_cols(c, W, x, yr, why) ? 1 : 0;
    if (err)
        *err = 0;
    for (int s = 0; s < nseeds && ok; s++) {
        memset(y, 0xff, (ny ? ny : 1) * 4);
        emu::Result rr = run_gemm(c, W, x, dig, y, seed * 7919u + (uint64_t)s);
        if (!rr.ok) {
            ok = 0;
            why = rr.msg;
            if (err)
                *err = rr.err;
            break;
        }
        for (size_t i = 0; i < ny && ok; i++)
            if (fb(y[i]) != fb(yr[i]) && !(std::isnan(y[i]) && std::isnan(yr[i]))) {
                ok = 0;
                char buf[200];
                snprintf(buf, sizeof buf, "第 %d 欄第 %d 列：多欄 %a，單欄 %a（CTA 順序 %d）",
                         (int)(i / (size_t)c.N), (int)(i % (size_t)c.N), (double)y[i], (double)yr[i], s);
                why = buf;
            }
    }
    if (ok && nan_col >= 0) {
        int nan_rows = 0, other = 0;
        for (size_t i = 0; i < ny; i++) {
            int col = (int)(i / (size_t)c.N);
            if (std::isnan(y[i])) {
                if (col == nan_col)
                    nan_rows++;
                else
                    other++;
            }
        }
        ok = nan_rows == c.N && other == 0;
        if (!ok)
            why = "NaN 不只在那一欄，或那一欄不是全部 NaN";
    }
    if (report)
        emu_check(ok, "%s T=%d N=%d K=%d ks=%d grid=%d%s：每一欄與單欄核心逐位元相同（%d 種 CTA 順序）%s%s",
                  c.kern == KQ4 ? "x_q4k_gemm" : "x_q6k_gemm", c.T, c.N, c.K, c.ks, c.grid,
                  nan_col >= 0 ? "（一欄含 NaN）" : "", nseeds, ok ? "" : "；", why.c_str());
    emu::gfree(x);
    emu::gfree(W);
    emu::gfree(dig);
    emu::gfree(y);
    return ok;
}

/* T = 0 or N = 0: nothing written */
static void empty_case(int kern, int T, int N)
{
    int K = 512, nb = 2;
    float *x = (float *)emu::galloc((size_t)(T > 0 ? T : 1) * K * 4);
    EmuRng r(77);
    for (int t = 0; t < (T > 0 ? T : 1); t++)
        fill_x(x + (size_t)t * K, K, t, r);
    uint8_t *W = (uint8_t *)emu::galloc(2 * nb * gbytes(kern));
    fill_w(kern, W, 2, nb, r);
    uint8_t *dig = (uint8_t *)emu::galloc((size_t)(T > 0 ? T : 1) * nb * 1280);
    float *y = (float *)emu::galloc(64 * 4);
    memset(y, 0x5a, 64 * 4);
    Case c = {kern, T, N, K, 2, 3};
    emu::Result rr = run_gemm(c, W, x, dig, y, 5);
    int same = 1;
    for (int i = 0; i < 64; i++)
        same &= fb(y[i]) == 0x5a5a5a5au;
    emu_check(rr.ok && same, "%s T=%d N=%d：什麼都不寫%s",
              kern == KQ4 ? "x_q4k_gemm" : "x_q6k_gemm", T, N, rr.ok ? "" : rr.msg.c_str());
    emu::gfree(x);
    emu::gfree(W);
    emu::gfree(dig);
    emu::gfree(y);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "-v") == 0)
        g_emu_verbose = 1;
    double t0 = now_s();
    static const Case cases[] = {
        { 0, 1, 40, 512, 1, 2 },   { 0, 2, 33, 1024, 2, 3 },  { 0, 3, 72, 2048, 4, 5 },
        { 0, 9, 48, 1024, 4, 2 },  { 0, 17, 16, 768, 4, 7 },  { 0, 8, 21, 256, 1, 40 },
        { 0, 9, 80, 2048, 2, 4 },  { 0, 3, 16, 256, 4, 1 },
        { 1, 1, 40, 512, 1, 2 },   { 1, 2, 33, 1024, 2, 3 },  { 1, 3, 72, 2048, 4, 5 },
        { 1, 9, 48, 1024, 4, 2 },  { 1, 17, 16, 768, 4, 7 },  { 1, 8, 21, 256, 1, 40 },
        { 1, 9, 80, 2048, 2, 4 },  { 1, 3, 16, 256, 4, 1 },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
        check_case(cases[i], 300u + (uint64_t)i, cases[i].T * cases[i].N <= 200 ? 6 : 3, true);
    for (int kern = 0; kern < 2; kern++) {
        Case c = {kern, 5, 32, 1024, 2, 3};
        check_case(c, 401u + (unsigned)kern, 2, true, 2);
        empty_case(kern, 0, 32);
        empty_case(kern, 4, 0);
    }

    /* mutants: each must make the check fail (wrong result or an
     * emulator error) */
    struct Mut {
        int n, kern;
        const char *what;
    };
    static const Mut muts[] = {
        { 20, KQ4, "Q4_K：B 讀成一對裡另一欄的數位" },
        { 22, KQ4, "Q4_K：一對的第二欄用第一欄的步長" },
        { 20, KQ6, "Q6_K：B 讀成下一欄的數位" },
        { 23, KQ4, "x_xquant 不先把數位槽清成 0" },
        { 7, KQ4, "Q4_K：不等權重階段複製完成" },
        { 8, KQ4, "Q4_K：重新填入階段之前沒有 __syncwarp" },
        { 8, KQ6, "Q6_K：重新填入階段之前沒有 __syncwarp" },
        { 11, KQ6, "Q6_K：漏掉零點項（-32 乘以數位和）" },
        { 24, KQ6, "x_xquant：零點項一對裡的兩欄對調" },
        { 25, KQ6, "Q6_K：讀成相鄰子區塊的零點項" },
    };
    for (size_t i = 0; i < sizeof(muts) / sizeof(muts[0]); i++) {
        Case c = {muts[i].kern, 9, 72, 2048, 1, 2};   /* several items per warp: refills happen */
        g_x_mv_mut = muts[i].n;
        int err = 0;
        int ok = check_case(c, 900u + (unsigned)i, 3, false, -1, &err);
        g_x_mv_mut = 0;
        EMU_CHECK(!ok, "變異「%s」被抓到（%s）", muts[i].what,
                  err ? emu::err_name(err) : "結果不同");
    }
    printf("模擬器耗時：%.1f 秒（CPU 上的模擬時間，不是顯卡的速度）\n", now_s() - t0);
    return emu_summary("x_gemm_emu");
}
