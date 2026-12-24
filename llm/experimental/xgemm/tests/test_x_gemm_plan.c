/*
 * test_x_gemm_plan.c - EXPERIMENTAL: the split (ks) and grid model of
 * x_q4k_gemm / x_q6k_gemm (llm/experimental/engine/llm_x_gemm_plan.h),
 * without a device.
 *
 * At ks = 4 the four warps of a CTA read disjoint digit bytes, so every
 * warp item loads its 8 KB (Q4_K) or 9 KB (Q6_K) of B fragments from L2;
 * at ks = 1 or 2 the warps with the same slice read the same bytes.  Every
 * item also copies its own weight block (2304 or 3360 bytes, cp.async.cg,
 * bypassing L1) from L2, at any split.  The model counts both at an
 * assumed L2-to-SM rate.  The test requires, for the 8B Q4_K_M shapes
 * with T = 128 and C = 510 (170 SMs x 3 CTAs):
 *
 *   q4k       Q4_K picks ks = 1 for (N, K) = (4096, 4096), (14336, 4096),
 *             (4096, 14336), (1024, 4096); the shortest path alone is
 *             ks = 4 for all four and the digit term alone (no weight
 *             bytes) gives ks = 2 for the first three: both are checked,
 *             so the test fails if either term is dropped;
 *   q6k       Q6_K picks ks = 1 for (1024, 4096) and ks = 2 for
 *             (4096, 14336), where the digit term alone keeps ks = 4;
 *   rate      at the picked splits the L2 bytes of an item (digits
 *             * ks / 4 + weights) fit in its tensor core time at the
 *             assumed 16 bytes per clock;
 *   bounds    a fixed split (LLM_EXT_MV_KS) is taken as given, a split is
 *             never more than nb, the grid is min(units, C) and at least 1.
 *
 * Only the model: whether these splits are faster on the card is
 * 待 RTX 5090 實測.
 *
 * Last line: "x_gemm_plan: N passed, M failed".
 */
#include <stdio.h>
#include "../../engine/llm_x_gemm_plan.h"

static int n_pass, n_fail;

static void ck(int ok, const char *what)
{
    if (ok) {
        n_pass++;
    } else {
        n_fail++;
        printf("失敗 %s\n", what);
    }
}

#define C8B 510
#define T8B 128

/* the split of the path alone (the model before the digit term) */
static int path_only(long long Gt, int nb, int T, int C)
{
    long long best = -1;
    int k = 1;
    for (int c = 1; c <= 4; c <<= 1) {
        if (c > 1 && nb < c)
            break;
        long long units = llmx_gemm_units(Gt, (T + 7) / 8, c);
        long long path = (units + C - 1) / C * (long long)((nb + c - 1) / c);
        if (best < 0 || path < best) {
            best = path;
            k = c;
        }
    }
    return k;
}

/* the split of the model without the weight bytes (digits only) */
static int digits_only(int kind, long long Gt, int nb, int T, int C)
{
    long long best = -1;
    int k = 1;
    for (int c = 1; c <= 4; c <<= 1) {
        if (c > 1 && nb < c)
            break;
        long long units = llmx_gemm_units(Gt, (T + 7) / 8, c);
        long long path = (units + C - 1) / C * (long long)((nb + c - 1) / c);
        long long tc = llmx_gm_tc[kind], dt = llmx_gm_dig[kind] * c / 4 / LLMX_GM_L2B;
        long long cost = path * (tc > dt ? tc : dt);
        if (best < 0 || cost < best) {
            best = cost;
            k = c;
        }
    }
    return k;
}

/* L2 bytes of one item at split ks fit in its tensor core time */
static int fits(int kind, int ks)
{
    return llmx_gm_dig[kind] * ks / 4 + llmx_gm_wb[kind] <= llmx_gm_tc[kind] * LLMX_GM_L2B;
}

static void t_q4k(void)
{
    static const int shp[4][4] = {
        { 4096, 4096, 1, 2 }, { 14336, 4096, 1, 2 }, { 4096, 14336, 1, 2 }, { 1024, 4096, 1, 1 } };
    char m[220];
    for (int i = 0; i < 4; i++) {
        int N = shp[i][0], K = shp[i][1];
        unsigned g = 0;
        int ks = llmx_gemm_pick(0, (N + 15) / 16, K / 256, T8B, C8B, 0, &g);
        snprintf(m, sizeof m, "q4k：N=%d K=%d 選 ks=%d（預期 %d），每個 warp 項目從 L2 讀 %lld 位元組", N, K,
                 ks, shp[i][2], llmx_gm_dig[0] * ks / 4 + llmx_gm_wb[0]);
        ck(ks == shp[i][2], m);
        snprintf(m, sizeof m, "rate：q4k N=%d K=%d ks=%d 的 L2 位元組在張量核心時間內送得完", N, K, ks);
        ck(fits(0, ks), m);
        snprintf(m, sizeof m, "q4k：N=%d K=%d 只看路徑長時是 ks=4（數位流量那一項確實改變了選擇）", N, K);
        ck(path_only((N + 15) / 16, K / 256, T8B, C8B) == 4, m);
        snprintf(m, sizeof m, "q4k：N=%d K=%d 不算權重位元組時是 ks=%d", N, K, shp[i][3]);
        ck(digits_only(0, (N + 15) / 16, K / 256, T8B, C8B) == shp[i][3], m);
    }
}

static void t_q6k(void)
{
    static const int shp[2][3] = { { 1024, 4096, 1 }, { 4096, 14336, 2 } };
    char m[200];
    for (int i = 0; i < 2; i++) {
        unsigned g = 0;
        long long Gt = (shp[i][0] + 15) / 16;
        int nb = shp[i][1] / 256;
        int ks = llmx_gemm_pick(1, Gt, nb, T8B, C8B, 0, &g);
        snprintf(m, sizeof m, "q6k：N=%d K=%d 選 ks=%d（預期 %d）", shp[i][0], shp[i][1], ks, shp[i][2]);
        ck(ks == shp[i][2], m);
        snprintf(m, sizeof m, "rate：q6k N=%d K=%d ks=%d 的 L2 位元組在張量核心時間內送得完", shp[i][0],
                 shp[i][1], ks);
        ck(fits(1, ks), m);
        snprintf(m, sizeof m, "q6k：N=%d K=%d 不算權重位元組時是 ks=4（權重那一項確實改變了選擇）",
                 shp[i][0], shp[i][1]);
        ck(digits_only(1, Gt, nb, T8B, C8B) == 4, m);
    }
    ck(!fits(1, 4), "rate：q6k ks=4 的 L2 位元組（數位 9 KB 加權重 3360）超過張量核心時間");
}

static void t_bounds(void)
{
    unsigned g = 0;
    ck(llmx_gemm_pick(0, 256, 16, T8B, C8B, 4, &g) == 4 && g == C8B,
       "bounds：LLM_EXT_MV_KS=4 照用，grid 是 C");
    ck(llmx_gemm_pick(1, 256, 16, T8B, C8B, 1, &g) == 1 && g == C8B,
       "bounds：LLM_EXT_MV_KS=1 照用");
    ck(llmx_gemm_pick(0, 256, 1, T8B, C8B, 4, &g) == 1, "bounds：nb=1 時固定的 ks=4 降成 1");
    ck(llmx_gemm_pick(0, 256, 3, T8B, C8B, 4, &g) == 2, "bounds：nb=3 時固定的 ks=4 降成 2");
    for (int kind = 0; kind < 2; kind++)
        for (int nb = 1; nb <= 9; nb++) {
            int ks = llmx_gemm_pick(kind, 5, nb, 9, C8B, 0, &g);
            long long u = llmx_gemm_units(5, 2, ks);
            char m[160];
            snprintf(m, sizeof m, "bounds：kind=%d nb=%d：ks=%d 不大於 nb，grid=%u 等於單位數 %lld", kind,
                     nb, ks, g, u);
            ck(ks >= 1 && ks <= nb && (ks == 1 || ks == 2 || ks == 4) && g == (unsigned)u, m);
        }
    ck(llmx_gemm_pick(0, 0, 16, 0, C8B, 0, &g) >= 1 && g == 1, "bounds：沒有單位時 grid 是 1");
    ck(llmx_gemm_pick(0, 256, 16, T8B, 0, 0, &g) >= 1 && g == 1, "bounds：C<1 當成 1");
}

int main(void)
{
    t_q4k();
    t_q6k();
    t_bounds();
    printf("x_gemm_plan: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
