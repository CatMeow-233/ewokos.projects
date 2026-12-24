/*
 * test_x_gemm_plan.c - EXPERIMENTAL: the split (ks) and grid model of
 * x_q4k_gemm / x_q6k_gemm (llm/experimental/engine/llm_x_gemm_plan.h),
 * without a device.
 *
 * At ks = 4 the four warps of a CTA read disjoint digit bytes, so every
 * warp item loads its B fragments from L2: 8 KB requested (Q4_K) or 9 KB
 * (Q6_K), but the 80-byte digit rows straddle 32-byte sectors, so both
 * kinds move the whole 8 x 1280 = 10240 bytes of their 8 digit slots; at
 * ks = 1 or 2 the warps with the same slice read the same bytes.  Every
 * item also copies its own weight block (2304 or 3360 bytes, cp.async.cg,
 * bypassing L1) from L2, at any split.  The model counts both at an
 * assumed L2-to-SM rate and costs a split by the work of the busiest SM
 * (CTAs on it x rounds x items).  The test re-implements the model with
 * each term switchable and requires, with C = 510 and 170 SMs (3 CTAs per
 * SM), for the 8B Q4_K_M shapes:
 *
 *   q4k       at T = 128, Q4_K picks ks = 1 for (N, K) = (4096, 4096),
 *             (14336, 4096), (4096, 14336), (1024, 4096); without the L2
 *             terms the first three pick ks = 4 and without the weight
 *             bytes the two N 4096 shapes pick ks = 2: the test fails if
 *             either term is dropped;
 *   q6k       at T = 128, Q6_K picks ks = 1 for (1024, 4096) and ks = 2
 *             for (4096, 14336), where the split without the L2 terms is
 *             ks = 4;
 *   short     T < 128, where the grid has fewer than C CTAs and the splits
 *             put different numbers of CTAs on an SM: k/v (1024, 4096) at
 *             T = 48 picks ks = 1 for both kinds, q/o (4096, 4096) Q4_K and
 *             ffn_down Q6_K at T = 12 pick ks = 1; counting only the warp's
 *             path (no CTAs per SM) picks 4, 4, 2 and 2 there;
 *   sweep     for T = 1..128 on all six shapes, the header's pick equals
 *             the test's own copy of the model;
 *   rate      the sector count is 8 x 16 x 80 bytes; at ks = 1 a Q4_K item
 *             moves 4864 bytes, more than its 284 tensor core clocks carry
 *             at the assumed 16 bytes per clock (the L2 time is the item
 *             cost); the Q6_K picks fit, Q6_K at ks = 4 does not;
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
#define SMS 170
#define T8B 128

/* the model with its terms switchable: wb weight bytes, dg digit bytes,
 * sm CTAs per SM */
static int variant(int kind, long long Gt, int nb, int T, int wb, int dg, int sm)
{
    long long best = -1;
    int k = 1;
    for (int c = 1; c <= 4; c <<= 1) {
        if (c > 1 && nb < c)
            break;
        long long units = llmx_gemm_units(Gt, (T + 7) / 8, c);
        long long g = units < C8B ? units : C8B;
        if (g < 1)
            g = 1;
        long long path = (sm ? (g + SMS - 1) / SMS : 1) * ((units + g - 1) / g) * ((nb + c - 1) / c);
        long long tc = llmx_gm_tc[kind];
        long long dt = ((dg ? llmx_gm_dig[kind] * c / 4 : 0) + (wb ? llmx_gm_wb[kind] : 0)) / LLMX_GM_L2B;
        long long cost = path * (tc > dt ? tc : dt);
        if (best < 0 || cost < best) {
            best = cost;
            k = c;
        }
    }
    return k;
}

static int pick(int kind, int N, int K, int T)
{
    unsigned g = 0;
    return llmx_gemm_pick(kind, (N + 15) / 16, K / 256, T, C8B, SMS, 0, &g);
}

/* L2 bytes of one item at split ks fit in its tensor core time */
static int fits(int kind, int ks)
{
    return llmx_gm_dig[kind] * ks / 4 + llmx_gm_wb[kind] <= llmx_gm_tc[kind] * LLMX_GM_L2B;
}

static void t_q4k(void)
{
    /* N, K, pick, no L2 terms, no weight bytes */
    static const int shp[4][5] = { { 4096, 4096, 1, 4, 2 },
                                   { 14336, 4096, 1, 4, 1 },
                                   { 4096, 14336, 1, 4, 2 },
                                   { 1024, 4096, 1, 1, 1 } };
    char m[240];
    for (int i = 0; i < 4; i++) {
        int N = shp[i][0], K = shp[i][1];
        long long Gt = (N + 15) / 16;
        int ks = pick(0, N, K, T8B);
        snprintf(m, sizeof m, "q4k：T=128 N=%d K=%d 選 ks=%d（預期 %d），每個 warp 項目從 L2 讀 %lld 位元組", N,
                 K, ks, shp[i][2], llmx_gm_dig[0] * ks / 4 + llmx_gm_wb[0]);
        ck(ks == shp[i][2], m);
        snprintf(m, sizeof m, "q4k：T=128 N=%d K=%d 不算 L2 流量時是 ks=%d", N, K, shp[i][3]);
        ck(variant(0, Gt, K / 256, T8B, 0, 0, 1) == shp[i][3], m);
        snprintf(m, sizeof m, "q4k：T=128 N=%d K=%d 不算權重位元組時是 ks=%d", N, K, shp[i][4]);
        ck(variant(0, Gt, K / 256, T8B, 0, 1, 1) == shp[i][4], m);
    }
}

static void t_q6k(void)
{
    /* N, K, pick, no L2 terms */
    static const int shp[2][4] = { { 1024, 4096, 1, 1 }, { 4096, 14336, 2, 4 } };
    char m[200];
    for (int i = 0; i < 2; i++) {
        int N = shp[i][0], K = shp[i][1];
        int ks = pick(1, N, K, T8B);
        snprintf(m, sizeof m, "q6k：T=128 N=%d K=%d 選 ks=%d（預期 %d）", N, K, ks, shp[i][2]);
        ck(ks == shp[i][2], m);
        snprintf(m, sizeof m, "rate：q6k N=%d K=%d ks=%d 的 L2 位元組在張量核心時間內送得完", N, K, ks);
        ck(fits(1, ks), m);
        snprintf(m, sizeof m, "q6k：T=128 N=%d K=%d 不算 L2 流量時是 ks=%d", N, K, shp[i][3]);
        ck(variant(1, (N + 15) / 16, K / 256, T8B, 0, 0, 1) == shp[i][3], m);
    }
    ck(!fits(1, 4), "rate：q6k ks=4 的 L2 位元組（數位 10240 加權重 3360）超過張量核心時間");
}

static void t_short(void)
{
    /* kind, N, K, T, pick, pick without the CTAs per SM */
    static const int cs[4][6] = { { 0, 1024, 4096, 48, 1, 4 },
                                  { 1, 1024, 4096, 48, 1, 4 },
                                  { 0, 4096, 4096, 12, 1, 2 },
                                  { 1, 4096, 14336, 12, 1, 2 } };
    char m[200];
    for (int i = 0; i < 4; i++) {
        int kd = cs[i][0], N = cs[i][1], K = cs[i][2], T = cs[i][3];
        unsigned g = 0;
        int ks = llmx_gemm_pick(kd, (N + 15) / 16, K / 256, T, C8B, SMS, 0, &g);
        long long u = llmx_gemm_units((N + 15) / 16, (T + 7) / 8, ks);
        snprintf(m, sizeof m, "short：kind=%d N=%d K=%d T=%d 選 ks=%d（預期 %d），grid=%u", kd, N, K, T, ks,
                 cs[i][4], g);
        ck(ks == cs[i][4] && g == (unsigned)(u < C8B ? u : C8B), m);
        snprintf(m, sizeof m, "short：kind=%d N=%d K=%d T=%d 不算每個 SM 的 CTA 數時是 ks=%d", kd, N, K, T,
                 cs[i][5]);
        ck(variant(kd, (N + 15) / 16, K / 256, T, 1, 1, 0) == cs[i][5], m);
    }
}

static void t_sweep(void)
{
    static const int shp[6][3] = { { 0, 4096, 4096 }, { 0, 14336, 4096 }, { 0, 4096, 14336 },
                                   { 0, 1024, 4096 }, { 1, 1024, 4096 },  { 1, 4096, 14336 } };
    int bad = 0;
    char m[200] = "sweep：T=1..128 六種形狀的選擇和測試自己的模型副本相同";
    for (int i = 0; i < 6; i++)
        for (int T = 1; T <= 128; T++) {
            int kd = shp[i][0], N = shp[i][1], K = shp[i][2];
            int a = pick(kd, N, K, T), b = variant(kd, (N + 15) / 16, K / 256, T, 1, 1, 1);
            if (a != b && !bad++)
                snprintf(m, sizeof m, "sweep：kind=%d N=%d K=%d T=%d 選 ks=%d，模型副本是 %d", kd, N, K, T, a, b);
        }
    ck(!bad, m);
}

static void t_rate(void)
{
    ck(LLMX_GM_DIG == 8 * 16 * 80 && llmx_gm_dig[0] == LLMX_GM_DIG && llmx_gm_dig[1] == LLMX_GM_DIG,
       "rate：數位以 32 位元組的 sector 計：8 欄 × 16 列 × 80 位元組＝10240");
    ck(llmx_gm_dig[0] / 4 + llmx_gm_wb[0] == 4864 && !fits(0, 1),
       "rate：q4k ks=1 的項目讀 4864 位元組，在假設的每時脈 16 位元組下超過 284 個張量核心時脈");
}

static void t_bounds(void)
{
    unsigned g = 0;
    ck(llmx_gemm_pick(0, 256, 16, T8B, C8B, SMS, 4, &g) == 4 && g == C8B,
       "bounds：LLM_EXT_MV_KS=4 照用，grid 是 C");
    ck(llmx_gemm_pick(1, 256, 16, T8B, C8B, SMS, 1, &g) == 1 && g == C8B,
       "bounds：LLM_EXT_MV_KS=1 照用");
    ck(llmx_gemm_pick(0, 256, 1, T8B, C8B, SMS, 4, &g) == 1, "bounds：nb=1 時固定的 ks=4 降成 1");
    ck(llmx_gemm_pick(0, 256, 3, T8B, C8B, SMS, 4, &g) == 2, "bounds：nb=3 時固定的 ks=4 降成 2");
    for (int kind = 0; kind < 2; kind++)
        for (int nb = 1; nb <= 9; nb++) {
            int ks = llmx_gemm_pick(kind, 5, nb, 9, C8B, SMS, 0, &g);
            long long u = llmx_gemm_units(5, 2, ks);
            char m[160];
            snprintf(m, sizeof m, "bounds：kind=%d nb=%d：ks=%d 不大於 nb，grid=%u 等於單位數 %lld", kind,
                     nb, ks, g, u);
            ck(ks >= 1 && ks <= nb && (ks == 1 || ks == 2 || ks == 4) && g == (unsigned)u, m);
        }
    ck(llmx_gemm_pick(0, 0, 16, 0, C8B, SMS, 0, &g) >= 1 && g == 1, "bounds：沒有單位時 grid 是 1");
    ck(llmx_gemm_pick(0, 256, 16, T8B, 0, SMS, 0, &g) >= 1 && g == 1, "bounds：C<1 當成 1");
    ck(llmx_gemm_pick(0, 256, 16, T8B, C8B, 0, 0, &g) >= 1 && g == C8B, "bounds：SM 數小於 1 當成 1");
}

int main(void)
{
    t_q4k();
    t_q6k();
    t_short();
    t_sweep();
    t_rate();
    t_bounds();
    printf("x_gemm_plan: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
