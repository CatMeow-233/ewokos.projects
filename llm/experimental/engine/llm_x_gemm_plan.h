/*
 * llm_x_gemm_plan.h - EXPERIMENTAL: the split (ks) and grid of
 * x_q4k_gemm / x_q6k_gemm (kuda/experimental/ops), as a pure function so
 * that xgemm/tests/test_x_gemm_plan.c can check it without a device.
 * #included by llm_x_mv.inc; no kuda calls.
 *
 * A CTA has four worker warps; at split ks the warps of a CTA take
 * 4 / ks groups of 16 rows and ks slices of the super-blocks of one unit
 * (tile, block of 8 columns).  A warp item (16 rows x 256 of K, 8 columns)
 * loads the B fragments of the 8 columns from the digit buffer: about
 * 8 KB for Q4_K, 8 KB + 1 KB of zero-point terms for Q6_K (nvcc 13.5
 * sm_120: 16 LDG.E.128 per lane in the item loop of x_q4k_gemm).  Warps
 * with the same slice read the same digit bytes at about the same time,
 * so 4 / ks warps can share one L2 read through L1; the warps of
 * different slices read disjoint bytes.  The units of one CTA all have
 * other column blocks, and the CTAs that read the same column block run
 * other tiles, mostly on other SMs (they share L2 lines, not L1 reads).
 * At ks = 4 every warp item therefore reads its 8 or 9 KB from L2.
 *
 * Model: a warp's critical path is ceil(units / C) rounds of ceil(nb / ks)
 * items; an item costs max(tensor core time, digit time) per SM, with the
 * tensor core time at the upper end of the assumed efficiency (0.45: 284
 * clocks for Q4_K, 569 for Q6_K, kuda/backends/cuda_driver_b1/README_5090.md
 * step 6) and the digit time (digit bytes of the item) * ks / 4 / B for an
 * ASSUMED L2-to-SM rate B of 16 bytes per clock per SM (about 6.6 TB/s on
 * 170 SMs at 2.41 GHz; the RTX 5090's L2 bandwidth is not published) and
 * L1 hits for the shared reads.  Both constants are assumptions, not
 * measurements (待 RTX 5090 實測).  The smaller split wins a tie (fewer
 * barriers per unit, fewer L2 bytes).  For the 8B shapes at C = 510 this
 * gives ks = 2 (Q4_K, N 4096 or 14336) or 1 (Q4_K, N 1024) and keeps
 * ks = 4 for Q6_K, whose tensor core time about covers its digits.
 *
 * fixed = 1, 2 or 4 (LLM_EXT_MV_KS) fixes the split; 0 lets the model
 * choose.  A split is never more than nb.  Returns ks; *grid gets
 * min(units, C) (at least 1).
 */
#ifndef LLM_X_GEMM_PLAN_H
#define LLM_X_GEMM_PLAN_H

#define LLMX_GM_L2B 16              /* assumed L2->SM bytes per clock per SM */

/* per kind (0 Q4_K, 1 Q6_K): tensor core clocks per item per SM at
 * efficiency 0.45, digit bytes a warp loads per item */
static const long long llmx_gm_tc[2] = { 284, 569 };
static const long long llmx_gm_dig[2] = { 8192, 9216 };

static long long llmx_gemm_units(long long Gt, long long ntb, int ks)
{
    return (Gt + 4 / ks - 1) / (4 / ks) * ntb;
}

/* model cost of split ks (in clocks per SM, up to a constant) */
static long long llmx_gemm_cost(int kind, long long Gt, int nb, int T, int C, int ks)
{
    long long ntb = (T + 7) / 8;
    long long units = llmx_gemm_units(Gt, ntb, ks);
    long long path = (units + C - 1) / C * (long long)((nb + ks - 1) / ks);
    long long tc = llmx_gm_tc[kind ? 1 : 0];
    long long dt = llmx_gm_dig[kind ? 1 : 0] * ks / 4 / LLMX_GM_L2B;
    return path * (tc > dt ? tc : dt);
}

static int llmx_gemm_pick(int kind, long long Gt, int nb, int T, int C, int fixed,
                          unsigned *grid)
{
    int k = fixed == 1 || fixed == 2 || fixed == 4 ? fixed : 0;
    if (C < 1)
        C = 1;
    if (!k) {
        long long best = -1;
        for (int c = 1; c <= 4; c <<= 1) {
            if (c > 1 && nb < c)
                break;
            long long cost = llmx_gemm_cost(kind, Gt, nb, T, C, c);
            if (best < 0 || cost < best) {
                best = cost;
                k = c;
            }
        }
        if (!k)
            k = 1;
    }
    while (k > 1 && nb < k)
        k >>= 1;
    long long units = llmx_gemm_units(Gt, (T + 7) / 8, k);
    *grid = (unsigned)(units < C ? (units > 0 ? units : 1) : C);
    return k;
}

#endif /* LLM_X_GEMM_PLAN_H */
