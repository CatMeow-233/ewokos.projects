/*
 * llm_x_gemm_plan.h - EXPERIMENTAL: the split (ks) and grid of
 * x_q4k_gemm / x_q6k_gemm (kuda/experimental/ops), as a pure function so
 * that xgemm/tests/test_x_gemm_plan.c can check it without a device.
 * #included by llm_x_mv.inc; no kuda calls.
 *
 * A CTA has four worker warps; at split ks the warps of a CTA take
 * 4 / ks groups of 16 rows and ks slices of the super-blocks of one unit
 * (tile, block of 8 columns).  A warp item (16 rows x 256 of K, 8 columns)
 * loads the B fragments of the 8 columns from the digit buffer: 8 KB
 * requested for Q4_K, 8 KB + 1 KB of zero-point terms for Q6_K (nvcc 13.5
 * sm_120: 16 LDG.E.128 per lane in the item loop of x_q4k_gemm, 48 in
 * x_q6k_gemm).  L2 moves whole 32-byte sectors, and a digit slot is
 * 16 rows of XMV_DROW = 80 bytes (x_mv_ring.h): the 64 digit bytes of an
 * even row cover 2 sectors, those of an odd row (80 r mod 32 = 16) cover 3,
 * so the 16 rows a lane pair reads touch all 40 sectors of the slot, with
 * the padding (sums, step, Q6_K zero-point terms) in the same sectors.
 * The model therefore counts 8 x XMV_DIG = 10240 sector bytes per item for
 * both kinds.  Warps with the same slice read the same digit bytes at
 * about the same time, so 4 / ks warps can share one L2 read through L1;
 * the warps of different slices read disjoint bytes.  The units of one
 * CTA all have other column blocks, and the CTAs that read the same column
 * block run other tiles, mostly on other SMs (they share L2 lines, not L1
 * reads).  At ks = 4 every warp item therefore reads its 10 KB from L2.
 * Independently of ks, every warp item also copies its own weight block
 * (2304 bytes for Q4_K, 3360 for Q6_K) into its shared-memory stage with
 * cp.async.cg, which bypasses L1; no other warp of the CTA reads those
 * bytes, and the CTAs of the other column blocks of the tile run on other
 * SMs, so the weights cross L2 -> SM once per column block.
 *
 * Model: the time of a launch is the work of its busiest SM.  The grid is
 * g = min(units, C) CTAs (C = SMs x occupancy), so the busiest SM holds
 * ceil(g / sms) CTAs, and each CTA's warps run ceil(units / g) rounds of
 * ceil(nb / ks) items.  An item costs max(tensor core time, L2 time) per
 * SM, with the tensor core time at the upper end of the assumed efficiency
 * (0.45: 284 clocks for Q4_K, 569 for Q6_K,
 * kuda/backends/cuda_driver_b1/README_5090.md step 6) and the L2 time
 * (digit sector bytes of the item * ks / 4 + weight bytes of the item) / B
 * for an ASSUMED L2-to-SM rate B of 16 bytes per clock per SM (about
 * 6.6 TB/s on 170 SMs at 2.41 GHz; the RTX 5090's L2 bandwidth is not
 * published) and L1 hits for the shared digit reads.  When units >= C
 * every split puts the same ceil(C / sms) CTAs on an SM; when units < C
 * (short prompts, the last chunk of a long one) the splits differ in it,
 * which is why the CTAs per SM are counted.  Both constants are
 * assumptions, not measurements (待 RTX 5090 實測).  The smaller split
 * wins a tie (fewer barriers per unit, fewer L2 bytes).  For the 8B shapes
 * at T = 128 and C = 510 this gives ks = 1 for every Q4_K shape (4864
 * bytes per item, 304 clocks at 16 bytes per clock: the L2 time, not the
 * 284 tensor core clocks, is the item cost) and, for Q6_K, ks = 1 (N 1024)
 * or 2 (ffn_down, 8480 bytes per 569 clocks); at ks = 4 a Q6_K item would
 * move 13600 bytes, about 24 per clock, above the assumed rate.
 *
 * fixed = 1, 2 or 4 (LLM_EXT_MV_KS) fixes the split; 0 lets the model
 * choose.  A split is never more than nb.  sms < 1 counts as 1, C < 1 as
 * 1.  Returns ks; *grid gets min(units, C) (at least 1).
 */
#ifndef LLM_X_GEMM_PLAN_H
#define LLM_X_GEMM_PLAN_H

#define LLMX_GM_L2B 16              /* assumed L2->SM bytes per clock per SM */

/* per kind (0 Q4_K, 1 Q6_K): tensor core clocks per item per SM at
 * efficiency 0.45; digit bytes per item that cross L2 -> SM, in whole
 * 32-byte sectors: 8 columns x one digit slot (16 x 80 bytes, XMV_DIG of
 * x_mv_ring.h), for both kinds (the requested bytes are 8192 / 9216) */
#define LLMX_GM_DIG (8 * 16 * 80)
static const long long llmx_gm_tc[2] = { 284, 569 };
static const long long llmx_gm_dig[2] = { LLMX_GM_DIG, LLMX_GM_DIG };
/* weight bytes a warp copies per item (cp.async.cg into its own stage,
 * bypassing L1: XG4_WB / XG6_WB of x_q4k_gemm.cu / x_q6k_gemm.cu); no
 * other warp of the CTA reads them, so they are not divided by 4 / ks */
static const long long llmx_gm_wb[2] = { 2304, 3360 };

static long long llmx_gemm_units(long long Gt, long long ntb, int ks)
{
    return (Gt + 4 / ks - 1) / (4 / ks) * ntb;
}

/* model cost of split ks: the work of the busiest SM (in clocks, up to a
 * constant) */
static long long llmx_gemm_cost(int kind, long long Gt, int nb, int T, int C, int sms, int ks)
{
    long long ntb = (T + 7) / 8;
    long long units = llmx_gemm_units(Gt, ntb, ks);
    if (C < 1)
        C = 1;
    if (sms < 1)
        sms = 1;
    long long g = units < C ? units : C;
    if (g < 1)
        g = 1;
    long long path = (g + sms - 1) / sms * ((units + g - 1) / g) * (long long)((nb + ks - 1) / ks);
    long long tc = llmx_gm_tc[kind ? 1 : 0];
    long long dt = (llmx_gm_dig[kind ? 1 : 0] * ks / 4 + llmx_gm_wb[kind ? 1 : 0]) / LLMX_GM_L2B;
    return path * (tc > dt ? tc : dt);
}

static int llmx_gemm_pick(int kind, long long Gt, int nb, int T, int C, int sms, int fixed,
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
            long long cost = llmx_gemm_cost(kind, Gt, nb, T, C, sms, c);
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
