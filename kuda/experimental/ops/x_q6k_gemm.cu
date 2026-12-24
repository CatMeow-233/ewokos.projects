/*
 * x_q6k_gemm.cu - EXPERIMENTAL (ops_x): Y = W X for T columns of x against
 * one Q6_K matrix in the stable packed layout (as x_q6k_mv.cu), for the
 * engine's multi-column slot q6k_gemm (W, x, y, T, N, K) through the launch
 * hook (llm/experimental/engine/llm_x_mv.inc).  The engine passes this slot
 * only for the packed layout (never with the padded 212-byte Q6_K one,
 * llm.c w_gemvN: q6_pad ? NULL : f_q6k_gemm); the adapter requires the
 * packed layout before it hands the slot out.
 *
 * Params: (const uint8_t *W, const float *x, const uint8_t *dig, float *y,
 *          int T, int N, int K, int ks)
 * param sizes [8,8,8,8,4,4,4,4].
 * Same contract as x_q4k_gemm.cu (digit slots of x_xquant.cu, K a multiple
 * of 256, 16-byte aligned W and dig, ks 1/2/4, block 128).
 * Shared memory: 27392 bytes static, no dynamic.
 *
 * GPU body (schedule in x_mv_ring.h, "multi-column shell").  x_q6k_mv
 * already fills all 8 MMA columns with one x (two scale groups x four
 * digits), so the columns of x are not paired here: per item the lane
 * builds the A fragments of the 8 slots (6-bit codes), their int8 scales
 * and d once, and runs x_q6k_mv's per-item arithmetic (bias MMA, main MMA,
 * integer sums, float epilogue) for each of the XGM_TB columns of the unit
 * with that column's B and step.  The lane sums and the split combine are
 * x_q6k_mv's, so every column is bit for bit x_q6k_mv's result for that x
 * column at the same ks (tests/test_x_gemm_emu.cpp); the overflow bounds
 * are x_q6k_mv's.
 *
 * C twin (sim): x_q6k_mv's C twin (the scalar order of the stable twin),
 * once per column.
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#else
#include "x_gpu.h"
#endif
#include "x_mv_ring.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void x_q6k_gemm(const uint8_t *W, const float *x, const uint8_t *dig, float *y,
                           int T, int N, int K, int ks)
{
    (void)dig;
    if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0)
        return;
    for (int t = 0; t < T; t++)
        x_q6k_mv(W, y + (size_t)t * (N > 0 ? N : 0), N, NULL, NULL, 0, NULL, NULL, 0,
                 x + (size_t)t * (K > 0 ? K : 0), K, ks, 0, NULL, 0);
}
#else /* GPU body */

#define XG6_WB 3360                     /* weight bytes per group-super-block */
/* 6-bit code bytes of one A register (x_q6k_mv.cu X6_U) */
#define XG6_U(q, h) (((q) & 0x0f0f0f0fu) | ((h) & 0x30303030u))

__global__ void XGM_BOUNDS
x_q6k_gemm(const uint8_t *__restrict__ W, const float *__restrict__ x,
           const uint8_t *__restrict__ dig, float *y, int T, int N, int K, int ks)
{
    (void)x;
    xmv_sched S;
    xmv_plan(S, N, 0, 0, K, ks, 0);
    xgm_sched U;
    xgm_plan(U, S, T);
    if (S.Gt == 0 || U.ntb == 0)
        return;
    X_SHARED(uint4, s_stg, XMV_NW * XMV_S * (XG6_WB / 16));
    X_SHARED(float, s_part, 2 * XMV_NW * 16);
    const int lane = S.lane, g = lane >> 2, t = lane & 3;
    const int wk = S.worker ? S.wid : 0;
    X_SPTR(uint4) stg = s_stg + wk * XMV_S * (XG6_WB / 16);
    /* one declarator per X_SPTR: it is T * on the device */
    X_SPTR(uint4) sg0 = stg;
    X_SPTR(uint4) sg1 = stg + XG6_WB / 16;
    xgm_cursor C;
    xgm_prologue(C, S, U, sg0, sg1, W, XG6_WB);

    const int gsel = t >> 1;
    /* B of the lane: digit g & 3 of scale group g >> 2, live when that group
     * is the one of the lane's k-range (group t >> 1); the others are 0 */
    const int live = X_MV_MUT(12) ? 1 : ((g >> 2) == gsel);
    const int bofs = ((g & 3) * 4 + t) * XMV_DROW;
    const int she = 24 - 8 * gsel, sho = 8 - 8 * gsel;
    const float pw = (t & 1) ? 65536.0f : 1.0f;
    const int z4[4] = { 0, 0, 0, 0 };
    const uint32_t m32[4] = { 0xe0e0e0e0u, 0xe0e0e0e0u, 0xe0e0e0e0u, 0xe0e0e0e0u };
    const int nb = S.nb;
    int ci = 0, pc = 0;
    for (int u = (int)blockIdx.x; u < U.units; u += (int)gridDim.x) {
        const int tile = u / U.ntb, tok0 = (u - tile * U.ntb) * XGM_TB;
        const int gl = tile * S.gtile + S.gi;
        const int active = S.worker && S.L > 0 && gl < S.Gt;
        float ra[XGM_TB][2];
#pragma unroll
        for (int j = 0; j < XGM_TB; j++)
            ra[j][0] = ra[j][1] = 0.0f;
        for (int sb = S.slo; active && sb < S.shi; sb++, ci++) {
            X_SPTR(uint4) sg = (ci & 1) ? sg1 : sg0;
            if (!X_MV_MUT(7))
                x_cp_async_wait<XMV_S - 1>();
            __syncwarp();
            X_SPTR(uint2) ql = X_SCAST(uint2, sg + 18) + lane;   /* byte 288 */
            X_SPTR(uint2) qh = X_SCAST(uint2, sg + 146) + lane;  /* byte 2336 */
            uint2 Q[4][2], H[2][2];
#pragma unroll
            for (int pl = 0; pl < 4; pl++) {
                Q[pl][0] = ql[pl * 64];
                Q[pl][1] = ql[pl * 64 + 32];
            }
#pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                H[nh][0] = qh[nh * 64];
                H[nh][1] = qh[nh * 64 + 32];
            }
            uint4 sc0 = sg[g], sc1 = sg[g + 8];
            X_SPTR(unsigned short) dp = X_SCAST(unsigned short, sg + 16);
            unsigned short dd0 = dp[g], dd1 = dp[g + 8];
            if (!X_MV_MUT(8))
                __syncwarp();
            xgm_issue(C, S, U, sg, W, XG6_WB);

            /* A fragments and scales of the 8 slots, for every column */
            uint32_t a[8][4];
            int s0[8], s1[8];
#pragma unroll
            for (int nh = 0; nh < 2; nh++) {
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    const int sig = nh * 4 + s, pl = nh * 2 + (s & 1);
                    uint2 qa = Q[pl][0], qb = Q[pl][1], ha = H[nh][0], hb = H[nh][1];
                    if (s >= 2) {
                        qa.x >>= 4; qa.y >>= 4; qb.x >>= 4; qb.y >>= 4;
                    }
                    if (s == 0) {
                        ha.x <<= 4; ha.y <<= 4; hb.x <<= 4; hb.y <<= 4;
                    } else if (s == 1) {
                        ha.x <<= 2; ha.y <<= 2; hb.x <<= 2; hb.y <<= 2;
                    } else if (s == 3) {
                        ha.x >>= 2; ha.y >>= 2; hb.x >>= 2; hb.y >>= 2;
                    }
                    a[sig][0] = XG6_U(qa.x, ha.x);
                    a[sig][1] = XG6_U(qb.x, hb.x);
                    a[sig][2] = XG6_U(qa.y, ha.y);
                    a[sig][3] = XG6_U(qb.y, hb.y);
                    const int wi = nh * 2 + (s >> 1);
                    unsigned r0 = wi == 0 ? sc0.x : wi == 1 ? sc0.y : wi == 2 ? sc0.z : sc0.w;
                    unsigned r1 = wi == 0 ? sc1.x : wi == 1 ? sc1.y : wi == 2 ? sc1.z : sc1.w;
                    const int sh = (s & 1) ? sho : she;
                    s0[sig] = (int)(r0 << sh) >> 24;
                    s1[sig] = (int)(r1 << sh) >> 24;
                }
            }
            const float dA = x_h2f(dd0), dB = x_h2f(dd1);

#pragma unroll
            for (int j = 0; j < XGM_TB; j++) {
                const int tk = tok0 + j;
                const uint8_t *slot = xgm_slot(dig, X_MV_MUT(20) ? tk + 1 : tk, T, nb, sb);
                uint4 bq[4];
                if (live) {
                    const uint4 *brow = (const uint4 *)(slot + bofs);
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        bq[i] = x_ldg(brow + i);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        bq[i] = make_uint4(0u, 0u, 0u, 0u);
                }
                float h = x_ldg((const float *)slot + XMV_STEP);
                int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
#pragma unroll
                for (int sig = 0; sig < 8; sig++) {
                    uint4 bb = bq[sig >> 1];
                    uint32_t b[2] = { (sig & 1) ? bb.z : bb.x, (sig & 1) ? bb.w : bb.y };
                    int zb[4], c[4];
                    if (X_MV_MUT(11)) {
                        zb[0] = zb[1] = zb[2] = zb[3] = 0;
                    } else {
                        x_mma_s8s8_16832(zb, m32, b, z4);
                    }
                    x_mma_u8s8_16832(c, a[sig], b, zb);
                    lo0 += s0[sig] * c[0];
                    hi0 += s0[sig] * c[1];
                    lo1 += s1[sig] * c[2];
                    hi1 += s1[sig] * c[3];
                }
                float sc = __fmul_rn(h, pw);
                float f0 = __fmaf_rn(__int2float_rn(hi0), 256.0f, __int2float_rn(lo0));
                float f1 = __fmaf_rn(__int2float_rn(hi1), 256.0f, __int2float_rn(lo1));
                ra[j][0] = __fadd_rn(ra[j][0], __fmul_rn(__fmul_rn(dA, sc), f0));
                ra[j][1] = __fadd_rn(ra[j][1], __fmul_rn(__fmul_rn(dB, sc), f1));
            }
        }
        int o1 = X_MV_MUT(3) ? 2 : 1, o2 = X_MV_MUT(3) ? 1 : 2;
#pragma unroll
        for (int j = 0; j < XGM_TB; j++) {
            float r0 = ra[j][0], r1 = ra[j][1];
            r0 = __fadd_rn(r0, __shfl_xor_sync(0xffffffffu, r0, o1));
            r1 = __fadd_rn(r1, __shfl_xor_sync(0xffffffffu, r1, o1));
            r0 = __fadd_rn(r0, __shfl_xor_sync(0xffffffffu, r0, o2));
            r1 = __fadd_rn(r1, __shfl_xor_sync(0xffffffffu, r1, o2));
            const int tk = tok0 + j;
            const int on = tk < T;
            xmv_store(S, tile, pc & 1, r0, r1, s_part, y + (long long)(on ? tk : 0) * N,
                      on ? N : 0, (float *)0, 0, (float *)0, 0, 0,
                      (unsigned long long *)0);
            pc++;
        }
    }
}

#undef XG6_WB
#undef XG6_U
#endif /* GPU body */

#ifdef __cplusplus
}
#endif
