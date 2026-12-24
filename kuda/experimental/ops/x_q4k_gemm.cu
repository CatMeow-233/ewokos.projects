/*
 * x_q4k_gemm.cu - EXPERIMENTAL (ops_x): Y = W X for T columns of x against
 * one Q4_K matrix in the stable packed layout (as x_q4k_mv.cu), for the
 * engine's multi-column slot q4k_gemm (W, x, y, T, N, K) through the launch
 * hook (llm/experimental/engine/llm_x_mv.inc).
 *
 * Params: (const uint8_t *W, const float *x, const uint8_t *dig, float *y,
 *          int T, int N, int K, int ks)
 * param sizes [8,8,8,8,4,4,4,4].
 * x holds T columns of K floats, y T columns of N floats (column t at
 * x + t * K, y + t * N).  dig holds the digit slots of x written by
 * x_xquant.cu for the same x, T and K (the GPU body reads only dig; the C
 * twin computes from x and checks the tags of dig).  K is a multiple of 256, W and dig 16-byte aligned,
 * ks = 1, 2 or 4 warps per 16-row group (split-K), as in x_q4k_mv.
 *
 * Launch: 1-D grid (any size; units are taken grid-stride), block 128 (the
 * four worker warps; the nvcc build declares __launch_bounds__(128), so no
 * larger block).  Shared memory: 18944 bytes static, no dynamic.
 *
 * GPU body (schedule in x_mv_ring.h, "multi-column shell").  Per item the
 * lane decodes once what x_q4k_mv decodes per item: the A fragments
 * (quant words & 0x0f0f0f0f and & 0xf0f0f0f0 of the four 32-byte pairs),
 * the 6-bit scales of its rows g and g + 8 for every sub-block, the mins of
 * sub-blocks 2t, 2t + 1 and d, dmin.  Then for each pair of columns
 * (t0, t0 + 1) of the unit it loads B with column c = 2 n + j holding digit
 * n of column t0 + j (lane g reads the slot of column t0 + (g & 1), row
 * (g >> 1, t)), so one m16n8k32 u8.s8 MMA covers both columns:
 * C columns 2t, 2t + 1 are digit t of columns t0, t0 + 1, the digit of
 * x_q4k_mv's lane t (whose B repeats digit c >> 1 in both columns).  The
 * integer and float epilogue of x_q4k_mv follows unchanged for each column
 * (its step h and min sums S_2t, S_2t+1 from that column's slot), and so do
 * the lane sums and the split combine (xmv_store, one call per column).
 * Every column is therefore bit for bit x_q4k_mv's result for that x
 * column at the same ks (tests/test_x_gemm_emu.cpp).  Overflow bounds are
 * those of x_q4k_mv: each MMA still covers one 32-wide sub-block.
 *
 * C twin (sim): x_q4k_mv's C twin (the scalar order of the stable twin),
 * once per column; a column whose digit slots do not carry x_xquant's
 * check tag for that x column is NaN (x_mv_ring.h, sim twins).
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
__global__ void x_q4k_gemm(const uint8_t *W, const float *x, const uint8_t *dig, float *y,
                           int T, int N, int K, int ks)
{
    if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0)
        return;
    if (N <= 0) /* empty launch: the digit scratch may be smaller than T * nb slots */
        return;
    for (int t = 0; t < T; t++) {
        float *yt = y + (size_t)t * (N > 0 ? N : 0);
        x_q4k_mv(W, yt, N, NULL, NULL, 0, NULL, NULL, 0, x + (size_t)t * (K > 0 ? K : 0), K, ks,
                 0, NULL, 0);
        if (!xgm_sim_col_ok(dig, x, t, K))
            for (int i = 0; i < N; i++)
                yt[i] = NAN;
    }
}
#else /* GPU body */

#define XG4_WB 2304                     /* weight bytes per group-super-block */

__global__ void XGM_BOUNDS
x_q4k_gemm(const uint8_t *__restrict__ W, const float *__restrict__ x,
           const uint8_t *__restrict__ dig, float *y, int T, int N, int K, int ks)
{
    (void)x;
    xmv_sched S;
    xmv_plan(S, N, 0, 0, K, ks, 0);
    xgm_sched U;
    xgm_plan(U, S, T);
    if (S.Gt == 0 || U.ntb == 0)
        return;
    X_SHARED(uint4, s_stg, XMV_NW * XMV_S * (XG4_WB / 16));
    X_SHARED(float, s_part, 2 * XMV_NW * 16);
    const int lane = S.lane, g = lane >> 2, t = lane & 3;
    const int wk = S.worker ? S.wid : 0;
    X_SPTR(uint4) stg = s_stg + wk * XMV_S * (XG4_WB / 16);
    /* one declarator per X_SPTR: it is T * on the device */
    X_SPTR(uint4) sg0 = stg;
    X_SPTR(uint4) sg1 = stg + XG4_WB / 16;
    xgm_cursor C;
    xgm_prologue(C, S, U, sg0, sg1, W, XG4_WB);

    const float pw = t == 0 ? 0x1p-4f : t == 1 ? 0x1p4f : t == 2 ? 0x1p12f : 0x1p20f;
    const int z4[4] = { 0, 0, 0, 0 };
    /* the column of the lane's B (g & 1 of the pair) */
    const int bj = X_MV_MUT(20) ? ((g & 1) ^ 1) : (g & 1);
    const int brow_off = ((g >> 1) * 4 + t) * XMV_DROW;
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
            uint4 h0 = sg[g], h1 = sg[g + 8];
            X_SPTR(uint2) wq = X_SCAST(uint2, sg + 16) + lane;
            uint2 w[4][2];
#pragma unroll
            for (int p = 0; p < 4; p++) {
                w[p][0] = wq[p * 64];
                w[p][1] = wq[p * 64 + 32];
            }
            if (!X_MV_MUT(8))
                __syncwarp();
            /* the stage is free: refill it with item ci + XMV_S */
            xgm_issue(C, S, U, sg, W, XG4_WB);

            /* everything of the item that does not depend on the column */
            unsigned SL0 = h0.y & 0x3f3f3f3fu;
            unsigned SH0 = (h0.w & 0x0f0f0f0fu) | ((h0.y >> 2) & 0x30303030u);
            unsigned SL1 = h1.y & 0x3f3f3f3fu;
            unsigned SH1 = (h1.w & 0x0f0f0f0fu) | ((h1.y >> 2) & 0x30303030u);
            uint32_t al[4][4], ah[4][4];
            int se0[4], se1[4], so0[4], so1[4];
#pragma unroll
            for (int p = 0; p < 4; p++) {
                uint2 a = w[p][0], b = w[p][1];
                al[p][0] = a.x & 0x0f0f0f0fu;
                al[p][1] = b.x & 0x0f0f0f0fu;
                al[p][2] = a.y & 0x0f0f0f0fu;
                al[p][3] = b.y & 0x0f0f0f0fu;
                ah[p][0] = a.x & 0xf0f0f0f0u;
                ah[p][1] = b.x & 0xf0f0f0f0u;
                ah[p][2] = a.y & 0xf0f0f0f0u;
                ah[p][3] = b.y & 0xf0f0f0f0u;
                unsigned w0 = p < 2 ? SL0 : SH0, w1 = p < 2 ? SL1 : SH1;
                unsigned je = (unsigned)((2 * p) & 3), jo = je + 1u;
                if (X_MV_MUT(2))
                    jo = je;
                se0[p] = (int)__byte_perm(w0, 0u, 0x4440u | je);
                se1[p] = (int)__byte_perm(w1, 0u, 0x4440u | je);
                so0[p] = (int)__byte_perm(w0, 0u, 0x4440u | jo);
                so1[p] = (int)__byte_perm(w1, 0u, 0x4440u | jo);
            }
            unsigned ML0 = h0.z & 0x3f3f3f3fu;
            unsigned MH0 = ((h0.w >> 4) & 0x0f0f0f0fu) | ((h0.z >> 2) & 0x30303030u);
            unsigned ML1 = h1.z & 0x3f3f3f3fu;
            unsigned MH1 = ((h1.w >> 4) & 0x0f0f0f0fu) | ((h1.z >> 2) & 0x30303030u);
            unsigned ms0 = t < 2 ? ML0 : MH0, ms1 = t < 2 ? ML1 : MH1;
            int sh = 16 * (t & 1);
            float ma0 = __int2float_rn((int)((ms0 >> sh) & 63u));
            float mb0 = __int2float_rn((int)((ms0 >> (sh + 8)) & 63u));
            float ma1 = __int2float_rn((int)((ms1 >> sh) & 63u));
            float mb1 = __int2float_rn((int)((ms1 >> (sh + 8)) & 63u));
            float d0 = x_h2f((unsigned short)(h0.x & 0xffffu));
            float dm0 = x_h2f((unsigned short)(h0.x >> 16));
            float d1 = x_h2f((unsigned short)(h1.x & 0xffffu));
            float dm1 = x_h2f((unsigned short)(h1.x >> 16));

#pragma unroll
            for (int q = 0; q < XGM_TB / 2; q++) {
                const int ta = tok0 + 2 * q;
                const uint8_t *sb_b = xgm_slot(dig, ta + bj, T, nb, sb);
                const uint4 *brow = (const uint4 *)(sb_b + brow_off);
                uint4 bq[4];
#pragma unroll
                for (int i = 0; i < 4; i++)
                    bq[i] = x_ldg(brow + i);
                /* step and S_{2t}, S_{2t+1} of both columns */
                const float *f0 = (const float *)xgm_slot(dig, ta, T, nb, sb);
                const float *f1 = (const float *)xgm_slot(dig, ta + 1, T, nb, sb);
                float2 xs0 = x_ldg((const float2 *)(f0 + XMV_SUM(2 * t)));
                float2 xs1 = x_ldg((const float2 *)(f1 + XMV_SUM(2 * t)));
                float hA = x_ldg(f0 + XMV_STEP);
                float hB = X_MV_MUT(22) ? hA : x_ldg(f1 + XMV_STEP);
                int ae[2][2] = { { 0, 0 }, { 0, 0 } }, ao[2][2] = { { 0, 0 }, { 0, 0 } };
#pragma unroll
                for (int p = 0; p < 4; p++) {
                    uint32_t bl[2] = { bq[p].x, bq[p].y };
                    uint32_t bh[2] = { bq[p].z, bq[p].w };
                    int c[4];
                    x_mma_u8s8_16832(c, al[p], bl, z4);
                    ae[0][0] += se0[p] * c[0];
                    ae[1][0] += se0[p] * c[1];
                    ae[0][1] += se1[p] * c[2];
                    ae[1][1] += se1[p] * c[3];
                    x_mma_u8s8_16832(c, ah[p], bh, z4);
                    ao[0][0] += so0[p] * c[0];
                    ao[1][0] += so0[p] * c[1];
                    ao[0][1] += so1[p] * c[2];
                    ao[1][1] += so1[p] * c[3];
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    float h = j ? hB : hA;
                    float2 xs = j ? xs1 : xs0;
                    int P0 = X_MV_MUT(10) ? ae[j][0] + ao[j][0] : ae[j][0] * 16 + ao[j][0];
                    int P1 = X_MV_MUT(10) ? ae[j][1] + ao[j][1] : ae[j][1] * 16 + ao[j][1];
                    float sc = __fmul_rn(h, pw);
                    float mt0 = __fmaf_rn(mb0, xs.y, __fmul_rn(ma0, xs.x));
                    float mt1 = __fmaf_rn(mb1, xs.y, __fmul_rn(ma1, xs.x));
                    if (X_MV_MUT(5)) {
                        mt0 = 0.0f;
                        mt1 = 0.0f;
                    }
                    float term0 = __fmul_rn(__fmul_rn(d0, sc), __int2float_rn(P0));
                    float term1 = __fmul_rn(__fmul_rn(d1, sc), __int2float_rn(P1));
                    ra[2 * q + j][0] = __fadd_rn(ra[2 * q + j][0], __fmaf_rn(-dm0, mt0, term0));
                    ra[2 * q + j][1] = __fadd_rn(ra[2 * q + j][1], __fmaf_rn(-dm1, mt1, term1));
                }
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
            const int live = tk < T;
            xmv_store(S, tile, pc & 1, r0, r1, s_part, y + (long long)(live ? tk : 0) * N,
                      live ? N : 0, (float *)0, 0, (float *)0, 0, 0,
                      (unsigned long long *)0);
            pc++;
        }
    }
}

#undef XG4_WB
#endif /* GPU body */

#ifdef __cplusplus
}
#endif
