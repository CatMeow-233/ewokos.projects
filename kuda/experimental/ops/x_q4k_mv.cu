/*
 * x_q4k_mv.cu - EXPERIMENTAL (ops_x): y = W x for up to three Q4_K matrices
 * in the stable packed layout (llm.c q4k_repack: [16-row group][super-block]
 * 2304 bytes = 16 row headers of 16 B, then quants at 256 + 512 p +
 * 256 half + 8 lane), against one fp32 x.  Drop-in for q4k_gemvr and
 * q4k_gemv3r through the launch hook (llm/experimental/engine/llm_hook.inc).
 *
 * Params: (const uint8_t *W0, float *y0, int N0, const uint8_t *W1,
 *          float *y1, int N1, const uint8_t *W2, float *y2, int N2,
 *          const float *x, int K, int ks, int row0,
 *          unsigned long long *amx, int fin)
 * param sizes [8,8,4,8,8,4,8,8,4,8,4,4,4,8,4].
 * Unused matrices have N = 0.  K is a multiple of 256 (the rest of K is
 * ignored, as in the stable kernel); W* and x are 16-byte aligned (the
 * adapter checks it).  ks = 1, 2 or 4 warps per 16-row group (split-K).
 * amx != NULL fuses the exact argmax over the rows of matrix 0 (index
 * row0 + row): amx[0] collects max key (x_mv_ring.h), and when fin != 0
 * the last CTA writes the token to amx[2] (low 32 bits) and resets amx[0]
 * and amx[1] (ticket) to 0.  amx[0] and amx[1] must be 0 before the first
 * launch (zeroed scratch).
 * Non-finite x (GPU body): a super-block of x holding a NaN or an infinity
 * makes every output row NaN (its fixed-point step is NaN, x_mv_ring.h);
 * the C twin follows the stable twin instead.
 *
 * Launch: 1-D grid of at most (occupancy x SM count) CTAs, block 128 (four
 * worker warps; larger blocks are allowed, the extra warps only join the
 * barriers).  Shared memory: 47616 bytes static (47680 with the bulk ring),
 * no dynamic; with the 1 KB the driver reserves, two CTAs fit one sm_120 SM.
 *
 * GPU body (sm_120 has no native u4.s4 MMA; this kernel uses only the
 * native IMMA.16832.U8.S8): see x_mv_ring.h for the schedule, the ring and
 * the quantization of x.  Per item (one 16-row group, one super-block) a
 * lane (g = lane >> 2, t = lane & 3) owns rows g and g + 8:
 *
 *   products   for each 32-byte pair p (0..3) two m16n8k32 u8.s8 MMAs:
 *              A_lo = quant words & 0x0f0f0f0f (sub-block 2p, values 0..15)
 *              A_hi = quant words & 0xf0f0f0f0 (sub-block 2p+1, 16 x 0..15),
 *              B = the digits of x of that sub-block, column c holding
 *              digit c >> 1; the lane keeps C column 2t (digit t) of its
 *              two rows.
 *   integers   ae += s_{2p} c, ao += s_{2p+1} c (6-bit scales), then
 *              P = 16 ae + ao = 16 sum_j s_j sum_k q_jk D_t(X_jk).
 *              No int32 overflow: |c_lo| <= 32*15*128 = 61440,
 *              |c_hi| <= 32*240*128 = 983040, so |16 ae| <= 16*4*63*61440 =
 *              247,726,080 and |ao| <= 4*63*983040 = 247,726,080; every
 *              partial sum is bounded by the same, |P| <= 495,452,160 < 2^31
 *              for every legal weight and digit (|D| <= 128).
 *   floats     with h = 2^-e of the super-block, sc = h * 2^(8t-4) (exact),
 *              m_a, m_b the 6-bit mins of sub-blocks 2t, 2t+1 and S_a, S_b
 *              their x sums (x_mv_ring.h):
 *                term = (d * sc) * float(P)
 *                mt   = fma(m_b, S_b, m_a * S_a)
 *                ra   = ra + fma(-dmin, mt, term)
 *              (each operation rounded once, __fmul_rn/__fmaf_rn/__fadd_rn).
 *   rows       after the warp's slice: r = (ra_t0 + ra_t1) + (ra_t2 + ra_t3)
 *              (xor shuffles 1 then 2), then the split combine of
 *              x_mv_ring.h.
 * The emulator test kuda/experimental/ops/tests/test_x_mv_emu.cpp checks
 * this order bit for bit against a host implementation.
 *
 * C twin (sim): the scalar reference of q4kr_row_dot (same FP order as the
 * stable twin), run by thread 0 of CTA 0; the fused argmax as above.
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#include "../../libs/kuda/ops/quant.h"
#else
#include "x_gpu.h"
#endif
#include "x_mv_ring.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
/* q4kr_row_dot (kuda/libs/kuda/ops/q4k_gemv.cu), same loop and FP order */
static float x4_ref_row(const uint8_t *W, const float *x, int row, int nb)
{
    int rg = row >> 4, gr = row & 15, half = gr >> 3;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *G = W + ((size_t)rg * nb + b) * 2304;
        const uint8_t *blk = G + gr * 16;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            for (int l = 0; l < 32; l++) {
                int lane = (gr & 7) * 4 + l / 8;
                const uint8_t *q = G + 256 + (j / 2) * 512 + half * 256 +
                                   lane * 8 + (l & 7);
                int v = (j & 1) ? (*q >> 4) : (*q & 0xF);
                acc += (ds * (float)v - mm) * xb[j * 32 + l];
            }
        }
    }
    return acc;
}

__global__ void x_q4k_mv(const uint8_t *W0, float *y0, int N0,
                         const uint8_t *W1, float *y1, int N1,
                         const uint8_t *W2, float *y2, int N2,
                         const float *x, int K, int ks, int row0,
                         unsigned long long *amx, int fin)
{
    (void)ks;
    if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0)
        return;
    int nb = K > 0 ? K / 256 : 0;
    unsigned long long best = 0;
    for (int i = 0; i < N0; i++) {
        y0[i] = x4_ref_row(W0, x, i, nb);
        unsigned long long k = xam_key(y0[i], row0 + i);
        best = k > best ? k : best;
    }
    for (int i = 0; i < N1; i++)
        y1[i] = x4_ref_row(W1, x, i, nb);
    for (int i = 0; i < N2; i++)
        y2[i] = x4_ref_row(W2, x, i, nb);
    if (amx) {
        if (best > amx[0])
            amx[0] = best;
        if (fin) {
            amx[2] = (unsigned long long)(unsigned)xam_token(amx[0]);
            amx[0] = 0;
            amx[1] = 0;
        }
    }
}
#else /* GPU body */

#define X4_WB 2304                      /* weight bytes per group-super-block */
#define X4_STAGE (X4_WB + XMV_XB)       /* 3328 */
#define X4_NSLOT 4
#define X4_SLOT XMV_DIG                 /* digits; sums and step in the padding */

__global__ void XMV_BOUNDS
x_q4k_mv(const uint8_t *__restrict__ W0, float *y0, int N0,
         const uint8_t *__restrict__ W1, float *y1, int N1,
         const uint8_t *__restrict__ W2, float *y2, int N2,
         const float *__restrict__ x, int K, int ks, int row0,
         unsigned long long *amx, int fin)
{
    xmv_sched S;
    xmv_plan(S, N0, N1, N2, K, ks, X4_NSLOT);
    /* An empty launch (the hook's N = 0 no-op) still waits: under PDL the
     * next plain launch is ordered only after this grid, so this grid must
     * not finish before its predecessor has. */
    if (S.Gt == 0) {
        x_griddep_wait();
        return;
    }
    X_SHARED(uint4, s_stg, XMV_NW * XMV_S * (X4_STAGE / 16));
    X_SHARED(uint4, s_dig, XMV_NW * X4_NSLOT * (X4_SLOT / 16));
    X_SHARED(float, s_part, 2 * XMV_NW * 16);
    X_SHARED(uint64_t, s_bar, XMV_NW * XMV_S);
    const int lane = S.lane, g = lane >> 2, t = lane & 3;
    const int wk = S.worker ? S.wid : 0;
#if !X_MV_CPASYNC
    if (S.worker && lane == 0)
        for (int s = 0; s < XMV_S; s++)
            x_mbar_init(&s_bar[wk * XMV_S + s], 1);
#endif
    __syncthreads();

    xmv_cursor C;
    xmv_cursor_init(C, S, W0, W1, W2, x, X4_WB);
    X_SPTR(uint4) stg = s_stg + wk * XMV_S * (X4_STAGE / 16);
    X_SPTR(uint4) slots = s_dig + wk * X4_NSLOT * (X4_SLOT / 16);
    /* one declarator per X_SPTR: it is T * on the device */
    X_SPTR(uint4) sg0 = stg;
    X_SPTR(uint4) sg1 = stg + X4_STAGE / 16;
    X_SPTR(uint64_t) bar0 = &s_bar[wk * XMV_S];
    X_SPTR(uint64_t) bar1 = &s_bar[wk * XMV_S + 1];
    xmv_prologue(C, S, sg0, bar0, sg1, bar1, W0, W1, W2, x, X4_WB);

    const float pw = t == 0 ? 0x1p-4f : t == 1 ? 0x1p4f : t == 2 ? 0x1p12f : 0x1p20f;
    const int z4[4] = { 0, 0, 0, 0 };
    int ci = 0;
    for (int tile = (int)blockIdx.x, tc = 0; tile < S.tiles; tile += (int)gridDim.x, tc++) {
        int gl = tile * S.gtile + S.gi;
        int active = S.worker && S.L > 0 && gl < S.Gt;
        float ra0 = 0.0f, ra1 = 0.0f;
        for (int sb = S.slo; active && sb < S.shi; sb++, ci++) {
            const int st = ci & 1;                   /* XMV_S == 2 */
            const unsigned ph = (unsigned)(ci >> 1) & 1u;
            X_SPTR(uint4) sg = st ? sg1 : sg0;
            X_SPTR(uint64_t) bar = st ? bar1 : bar0;
            xmv_wait(bar, ph);
            X_SPTR(uint4) sl = slots + (S.cache ? sb - S.slo : (ci & 1)) * (X4_SLOT / 16);
            X_SPTR(float) slf = X_SCAST(float, sl);
            if (!S.cache || tile == (int)blockIdx.x)
                xmv_quant(X_SCAST(float4, sg + X4_WB / 16), X_SCAST(uint2, sl), slf, lane, 1);
            /* everything the item needs, into registers */
            uint4 h0 = sg[g], h1 = sg[g + 8];
            X_SPTR(uint2) wq = X_SCAST(uint2, sg + 16) + lane;
            uint2 w[4][2];
#pragma unroll
            for (int p = 0; p < 4; p++) {
                w[p][0] = wq[p * 64];
                w[p][1] = wq[p * 64 + 32];
            }
            X_SPTR(uint4) brow = sl + ((g >> 1) * 4 + t) * (XMV_DROW / 16);
            uint4 bq[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                bq[i] = brow[i];
            /* S_{2t}, S_{2t+1}: one aligned float2 */
            float2 xsum = *X_SCAST(float2, slf + XMV_SUM(2 * t));
            float h = slf[XMV_STEP];
            if (!X_MV_MUT(8))
                __syncwarp();
            /* the stage is free: refill it with item ci + XMV_S */
            xmv_issue(C, S, sg, bar, W0, W1, W2, x, X4_WB);

            unsigned SL0 = h0.y & 0x3f3f3f3fu;
            unsigned SH0 = (h0.w & 0x0f0f0f0fu) | ((h0.y >> 2) & 0x30303030u);
            unsigned SL1 = h1.y & 0x3f3f3f3fu;
            unsigned SH1 = (h1.w & 0x0f0f0f0fu) | ((h1.y >> 2) & 0x30303030u);
            int ae0 = 0, ao0 = 0, ae1 = 0, ao1 = 0;
#pragma unroll
            for (int p = 0; p < 4; p++) {
                uint2 a = w[p][0], b = w[p][1];
                uint32_t al[4] = { a.x & 0x0f0f0f0fu, b.x & 0x0f0f0f0fu,
                                   a.y & 0x0f0f0f0fu, b.y & 0x0f0f0f0fu };
                uint32_t ah[4] = { a.x & 0xf0f0f0f0u, b.x & 0xf0f0f0f0u,
                                   a.y & 0xf0f0f0f0u, b.y & 0xf0f0f0f0u };
                uint32_t bl[2] = { bq[p].x, bq[p].y };
                uint32_t bh[2] = { bq[p].z, bq[p].w };
                unsigned w0 = p < 2 ? SL0 : SH0, w1 = p < 2 ? SL1 : SH1;
                unsigned je = (unsigned)((2 * p) & 3), jo = je + 1u;
                if (X_MV_MUT(2))
                    jo = je;
                int c[4];
                x_mma_u8s8_16832(c, al, bl, z4);
                ae0 += (int)__byte_perm(w0, 0u, 0x4440u | je) * c[0];
                ae1 += (int)__byte_perm(w1, 0u, 0x4440u | je) * c[2];
                x_mma_u8s8_16832(c, ah, bh, z4);
                ao0 += (int)__byte_perm(w0, 0u, 0x4440u | jo) * c[0];
                ao1 += (int)__byte_perm(w1, 0u, 0x4440u | jo) * c[2];
            }
            int P0 = X_MV_MUT(10) ? ae0 + ao0 : ae0 * 16 + ao0;
            int P1 = X_MV_MUT(10) ? ae1 + ao1 : ae1 * 16 + ao1;
            float sc = __fmul_rn(h, pw);
            /* 6-bit mins of sub-blocks 2t, 2t+1 (bytes 2(t&1), +1 of the
             * low or high min word) */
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
            float mt0 = __fmaf_rn(mb0, xsum.y, __fmul_rn(ma0, xsum.x));
            float mt1 = __fmaf_rn(mb1, xsum.y, __fmul_rn(ma1, xsum.x));
            if (X_MV_MUT(5)) {
                mt0 = 0.0f;
                mt1 = 0.0f;
            }
            float d0 = x_h2f((unsigned short)(h0.x & 0xffffu));
            float dm0 = x_h2f((unsigned short)(h0.x >> 16));
            float d1 = x_h2f((unsigned short)(h1.x & 0xffffu));
            float dm1 = x_h2f((unsigned short)(h1.x >> 16));
            float term0 = __fmul_rn(__fmul_rn(d0, sc), __int2float_rn(P0));
            float term1 = __fmul_rn(__fmul_rn(d1, sc), __int2float_rn(P1));
            ra0 = __fadd_rn(ra0, __fmaf_rn(-dm0, mt0, term0));
            ra1 = __fadd_rn(ra1, __fmaf_rn(-dm1, mt1, term1));
        }
        int o1 = X_MV_MUT(3) ? 2 : 1, o2 = X_MV_MUT(3) ? 1 : 2;
        ra0 = __fadd_rn(ra0, __shfl_xor_sync(0xffffffffu, ra0, o1));
        ra1 = __fadd_rn(ra1, __shfl_xor_sync(0xffffffffu, ra1, o1));
        ra0 = __fadd_rn(ra0, __shfl_xor_sync(0xffffffffu, ra0, o2));
        ra1 = __fadd_rn(ra1, __shfl_xor_sync(0xffffffffu, ra1, o2));
        xmv_store(S, tile, tc & 1, ra0, ra1, s_part, y0, N0, y1, N1, y2, N2, row0, amx);
    }
    xmv_finish(amx, fin);
}

#undef X4_WB
#undef X4_STAGE
#undef X4_NSLOT
#undef X4_SLOT
#endif /* GPU body */

#ifdef __cplusplus
}
#endif
