/*
 * x_q6k_mv.cu - EXPERIMENTAL (ops_x): y = W x for up to three Q6_K matrices
 * in the stable packed layout (llm.c q6k_repack: [16-row group][super-block]
 * 3360 bytes = 16 x 16 int8 scales, 16 fp16 d at 256, ql at 288 +
 * 512 plane + 256 half + 8 lane, qh at 2336 + 512 nh + 256 half + 8 lane),
 * against one fp32 x.  Drop-in for q6k_gemvr and q6k_gemv3r through the
 * launch hook (llm/experimental/engine/llm_hook.inc).
 *
 * Params: (const uint8_t *W0, float *y0, int N0, const uint8_t *W1,
 *          float *y1, int N1, const uint8_t *W2, float *y2, int N2,
 *          const float *x, int K, int ks, int row0,
 *          unsigned long long *amx, int fin)
 * param sizes [8,8,4,8,8,4,8,8,4,8,4,4,4,8,4].
 * Same contract as x_q4k_mv.cu (K a multiple of 256, 16-byte aligned W*
 * and x, ks 1/2/4, fused argmax over matrix 0 with amx/fin).  The packed
 * group-super-block is 3360 = 16 * 210 bytes, so it stays 16-byte aligned
 * and moves with aligned bulk (or 16-byte cp.async) copies.
 * Non-finite x (GPU body): a super-block of x holding a NaN or an infinity
 * makes every output row NaN (its fixed-point step is NaN, x_mv_ring.h),
 * also where the stable q6k_gemvr stays finite; the C twin follows the
 * stable twin instead.
 * Shared memory: 45888 bytes static (45952 with the bulk ring), no dynamic.  Block 128 (larger blocks
 * allowed: the extra warps only join the barriers).
 *
 * GPU body (native IMMA.16832.U8.S8 and .S8.S8 only; schedule, ring and x
 * quantization in x_mv_ring.h).  Per item a lane (g = lane >> 2,
 * t = lane & 3) owns rows g and g + 8.  Each of the 8 slots sigma = 4 nh + s
 * (32 weights, x[32 sigma .. 32 sigma + 31]) is one m16n8k32 MMA:
 *
 *   A          the 6-bit codes u = (ql nibble) | (qh 2 bits << 4), 0..63,
 *              one per byte (two LOP3 per register, shifts by slot);
 *   B          column c = 4 * grp + n holds digit n of the slot's x values
 *              of scale group grp (k in the group), 0 elsewhere; the lanes
 *              whose k-range is in the other group read a zero row;
 *   bias       Z = mma_s8s8(-32 everywhere, B, 0) = -32 * sum_k B[k][c];
 *              D = mma_u8s8(A, B, Z) = sum_k (u_k - 32) B[k][c], exact.
 *   integers   lane t keeps columns 2t, 2t+1 (group t >> 1, digits
 *              2(t & 1) and 2(t & 1) + 1): lo += s c0, hi += s c1 per row
 *              with the int8 scale s of that slot and group.
 *              No int32 overflow: |D| <= 16*32*128 = 65536 (and the
 *              partial u*B sum <= 16*63*128 = 129024), so
 *              |lo|, |hi| <= 8*128*65536 = 67,108,864 < 2^31.
 *   floats     sc = h * 65536^(t & 1) (exact), h = 2^-e of the super-block:
 *                f  = fma(float(hi), 256, float(lo))
 *                ra = ra + (d * sc) * f
 *   rows       r = (ra_t0 + ra_t1) + (ra_t2 + ra_t3), then the split
 *              combine of x_mv_ring.h.
 * test_x_mv_emu.cpp checks this order bit for bit against a host
 * implementation.
 *
 * C twin (sim): the scalar reference of q6kr_row_dot (same FP order as the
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
/* q6kr_row_dot (kuda/libs/kuda/ops/q6k_gemv.cu), same loop and FP order */
static float x6_ref_row(const uint8_t *W, const float *x, int row, int nb)
{
    int rg = row >> 4, gr = row & 15;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *G = W + ((size_t)rg * nb + b) * 3360;
        float d = qk_h2f(qk_rd16(G + 256 + gr * 2));
        const float *xb = x + b * 256;
        for (int n = 0; n < 256; n += 128) {
            int nh = n / 128;
            const int8_t *sc = (const int8_t *)(G + gr * 16) + nh * 8;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float dot = (float)sc[is]     * (float)qk_q6qr(G, gr, nh, l, 0) * xb[n + l]
                          + (float)sc[is + 2] * (float)qk_q6qr(G, gr, nh, l, 1) * xb[n + l + 32]
                          + (float)sc[is + 4] * (float)qk_q6qr(G, gr, nh, l, 2) * xb[n + l + 64]
                          + (float)sc[is + 6] * (float)qk_q6qr(G, gr, nh, l, 3) * xb[n + l + 96];
                acc += d * dot;
            }
        }
    }
    return acc;
}

__global__ void x_q6k_mv(const uint8_t *W0, float *y0, int N0,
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
        y0[i] = x6_ref_row(W0, x, i, nb);
        unsigned long long k = xam_key(y0[i], row0 + i);
        best = k > best ? k : best;
    }
    for (int i = 0; i < N1; i++)
        y1[i] = x6_ref_row(W1, x, i, nb);
    for (int i = 0; i < N2; i++)
        y2[i] = x6_ref_row(W2, x, i, nb);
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

#define X6_WB 3360                      /* weight bytes per group-super-block */
#define X6_STAGE (X6_WB + XMV_XB)       /* 4384 */
#define X6_NSLOT 2
#define X6_SLOT XMV_DIG                 /* digits; the step in the padding */

/* 6-bit code bytes of one A register: q nibble (shifted by the slot) in
 * bits 0..3, qh bits (shifted) in 4..5 */
#define X6_U(q, h) (((q) & 0x0f0f0f0fu) | ((h) & 0x30303030u))

__global__ void XMV_BOUNDS
x_q6k_mv(const uint8_t *__restrict__ W0, float *y0, int N0,
         const uint8_t *__restrict__ W1, float *y1, int N1,
         const uint8_t *__restrict__ W2, float *y2, int N2,
         const float *__restrict__ x, int K, int ks, int row0,
         unsigned long long *amx, int fin)
{
    xmv_sched S;
    xmv_plan(S, N0, N1, N2, K, ks, X6_NSLOT);
    /* An empty launch (the hook's N = 0 no-op) still waits: under PDL the
     * next plain launch is ordered only after this grid, so this grid must
     * not finish before its predecessor has. */
    if (S.Gt == 0) {
        x_griddep_wait();
        return;
    }
    X_SHARED(uint4, s_stg, XMV_NW * XMV_S * (X6_STAGE / 16));
    X_SHARED(uint4, s_dig, XMV_NW * X6_NSLOT * (X6_SLOT / 16));
    X_SHARED(uint4, s_zero, 4);
    X_SHARED(float, s_part, 2 * XMV_NW * 16);
    X_SHARED(uint64_t, s_bar, XMV_NW * XMV_S);
    const int lane = S.lane, g = lane >> 2, t = lane & 3;
    const int wk = S.worker ? S.wid : 0;
    if (threadIdx.x < 4)
        s_zero[threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
#if !X_MV_CPASYNC
    if (S.worker && lane == 0)
        for (int s = 0; s < XMV_S; s++)
            x_mbar_init(&s_bar[wk * XMV_S + s], 1);
#endif
    __syncthreads();

    xmv_cursor C;
    xmv_cursor_init(C, S, W0, W1, W2, x, X6_WB);
    X_SPTR(uint4) stg = s_stg + wk * XMV_S * (X6_STAGE / 16);
    X_SPTR(uint4) slots = s_dig + wk * X6_NSLOT * (X6_SLOT / 16);
    /* one declarator per X_SPTR: it is T * on the device */
    X_SPTR(uint4) sg0 = stg;
    X_SPTR(uint4) sg1 = stg + X6_STAGE / 16;
    X_SPTR(uint64_t) bar0 = &s_bar[wk * XMV_S];
    X_SPTR(uint64_t) bar1 = &s_bar[wk * XMV_S + 1];
    xmv_prologue(C, S, sg0, bar0, sg1, bar1, W0, W1, W2, x, X6_WB);

    const int gsel = t >> 1;
    /* B of the lane: digit g & 3 of scale group g >> 2, live when that group
     * is the one of the lane's k-range (group t >> 1) */
    const int live = X_MV_MUT(12) ? 1 : ((g >> 2) == gsel);
    const int bofs = ((g & 3) * 4 + t) * (XMV_DROW / 16);
    /* int8 scale byte gsel (even slots) or 2 + gsel (odd slots) of a word */
    const int she = 24 - 8 * gsel, sho = 8 - 8 * gsel;
    const float pw = (t & 1) ? 65536.0f : 1.0f;
    const int z4[4] = { 0, 0, 0, 0 };
    const uint32_t m32[4] = { 0xe0e0e0e0u, 0xe0e0e0e0u, 0xe0e0e0e0u, 0xe0e0e0e0u };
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
            X_SPTR(uint4) sl = slots + (S.cache ? sb - S.slo : (ci & 1)) * (X6_SLOT / 16);
            X_SPTR(float) slf = X_SCAST(float, sl);
            if (!S.cache || tile == (int)blockIdx.x)
                xmv_quant(X_SCAST(float4, sg + X6_WB / 16), X_SCAST(uint2, sl), slf, lane, 0);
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
            X_SPTR(uint4) brow = live ? sl + bofs : (X_SPTR(uint4))s_zero;
            uint4 bq[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                bq[i] = brow[i];
            float h = slf[XMV_STEP];
            if (!X_MV_MUT(8))
                __syncwarp();
            xmv_issue(C, S, sg, bar, W0, W1, W2, x, X6_WB);

            int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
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
                    uint32_t a[4] = { X6_U(qa.x, ha.x), X6_U(qb.x, hb.x),
                                      X6_U(qa.y, ha.y), X6_U(qb.y, hb.y) };
                    uint4 bb = bq[sig >> 1];
                    uint32_t b[2] = { (sig & 1) ? bb.z : bb.x, (sig & 1) ? bb.w : bb.y };
                    int zb[4], c[4];
                    if (X_MV_MUT(11)) {
                        zb[0] = zb[1] = zb[2] = zb[3] = 0;
                    } else {
                        x_mma_s8s8_16832(zb, m32, b, z4);
                    }
                    x_mma_u8s8_16832(c, a, b, zb);
                    const int wi = nh * 2 + (s >> 1);
                    unsigned r0 = wi == 0 ? sc0.x : wi == 1 ? sc0.y : wi == 2 ? sc0.z : sc0.w;
                    unsigned r1 = wi == 0 ? sc1.x : wi == 1 ? sc1.y : wi == 2 ? sc1.z : sc1.w;
                    const int sh = (s & 1) ? sho : she;
                    int s0 = (int)(r0 << sh) >> 24, s1 = (int)(r1 << sh) >> 24;
                    lo0 += s0 * c[0];
                    hi0 += s0 * c[1];
                    lo1 += s1 * c[2];
                    hi1 += s1 * c[3];
                }
            }
            float sc = __fmul_rn(h, pw);
            float f0 = __fmaf_rn(__int2float_rn(hi0), 256.0f, __int2float_rn(lo0));
            float f1 = __fmaf_rn(__int2float_rn(hi1), 256.0f, __int2float_rn(lo1));
            ra0 = __fadd_rn(ra0, __fmul_rn(__fmul_rn(x_h2f(dd0), sc), f0));
            ra1 = __fadd_rn(ra1, __fmul_rn(__fmul_rn(x_h2f(dd1), sc), f1));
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

#undef X6_WB
#undef X6_STAGE
#undef X6_NSLOT
#undef X6_SLOT
#undef X6_U
#endif /* GPU body */

#ifdef __cplusplus
}
#endif
