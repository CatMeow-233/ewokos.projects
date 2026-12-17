/*
 * q6k_row.cu - dequantize one row of a Q6_K [K, N] tensor to fp32 y[K]
 * (embedding lookup).  One thread per 256-weight super-block.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef KUDACC_QC
__global__ void q6k_row(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * nb + b) * 210;
    float d = qk_h2f(qk_rd16(blk + 208));
    float *yb = y + b * 256;
    for (int n = 0; n < 256; n += 128) {
        const uint8_t *ql = blk + n / 2;
        const uint8_t *qh = blk + 128 + n / 4;
        const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            yb[n + l]      = d * (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0);
            yb[n + l + 32] = d * (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1);
            yb[n + l + 64] = d * (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2);
            yb[n + l + 96] = d * (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3);
        }
    }
}
#else
/* Workgroup-cooperative Q6_K row dequant (q6k_row.comp): one unit = 8
 * positions x 4 slots of one half block, 8 units per super-block; threads
 * grid-stride over units.  Word reads at even byte offsets and the
 * f*(q-32) FP order match the .comp exactly (bit-identical emb rows). */
__device__ static inline uint32_t q6r_word(const uint8_t *W, uint32_t off)
{
    uint32_t p = off >> 2;
    const uint32_t *w = (const uint32_t *)W;
    return (off & 2u) != 0u ? (w[p] >> 16) | (w[p + 1u] << 16) : w[p];
}
__global__ void __launch_bounds__(64) q6k_row(const uint8_t *W, float *y, int row, int K)
{
    uint32_t nb = (uint32_t)K / 256u;
    uint32_t units = nb * 8u;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t u = blockIdx.x * blockDim.x + threadIdx.x; u < units; u += stride) {
        uint32_t b = u >> 3;
        uint32_t hf = (u >> 2) & 1u;
        uint32_t lg = u & 3u;
        uint32_t l0 = lg * 8u;
        uint32_t blk = ((uint32_t)row * nb + b) * 210u;
        uint32_t dw = *(const uint32_t *)(W + ((blk + 208u) & ~3u));
        float d = qk_h2f((uint16_t)((blk & 2u) != 0u ? dw >> 16 : dw & 65535u));
        uint32_t slo = q6r_word(W, blk + 192u + hf * 8u);
        uint32_t shi = q6r_word(W, blk + 196u + hf * 8u);
        uint32_t ss = (lg >> 1) * 8u;
        float f0 = d * (float)((int)(slo << (24u - ss)) >> 24);
        float f1 = d * (float)((int)(slo << (8u - ss)) >> 24);
        float f2 = d * (float)((int)(shi << (24u - ss)) >> 24);
        float f3 = d * (float)((int)(shi << (8u - ss)) >> 24);
        uint32_t qo = blk + hf * 64u + l0;
        uint32_t ho = blk + 128u + hf * 32u + l0;
        uint32_t ob = b * 256u + hf * 128u + l0;
        {
            uint32_t qa = q6r_word(W, qo + 0u);
            uint32_t qb = q6r_word(W, qo + 32u);
            uint32_t qh = q6r_word(W, ho + 0u);
            y[ob + 0u] = f0 * (float)((int)(((qa & 255u) & 15u) | (((qh & 255u) & 3u) << 4)) - 32);
            y[ob + 32u] = f1 * (float)((int)(((qb & 255u) & 15u) | ((((qh & 255u) >> 2) & 3u) << 4)) - 32);
            y[ob + 64u] = f2 * (float)((int)(((qa & 255u) >> 4) | ((((qh & 255u) >> 4) & 3u) << 4)) - 32);
            y[ob + 96u] = f3 * (float)((int)(((qb & 255u) >> 4) | (((qh & 255u) >> 6) << 4)) - 32);
            y[ob + 1u] = f0 * (float)((int)((((qa >> 8u) & 255u) & 15u) | ((((qh >> 8u) & 255u) & 3u) << 4)) - 32);
            y[ob + 33u] = f1 * (float)((int)((((qb >> 8u) & 255u) & 15u) | (((((qh >> 8u) & 255u) >> 2) & 3u) << 4)) - 32);
            y[ob + 65u] = f2 * (float)((int)((((qa >> 8u) & 255u) >> 4) | (((((qh >> 8u) & 255u) >> 4) & 3u) << 4)) - 32);
            y[ob + 97u] = f3 * (float)((int)((((qb >> 8u) & 255u) >> 4) | ((((qh >> 8u) & 255u) >> 6) << 4)) - 32);
            y[ob + 2u] = f0 * (float)((int)((((qa >> 16u) & 255u) & 15u) | ((((qh >> 16u) & 255u) & 3u) << 4)) - 32);
            y[ob + 34u] = f1 * (float)((int)((((qb >> 16u) & 255u) & 15u) | (((((qh >> 16u) & 255u) >> 2) & 3u) << 4)) - 32);
            y[ob + 66u] = f2 * (float)((int)((((qa >> 16u) & 255u) >> 4) | (((((qh >> 16u) & 255u) >> 4) & 3u) << 4)) - 32);
            y[ob + 98u] = f3 * (float)((int)((((qb >> 16u) & 255u) >> 4) | ((((qh >> 16u) & 255u) >> 6) << 4)) - 32);
            y[ob + 3u] = f0 * (float)((int)((((qa >> 24u) & 255u) & 15u) | ((((qh >> 24u) & 255u) & 3u) << 4)) - 32);
            y[ob + 35u] = f1 * (float)((int)((((qb >> 24u) & 255u) & 15u) | (((((qh >> 24u) & 255u) >> 2) & 3u) << 4)) - 32);
            y[ob + 67u] = f2 * (float)((int)((((qa >> 24u) & 255u) >> 4) | (((((qh >> 24u) & 255u) >> 4) & 3u) << 4)) - 32);
            y[ob + 99u] = f3 * (float)((int)((((qb >> 24u) & 255u) >> 4) | ((((qh >> 24u) & 255u) >> 6) << 4)) - 32);
        }
        {
            uint32_t qa = q6r_word(W, qo + 4u);
            uint32_t qb = q6r_word(W, qo + 36u);
            uint32_t qh = q6r_word(W, ho + 4u);
            y[ob + 4u] = f0 * (float)((int)(((qa & 255u) & 15u) | (((qh & 255u) & 3u) << 4)) - 32);
            y[ob + 36u] = f1 * (float)((int)(((qb & 255u) & 15u) | ((((qh & 255u) >> 2) & 3u) << 4)) - 32);
            y[ob + 68u] = f2 * (float)((int)(((qa & 255u) >> 4) | ((((qh & 255u) >> 4) & 3u) << 4)) - 32);
            y[ob + 100u] = f3 * (float)((int)(((qb & 255u) >> 4) | (((qh & 255u) >> 6) << 4)) - 32);
            y[ob + 5u] = f0 * (float)((int)((((qa >> 8u) & 255u) & 15u) | ((((qh >> 8u) & 255u) & 3u) << 4)) - 32);
            y[ob + 37u] = f1 * (float)((int)((((qb >> 8u) & 255u) & 15u) | (((((qh >> 8u) & 255u) >> 2) & 3u) << 4)) - 32);
            y[ob + 69u] = f2 * (float)((int)((((qa >> 8u) & 255u) >> 4) | (((((qh >> 8u) & 255u) >> 4) & 3u) << 4)) - 32);
            y[ob + 101u] = f3 * (float)((int)((((qb >> 8u) & 255u) >> 4) | ((((qh >> 8u) & 255u) >> 6) << 4)) - 32);
            y[ob + 6u] = f0 * (float)((int)((((qa >> 16u) & 255u) & 15u) | ((((qh >> 16u) & 255u) & 3u) << 4)) - 32);
            y[ob + 38u] = f1 * (float)((int)((((qb >> 16u) & 255u) & 15u) | (((((qh >> 16u) & 255u) >> 2) & 3u) << 4)) - 32);
            y[ob + 70u] = f2 * (float)((int)((((qa >> 16u) & 255u) >> 4) | (((((qh >> 16u) & 255u) >> 4) & 3u) << 4)) - 32);
            y[ob + 102u] = f3 * (float)((int)((((qb >> 16u) & 255u) >> 4) | ((((qh >> 16u) & 255u) >> 6) << 4)) - 32);
            y[ob + 7u] = f0 * (float)((int)((((qa >> 24u) & 255u) & 15u) | ((((qh >> 24u) & 255u) & 3u) << 4)) - 32);
            y[ob + 39u] = f1 * (float)((int)((((qb >> 24u) & 255u) & 15u) | (((((qh >> 24u) & 255u) >> 2) & 3u) << 4)) - 32);
            y[ob + 71u] = f2 * (float)((int)((((qa >> 24u) & 255u) >> 4) | (((((qh >> 24u) & 255u) >> 4) & 3u) << 4)) - 32);
            y[ob + 103u] = f3 * (float)((int)((((qb >> 24u) & 255u) >> 4) | ((((qh >> 24u) & 255u) >> 6) << 4)) - 32);
        }
    }
}
#endif /* KUDACC_QC */

#if ((defined(KUDACC_PORTABLE) && !defined(KUDACC_RV)) || defined(KUDA_SIM)) && !defined(KUDACC_QC)
/* 212-byte padded layout (engine q6k_repack_pad): same byte-wise dequant,
 * block stride 212 keeps every block 4-byte aligned for the gemv twin.
 * Omitted on QC together with q6k_gemvw: the pair enables the engine's
 * padded repack, which bypasses the cooperative q6k_gemv. */
__global__ void q6k_roww(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * nb + b) * 212;
    float d = qk_h2f(qk_rd16(blk + 208));
    float *yb = y + b * 256;
    for (int n = 0; n < 256; n += 128) {
        const uint8_t *ql = blk + n / 2;
        const uint8_t *qh = blk + 128 + n / 4;
        const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            yb[n + l]      = d * (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0);
            yb[n + l + 32] = d * (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1);
            yb[n + l + 64] = d * (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2);
            yb[n + l + 96] = d * (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3);
        }
    }
}
#endif

__global__ void q6k_rowr(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    int rg = row >> 4, gr = row & 15;
    const uint8_t *G = W + ((size_t)rg * nb + b) * 3360;
    float d = qk_h2f(qk_rd16(G + 256 + gr * 2));
    float *yb = y + b * 256;
    for (int n = 0; n < 256; n += 128) {
        int nh = n / 128;
        const int8_t *sc = (const int8_t *)(G + gr * 16) + nh * 8;
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            yb[n + l]      = d * (float)sc[is]     * (float)qk_q6qr(G, gr, nh, l, 0);
            yb[n + l + 32] = d * (float)sc[is + 2] * (float)qk_q6qr(G, gr, nh, l, 1);
            yb[n + l + 64] = d * (float)sc[is + 4] * (float)qk_q6qr(G, gr, nh, l, 2);
            yb[n + l + 96] = d * (float)sc[is + 6] * (float)qk_q6qr(G, gr, nh, l, 3);
        }
    }
}

#ifdef __cplusplus
}
#endif