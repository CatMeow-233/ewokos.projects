/*
 * q4k_row.cu - dequantize one row of a Q4_K [K, N] tensor to fp32 y[K]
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
__global__ void q4k_row(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * nb + b) * 144;
    float d = qk_h2f(qk_rd16(blk));
    float dmin = qk_h2f(qk_rd16(blk + 2));
    const uint8_t *sc = blk + 4;
    const uint8_t *qs = blk + 16;
    float *yb = y + b * 256;
    for (int j = 0; j < 8; j++) {
        float s, m;
        qk_scale_min(sc, j, &s, &m);
        float ds = d * s, mm = dmin * m;
        const uint8_t *q = qs + (j / 2) * 32;
        if (j & 1) {
            for (int l = 0; l < 32; l++)
                yb[j * 32 + l] = ds * (float)(q[l] >> 4) - mm;
        } else {
            for (int l = 0; l < 32; l++)
                yb[j * 32 + l] = ds * (float)(q[l] & 0xF) - mm;
        }
    }
}
#else
/* Workgroup-cooperative Q4_K row dequant (q4k_row.comp): 64 lanes per
 * super-block, lane li owns weights [li*4, li*4+4); grid-stride over the
 * blocks.  Byte extracts and the d*s*v - dmin*m FP order match the .comp
 * exactly, so the embedding row is bit-identical to generate.c. */
__device__ static inline uint32_t q4r_byte(const uint8_t *W, uint32_t off)
{
    return (*(const uint32_t *)(W + (off & ~3u)) >> ((off & 3u) * 8u)) & 255u;
}
__global__ void __launch_bounds__(64) q4k_row(const uint8_t *W, float *y, int row, int K)
{
    uint32_t li = threadIdx.x;
    uint32_t nb = (uint32_t)K / 256u;
    uint32_t j = li >> 3;
    uint32_t sel = (j & 1u) != 0u ? 4u : 0u;
    for (uint32_t b = blockIdx.x; b < nb; b += gridDim.x) {
        uint32_t blk = ((uint32_t)row * nb + b) * 144u;
        uint32_t h0 = *(const uint32_t *)(W + blk);
        float d = qk_h2f((uint16_t)(h0 & 65535u));
        float dmin = qk_h2f((uint16_t)(h0 >> 16));
        float s, m;
        if (j < 4u) {
            s = (float)(q4r_byte(W, blk + 4u + j) & 63u);
            m = (float)(q4r_byte(W, blk + 8u + j) & 63u);
        } else {
            uint32_t sj4 = q4r_byte(W, blk + 8u + j);
            s = (float)((sj4 & 15u) | ((q4r_byte(W, blk + j) >> 6) << 4));
            m = (float)((sj4 >> 4) | ((q4r_byte(W, blk + 4u + j) >> 6) << 4));
        }
        uint32_t qw = *(const uint32_t *)(W + (blk + 16u + (j >> 1) * 32u + (li & 7u) * 4u));
        for (uint32_t i = 0u; i < 4u; i++) {
            uint32_t v = (qw >> (i * 8u + sel)) & 15u;
            y[b * 256u + li * 4u + i] = d * s * (float)v - dmin * m;
        }
    }
}
#endif /* KUDACC_QC */

__global__ void q4k_rowr(const uint8_t *W, float *y, int row, int K)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 256;
    if (b >= nb)
        return;
    int rg = row >> 4, gr = row & 15, half = gr >> 3;
    const uint8_t *G = W + ((size_t)rg * nb + b) * 2304;
    const uint8_t *blk = G + gr * 16;
    float d = qk_h2f(qk_rd16(blk));
    float dmin = qk_h2f(qk_rd16(blk + 2));
    const uint8_t *sc = blk + 4;
    float *yb = y + b * 256;
    for (int j = 0; j < 8; j++) {
        float s, m;
        qk_scale_min(sc, j, &s, &m);
        float ds = d * s, mm = dmin * m;
        for (int l = 0; l < 32; l++) {
            int lane = (gr & 7) * 4 + l / 8;
            const uint8_t *q = G + 256 + (j / 2) * 512 + half * 256 +
                               lane * 8 + (l & 7);
            int v = (j & 1) ? (*q >> 4) : (*q & 0xF);
            yb[j * 32 + l] = ds * (float)v - mm;
        }
    }
}

#ifdef __cplusplus
}
#endif