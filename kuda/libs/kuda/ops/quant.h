/*
 * quant.h - device helpers shared by the Q4_K/Q6_K quantized kernels.
 * Single source: nvcc compiles these as __device__ inline; under KUDA_SIM
 * the shim turns __device__ into nothing and they are plain C inline.
 * Block layouts transcribed from ggml-common.h (block_q4_K / block_q6_K).
 */
#ifndef KUDA_OPS_QUANT_H
#define KUDA_OPS_QUANT_H

#include <stdint.h>
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#else
#include <cuda_fp16.h>
/* block-scale decode on the GPU hot path: one F2F, no divergence */
#define qk_h2f_hw(h) __half2float(__ushort_as_half((unsigned short)(h)))
#endif

__device__ static inline float qk_h2f(uint16_t h)
{
#ifdef KUDA_SIM
    /* the sim shim has no cuda_fp16, so it keeps the reference bit arithmetic */
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        exp = 127 - 15 + 1;
        while (mant != 0 && !(mant & 0x400u)) {
            mant <<= 1;
            exp--;
        }
        uint32_t sub = sign | (exp << 23) | ((mant & 0x3ffu) << 13);
        x = mant == 0 ? sign : sub;
    } else if (exp == 0x1f) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = x;
    return cvt.f;
#else
    /* every device compiler here lowers __half2float to one hardware
     * conversion (nvcc HADD2.F32, kudacc HADD2.F32 via nir_intrinsic_h2f) */
    return qk_h2f_hw(h);
#endif
}

__device__ static inline uint16_t qk_rd16(const uint8_t *p)
{
#ifdef KUDACC_PORTABLE
    return *(const uint16_t *)p;
#else
    return (uint16_t)(p[0] | (p[1] << 8));
#endif
}

__device__ static inline float qk_packed_h2f(uint16_t h)
{
#ifdef KUDA_SIM
    return qk_h2f(h);
#else
    return qk_h2f_hw(h);
#endif
}

/* 6-bit packed scale/min of Q4_K sub-block j (0..7) from the 12 scale bytes */
__device__ static inline void qk_scale_min(const uint8_t *sc, int j,
                                           float *s, float *m)
{
    uint32_t su, mu;
    if (j < 4) {
        su = sc[j] & 63;
        mu = sc[j + 4] & 63;
    } else {
        su = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        mu = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    *s = (float)su;
    *m = (float)mu;
}

/* Same as qk_scale_min, from the 12 scale bytes already loaded as 3 words */
__device__ static inline void qk_scale_min_w(uint32_t w0, uint32_t w1,
                                             uint32_t w2, int j,
                                             float *s, float *m)
{
    uint32_t su, mu;
    if (j < 4) {
        su = (w0 >> (8 * j)) & 63;
        mu = (w1 >> (8 * j)) & 63;
    } else {
        int sh = 8 * (j - 4);
        uint32_t bj4 = (w2 >> sh) & 0xff;   /* sc[j + 4] */
        uint32_t bjm = (w0 >> sh) & 0xff;   /* sc[j - 4] */
        uint32_t bj = (w1 >> sh) & 0xff;    /* sc[j]     */
        su = (bj4 & 0xF) | ((bjm >> 6) << 4);
        mu = (bj4 >> 4) | ((bj >> 6) << 4);
    }
    *s = (float)su;
    *m = (float)mu;
}

/* Q6_K signed 6-bit quant: slot 0..3 of lane l within a 128-weight group */
__device__ static inline int qk_q6q(const uint8_t *ql, const uint8_t *qh,
                                    int l, int slot)
{
    uint8_t byte = ql[l + (slot & 1) * 32];
    int v = (slot >> 1) ? (byte >> 4) : (byte & 0xF);
    v |= ((qh[l] >> (2 * slot)) & 3) << 4;
    return v - 32;
}

__device__ static inline int qk_q6qr(const uint8_t *G, int gr, int nh,
                                     int l, int slot)
{
    int half = gr >> 3, lane = (gr & 7) * 4 + (l >> 3);
    int off = lane * 8 + (l & 7);
    const uint8_t *q = G + 288 + (nh * 2 + (slot & 1)) * 512 + half * 256 + off;
    const uint8_t *h = G + 2336 + nh * 512 + half * 256 + off;
    int v = (slot >> 1) ? (*q >> 4) : (*q & 0xF);
    v |= ((*h >> (2 * slot)) & 3) << 4;
    return v - 32;
}

#endif /* KUDA_OPS_QUANT_H */
