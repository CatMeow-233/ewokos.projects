/*
 * iquant_gemv.h - device helpers shared by the i-quant GEMV kernels
 * (iq2xxs / iq2xs / iq3xxs / iq3s / iq1s / iq1m / iq4xs / iq4nl).
 * Single source: nvcc compiles these as __device__ inline; under KUDA_SIM
 * the shim turns __device__ into nothing and they are plain C inline.
 * The math mirrors iquant.c (q4o src/quant.cpp port) byte for byte; the
 * codebook grids arrive as kernel params (uploaded buffers), never as
 * device globals, so no loader relocation is needed.
 */
#ifndef KUDA_OPS_IQUANT_GEMV_H
#define KUDA_OPS_IQUANT_GEMV_H

#include <stdint.h>

/* byte j of a grid entry as a signed int8 value (iquant.c g8) */
__device__ static inline float iqg8(const uint8_t *p, int j)
{
    int v = p[j];
    return (float)(v > 127 ? v - 256 : v);
}

/* per-coordinate sign from a ksigns_iq2xs mask (kmask_iq2xs[j] == 1<<j) */
__device__ static inline float iqsgn(uint8_t signs, int j)
{
    return (signs & (1 << j)) ? -1.0f : 1.0f;
}

/* little-endian uint32 from the byte stream (iquant.c read_le16 pair) */
__device__ static inline uint32_t iqrd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* IQ1_S / IQ1_M grid offset (iquant.c kIq1sDelta) */
#define IQ1S_DELTA 0.125f

#endif /* KUDA_OPS_IQUANT_GEMV_H */