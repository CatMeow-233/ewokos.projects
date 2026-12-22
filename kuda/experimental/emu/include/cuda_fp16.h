/*
 * cuda_fp16.h - emulator stand-in for the CUDA half-precision header, found
 * through -I kuda/experimental/emu/include when a stable kernel file
 * (kuda/libs/kuda/ops/quant.h includes <cuda_fp16.h> outside KUDA_SIM) is
 * compiled by the SIMT emulator.  Only what the kernels use: the storage
 * type and exact conversions (IEEE binary16, round to nearest even).
 */
#ifndef KUDA_EMU_CUDA_FP16_H
#define KUDA_EMU_CUDA_FP16_H

#ifndef KUDA_EMU
#error "emu/include/cuda_fp16.h is only for the SIMT emulator"
#endif

#include <stdint.h>
#include <string.h>

struct __half {
    unsigned short x;
};
typedef __half half;

static inline __half __ushort_as_half(unsigned short u)
{
    __half h;
    h.x = u;
    return h;
}
static inline unsigned short __half_as_ushort(__half h) { return h.x; }

static inline float __half2float(__half h)
{
    uint32_t sign = (uint32_t)(h.x & 0x8000u) << 16;
    uint32_t e = (h.x >> 10) & 0x1fu, m = h.x & 0x3ffu, u;
    if (e == 0) {
        if (m == 0) {
            u = sign;
        } else { /* subnormal: normalise */
            int k = 0;
            while (!(m & 0x400u)) {
                m <<= 1;
                k++;
            }
            u = sign | ((uint32_t)(127 - 15 + 1 - k) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        u = sign | 0x7f800000u | (m << 13);
    } else {
        u = sign | ((e - 15 + 127) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline __half __float2half(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t a = u & 0x7fffffffu;
    unsigned short r;
    if (a > 0x7f800000u) {
        r = (unsigned short)(sign | 0x7e00u);
    } else if (a >= 0x477ff000u) { /* rounds to >= 65520: inf */
        r = (unsigned short)(sign | 0x7c00u);
    } else if (a < 0x38800000u) { /* below the smallest normal half */
        float af;
        memcpy(&af, &a, 4);
        /* units of 2^-24, exact in double, nearbyint rounds to even */
        double v = __builtin_nearbyint((double)af * 16777216.0);
        r = (unsigned short)(sign | (uint32_t)v);
    } else {
        uint32_t v = ((a >> 13) - (112u << 10));
        uint32_t rem = a & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (v & 1u)))
            v++;
        r = (unsigned short)(sign | v);
    }
    __half h;
    h.x = r;
    return h;
}

#endif /* KUDA_EMU_CUDA_FP16_H */
