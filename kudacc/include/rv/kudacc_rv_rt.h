/*
 * kudacc_rv_rt.h - Freestanding RV64/RVV device runtime library for kudacc-rv.
 *
 * Included by generated kudacc_rv_kernels.c translation units instead of
 * embedding hundreds of lines of escaped C string literals inside rv_c.c.
 *
 * Contents:
 *   1. CUDA vector types (kfe_float2..kfe_uchar4), FP16 / Zfh helpers, bitops
 *   2. Math helpers: IEEE-754 NaN-safe kfe_fmaxf/kfe_fminf (__builtin_fmaxf/fminf),
 *      fast transcendental polynomials (with negative-base safe kfe_fast_powf_rt)
 *   3. RVV warp sum/max reductions, atomic CAS/F32/F64 helpers
 *   4. Parameterized RVV hot-loop primitives:
 *        - kfe_rvv_dot{1,2,4}_f32_{m1,m2,m4} (for warp_row_dot)
 *        - kfe_rvv_arg{max,min}_f32_{m1,m2,m4,m8} + split-red merge (for block_argmax_red)
 *   5. Freestanding memcpy/memset fallbacks
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDACC_RV_RT_H
#define KUDACC_RV_RT_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __riscv_vector
#include <riscv_vector.h>
#ifdef __riscv_zvfh
static inline vfloat32m1_t kfe_rvv_i8_scale_m1(vint8mf4_t q, _Float16 d, size_t vl) {
    return __riscv_vfwmul_vf_f32m1(__riscv_vfwcvt_f_x_v_f16mf2(q, vl), d, vl);
}
static inline vfloat32m2_t kfe_rvv_i8_scale_m2(vint8mf2_t q, _Float16 d, size_t vl) {
    return __riscv_vfwmul_vf_f32m2(__riscv_vfwcvt_f_x_v_f16m1(q, vl), d, vl);
}
static inline vfloat32m4_t kfe_rvv_i8_scale_m4(vint8m1_t q, _Float16 d, size_t vl) {
    return __riscv_vfwmul_vf_f32m4(__riscv_vfwcvt_f_x_v_f16m2(q, vl), d, vl);
}
#else
static inline vfloat32m1_t kfe_rvv_i8_scale_m1(vint8mf4_t q, float d, size_t vl) {
    return __riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_x_v_f32m1(__riscv_vsext_vf4_i32m1(q, vl), vl), d, vl);
}
static inline vfloat32m2_t kfe_rvv_i8_scale_m2(vint8mf2_t q, float d, size_t vl) {
    return __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(__riscv_vsext_vf4_i32m2(q, vl), vl), d, vl);
}
static inline vfloat32m4_t kfe_rvv_i8_scale_m4(vint8m1_t q, float d, size_t vl) {
    return __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(__riscv_vsext_vf4_i32m4(q, vl), vl), d, vl);
}
#endif
#endif /* __riscv_vector */

#include "rvk_image.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif
#ifndef NAN
#define NAN (__builtin_nanf(""))
#endif

#define KFE_YIELD_DONE    0
#define KFE_YIELD_BARRIER 1
#define KFE_YIELD_WARP    2

/* ---- CUDA vector types --------------------------------------------------- */
typedef struct __attribute__((aligned(8)))  { float x, y; } kfe_float2;
typedef struct __attribute__((aligned(16))) { float x, y, z, _pad; } kfe_float3;
typedef struct __attribute__((aligned(16))) { float x, y, z, w; } kfe_float4;
typedef struct __attribute__((aligned(16))) { double x, y; } kfe_double2;
typedef struct __attribute__((aligned(16))) { double x, y, z, _pad; } kfe_double3;
typedef struct __attribute__((aligned(16))) { double x, y, z, w; } kfe_double4;
typedef struct __attribute__((aligned(8)))  { int32_t x, y; } kfe_int2;
typedef struct __attribute__((aligned(16))) { int32_t x, y, z, _pad; } kfe_int3;
typedef struct __attribute__((aligned(16))) { int32_t x, y, z, w; } kfe_int4;
typedef struct __attribute__((aligned(8)))  { uint32_t x, y; } kfe_uint2;
typedef struct __attribute__((aligned(16))) { uint32_t x, y, z, _pad; } kfe_uint3;
typedef struct __attribute__((aligned(16))) { uint32_t x, y, z, w; } kfe_uint4;
typedef struct __attribute__((aligned(4)))  { int16_t x, y; } kfe_short2;
typedef struct __attribute__((aligned(8)))  { int16_t x, y, z, _pad; } kfe_short3;
typedef struct __attribute__((aligned(8)))  { int16_t x, y, z, w; } kfe_short4;
typedef struct __attribute__((aligned(4)))  { uint16_t x, y; } kfe_ushort2;
typedef struct __attribute__((aligned(8)))  { uint16_t x, y, z, _pad; } kfe_ushort3;
typedef struct __attribute__((aligned(8)))  { uint16_t x, y, z, w; } kfe_ushort4;
typedef struct __attribute__((aligned(4)))  { uint16_t x, y; } kfe_half2;
typedef struct __attribute__((aligned(8)))  { uint16_t x, y, z, _pad; } kfe_half3;
typedef struct __attribute__((aligned(8)))  { uint16_t x, y, z, w; } kfe_half4;
typedef struct __attribute__((aligned(2)))  { int8_t x, y; } kfe_char2;
typedef struct __attribute__((aligned(4)))  { int8_t x, y, z, _pad; } kfe_char3;
typedef struct __attribute__((aligned(4)))  { int8_t x, y, z, w; } kfe_char4;
typedef struct __attribute__((aligned(2)))  { uint8_t x, y; } kfe_uchar2;
typedef struct __attribute__((aligned(4)))  { uint8_t x, y, z, _pad; } kfe_uchar3;
typedef struct __attribute__((aligned(4)))  { uint8_t x, y, z, w; } kfe_uchar4;

/* ---- FP16 / rounding / byte-perm helpers --------------------------------- */
static inline float kfe_h2f(uint16_t h) {
#ifdef __riscv_zfh
    _Float16 fh;
    __builtin_memcpy(&fh, &h, 2);
    return (float)fh;
#else
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t r;
    if (e == 0) {
        if (m == 0) r = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            r = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        r = s | 0x7F800000u | (m << 13);
    } else {
        r = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    __builtin_memcpy(&f, &r, 4);
    return f;
#endif
}

static inline uint16_t kfe_f2h(float f) {
#ifdef __riscv_zfh
    _Float16 fh = (_Float16)f;
    uint16_t h;
    __builtin_memcpy(&h, &fh, 2);
    return h;
#else
    uint32_t x;
    __builtin_memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 112;
    uint32_t m = x & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x00800000u) >> (1 - e);
        return (uint16_t)(s | ((m + 0x1000u) >> 13));
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7C00u | (m ? 0x0200u : 0u));
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
#endif
}

static inline int32_t kfe_f2i_rn(float f) {
    int32_t r;
#if defined(__riscv) && defined(__riscv_flen) && __riscv_flen >= 32
    __asm__("fcvt.w.s %0, %1, rne" : "=r"(r) : "f"(f));
#else
    r = (int32_t)(f >= 0.0f ? (f + 0.5f) : (f - 0.5f));
#endif
    return r;
}

static inline uint32_t kfe_byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    uint8_t bytes[8] = {
        (uint8_t)(a), (uint8_t)(a >> 8), (uint8_t)(a >> 16), (uint8_t)(a >> 24),
        (uint8_t)(b), (uint8_t)(b >> 8), (uint8_t)(b >> 16), (uint8_t)(b >> 24)
    };
    uint32_t res = 0;
    for (int i = 0; i < 4; i++) {
        uint32_t sel = (s >> (4 * i)) & 0xFu;
        uint8_t v = (sel < 8u) ? bytes[sel]
                               : ((bytes[sel & 7u] & 0x80u) ? 0xFFu : 0x00u);
        res |= ((uint32_t)v) << (8 * i);
    }
    return res;
}

/* ---- CUDA __dp4a (4-way 8-bit integer dot-product accumulate) ------------ */
static inline int32_t kfe_dp4a_ss(uint32_t a, uint32_t b, int32_t c) {
    int32_t a0 = (int32_t)(int8_t)(a & 0xFFu);
    int32_t a1 = (int32_t)(int8_t)((a >> 8) & 0xFFu);
    int32_t a2 = (int32_t)(int8_t)((a >> 16) & 0xFFu);
    int32_t a3 = (int32_t)(int8_t)((a >> 24) & 0xFFu);
    int32_t b0 = (int32_t)(int8_t)(b & 0xFFu);
    int32_t b1 = (int32_t)(int8_t)((b >> 8) & 0xFFu);
    int32_t b2 = (int32_t)(int8_t)((b >> 16) & 0xFFu);
    int32_t b3 = (int32_t)(int8_t)((b >> 24) & 0xFFu);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}
static inline uint32_t kfe_dp4a_uu(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t a0 = a & 0xFFu, a1 = (a >> 8) & 0xFFu, a2 = (a >> 16) & 0xFFu, a3 = (a >> 24) & 0xFFu;
    uint32_t b0 = b & 0xFFu, b1 = (b >> 8) & 0xFFu, b2 = (b >> 16) & 0xFFu, b3 = (b >> 24) & 0xFFu;
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}
static inline int32_t kfe_dp4a_su(uint32_t a, uint32_t b, int32_t c) {
    int32_t a0 = (int32_t)(int8_t)(a & 0xFFu);
    int32_t a1 = (int32_t)(int8_t)((a >> 8) & 0xFFu);
    int32_t a2 = (int32_t)(int8_t)((a >> 16) & 0xFFu);
    int32_t a3 = (int32_t)(int8_t)((a >> 24) & 0xFFu);
    int32_t b0 = (int32_t)(b & 0xFFu);
    int32_t b1 = (int32_t)((b >> 8) & 0xFFu);
    int32_t b2 = (int32_t)((b >> 16) & 0xFFu);
    int32_t b3 = (int32_t)((b >> 24) & 0xFFu);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}
static inline int32_t kfe_dp4a_us(uint32_t a, uint32_t b, int32_t c) {
    return kfe_dp4a_su(b, a, c);
}
static inline uint32_t kfe_pack_c4(kfe_char4 v) {
    return ((uint32_t)(uint8_t)v.x) | ((uint32_t)(uint8_t)v.y << 8) |
           ((uint32_t)(uint8_t)v.z << 16) | ((uint32_t)(uint8_t)v.w << 24);
}
static inline uint32_t kfe_pack_uc4(kfe_uchar4 v) {
    return ((uint32_t)v.x) | ((uint32_t)v.y << 8) |
           ((uint32_t)v.z << 16) | ((uint32_t)v.w << 24);
}

/* ---- Scalar & fast transcendental math helpers --------------------------- */
static inline float kfe_sqrtf(float x) { return __builtin_sqrtf(x); }
static inline float kfe_rsqrtf(float x) { return 1.0f / __builtin_sqrtf(x); }
/* IEEE-754 NaN-safe fmaxf/fminf (maps to single RV64F fmax.s / fmin.s instruction) */
static inline float kfe_fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
static inline float kfe_fminf(float a, float b) { return __builtin_fminf(a, b); }

static inline float kfe_fast_expf(float x) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    float xc = kfe_fminf(kfe_fmaxf(x, -88.02969f), 88.722839f);
    float t  = xc * 0x1.715476p+0f;
    float s  = t + 0x1.8p+23f;
    int32_t ki; __builtin_memcpy(&ki, &s, 4);
    ki -= 0x4b400000;
    float kf = s - 0x1.8p+23f;
    float r  = (xc - kf * 0x1.62e000p-1f) - kf * 0x1.0bfbe8p-15f;
    float p  = 1.0f + r * (1.0f + r * (0.5f + r * (0x1.555556p-3f +
               r * (0x1.555556p-5f + r * (0x1.111112p-7f + r * 0x1.6c16c2p-10f)))));
    uint32_t bits = (uint32_t)(ki + 127) << 23;
    float pow2k;
    __builtin_memcpy(&pow2k, &bits, 4);
    return p * pow2k;
}
static inline float kfe_fast_exp2f(float x) {
    return kfe_fast_expf(x * 0x1.62e430p-1f);
}
static inline float kfe_fast_tanhf(float x) {
    float ax = __builtin_fabsf(x);
    float e  = kfe_fast_expf(-2.0f * ax);
    float y  = (1.0f - e) / (1.0f + e);
    return __builtin_copysignf(y, x);
}
static inline float kfe_fast_log2f(float x) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    uint32_t u; __builtin_memcpy(&u, &x, 4);
    int32_t e = ((int32_t)(u - 0x3f3504f3u)) >> 23;
    uint32_t mb = u - ((uint32_t)e << 23);
    float m; __builtin_memcpy(&m, &mb, 4);
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float lnm = (2.0f * y) * (1.0f + y2 * (0x1.555556p-2f + y2 * (0x1.99999ap-3f + y2 * 0x1.249249p-3f)));
    return (float)e + lnm * 0x1.715476p+0f;
}
static inline float kfe_fast_logf(float x) {
    return kfe_fast_log2f(x) * 0x1.62e430p-1f;
}
/* Safe fast powf: handles a <= 0 (negative bases, 0^b) via exact libm rt->powf_fn */
static inline float kfe_fast_powf_rt(float a, float b, const kuda_rv_rt_t *rt) {
    if (__builtin_expect(a <= 0.0f, 0)) {
        if (rt && rt->powf_fn) return rt->powf_fn(a, b);
        if (a == 0.0f) return (b == 0.0f) ? 1.0f : (b > 0.0f ? 0.0f : INFINITY);
        return NAN;
    }
    return kfe_fast_exp2f(b * kfe_fast_log2f(a));
}
#define kfe_fast_powf(a, b) kfe_fast_powf_rt((a), (b), _rt)

static inline float kfe_fast_sinf(float x) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    float t  = x * 0x1.45f306p-1f;
    float s  = t + 0x1.8p+23f;
    int32_t qi; __builtin_memcpy(&qi, &s, 4);
    qi -= 0x4b400000;
    float qf = s - 0x1.8p+23f;
    float r  = ((x - qf * 0x1.920000p+0f) - qf * 0x1.fb4000p-12f) - qf * 0x1.4442d2p-24f;
    float r2 = r * r;
    float sv = r + r * r2 * (-0x1.555556p-3f + r2 * (0x1.111112p-7f - r2 * 0x1.a01a02p-13f));
    float cv = 1.0f + r2 * (-0.5f + r2 * (0x1.555556p-5f + r2 * (-0x1.6c16c2p-10f + r2 * 0x1.a01a02p-16f)));
    float v  = (qi & 1) ? cv : sv;
    return (qi & 2) ? -v : v;
}
static inline float kfe_fast_cosf(float x) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    float t  = x * 0x1.45f306p-1f;
    float s  = t + 0x1.8p+23f;
    int32_t qi; __builtin_memcpy(&qi, &s, 4);
    qi -= 0x4b400000;
    float qf = s - 0x1.8p+23f;
    float r  = ((x - qf * 0x1.920000p+0f) - qf * 0x1.fb4000p-12f) - qf * 0x1.4442d2p-24f;
    float r2 = r * r;
    float sv = r + r * r2 * (-0x1.555556p-3f + r2 * (0x1.111112p-7f - r2 * 0x1.a01a02p-13f));
    float cv = 1.0f + r2 * (-0.5f + r2 * (0x1.555556p-5f + r2 * (-0x1.6c16c2p-10f + r2 * 0x1.a01a02p-16f)));
    float v  = (qi & 1) ? -sv : cv;
    return (qi & 2) ? -v : v;
}

/* ---- Warp reductions ----------------------------------------------------- */
static inline float kfe_rvv_warp_sum_f32(const uint32_t *wbuf, uint32_t wlen) {
    const float *fp = (const float *)wbuf;
#ifdef __riscv_vector
    size_t vl = __riscv_vsetvl_e32m1(wlen);
    vfloat32m1_t vacc = __riscv_vle32_v_f32m1(fp, vl);
    for (size_t i = vl; i < (size_t)wlen; ) {
        size_t n = __riscv_vsetvl_e32m1((size_t)wlen - i);
        vfloat32m1_t v = __riscv_vle32_v_f32m1(fp + i, n);
        vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, v, n);
        i += n;
    }
    vfloat32m1_t z = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vacc, z, vl));
#else
    float s = 0.0f;
    for (uint32_t i = 0; i < wlen; i++) s += fp[i];
    return s;
#endif
}

static inline float kfe_rvv_warp_max_f32(const uint32_t *wbuf, uint32_t wlen) {
    const float *fp = (const float *)wbuf;
#ifdef __riscv_vector
    size_t vl = __riscv_vsetvl_e32m1(wlen);
    vfloat32m1_t vacc = __riscv_vle32_v_f32m1(fp, vl);
    for (size_t i = vl; i < (size_t)wlen; ) {
        size_t n = __riscv_vsetvl_e32m1((size_t)wlen - i);
        vfloat32m1_t v = __riscv_vle32_v_f32m1(fp + i, n);
        vacc = __riscv_vfmax_vv_f32m1_tu(vacc, vacc, v, n);
        i += n;
    }
    vfloat32m1_t init = __riscv_vfmv_s_f_f32m1(-__builtin_inff(), 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m1_f32m1(vacc, init, vl));
#else
    float m = fp[0];
    for (uint32_t i = 1; i < wlen; i++) if (fp[i] > m) m = fp[i];
    return m;
#endif
}

/* ---- Parameterized RVV FP32 dot-product primitives (warp_row_dot) -------- */
#ifdef __riscv_vector
#define KFE_DEF_RVV_DOT_F32(LM) \
static inline __attribute__((always_inline)) float kfe_rvv_dot1_f32_##LM( \
    const float * __restrict__ w0, const float * __restrict__ xp, int32_t K) \
{ \
    const vfloat32m1_t vz = __riscv_vfmv_s_f_f32m1(0.0f, 1); \
    const size_t vlmax = __riscv_vsetvlmax_e32##LM(); \
    vfloat32##LM##_t a0 = __riscv_vfmv_v_f_f32##LM(0.0f, vlmax); \
    int32_t k = 0; \
    for (; k + (int32_t)vlmax <= K; k += (int32_t)vlmax) { \
        a0 = __riscv_vfmacc_vv_f32##LM(a0, __riscv_vle32_v_f32##LM(w0 + k, vlmax), \
                                       __riscv_vle32_v_f32##LM(xp + k, vlmax), vlmax); \
    } \
    if (k < K) { \
        size_t vl = __riscv_vsetvl_e32##LM((size_t)(K - k)); \
        a0 = __riscv_vfmacc_vv_f32##LM##_tu(a0, __riscv_vle32_v_f32##LM(w0 + k, vl), \
                                            __riscv_vle32_v_f32##LM(xp + k, vl), vl); \
    } \
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32##LM##_f32m1(a0, vz, vlmax)); \
} \
static inline __attribute__((always_inline)) void kfe_rvv_dot4_f32_##LM( \
    const float * __restrict__ w0, const float * __restrict__ w1, \
    const float * __restrict__ w2, const float * __restrict__ w3, \
    const float * __restrict__ xp, int32_t K, int32_t pdist, \
    float *o0, float *o1, float *o2, float *o3) \
{ \
    const vfloat32m1_t vz = __riscv_vfmv_s_f_f32m1(0.0f, 1); \
    const size_t vlmax = __riscv_vsetvlmax_e32##LM(); \
    vfloat32##LM##_t a0 = __riscv_vfmv_v_f_f32##LM(0.0f, vlmax); \
    vfloat32##LM##_t a1 = __riscv_vfmv_v_f_f32##LM(0.0f, vlmax); \
    vfloat32##LM##_t a2 = __riscv_vfmv_v_f_f32##LM(0.0f, vlmax); \
    vfloat32##LM##_t a3 = __riscv_vfmv_v_f_f32##LM(0.0f, vlmax); \
    int32_t k = 0; \
    for (; k + (int32_t)vlmax <= K; k += (int32_t)vlmax) { \
        if (pdist > 0) { \
            __builtin_prefetch((const char *)(w0 + k) + pdist, 0, 0); \
            __builtin_prefetch((const char *)(w1 + k) + pdist, 0, 0); \
            __builtin_prefetch((const char *)(w2 + k) + pdist, 0, 0); \
            __builtin_prefetch((const char *)(w3 + k) + pdist, 0, 0); \
        } \
        vfloat32##LM##_t vx = __riscv_vle32_v_f32##LM(xp + k, vlmax); \
        vfloat32##LM##_t v0 = __riscv_vle32_v_f32##LM(w0 + k, vlmax); \
        vfloat32##LM##_t v1 = __riscv_vle32_v_f32##LM(w1 + k, vlmax); \
        vfloat32##LM##_t v2 = __riscv_vle32_v_f32##LM(w2 + k, vlmax); \
        vfloat32##LM##_t v3 = __riscv_vle32_v_f32##LM(w3 + k, vlmax); \
        a0 = __riscv_vfmacc_vv_f32##LM(a0, v0, vx, vlmax); \
        a1 = __riscv_vfmacc_vv_f32##LM(a1, v1, vx, vlmax); \
        a2 = __riscv_vfmacc_vv_f32##LM(a2, v2, vx, vlmax); \
        a3 = __riscv_vfmacc_vv_f32##LM(a3, v3, vx, vlmax); \
    } \
    if (k < K) { \
        size_t vl = __riscv_vsetvl_e32##LM((size_t)(K - k)); \
        vfloat32##LM##_t vx = __riscv_vle32_v_f32##LM(xp + k, vl); \
        a0 = __riscv_vfmacc_vv_f32##LM##_tu(a0, __riscv_vle32_v_f32##LM(w0 + k, vl), vx, vl); \
        a1 = __riscv_vfmacc_vv_f32##LM##_tu(a1, __riscv_vle32_v_f32##LM(w1 + k, vl), vx, vl); \
        a2 = __riscv_vfmacc_vv_f32##LM##_tu(a2, __riscv_vle32_v_f32##LM(w2 + k, vl), vx, vl); \
        a3 = __riscv_vfmacc_vv_f32##LM##_tu(a3, __riscv_vle32_v_f32##LM(w3 + k, vl), vx, vl); \
    } \
    *o0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32##LM##_f32m1(a0, vz, vlmax)); \
    *o1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32##LM##_f32m1(a1, vz, vlmax)); \
    *o2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32##LM##_f32m1(a2, vz, vlmax)); \
    *o3 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32##LM##_f32m1(a3, vz, vlmax)); \
}
KFE_DEF_RVV_DOT_F32(m1)
KFE_DEF_RVV_DOT_F32(m2)
KFE_DEF_RVV_DOT_F32(m4)
#undef KFE_DEF_RVV_DOT_F32
#endif /* __riscv_vector */

/* ---- Parameterized RVV argmax/argmin scan + split-red merge -------------- */
typedef struct {
    float   v;
    int32_t i;
} kfe_am_slot_t;

static inline __attribute__((always_inline)) void kfe_am_merge_phase2(
    const void *smem, uint32_t wt, uint32_t cl_bytes, int is_min,
    float bv_init, int32_t bi_init, float *out_bv, int32_t *out_bi)
{
    float bv = is_min ? __builtin_inff() : -__builtin_inff();
    int32_t bi = 0x7fffffff;
    for (uint32_t w = 0u; w < wt; w++) {
        const kfe_am_slot_t *sl = (const kfe_am_slot_t *)((const uint8_t *)smem + (size_t)w * (size_t)cl_bytes);
        if (sl->i != 0x7fffffff &&
            ((is_min ? (sl->v < bv) : (sl->v > bv)) || (sl->v == bv && sl->i < bi))) {
            bv = sl->v;
            bi = sl->i;
        }
    }
    *out_bv = (bi == 0x7fffffff) ? bv_init : bv;
    *out_bi = (bi == 0x7fffffff) ? bi_init : bi;
}

#define KFE_DEF_RVV_EXTREMA_F32(LM, BT, BM) \
static inline __attribute__((always_inline)) void kfe_rvv_extrema_scan_##LM( \
    const float * __restrict__ xp, int32_t s0, int32_t s1, int is_min, \
    float *out_bv, int32_t *out_bi) \
{ \
    const float inf_init = is_min ? __builtin_inff() : -__builtin_inff(); \
    float bv = inf_init; \
    int32_t bi = 0x7fffffff; \
    if (s0 < s1) { \
        /* Portable RVV scan with earliest-index tie-breaking and NaN rejection */ \
        kfe_rvv_extrema_scan_impl_##LM(xp, s0, s1, is_min, inf_init, &bv, &bi); \
    } \
    *out_bv = bv; \
    *out_bi = bi; \
}

#ifdef __riscv_vector
#define KFE_DEF_RVV_EXTREMA_IMPL(LM, BT, BM) \
static inline __attribute__((always_inline)) void kfe_rvv_extrema_scan_impl_##LM( \
    const float * __restrict__ xp, int32_t s0, int32_t s1, int is_min, float inf_init, \
    float *out_bv, int32_t *out_bi) \
{ \
    size_t vl0 = __riscv_vsetvl_e32##LM((size_t)(s1 - s0)); \
    vfloat32##LM##_t vmx = __riscv_vfmv_v_f_f32##LM(inf_init, vl0); \
    vint32##LM##_t vidx = __riscv_vmv_v_x_i32##LM(0x7fffffff, vl0); \
    vint32##LM##_t vid = __riscv_vreinterpret_v_u32##LM##_i32##LM(__riscv_vid_v_u32##LM(vl0)); \
    for (int32_t p = s0; p < s1; ) { \
        size_t vl = __riscv_vsetvl_e32##LM((size_t)(s1 - p)); \
        vfloat32##LM##_t vv = __riscv_vle32_v_f32##LM(xp + p, vl); \
        BT m = is_min ? __riscv_vmflt_vv_f32##LM##_##BM(vv, vmx, vl) \
                      : __riscv_vmfgt_vv_f32##LM##_##BM(vv, vmx, vl); \
        vint32##LM##_t vi = __riscv_vadd_vx_i32##LM(vid, p, vl); \
        vmx = __riscv_vmerge_vvm_f32##LM##_tu(vmx, vmx, vv, m, vl); \
        vidx = __riscv_vmerge_vvm_i32##LM##_tu(vidx, vidx, vi, m, vl); \
        p += (int32_t)vl; \
    } \
    vfloat32m1_t vs_init = __riscv_vfmv_s_f_f32m1(inf_init, 1); \
    float mv = __riscv_vfmv_f_s_f32m1_f32( \
        is_min ? __riscv_vfredmin_vs_f32##LM##_f32m1(vmx, vs_init, vl0) \
               : __riscv_vfredmax_vs_f32##LM##_f32m1(vmx, vs_init, vl0)); \
    if (is_min ? (mv < inf_init) : (mv > inf_init)) { \
        BT eq = __riscv_vmfeq_vf_f32##LM##_##BM(vmx, mv, vl0); \
        *out_bv = mv; \
        *out_bi = __riscv_vmv_x_s_i32m1_i32( \
            __riscv_vredmin_vs_i32##LM##_i32m1_m(eq, vidx, __riscv_vmv_s_x_i32m1(0x7fffffff, 1), vl0)); \
    } \
}
#else
#define KFE_DEF_RVV_EXTREMA_IMPL(LM, BT, BM) \
static inline __attribute__((always_inline)) void kfe_rvv_extrema_scan_impl_##LM( \
    const float * __restrict__ xp, int32_t s0, int32_t s1, int is_min, float inf_init, \
    float *out_bv, int32_t *out_bi) \
{ \
    (void)inf_init; \
    float bv = *out_bv; int32_t bi = *out_bi; \
    for (int32_t p = s0; p < s1; p++) { \
        float v = xp[p]; \
        if ((is_min ? (v < bv) : (v > bv)) || (v == bv && p < bi)) { bv = v; bi = p; } \
    } \
    *out_bv = bv; *out_bi = bi; \
}
#endif

KFE_DEF_RVV_EXTREMA_IMPL(m1, vbool32_t, b32)
KFE_DEF_RVV_EXTREMA_IMPL(m2, vbool16_t, b16)
KFE_DEF_RVV_EXTREMA_IMPL(m4, vbool8_t,  b8)
KFE_DEF_RVV_EXTREMA_IMPL(m8, vbool4_t,  b4)
KFE_DEF_RVV_EXTREMA_F32(m1, vbool32_t, b32)
KFE_DEF_RVV_EXTREMA_F32(m2, vbool16_t, b16)
KFE_DEF_RVV_EXTREMA_F32(m4, vbool8_t,  b8)
KFE_DEF_RVV_EXTREMA_F32(m8, vbool4_t,  b4)
#undef KFE_DEF_RVV_EXTREMA_IMPL
#undef KFE_DEF_RVV_EXTREMA_F32

/* ---- Atomics, bitcasts, and half2 helpers -------------------------------- */
static inline float kfe_atomic_add_f32(float *p, float v) {
    uint32_t *u = (uint32_t *)p;
    uint32_t old = __atomic_load_n(u, __ATOMIC_RELAXED);
    for (;;) {
        float f; __builtin_memcpy(&f, &old, 4);
        float nf = f + v;
        uint32_t nb; __builtin_memcpy(&nb, &nf, 4);
        if (__atomic_compare_exchange_n(u, &old, nb, 1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            return f;
    }
}
static inline double kfe_atomic_add_f64(double *p, double v) {
    uint64_t *u = (uint64_t *)p;
    uint64_t old = __atomic_load_n(u, __ATOMIC_RELAXED);
    for (;;) {
        double f; __builtin_memcpy(&f, &old, 8);
        double nf = f + v;
        uint64_t nb; __builtin_memcpy(&nb, &nf, 8);
        if (__atomic_compare_exchange_n(u, &old, nb, 1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
            return f;
    }
}
static inline float kfe_atomic_exch_f32(float *p, float v) {
    uint32_t nb; __builtin_memcpy(&nb, &v, 4);
    uint32_t ob = __atomic_exchange_n((uint32_t *)p, nb, __ATOMIC_RELAXED);
    float r; __builtin_memcpy(&r, &ob, 4); return r;
}
static inline uint32_t kfe_atomic_cas_u32(uint32_t *p, uint32_t cmp, uint32_t val) {
    uint32_t expected = cmp;
    __atomic_compare_exchange_n(p, &expected, val, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    return expected;
}
static inline int32_t kfe_atomic_cas_i32(int32_t *p, int32_t cmp, int32_t val) {
    int32_t expected = cmp;
    __atomic_compare_exchange_n(p, &expected, val, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    return expected;
}
static inline uint64_t kfe_atomic_cas_u64(uint64_t *p, uint64_t cmp, uint64_t val) {
    uint64_t expected = cmp;
    __atomic_compare_exchange_n(p, &expected, val, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    return expected;
}
static inline int32_t kfe_float_as_int(float f) { int32_t i; __builtin_memcpy(&i, &f, 4); return i; }
static inline float kfe_int_as_float(int32_t i) { float f; __builtin_memcpy(&f, &i, 4); return f; }
static inline uint32_t kfe_float_as_uint(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
static inline float kfe_uint_as_float(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
static inline uint32_t kfe_brev32(uint32_t x) {
    x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
    return __builtin_bswap32(x);
}
static inline uint16_t kfe_hadd(uint16_t a, uint16_t b) {
#ifdef __riscv_zfh
    _Float16 fa, fb, fr; __builtin_memcpy(&fa, &a, 2); __builtin_memcpy(&fb, &b, 2);
    fr = fa + fb; uint16_t r; __builtin_memcpy(&r, &fr, 2); return r;
#else
    return kfe_f2h(kfe_h2f(a) + kfe_h2f(b));
#endif
}
static inline uint16_t kfe_hsub(uint16_t a, uint16_t b) {
#ifdef __riscv_zfh
    _Float16 fa, fb, fr; __builtin_memcpy(&fa, &a, 2); __builtin_memcpy(&fb, &b, 2);
    fr = fa - fb; uint16_t r; __builtin_memcpy(&r, &fr, 2); return r;
#else
    return kfe_f2h(kfe_h2f(a) - kfe_h2f(b));
#endif
}
static inline uint16_t kfe_hmul(uint16_t a, uint16_t b) {
#ifdef __riscv_zfh
    _Float16 fa, fb, fr; __builtin_memcpy(&fa, &a, 2); __builtin_memcpy(&fb, &b, 2);
    fr = fa * fb; uint16_t r; __builtin_memcpy(&r, &fr, 2); return r;
#else
    return kfe_f2h(kfe_h2f(a) * kfe_h2f(b));
#endif
}
static inline uint16_t kfe_hfma(uint16_t a, uint16_t b, uint16_t c) {
#ifdef __riscv_zfh
    _Float16 fa, fb, fc, fr; __builtin_memcpy(&fa, &a, 2); __builtin_memcpy(&fb, &b, 2); __builtin_memcpy(&fc, &c, 2);
    fr = fa * fb + fc; uint16_t r; __builtin_memcpy(&r, &fr, 2); return r;
#else
    return kfe_f2h(kfe_h2f(a) * kfe_h2f(b) + kfe_h2f(c));
#endif
}
static inline kfe_half2 kfe_halves2half2(uint16_t a, uint16_t b) { return (kfe_half2){ a, b }; }
static inline float kfe_low2float(kfe_half2 h) { return kfe_h2f(h.x); }
static inline float kfe_high2float(kfe_half2 h) { return kfe_h2f(h.y); }
static inline kfe_half2 kfe_float22half2(kfe_float2 f) { return (kfe_half2){ kfe_f2h(f.x), kfe_f2h(f.y) }; }
static inline kfe_half2 kfe_float2half2(float f) { uint16_t h = kfe_f2h(f); return (kfe_half2){ h, h }; }
static inline kfe_float2 kfe_half22float2(kfe_half2 h) { return (kfe_float2){ kfe_h2f(h.x), kfe_h2f(h.y) }; }
static inline kfe_half2 kfe_hadd2(kfe_half2 a, kfe_half2 b) { return (kfe_half2){ kfe_hadd(a.x, b.x), kfe_hadd(a.y, b.y) }; }
static inline kfe_half2 kfe_hsub2(kfe_half2 a, kfe_half2 b) { return (kfe_half2){ kfe_hsub(a.x, b.x), kfe_hsub(a.y, b.y) }; }
static inline kfe_half2 kfe_hmul2(kfe_half2 a, kfe_half2 b) { return (kfe_half2){ kfe_hmul(a.x, b.x), kfe_hmul(a.y, b.y) }; }
static inline kfe_half2 kfe_hfma2(kfe_half2 a, kfe_half2 b, kfe_half2 c) { return (kfe_half2){ kfe_hfma(a.x, b.x, c.x), kfe_hfma(a.y, b.y, c.y) }; }
static inline kfe_half2 kfe_hneg2(kfe_half2 a) { return (kfe_half2){ (uint16_t)(a.x ^ 0x8000u), (uint16_t)(a.y ^ 0x8000u) }; }

/* Self-contained freestanding fallbacks if compiler lowers aggregate copy/init */
__attribute__((visibility("hidden"), used))
void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}
__attribute__((visibility("hidden"), used))
void *memset(void *dst, int c, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) d[i] = (uint8_t)c;
    return dst;
}

#endif /* KUDACC_RV_RT_H */
