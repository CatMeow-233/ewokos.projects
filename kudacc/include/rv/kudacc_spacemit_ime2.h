/*
 * kudacc_spacemit_ime2.h - SpacemiT K3 A100 IME2 device microkernels.
 *
 * Included ONLY when targeting --target spacemit.k3.  Replaces ~450 lines of
 * escaped inline-assembly string templates in spacemit_ime2.c with cleanly
 * typed, statically checked static-inline functions.
 *
 * Tile layout (packed by compiler-synthesized __kuda_rv_extract_<kernel>):
 *   - No-bias (576 B/tile): [64B FP16 scale[32] | 512B i4 (32x32) or i8 (32x16)]
 *   - Affine  (640 B/tile): [64B FP16 scale[32] | 64B FP16 bias[32] | 512B weights]
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDACC_SPACEMIT_IME2_H
#define KUDACC_SPACEMIT_IME2_H

#if defined(__riscv_vector) && defined(__riscv_zfh)

#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>

/* ---- Named SpacemiT A100 IME2 instruction encodings ---------------------- */
#define KFE_IME2_I4_HI_T0 \
    ".4byte 0xc245382b \n\t" /* vmadot.s4  v16, v4,  v10 */ \
    ".4byte 0xc255392b \n\t" /* vmadot.s4  v18, v5,  v10 */ \
    ".4byte 0xc2653a2b \n\t" /* vmadot.s4  v20, v6,  v10 */ \
    ".4byte 0xc2753b2b \n\t" /* vmadot.s4  v22, v7,  v10 */

#define KFE_IME2_I4_LO_T0 \
    ".4byte 0xc244182b \n\t" /* vmadotsu4  v16, v4,  v8  */ \
    ".4byte 0xc254192b \n\t" /* vmadotsu4  v18, v5,  v8  */ \
    ".4byte 0xc2641a2b \n\t" /* vmadotsu4  v20, v6,  v8  */ \
    ".4byte 0xc2741b2b \n\t" /* vmadotsu4  v22, v7,  v8  */

#define KFE_IME2_I4_HI_T1 \
    ".4byte 0xc2c5b82b \n\t" /* vmadot.s4  v16, v12, v11 */ \
    ".4byte 0xc2d5b92b \n\t" /* vmadot.s4  v18, v13, v11 */ \
    ".4byte 0xc2e5ba2b \n\t" /* vmadot.s4  v20, v14, v11 */ \
    ".4byte 0xc2f5bb2b \n\t" /* vmadot.s4  v22, v15, v11 */

#define KFE_IME2_I4_LO_T1 \
    ".4byte 0xc2c4982b \n\t" /* vmadotsu4  v16, v12, v9  */ \
    ".4byte 0xc2d4992b \n\t" /* vmadotsu4  v18, v13, v9  */ \
    ".4byte 0xc2e49a2b \n\t" /* vmadotsu4  v20, v14, v9  */ \
    ".4byte 0xc2f49b2b \n\t" /* vmadotsu4  v22, v15, v9  */

#define KFE_IME2_I8_T0 \
    ".4byte 0xe244382b \n\t" /* vmadot.s8  v16, v4,  v8  */ \
    ".4byte 0xe254392b \n\t" /* vmadot.s8  v18, v5,  v8  */ \
    ".4byte 0xe2643a2b \n\t" /* vmadot.s8  v20, v6,  v8  */ \
    ".4byte 0xe2743b2b \n\t" /* vmadot.s8  v22, v7,  v8  */

#define KFE_IME2_I8_T1 \
    ".4byte 0xe2c4b82b \n\t" /* vmadot.s8  v16, v12, v9  */ \
    ".4byte 0xe2d4b92b \n\t" /* vmadot.s8  v18, v13, v9  */ \
    ".4byte 0xe2e4ba2b \n\t" /* vmadot.s8  v20, v14, v9  */ \
    ".4byte 0xe2f4bb2b \n\t" /* vmadot.s8  v22, v15, v9  */

#define KFE_IME2_VPACK_32 \
    ".4byte 0x67282c2b \n\t" /* vpack      v24, v16, v18 */ \
    ".4byte 0x676a2d2b \n\t" /* vpack      v26, v20, v22 */ \
    ".4byte 0x67ac382b \n\t" /* vpack      v16, v24, v26 */

#define KFE_IME2_PREFETCH_PAIR \
    "prefetch.r    0(%[pb]) \n\t" \
    "prefetch.r  128(%[pb]) \n\t" \
    "prefetch.r  256(%[pb]) \n\t" \
    "prefetch.r  384(%[pb]) \n\t" \
    "prefetch.r  512(%[pb]) \n\t" \
    "prefetch.r  640(%[pb]) \n\t" \
    "prefetch.r  768(%[pb]) \n\t" \
    "prefetch.r  896(%[pb]) \n\t" \
    "prefetch.r 1024(%[pb]) \n\t"

/* ---- I4 (32 rows x 32 weights per tile) ---------------------------------- */
static inline void kfe_spacemit_ime2_i4_nobias(
    const uint8_t * __restrict__ tbase, const float * __restrict__ xbase,
    float * __restrict__ y, int32_t *r_io, int32_t i1, int32_t tot_t)
{
    float   xd[512]      __attribute__((aligned(64)));
    uint8_t xlo4[512*16] __attribute__((aligned(64)));
    uint8_t xhi4[512*16] __attribute__((aligned(64)));
    const vfloat32m1_t vz0 = __riscv_vfmv_s_f_f32m1(0.0f, 1);

    for (int32_t b = 0; b < tot_t; b++) {
        const float *xb = xbase + (size_t)b * 32u;
        vfloat32mf2_t vlo = __riscv_vle32_v_f32mf2(xb, 16);
        vfloat32mf2_t vhi = __riscv_vle32_v_f32mf2(xb + 16, 16);
        vfloat32mf2_t vab = __riscv_vfmax_vv_f32mf2(__riscv_vfabs_v_f32mf2(vlo, 16),
                                                    __riscv_vfabs_v_f32mf2(vhi, 16), 16);
        float amax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32mf2_f32m1(vab, vz0, 16));
        xd[b] = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        vint8mf8_t qlo = __riscv_vncvt_x_x_w_i8mf8(__riscv_vncvt_x_x_w_i16mf4(
                             __riscv_vfcvt_x_f_v_i32mf2(__riscv_vfmul_vf_f32mf2(vlo, inv, 16), 16), 16), 16);
        vint8mf8_t qhi = __riscv_vncvt_x_x_w_i8mf8(__riscv_vncvt_x_x_w_i16mf4(
                             __riscv_vfcvt_x_f_v_i32mf2(__riscv_vfmul_vf_f32mf2(vhi, inv, 16), 16), 16), 16);
        vuint8mf8_t ulo = __riscv_vreinterpret_v_i8mf8_u8mf8(qlo);
        vuint8mf8_t uhi = __riscv_vreinterpret_v_i8mf8_u8mf8(qhi);
        vuint8mf8_t pl4 = __riscv_vor_vv_u8mf8(__riscv_vand_vx_u8mf8(ulo, 0x0Fu, 16),
                                               __riscv_vsll_vx_u8mf8(uhi, 4, 16), 16);
        vuint8mf8_t ph4 = __riscv_vor_vv_u8mf8(__riscv_vsrl_vx_u8mf8(ulo, 4, 16),
                                               __riscv_vand_vx_u8mf8(uhi, 0xF0u, 16), 16);
        __riscv_vse8_v_u8mf8(xlo4 + (size_t)b * 16u, pl4, 16);
        __riscv_vse8_v_u8mf8(xhi4 + (size_t)b * 16u, ph4, 16);
    }

    const size_t sbytes = (size_t)tot_t * 576u;
    int32_t r = *r_io;
    for (; r + 32 <= i1; r += 32) {
        const uint8_t *pb_t = tbase + (size_t)(r >> 5) * sbytes;
        const uint8_t *pxl  = xlo4;
        const uint8_t *pxh  = xhi4;
        const float   *pxd  = xd;
        float         *yp   = y + r;
        int32_t        pairs = tot_t >> 1;
        int32_t        odd   = tot_t & 1;
        __asm__ volatile(
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vmv.v.i    v2, 0                          \n\t"
            "beqz       %[pairs], 2f                   \n\t"
            "1:                                        \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vle16.v    v0,  0(%[pb])                  \n\t"
            "addi       t1,  %[pb], 64                 \n\t"
            "vl4r.v     v4,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 576                \n\t"
            "vle16.v    v1,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 640                \n\t"
            "vl4r.v     v12, 0(t1)                     \n\t"
            "addi       %[pb], %[pb], 1152             \n\t"
            KFE_IME2_PREFETCH_PAIR
            "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
            "vle8.v     v8,  0(%[pxl])                 \n\t"
            "addi       t1,  %[pxl], 16                \n\t"
            "vle8.v     v9,  0(t1)                     \n\t"
            "addi       %[pxl], %[pxl], 32             \n\t"
            "vle8.v     v10, 0(%[pxh])                 \n\t"
            "addi       t1,  %[pxh], 16                \n\t"
            "vle8.v     v11, 0(t1)                     \n\t"
            "addi       %[pxh], %[pxh], 32             \n\t"
            "flw        f0,  0(%[pxd])                 \n\t"
            "flw        f1,  4(%[pxd])                 \n\t"
            "addi       %[pxd], %[pxd], 8              \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I4_HI_T0
            "vsll.vi    v16, v16, 4                    \n\t"
            "vsll.vi    v18, v18, 4                    \n\t"
            "vsll.vi    v20, v20, 4                    \n\t"
            "vsll.vi    v22, v22, 4                    \n\t"
            KFE_IME2_I4_LO_T0
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v0                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f0                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I4_HI_T1
            "vsll.vi    v16, v16, 4                    \n\t"
            "vsll.vi    v18, v18, 4                    \n\t"
            "vsll.vi    v20, v20, 4                    \n\t"
            "vsll.vi    v22, v22, 4                    \n\t"
            KFE_IME2_I4_LO_T1
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v1                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f1                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "addi       %[pairs], %[pairs], -1         \n\t"
            "bnez       %[pairs], 1b                   \n\t"
            "2:                                        \n\t"
            "beqz       %[odd], 3f                     \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vle16.v    v0,  0(%[pb])                  \n\t"
            "addi       t1,  %[pb], 64                 \n\t"
            "vl4r.v     v4,  0(t1)                     \n\t"
            "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
            "vle8.v     v8,  0(%[pxl])                 \n\t"
            "vle8.v     v10, 0(%[pxh])                 \n\t"
            "flw        f0,  0(%[pxd])                 \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I4_HI_T0
            "vsll.vi    v16, v16, 4                    \n\t"
            "vsll.vi    v18, v18, 4                    \n\t"
            "vsll.vi    v20, v20, 4                    \n\t"
            "vsll.vi    v22, v22, 4                    \n\t"
            KFE_IME2_I4_LO_T0
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v0                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f0                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "3:                                        \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vse32.v    v2,  0(%[yp])                  \n\t"
            : [pb] "+r"(pb_t), [pxl] "+r"(pxl), [pxh] "+r"(pxh),
              [pxd] "+r"(pxd), [pairs] "+r"(pairs)
            : [odd] "r"(odd), [yp] "r"(yp)
            : "t0", "t1", "f0", "f1", "memory",
              "v0", "v1", "v2", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27"
        );
    }
    *r_io = r;
}

static inline void kfe_spacemit_ime2_i4_bias(
    const uint8_t * __restrict__ tbase, const float * __restrict__ xbase,
    float * __restrict__ y, int32_t *r_io, int32_t i1, int32_t tot_t)
{
    float   xd[512]      __attribute__((aligned(64)));
    float   xsum[512]    __attribute__((aligned(64)));
    uint8_t xlo4[512*16] __attribute__((aligned(64)));
    uint8_t xhi4[512*16] __attribute__((aligned(64)));
    const vfloat32m1_t vz0 = __riscv_vfmv_s_f_f32m1(0.0f, 1);

    for (int32_t b = 0; b < tot_t; b++) {
        const float *xb = xbase + (size_t)b * 32u;
        vfloat32mf2_t vlo = __riscv_vle32_v_f32mf2(xb, 16);
        vfloat32mf2_t vhi = __riscv_vle32_v_f32mf2(xb + 16, 16);
        xsum[b] = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32mf2_f32m1(__riscv_vfadd_vv_f32mf2(vlo, vhi, 16), vz0, 16));
        vfloat32mf2_t vab = __riscv_vfmax_vv_f32mf2(__riscv_vfabs_v_f32mf2(vlo, 16),
                                                    __riscv_vfabs_v_f32mf2(vhi, 16), 16);
        float amax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32mf2_f32m1(vab, vz0, 16));
        xd[b] = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        vint8mf8_t qlo = __riscv_vncvt_x_x_w_i8mf8(__riscv_vncvt_x_x_w_i16mf4(
                             __riscv_vfcvt_x_f_v_i32mf2(__riscv_vfmul_vf_f32mf2(vlo, inv, 16), 16), 16), 16);
        vint8mf8_t qhi = __riscv_vncvt_x_x_w_i8mf8(__riscv_vncvt_x_x_w_i16mf4(
                             __riscv_vfcvt_x_f_v_i32mf2(__riscv_vfmul_vf_f32mf2(vhi, inv, 16), 16), 16), 16);
        vuint8mf8_t ulo = __riscv_vreinterpret_v_i8mf8_u8mf8(qlo);
        vuint8mf8_t uhi = __riscv_vreinterpret_v_i8mf8_u8mf8(qhi);
        vuint8mf8_t pl4 = __riscv_vor_vv_u8mf8(__riscv_vand_vx_u8mf8(ulo, 0x0Fu, 16),
                                               __riscv_vsll_vx_u8mf8(uhi, 4, 16), 16);
        vuint8mf8_t ph4 = __riscv_vor_vv_u8mf8(__riscv_vsrl_vx_u8mf8(ulo, 4, 16),
                                               __riscv_vand_vx_u8mf8(uhi, 0xF0u, 16), 16);
        __riscv_vse8_v_u8mf8(xlo4 + (size_t)b * 16u, pl4, 16);
        __riscv_vse8_v_u8mf8(xhi4 + (size_t)b * 16u, ph4, 16);
    }

    const size_t sbytes = (size_t)tot_t * 640u;
    int32_t r = *r_io;
    for (; r + 32 <= i1; r += 32) {
        const uint8_t *pb_t = tbase + (size_t)(r >> 5) * sbytes;
        const uint8_t *pxl  = xlo4;
        const uint8_t *pxh  = xhi4;
        const float   *pxd  = xd;
        const float   *pxs  = xsum;
        float         *yp   = y + r;
        int32_t        pairs = tot_t >> 1;
        int32_t        odd   = tot_t & 1;
        __asm__ volatile(
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vmv.v.i    v2, 0                          \n\t"
            "beqz       %[pairs], 2f                   \n\t"
            "1:                                        \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vle16.v    v0,  0(%[pb])                  \n\t"
            "addi       t1,  %[pb], 64                 \n\t"
            "vle16.v    v3,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 128                \n\t"
            "vl4r.v     v4,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 640                \n\t"
            "vle16.v    v1,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 704                \n\t"
            "vle16.v    v28, 0(t1)                     \n\t"
            "addi       t1,  %[pb], 768                \n\t"
            "vl4r.v     v12, 0(t1)                     \n\t"
            "addi       %[pb], %[pb], 1280             \n\t"
            KFE_IME2_PREFETCH_PAIR
            "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
            "vle8.v     v8,  0(%[pxl])                 \n\t"
            "addi       t1,  %[pxl], 16                \n\t"
            "vle8.v     v9,  0(t1)                     \n\t"
            "addi       %[pxl], %[pxl], 32             \n\t"
            "vle8.v     v10, 0(%[pxh])                 \n\t"
            "addi       t1,  %[pxh], 16                \n\t"
            "vle8.v     v11, 0(t1)                     \n\t"
            "addi       %[pxh], %[pxh], 32             \n\t"
            "flw        f0,  0(%[pxd])                 \n\t"
            "flw        f1,  4(%[pxd])                 \n\t"
            "addi       %[pxd], %[pxd], 8              \n\t"
            "flw        f2,  0(%[pxs])                 \n\t"
            "flw        f3,  4(%[pxs])                 \n\t"
            "addi       %[pxs], %[pxs], 8              \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I4_HI_T0
            "vsll.vi    v16, v16, 4                    \n\t"
            "vsll.vi    v18, v18, 4                    \n\t"
            "vsll.vi    v20, v20, 4                    \n\t"
            "vsll.vi    v22, v22, 4                    \n\t"
            KFE_IME2_I4_LO_T0
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v0                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f0                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v3                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfmacc.vf    v2,  f2, v24                 \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I4_HI_T1
            "vsll.vi    v16, v16, 4                    \n\t"
            "vsll.vi    v18, v18, 4                    \n\t"
            "vsll.vi    v20, v20, 4                    \n\t"
            "vsll.vi    v22, v22, 4                    \n\t"
            KFE_IME2_I4_LO_T1
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v1                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f1                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v28                     \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfmacc.vf    v2,  f3, v24                 \n\t"
            "addi       %[pairs], %[pairs], -1         \n\t"
            "bnez       %[pairs], 1b                   \n\t"
            "2:                                        \n\t"
            "beqz       %[odd], 3f                     \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vle16.v    v0,  0(%[pb])                  \n\t"
            "addi       t1,  %[pb], 64                 \n\t"
            "vle16.v    v3,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 128                \n\t"
            "vl4r.v     v4,  0(t1)                     \n\t"
            "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
            "vle8.v     v8,  0(%[pxl])                 \n\t"
            "vle8.v     v10, 0(%[pxh])                 \n\t"
            "flw        f0,  0(%[pxd])                 \n\t"
            "flw        f2,  0(%[pxs])                 \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I4_HI_T0
            "vsll.vi    v16, v16, 4                    \n\t"
            "vsll.vi    v18, v18, 4                    \n\t"
            "vsll.vi    v20, v20, 4                    \n\t"
            "vsll.vi    v22, v22, 4                    \n\t"
            KFE_IME2_I4_LO_T0
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v0                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f0                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v3                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfmacc.vf    v2,  f2, v24                 \n\t"
            "3:                                        \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vse32.v    v2,  0(%[yp])                  \n\t"
            : [pb] "+r"(pb_t), [pxl] "+r"(pxl), [pxh] "+r"(pxh),
              [pxd] "+r"(pxd), [pxs] "+r"(pxs), [pairs] "+r"(pairs)
            : [odd] "r"(odd), [yp] "r"(yp)
            : "t0", "t1", "f0", "f1", "f2", "f3", "memory",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28"
        );
    }
    *r_io = r;
}

/* ---- I8 (32 rows x 16 weights per tile) ---------------------------------- */
/* Core IME2 I8 dot-product loop operating directly on pre-quantized int8 activations
 * xq[tot_t * 16] and per-tile activation scales xd[tot_t].  Used both by FP32-input
 * kfe_spacemit_ime2_i8_nobias (after online quantization) and directly by CUDA __dp4a
 * int8xint8 quantized GEMV kernels (zero activation quantization error!). */
static inline void kfe_spacemit_ime2_i8_q8x(
    const uint8_t * __restrict__ tbase, const int8_t * __restrict__ xq,
    const float * __restrict__ xd, float * __restrict__ y,
    int32_t *r_io, int32_t i1, int32_t tot_t)
{
    const size_t sbytes = (size_t)tot_t * 576u;
    int32_t r = *r_io;
    for (; r + 32 <= i1; r += 32) {
        const uint8_t *pb_t = tbase + (size_t)(r >> 5) * sbytes;
        const int8_t  *pxq  = xq;
        const float   *pxd  = xd;
        float         *yp   = y + r;
        int32_t        pairs = tot_t >> 1;
        int32_t        odd   = tot_t & 1;
        __asm__ volatile(
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vmv.v.i    v2, 0                          \n\t"
            "beqz       %[pairs], 2f                   \n\t"
            "1:                                        \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vle16.v    v0,  0(%[pb])                  \n\t"
            "addi       t1,  %[pb], 64                 \n\t"
            "vl4r.v     v4,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 576                \n\t"
            "vle16.v    v1,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 640                \n\t"
            "vl4r.v     v12, 0(t1)                     \n\t"
            "addi       %[pb], %[pb], 1152             \n\t"
            KFE_IME2_PREFETCH_PAIR
            "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
            "vle8.v     v8,  0(%[pxq])                 \n\t"
            "addi       t1,  %[pxq], 16                \n\t"
            "vle8.v     v9,  0(t1)                     \n\t"
            "addi       %[pxq], %[pxq], 32             \n\t"
            "flw        f0,  0(%[pxd])                 \n\t"
            "flw        f1,  4(%[pxd])                 \n\t"
            "addi       %[pxd], %[pxd], 8              \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I8_T0
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v0                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f0                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I8_T1
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v1                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f1                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "addi       %[pairs], %[pairs], -1         \n\t"
            "bnez       %[pairs], 1b                   \n\t"
            "2:                                        \n\t"
            "beqz       %[odd], 3f                     \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vle16.v    v0,  0(%[pb])                  \n\t"
            "addi       t1,  %[pb], 64                 \n\t"
            "vl4r.v     v4,  0(t1)                     \n\t"
            "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
            "vle8.v     v8,  0(%[pxq])                 \n\t"
            "flw        f0,  0(%[pxd])                 \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I8_T0
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v0                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f0                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "3:                                        \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vse32.v    v2,  0(%[yp])                  \n\t"
            : [pb] "+r"(pb_t), [pxq] "+r"(pxq),
              [pxd] "+r"(pxd), [pairs] "+r"(pairs)
            : [odd] "r"(odd), [yp] "r"(yp)
            : "t0", "t1", "f0", "f1", "memory",
              "v0", "v1", "v2", "v4", "v5", "v6", "v7",
              "v8", "v9", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27"
        );
    }
    *r_io = r;
}

static inline void kfe_spacemit_ime2_i8_nobias(
    const uint8_t * __restrict__ tbase, const float * __restrict__ xbase,
    float * __restrict__ y, int32_t *r_io, int32_t i1, int32_t tot_t)
{
    float  xd[1024]     __attribute__((aligned(64)));
    int8_t xq[1024*16]  __attribute__((aligned(64)));
    const vfloat32m1_t vz0 = __riscv_vfmv_s_f_f32m1(0.0f, 1);

    for (int32_t g = 0; g < tot_t; g++) {
        const float *xb = xbase + (size_t)g * 16u;
        vfloat32mf2_t vx = __riscv_vle32_v_f32mf2(xb, 16);
        float amax = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredmax_vs_f32mf2_f32m1(__riscv_vfabs_v_f32mf2(vx, 16), vz0, 16));
        xd[g] = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        vint8mf8_t q8 = __riscv_vncvt_x_x_w_i8mf8(__riscv_vncvt_x_x_w_i16mf4(
                            __riscv_vfcvt_x_f_v_i32mf2(__riscv_vfmul_vf_f32mf2(vx, inv, 16), 16), 16), 16);
        __riscv_vse8_v_i8mf8(xq + (size_t)g * 16u, q8, 16);
    }

    kfe_spacemit_ime2_i8_q8x(tbase, xq, xd, y, r_io, i1, tot_t);
}

/* Pure-int32 IME2 INT8xINT8 32-row strip microkernel (512B pure-weight tiles, no per-tile FP16 scale).
 * Eliminates int32->float->int32 roundtrip truncation (exact for |isum| > 2^24) AND saves 6 RVV FP
 * instructions + 64B header bandwidth per tile for flat INT8 / __dp4a GEMV. */
static inline void kfe_spacemit_ime2_i8_q8x_i32_strip(
    const uint8_t * __restrict__ tbase, const int8_t * __restrict__ xq,
    int32_t * __restrict__ y_i32, int32_t r, int32_t tot_t)
{
    const size_t   sbytes = (size_t)tot_t * 512u;
    const uint8_t *pb_t   = tbase + (size_t)(r >> 5) * sbytes;
    const int8_t  *pxq    = xq;
    int32_t        pairs  = tot_t >> 1;
    int32_t        odd    = tot_t & 1;
    __asm__ volatile(
        "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
        "vmv.v.i    v2, 0                          \n\t"
        "beqz       %[pairs], 2f                   \n\t"
        "1:                                        \n\t"
        "vl4r.v     v4,  0(%[pb])                  \n\t"
        "addi       t1,  %[pb], 512                \n\t"
        "vl4r.v     v12, 0(t1)                     \n\t"
        "addi       %[pb], %[pb], 1024             \n\t"
        KFE_IME2_PREFETCH_PAIR
        "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
        "vle8.v     v8,  0(%[pxq])                 \n\t"
        "addi       t1,  %[pxq], 16                \n\t"
        "vle8.v     v9,  0(t1)                     \n\t"
        "addi       %[pxq], %[pxq], 32             \n\t"
        "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
        "vxor.vv    v16, v16, v16                  \n\t"
        "vxor.vv    v18, v18, v18                  \n\t"
        "vxor.vv    v20, v20, v20                  \n\t"
        "vxor.vv    v22, v22, v22                  \n\t"
        KFE_IME2_I8_T0
        KFE_IME2_VPACK_32
        "vadd.vv    v2,  v2,  v16                  \n\t"
        "vxor.vv    v16, v16, v16                  \n\t"
        "vxor.vv    v18, v18, v18                  \n\t"
        "vxor.vv    v20, v20, v20                  \n\t"
        "vxor.vv    v22, v22, v22                  \n\t"
        KFE_IME2_I8_T1
        KFE_IME2_VPACK_32
        "vadd.vv    v2,  v2,  v16                  \n\t"
        "addi       %[pairs], %[pairs], -1         \n\t"
        "bnez       %[pairs], 1b                   \n\t"
        "2:                                        \n\t"
        "beqz       %[odd], 3f                     \n\t"
        "vl4r.v     v4,  0(%[pb])                  \n\t"
        "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
        "vle8.v     v8,  0(%[pxq])                 \n\t"
        "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
        "vxor.vv    v16, v16, v16                  \n\t"
        "vxor.vv    v18, v18, v18                  \n\t"
        "vxor.vv    v20, v20, v20                  \n\t"
        "vxor.vv    v22, v22, v22                  \n\t"
        KFE_IME2_I8_T0
        KFE_IME2_VPACK_32
        "vadd.vv    v2,  v2,  v16                  \n\t"
        "3:                                        \n\t"
        "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
        "vse32.v    v2,  0(%[yp])                  \n\t"
        : [pb] "+r"(pb_t), [pxq] "+r"(pxq), [pairs] "+r"(pairs)
        : [odd] "r"(odd), [yp] "r"(y_i32)
        : "t0", "t1", "memory",
          "v2", "v4", "v5", "v6", "v7",
          "v8", "v9", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23"
    );
}

static inline void kfe_spacemit_ime2_i8_bias(
    const uint8_t * __restrict__ tbase, const float * __restrict__ xbase,
    float * __restrict__ y, int32_t *r_io, int32_t i1, int32_t tot_t)
{
    float  xd[1024]     __attribute__((aligned(64)));
    float  xsum[1024]   __attribute__((aligned(64)));
    int8_t xq[1024*16]  __attribute__((aligned(64)));
    const vfloat32m1_t vz0 = __riscv_vfmv_s_f_f32m1(0.0f, 1);

    for (int32_t g = 0; g < tot_t; g++) {
        const float *xb = xbase + (size_t)g * 16u;
        vfloat32mf2_t vx = __riscv_vle32_v_f32mf2(xb, 16);
        xsum[g] = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32mf2_f32m1(vx, vz0, 16));
        float amax = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredmax_vs_f32mf2_f32m1(__riscv_vfabs_v_f32mf2(vx, 16), vz0, 16));
        xd[g] = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        vint8mf8_t q8 = __riscv_vncvt_x_x_w_i8mf8(__riscv_vncvt_x_x_w_i16mf4(
                            __riscv_vfcvt_x_f_v_i32mf2(__riscv_vfmul_vf_f32mf2(vx, inv, 16), 16), 16), 16);
        __riscv_vse8_v_i8mf8(xq + (size_t)g * 16u, q8, 16);
    }

    const size_t sbytes = (size_t)tot_t * 640u;
    int32_t r = *r_io;
    for (; r + 32 <= i1; r += 32) {
        const uint8_t *pb_t = tbase + (size_t)(r >> 5) * sbytes;
        const int8_t  *pxq  = xq;
        const float   *pxd  = xd;
        const float   *pxs  = xsum;
        float         *yp   = y + r;
        int32_t        pairs = tot_t >> 1;
        int32_t        odd   = tot_t & 1;
        __asm__ volatile(
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vmv.v.i    v2, 0                          \n\t"
            "beqz       %[pairs], 2f                   \n\t"
            "1:                                        \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vle16.v    v0,  0(%[pb])                  \n\t"
            "addi       t1,  %[pb], 64                 \n\t"
            "vle16.v    v3,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 128                \n\t"
            "vl4r.v     v4,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 640                \n\t"
            "vle16.v    v1,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 704                \n\t"
            "vle16.v    v28, 0(t1)                     \n\t"
            "addi       t1,  %[pb], 768                \n\t"
            "vl4r.v     v12, 0(t1)                     \n\t"
            "addi       %[pb], %[pb], 1280             \n\t"
            KFE_IME2_PREFETCH_PAIR
            "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
            "vle8.v     v8,  0(%[pxq])                 \n\t"
            "addi       t1,  %[pxq], 16                \n\t"
            "vle8.v     v9,  0(t1)                     \n\t"
            "addi       %[pxq], %[pxq], 32             \n\t"
            "flw        f0,  0(%[pxd])                 \n\t"
            "flw        f1,  4(%[pxd])                 \n\t"
            "addi       %[pxd], %[pxd], 8              \n\t"
            "flw        f2,  0(%[pxs])                 \n\t"
            "flw        f3,  4(%[pxs])                 \n\t"
            "addi       %[pxs], %[pxs], 8              \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I8_T0
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v0                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f0                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v3                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfmacc.vf    v2,  f2, v24                 \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I8_T1
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v1                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f1                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v28                     \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfmacc.vf    v2,  f3, v24                 \n\t"
            "addi       %[pairs], %[pairs], -1         \n\t"
            "bnez       %[pairs], 1b                   \n\t"
            "2:                                        \n\t"
            "beqz       %[odd], 3f                     \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vle16.v    v0,  0(%[pb])                  \n\t"
            "addi       t1,  %[pb], 64                 \n\t"
            "vle16.v    v3,  0(t1)                     \n\t"
            "addi       t1,  %[pb], 128                \n\t"
            "vl4r.v     v4,  0(t1)                     \n\t"
            "vsetivli   zero, 16, e8, mf8, ta, ma      \n\t"
            "vle8.v     v8,  0(%[pxq])                 \n\t"
            "flw        f0,  0(%[pxd])                 \n\t"
            "flw        f2,  0(%[pxs])                 \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v18, v18, v18                  \n\t"
            "vxor.vv    v20, v20, v20                  \n\t"
            "vxor.vv    v22, v22, v22                  \n\t"
            KFE_IME2_I8_T0
            KFE_IME2_VPACK_32
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v0                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfcvt.f.x.v  v16, v16                     \n\t"
            "vfmul.vf     v24, v24, f0                 \n\t"
            "vfmacc.vv    v2,  v24, v16                \n\t"
            "vsetvli    t0, zero, e16, mf2, ta, ma     \n\t"
            "vfwcvt.f.f.v v24, v3                      \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vfmacc.vf    v2,  f2, v24                 \n\t"
            "3:                                        \n\t"
            "vsetvli    t0, zero, e32, m1, ta, ma      \n\t"
            "vse32.v    v2,  0(%[yp])                  \n\t"
            : [pb] "+r"(pb_t), [pxq] "+r"(pxq),
              [pxd] "+r"(pxd), [pxs] "+r"(pxs), [pairs] "+r"(pairs)
            : [odd] "r"(odd), [yp] "r"(yp)
            : "t0", "t1", "f0", "f1", "f2", "f3", "memory",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v12", "v13", "v14", "v15",
              "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28"
        );
    }
    *r_io = r;
}

#endif /* __riscv_vector && __riscv_zfh */
#endif /* KUDACC_SPACEMIT_IME2_H */
