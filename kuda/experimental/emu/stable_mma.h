/*
 * stable_mma.h - definitions of the inline-asm MMA macros of the stable
 * packed kernels (kuda/libs/kuda/ops/q4k_gemv.cu: T4_IMMA, q6k_gemv.cu:
 * T6_IMMA and T6_IMMAS) in terms of x_gpu.h, for emulator tests that run a
 * stable GPU body.  emu_build.sh drops the asm definitions from its copies
 * in <out>/stable/; include this header before "stable/q4k_gemv.cu" or
 * "stable/q6k_gemv.cu", with KUDA_EMU_STABLE defined before simt_emu.h:
 *
 *     #define KUDA_EMU_STABLE 1
 *     #include "emu_test.h"
 *     #include "x_gpu.h"
 *     #include "stable_mma.h"
 *     #include "stable/q4k_gemv.cu"
 *
 * The operand order follows the asm strings of those files exactly.  A test
 * may define EMU_STABLE_MMA(kind, d, a, b, c) first to route the products
 * through its own function (test_emu_stable.cpp does, for its mutants).
 */
#ifndef KUDA_EMU_STABLE_MMA_H
#define KUDA_EMU_STABLE_MMA_H

#ifndef KUDA_EMU_STABLE
#error "stable_mma.h: define KUDA_EMU_STABLE before including simt_emu.h"
#endif

#ifndef EMU_STABLE_MMA
#define EMU_STABLE_MMA(kind, d, a, b, c) emu::mma((kind), (d), (a), (b), (c))
#endif

/* {%0..%3}, {%4..%7}, {%8,%9}, {%10,%10,%10,%10} */
#define T4_IMMA(c, a, b, z) do { \
    const int z4_[4] = {(z), (z), (z), (z)}; \
    const uint32_t b2_[2] = {(b).x, (b).y}; \
    EMU_STABLE_MMA(emu::MMA_U4S4_16864, (c), (a), b2_, z4_); \
} while (0)
#define T6_IMMA(c, a, b, z) do { \
    const int z4_[4] = {(z), (z), (z), (z)}; \
    const uint32_t b2_[2] = {(b).x, (b).y}; \
    EMU_STABLE_MMA(emu::MMA_U8S8_16832, (c), (a), b2_, z4_); \
} while (0)
/* {%4,%5,%7,%7}, {%6,%7}, {%7,%7,%7,%7}: a0 a1 z z, b0 z, z */
#define T6_IMMAS(c, a0, a1, b0, z) do { \
    const uint32_t a4_[4] = {(a0), (a1), (uint32_t)(z), (uint32_t)(z)}; \
    const uint32_t b2_[2] = {(b0), (uint32_t)(z)}; \
    const int z4_[4] = {(z), (z), (z), (z)}; \
    EMU_STABLE_MMA(emu::MMA_S8S8_16832, (c), a4_, b2_, z4_); \
} while (0)

#endif /* KUDA_EMU_STABLE_MMA_H */
