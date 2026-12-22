/*
 * x_common.h - shared helpers for the EXPERIMENTAL kernel module ops_x
 * (kuda/experimental/ops/x_*.cu).
 *
 * Every x_*.cu file is single source, exactly like the stable operator set in
 * kuda/libs/kuda/ops/:
 *   - nvcc (CUDA C++): the files are concatenated into one aggregate TU and
 *     built into ops_x.cubin; entry points are extern "C" __global__.
 *   - cc -x c -DKUDA_SIM (C99): each file becomes the C twin the CPU sim runs
 *     through the descriptor module in sim_xkernels.c.
 *   - host C++ with KUDA_EMU (kuda/experimental/emu/simt_emu.h): the GPU body
 *     of the file runs in the SIMT emulator; this is what the emulator tests
 *     kuda/experimental/ops/tests/test_*.cpp do.
 *
 * Kernel rules for this directory (see kuda/experimental/README.md 3):
 *   - fp32 data, parameters are pointers / int / float only, extern "C";
 *   - the element index is 64-bit (X_GID) and out-of-range threads return;
 *     every product of dimensions is formed in long long;
 *   - __restrict__ (never C99 restrict), no VLAs, no fast-math assumptions.
 * A kernel is either
 *   (a) per-thread independent (one source for GPU and twin, 1-D launch,
 *       block 256 by convention): no __shared__, no barriers, no atomics,
 *       no warp primitives, because the sim runs the threads one by one; or
 *   (b) a GPU body under #ifndef KUDA_SIM plus a C twin under #else.  The
 *       body includes "x_gpu.h" and may use X_SHARED (static, at most 48 KB
 *       per CTA in total: B1 has no kuFuncSetAttribute), __syncthreads,
 *       warp shuffles and votes, atomics, __threadfence, cp.async, bulk
 *       copies with mbarriers and mma.sync, all through x_gpu.h (no raw
 *       asm).  Every float multiply, add and fused multiply-add of the body
 *       is written __fmul_rn / __fadd_rn (__fsub_rn) / __fmaf_rn, so nvcc
 *       has no contraction freedom.  The twin is a scalar reference for the
 *       sequential sim; the body is proven in the emulator against a host
 *       implementation of its documented operation order.
 *
 * This header has an include guard so the nvcc aggregate may include several
 * kernel files that each include it.
 */
#ifndef KUDA_X_COMMON_H
#define KUDA_X_COMMON_H

#if defined(KUDA_SIM)
/* Path relative to this file, so no extra -I is needed for the sim twin. */
#include "../../libs/kuda/ops/kuda_sim_shim.h"
#elif defined(KUDA_EMU)
#include "../emu/simt_emu.h"
#endif
#include <math.h>

/* 64-bit global thread index of a 1-D launch.  blockIdx.x * blockDim.x is
 * done in 64 bits: in 32 bits it wraps once a launch has >= 2^32 threads. */
#define X_GID ((long long)blockIdx.x * (long long)blockDim.x + \
               (long long)threadIdx.x)

/* Threads of the launch that own work: count = a * b (both int), 0 when
 * either dimension is not positive (so a negative pair never turns into a
 * positive product). */
#define X_COUNT2(a, b) (((a) > 0 && (b) > 0) ? (long long)(a) * (long long)(b) : 0LL)

#endif /* KUDA_X_COMMON_H */
