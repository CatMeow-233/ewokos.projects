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
 *
 * Kernel rules for this directory (see kuda/experimental/README.md):
 *   - per-thread independent only: no __shared__, no __syncthreads, no
 *     atomics, no warp primitives (the sim runs threads sequentially);
 *   - fp32 data, parameters are pointers / int / float only, extern "C";
 *   - 1-D launches (block 256 by convention); the element index is 64-bit
 *     (X_GID) and out-of-range threads return;
 *   - every product of dimensions is formed in long long;
 *   - __restrict__ (never C99 restrict), no VLAs, no fast-math assumptions.
 *
 * This header has an include guard so the nvcc aggregate may include several
 * kernel files that each include it.
 */
#ifndef KUDA_X_COMMON_H
#define KUDA_X_COMMON_H

#ifdef KUDA_SIM
/* Path relative to this file, so no extra -I is needed for the sim twin. */
#include "../../libs/kuda/ops/kuda_sim_shim.h"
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
