/*
 * cuda_stub_pre.h - minimal stand-in for nvcc's implicit CUDA prelude, used
 * ONLY by tests/abi_check.sh for an offline clang -x cuda --cuda-device-only
 * check (no CUDA SDK, no nvcc).  It is force-included (-include) before each
 * kernel file.  Deliberately incomplete: anything the experimental kernels
 * may not use (__shared__, __syncthreads, atomics, warp primitives) is NOT
 * provided, so using it fails this check too.
 */
#ifndef KUDA_X_CUDA_STUB_PRE_H
#define KUDA_X_CUDA_STUB_PRE_H

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__   __attribute__((host))

/* threadIdx / blockIdx / blockDim / gridDim (clang resource header) */
#include <__clang_cuda_builtin_vars.h>

#endif /* KUDA_X_CUDA_STUB_PRE_H */
