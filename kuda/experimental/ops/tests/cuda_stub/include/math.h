/*
 * math.h - stub used ONLY by tests/abi_check.sh (clang -x cuda device-only
 * check without a CUDA SDK).  nvcc supplies the real <math.h>; this file
 * declares just what the experimental kernels use, so a kernel that starts
 * using another math function is noticed here first.
 */
#ifndef KUDA_X_CUDA_STUB_MATH_H
#define KUDA_X_CUDA_STUB_MATH_H

#define INFINITY (__builtin_inff())

extern "C" __attribute__((device)) float expf(float);

#endif /* KUDA_X_CUDA_STUB_MATH_H */
