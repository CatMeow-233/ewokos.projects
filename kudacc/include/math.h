/*
 * kudacc freestanding stub <math.h> - device intrinsic declarations.
 * kfe resolves these names as builtins at the call site (float and double
 * spellings map to the same GLSL builtin); the prototypes exist so host
 * preprocessing and mixed host/device TUs stay well formed.  INFINITY/NAN
 * and the M_* constants are seeded by the frontend itself.
 */
#ifndef _KUDACC_MATH_H
#define _KUDACC_MATH_H

float fabsf(float x);
float sqrtf(float x);
float rsqrtf(float x);
float expf(float x);
float exp2f(float x);
float logf(float x);
float log2f(float x);
float log10f(float x);
float powf(float x, float y);
float sinf(float x);
float cosf(float x);
float tanf(float x);
float asinf(float x);
float acosf(float x);
float atanf(float x);
float atan2f(float y, float x);
float sinhf(float x);
float coshf(float x);
float tanhf(float x);
float floorf(float x);
float ceilf(float x);
float roundf(float x);
float truncf(float x);
float fmodf(float x, float y);
float fminf(float x, float y);
float fmaxf(float x, float y);
float fmaf(float x, float y, float z);
float copysignf(float x, float y);
float ldexpf(float x, int n);
float frexpf(float x, int *n);
float modff(float x, float *iptr);
int   isfinite(float x);
int   isinf(float x);
int   isnan(float x);

/* CUDA fast-math intrinsics (also resolved as kfe builtins) */
float __expf(float x);
float __logf(float x);
float __log2f(float x);
float __log10f(float x);
float __sinf(float x);
float __cosf(float x);
float __tanf(float x);
float __powf(float x, float y);
float __fdividef(float x, float y);
float __frcp_rn(float x);
float __fsqrt_rn(float x);
float __frsqrt_rn(float x);

/* INFINITY, NAN and the M_* constants are seeded by the kfe frontend;
 * defining them here would shadow the seeds with unparseable builtins. */

#endif /* _KUDACC_MATH_H */