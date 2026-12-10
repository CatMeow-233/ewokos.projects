/*
 * x_softmax_scale.cu - EXPERIMENTAL (ops_x), reference grade: correct and
 * simple, NOT tuned.
 *
 *   Z[r,c] = expf(Z[r,c] - lse[r]) * coef[r]          (in place)
 *
 * Z is one column chunk (rows x cols, row-major fp32); lse and coef hold one
 * value per row.  With lse = the full-row log-sum-exp and coef = 1/N this
 * turns a logits chunk into the softmax part of dL/dz.  -inf entries become
 * 0 (for finite lse).  The formula is applied literally: lse[r] = -inf with
 * a -inf entry, or +inf/NaN inputs, give NaN exactly as the math does.
 *
 * Launch: 1-D, block 256, blocks = ceil(rows*cols / 256).  One thread owns
 * one element (r, c) = (i / cols, i % cols); threads with i >= rows*cols
 * return (rows <= 0 or cols <= 0 is a no-op).
 * Aliasing: lse and coef must not overlap Z (__restrict__); lse == coef is
 * allowed (both are read only).
 *
 * Params: (float *Z, int rows, int cols, const float *lse,
 * const float *coef), param sizes [8,4,4,8,8].
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void x_softmax_scale(float *__restrict__ Z, int rows, int cols,
                                const float *lse, const float *coef)
{
    long long i = X_GID;
    if (i >= X_COUNT2(rows, cols))
        return;
    long long r = i / cols;
    Z[i] = expf(Z[i] - lse[r]) * coef[r];
}

#ifdef __cplusplus
}
#endif
