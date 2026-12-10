/*
 * x_gather.cu - EXPERIMENTAL (ops_x), reference grade: correct and simple,
 * NOT tuned.
 *
 *   out[r*k + i] = Z[r, idx[r*k + i] - off]   when 0 <= idx - off < cols
 *
 * Z is one column chunk (rows x cols, row-major fp32) whose column 0 is the
 * global column 'off' (e.g. vocabulary rows [off, off+cols) of the head);
 * idx holds k global ids per row (rows x k, int32).  Ids outside the chunk
 * window (below off, or >= off + cols, negative included) leave out[]
 * UNTOUCHED, so calling the kernel once per chunk fills every slot whose id
 * lies in some chunk; the caller pre-fills out with a sentinel (e.g. NaN via
 * kuMemsetD32 0x7fc00000) to detect ids that never matched.  idx - off is
 * formed in 64 bits (no int overflow for any int values).
 *
 * Launch: 1-D, block 256, blocks = ceil(rows*k / 256).  One thread owns one
 * slot (r, i) = (j / k, j % k); threads with j >= rows*k return (rows <= 0 or
 * k <= 0 is a no-op).
 * Aliasing: out must not overlap Z or idx (__restrict__).
 *
 * Params: (const float *Z, int rows, int cols, const int *idx, int k,
 * int off, float *out), param sizes [8,4,4,8,4,4,8].
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void x_gather(const float *__restrict__ Z, int rows, int cols,
                         const int *__restrict__ idx, int k, int off,
                         float *__restrict__ out)
{
    long long j = X_GID;
    if (j >= X_COUNT2(rows, k))
        return;
    long long r = j / k;
    long long c = (long long)idx[j] - off;
    if (c >= 0 && c < cols)
        out[j] = Z[r * cols + c];
}

#ifdef __cplusplus
}
#endif
