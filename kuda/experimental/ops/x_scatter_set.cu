/*
 * x_scatter_set.cu - EXPERIMENTAL (ops_x), reference grade: correct and
 * simple, NOT tuned.
 *
 *   Z[r, idx[r*k + i] - off] = val[r*k + i]    when 0 <= idx - off < cols
 *
 * Z is one column chunk (rows x cols, row-major fp32) whose column 0 is the
 * global column 'off'; idx (int32) and val (fp32) hold k entries per row.
 * Ids outside the chunk window are skipped (the entry belongs to another
 * chunk).  Typical uses: mask the top-K ids with val = -inf before a second
 * (tail) x_lse_acc, or overwrite the top-K gradient entries.  idx - off is
 * formed in 64 bits.
 *
 * Launch: 1-D, block 256, blocks = ceil(rows / 256).  One thread owns one
 * ROW and applies its k entries serially in order i = 0..k-1, so with
 * duplicate ids in a row the LAST one wins, deterministically, on the sim and
 * on the GPU.  Threads with r >= rows return; k <= 0 is a no-op.
 * Aliasing: Z must not overlap idx or val (__restrict__).
 *
 * Params: (float *Z, int rows, int cols, const int *idx, int k, int off,
 * const float *val), param sizes [8,4,4,8,4,4,8].
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void x_scatter_set(float *__restrict__ Z, int rows, int cols,
                              const int *__restrict__ idx, int k, int off,
                              const float *__restrict__ val)
{
    long long r = X_GID;
    if (r >= X_COUNT2(rows, 1))
        return;
    float *z = Z + r * cols;
    for (int i = 0; i < k; i++) {
        long long e = r * k + i;
        long long c = (long long)idx[e] - off;
        if (c >= 0 && c < cols)
            z[c] = val[e];
    }
}

#ifdef __cplusplus
}
#endif
