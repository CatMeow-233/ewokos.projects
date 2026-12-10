/*
 * x_lse_acc.cu - EXPERIMENTAL (ops_x), reference grade: correct and simple,
 * NOT tuned (one thread walks a whole row).
 *
 * Online log-sum-exp over column chunks.  Per row r the running state is
 * (mx[r], s[r]) with LSE = mx + log(s); the caller initialises it once with
 * mx = -inf (kuMemsetD32 pattern 0xff800000) and s = 0, then launches this
 * kernel once per chunk Z (rows x cols, row-major fp32).  Update rule
 * (DESIGN 3.2), for each row:
 *
 *   cm  = max_c Z[r,c]
 *   if cm == -inf: state unchanged          (fully masked chunk / cols <= 0)
 *   mn  = max(mx[r], cm)
 *   loc = sum_c expf(Z[r,c] - mn)           (local fp32 accumulator)
 *   s[r]  = s[r] * expf(mx[r] - mn) + loc
 *   mx[r] = mn
 *
 * Final LSE (host side, in double) = s > 0 ? mx + log(s) : -inf.  -inf
 * entries contribute exp(-inf) = 0, and because a chunk whose max is -inf is
 * skipped, the expression (-inf) - (-inf) is never evaluated: an all -inf row
 * keeps (-inf, 0) and never becomes NaN.  The first non-empty chunk sees
 * mx = -inf, mn finite, so s = 0 * expf(-inf) + loc = loc.  Not handled
 * (garbage in, NaN out, as in the math): +inf or NaN entries.
 *
 * Launch: 1-D, block 256, blocks = ceil(rows / 256).  One thread owns one
 * row r (two serial passes over its cols entries: max, then sum); threads
 * with r >= rows return.
 * Aliasing: mx and s must not overlap each other or Z (__restrict__).
 *
 * Params: (const float *Z, int rows, int cols, float *mx, float *s),
 * param sizes [8,4,4,8,8].
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void x_lse_acc(const float *__restrict__ Z, int rows, int cols,
                          float *__restrict__ mx, float *__restrict__ s)
{
    long long r = X_GID;
    if (r >= X_COUNT2(rows, 1))
        return;
    const float *z = Z + r * cols;
    float cm = -INFINITY;
    for (int c = 0; c < cols; c++)
        if (z[c] > cm)
            cm = z[c];
    if (cm == -INFINITY)
        return;
    float m = mx[r];
    float mn = m > cm ? m : cm;
    float loc = 0.0f;
    for (int c = 0; c < cols; c++)
        loc += expf(z[c] - mn);
    s[r] = s[r] * expf(m - mn) + loc;
    mx[r] = mn;
}

#ifdef __cplusplus
}
#endif
