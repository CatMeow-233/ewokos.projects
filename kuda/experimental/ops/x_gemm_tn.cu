/*
 * x_gemm_tn.cu - EXPERIMENTAL (ops_x), reference grade: correct and simple,
 * NOT tuned (no tiling, no tensor cores; A is read with stride M).
 *
 *   C[m,n] = sum_k A[k,m] * B[k,n]          (C = A^T * B)
 *
 * A is K x M, B is K x N, C is M x N, all row-major fp32.  Typical use: the
 * weight gradient of one vocabulary chunk, gWb = P_b^T * H (P_b: positions x
 * chunk, H: positions x hidden).
 *
 * Launch: 1-D, block 256, blocks = ceil(M*N / 256).  One thread computes one
 * output element (m,n) = (i / N, i % N) with a serial fp32 K-loop; threads
 * with i >= M*N return.  M <= 0 or N <= 0 is a no-op; K <= 0 writes zeros.
 * Aliasing: C must not overlap A or B (__restrict__).
 *
 * Params: (const float *A, const float *B, float *C, int M, int N, int K),
 * param sizes [8,8,8,4,4,4].
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void x_gemm_tn(const float *__restrict__ A,
                          const float *__restrict__ B,
                          float *__restrict__ C, int M, int N, int K)
{
    long long i = X_GID;
    if (i >= X_COUNT2(M, N))
        return;
    long long m = i / N, n = i % N;
    const float *a = A + m;
    const float *b = B + n;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += a[(long long)k * M] * b[(long long)k * N];
    C[i] = acc;
}

#ifdef __cplusplus
}
#endif
