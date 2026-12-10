/*
 * x_gemm_nt.cu - EXPERIMENTAL (ops_x), reference grade: correct and simple,
 * NOT tuned (no tiling, no tensor cores).
 *
 *   C[m,n] = sum_k A[m,k] * B[n,k]          (C = A * B^T)
 *
 * A is M x K, B is N x K, C is M x N, all row-major fp32.  Typical use: one
 * logits chunk Z = H * Wb^T (H: positions x hidden, Wb: chunk rows of the
 * output head).
 *
 * Launch: 1-D, block 256, blocks = ceil(M*N / 256) (computed in 64 bits by
 * the host).  One thread computes one output element (m,n) = (i / N, i % N)
 * with a serial fp32 K-loop; threads with i >= M*N return.  M <= 0 or
 * N <= 0 is a no-op; K <= 0 writes zeros.
 * Aliasing: C must not overlap A or B (__restrict__).
 * Sim and GPU agree to fp32 rounding, not bit-exactly (FMA contraction).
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

__global__ void x_gemm_nt(const float *__restrict__ A,
                          const float *__restrict__ B,
                          float *__restrict__ C, int M, int N, int K)
{
    long long i = X_GID;
    if (i >= X_COUNT2(M, N))
        return;
    long long m = i / N, n = i % N;
    const float *a = A + m * K;
    const float *b = B + n * K;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += a[k] * b[k];
    C[i] = acc;
}

#ifdef __cplusplus
}
#endif
