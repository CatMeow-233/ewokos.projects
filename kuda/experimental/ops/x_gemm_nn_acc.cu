/*
 * x_gemm_nn_acc.cu - EXPERIMENTAL (ops_x), reference grade: correct and
 * simple, NOT tuned (no tiling, no tensor cores).
 *
 *   C[m,n] += sum_k A[m,k] * B[k,n]         (C += A * B, accumulating)
 *
 * A is M x K, B is K x N, C is M x N, all row-major fp32.  Typical use: the
 * hidden-state gradient over vocabulary chunks, gH += P_b * W_b.  C is NOT
 * cleared: the caller zeroes it once (kuMemsetD32(C, 0, M*N)) before the
 * first chunk.
 *
 * Launch: 1-D, block 256, blocks = ceil(M*N / 256).  One thread owns one
 * output element (m,n) = (i / N, i % N): it forms the K-sum in a local fp32
 * accumulator and then adds it to C[m,n] once (read-modify-write by the
 * owning thread only, so no atomics are needed).  Threads with i >= M*N
 * return.  M <= 0 or N <= 0 is a no-op; K <= 0 adds 0.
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

__global__ void x_gemm_nn_acc(const float *__restrict__ A,
                              const float *__restrict__ B,
                              float *__restrict__ C, int M, int N, int K)
{
    long long i = X_GID;
    if (i >= X_COUNT2(M, N))
        return;
    long long m = i / N, n = i % N;
    const float *a = A + m * K;
    const float *b = B + n;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += a[k] * b[(long long)k * N];
    C[i] += acc;
}

#ifdef __cplusplus
}
#endif
