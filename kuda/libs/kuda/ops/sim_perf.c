/*
 * sim_perf.c - sequential C twins of the GPU-only performance kernels
 * (ops/gpu/tiled_gemm.cu, ops/gpu/wmma_gemm.cu).  Same tile math, no shared
 * memory or warp primitives; wmma_gemm emulates fp16 inputs / fp32 accumulate.
 */
#include "perf_kernels.h"
#include "fp16.h"

#define TILE 16

void tiled_gemm(const float *A, const float *B, const float *bias, float *C,
                int M, int N, int K)
{
    for (int tm = 0; tm < M; tm += TILE)
        for (int tn = 0; tn < N; tn += TILE) {
            float acc[TILE][TILE];
            for (int r = 0; r < TILE; r++)
                for (int c = 0; c < TILE; c++)
                    acc[r][c] = 0.0f;
            for (int t = 0; t < K; t += TILE)
                for (int r = 0; r < TILE; r++)
                    for (int c = 0; c < TILE; c++)
                        for (int i = 0; i < TILE; i++) {
                            int row = tm + r, col = tn + c, k = t + i;
                            if (row < M && col < N && k < K)
                                acc[r][c] += A[row * K + k] * B[k * N + col];
                        }
            for (int r = 0; r < TILE; r++)
                for (int c = 0; c < TILE; c++) {
                    int row = tm + r, col = tn + c;
                    if (row < M && col < N)
                        C[row * N + col] = acc[r][c] + (bias ? bias[col] : 0.0f);
                }
        }
}

void wmma_gemm(const uint16_t *A, const uint16_t *B, const float *bias,
               float *C, int M, int N, int K)
{
    for (int tm = 0; tm < M; tm += 16)
        for (int tn = 0; tn < N; tn += 16) {
            float acc[16][16];
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++)
                    acc[r][c] = 0.0f;
            for (int k = 0; k < K; k += 16)
                for (int r = 0; r < 16; r++)
                    for (int c = 0; c < 16; c++)
                        for (int i = 0; i < 16; i++)
                            acc[r][c] += h2f(A[(tm + r) * K + k + i]) *
                                         h2f(B[(k + i) * N + tn + c]);
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++)
                    C[(tm + r) * N + tn + c] =
                        acc[r][c] + (bias ? bias[tn + c] : 0.0f);
        }
}