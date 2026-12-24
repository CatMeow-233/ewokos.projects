/*
 * x_gemm_nt_tile.cu - EXPERIMENTAL (ops_x): tiled form of x_gemm_nt, same
 * parameters and the same result rule (x_gemm_tile.h).
 *
 *   C[m,n] = sum_k A[m,k] * B[n,k]          (C = A * B^T)
 *
 * A is M x K, B is N x K, C is M x N, all row-major fp32.
 * Use: the logits chunk Z = H * Wb^T (M = positions, so one tile row).
 *
 * Tile 64 x 32 outputs per CTA, 4 x 2 per thread, k slices of 16
 * through two shared buffers (x_gemm_tile.h).  Per output: one fp32
 * accumulator, fmaf over k ascending from +0, so on the card the result is
 * meant to equal x_gemm_nt's bit for bit (nvcc contracts its loop to FFMA);
 * not verified on an RTX 5090.
 *
 * Launch: 1-D, block exactly 256, any grid (grid-stride over the
 * ceil(M/64) * ceil(N/32) tiles; llmx_dev launches one CTA per tile).
 * M <= 0 or N <= 0 is a no-op; K <= 0 writes zeros.
 * Aliasing: C must not overlap A or B (__restrict__).
 * C twin (sim): the scalar loop of x_gemm_nt, grid-stride per thread.
 *
 * Params: (const float *A, const float *B, float *C, int M, int N, int K),
 * param sizes [8,8,8,4,4,4].
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#else
#include "x_gpu.h"
#endif
#include "x_gemm_tile.h"

#ifdef __cplusplus
extern "C" {
#endif

__global__ void x_gemm_nt_tile(const float *__restrict__ A,
                               const float *__restrict__ B,
                               float *__restrict__ C, int M, int N, int K)
{
#ifdef KUDA_SIM
    xgt_twin(XGT_NT, A, B, C, M, N, K);
#else
    xgt_gemm<XGT_NT, 64, 32, 4, 2>(A, B, C, M, N, K);
#endif
}

#ifdef __cplusplus
}
#endif
