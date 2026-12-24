/*
 * x_gemm_tn_tile.cu - EXPERIMENTAL (ops_x): tiled form of x_gemm_tn, same
 * parameters and the same result rule (x_gemm_tile.h).
 *
 *   C[m,n] = sum_k A[k,m] * B[k,n]          (C = A^T * B)
 *
 * A is K x M, B is K x N, C is M x N, all row-major fp32.
 * Use: gWb = P_b^T * H (M = chunk, N = hidden, K = positions).
 *
 * Tile 64 x 64 outputs per CTA, 4 x 4 per thread, k slices of 16
 * through two shared buffers (x_gemm_tile.h).  Per output: one fp32
 * accumulator, fmaf over k ascending from +0, so on the card the result is
 * meant to equal x_gemm_tn's bit for bit (nvcc contracts its loop to FFMA);
 * not verified on an RTX 5090.
 *
 * Launch: 1-D, block exactly 256, any grid (grid-stride over the
 * ceil(M/64) * ceil(N/64) tiles; llmx_dev launches one CTA per tile).
 * M <= 0 or N <= 0 is a no-op; K <= 0 writes zeros.
 * Aliasing: C must not overlap A or B (__restrict__).
 * C twin (sim): the scalar loop of x_gemm_tn, grid-stride per thread.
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

__global__ void x_gemm_tn_tile(const float *__restrict__ A,
                               const float *__restrict__ B,
                               float *__restrict__ C, int M, int N, int K)
{
#ifdef KUDA_SIM
    xgt_twin(XGT_TN, A, B, C, M, N, K);
#else
    xgt_gemm<XGT_TN, 64, 64, 4, 4>(A, B, C, M, N, K);
#endif
}

#ifdef __cplusplus
}
#endif
