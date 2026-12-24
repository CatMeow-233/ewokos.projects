/*
 * x_ce_p1_tile.cu - EXPERIMENTAL (ops_x): fused pass 1 of the chunked
 * cross-entropy (llmx_dev_ce with LLMX_DEV_FUSED_P1=1).  One launch per
 * chunk computes the logits tile by tile and reduces them in the epilogue,
 * so the finite check, x_lse_acc and x_gather of the unfused schedule (three
 * kernels that walk a row with one thread) are not needed.
 *
 *   z[m,n] = sum_k A[m,k] * B[n,k]          (the logits chunk, as x_gemm_nt_tile)
 *
 * A is M x K (H), B is N x K (the chunk W_b), row-major fp32.  For every row
 * m < M and every 32-column tile t of the N columns (T = ceil(N / 32)
 * tiles), with z the tile's in-range logits of row m:
 *
 *   P[m*T + t]          = tile max tm            (planar table P, 3*M*T floats)
 *   P[M*T + m*T + t]    = tile sum ts = sum exp(z - tm)
 *   P[2*M*T + m*T + t]  = flag tf: +0 if every z is finite, NaN otherwise
 *   zy[m]               = z[m, y[m] - off]   if off <= y[m] < off + N (else untouched)
 *   Z[m*N + n]          = z[m,n]             only when Z != NULL (stored-logits mode)
 *
 * in the order of x_ce_p1.h (xcp_row_ref); x_lse_fold folds the table into
 * the running online-LSE state.  The logits follow the rule of
 * x_gemm_tile.h (one accumulator per output, fmaf over k ascending from +0),
 * so on the card Z and zy are meant to equal x_gemm_nt / x_gemm_nt_tile bit
 * for bit (not verified on an RTX 5090); the LSE state differs from the
 * x_lse_acc schedule at fp32 rounding (different summation order).
 *
 * Launch: 1-D, block exactly 256 (any other blockDim.x is a no-op), any
 * grid (grid-stride over the ceil(M/64) * T output tiles of 64 x 32;
 * llmx_dev launches one CTA per tile).  M <= 0 or N <= 0 is a no-op; K <= 0
 * gives z = 0.  Every thread of a CTA runs the epilogue (half-warp
 * shuffles); y[m] is read for m < M only.
 * Aliasing: Z, P and zy must not overlap A, B, y or each other.
 * C twin (sim): thread i = X_GID, i + gridDim.x * blockDim.x, ... takes
 * (row m, tile t) = (i / T, i % T), computes the tile's logits with the
 * scalar loop of x_gemm_nt (so the sim's Z equals the unfused sim's Z bit
 * for bit) and then xcp_row_ref.
 *
 * Params: (const float *A, const float *B, float *Z, int M, int N, int K,
 *          const int *y, int off, float *P, float *zy),
 * param sizes [8,8,8,4,4,4,8,4,8,8].
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#else
#include "x_gpu.h"
#endif
#ifndef KUDA_SIM
#include "x_gemm_tile.h"
#endif
#include "x_ce_p1.h"

#ifndef KUDA_SIM

/* the epilogue of the fused pass 1 (64 x 32 tile, 4 x 2 outputs per thread,
 * thread (ty, tx) = (tid / 16, tid % 16): the 16 threads of a tile row group
 * are one half warp, lane l of xcp_row_ref = tx) */
struct xcp_epi {
    float *Z;
    int M, N;
    const int *y;
    int off;
    float *P, *zy;
    long long T;
    __device__ __forceinline__ void operator()(long long m0, long long n0, int ty, int tx,
                                               float (&acc)[4][2]) const
    {
        const unsigned FULL = 0xffffffffu;
        const long long tn = n0 / XCP_TW;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const long long m = m0 + ty * 4 + i;
            const bool mv = m < M;
            float lm = -INFINITY, ls = 0.0f, lf = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const long long n = n0 + tx * 2 + j;
                if (n < N) {
                    if (mv && Z)
                        x_st(Z + m * N + n, acc[i][j]);
                    if (acc[i][j] > lm)
                        lm = acc[i][j];
                }
            }
#pragma unroll
            for (int d = XCP_LANES / 2; d > 0; d >>= 1) {
                float o = __shfl_xor_sync(FULL, lm, d);
                if (o > lm)
                    lm = o;
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const long long n = n0 + tx * 2 + j;
                if (n < N) {
                    float e = expf(__fsub_rn(acc[i][j], lm));
                    ls = __fadd_rn(ls, e);
                    lf = __fadd_rn(lf, __fsub_rn(acc[i][j], acc[i][j]));
                }
            }
#pragma unroll
            for (int d = XCP_LANES / 2; d > 0; d >>= 1) {
                ls = __fadd_rn(ls, __shfl_xor_sync(FULL, ls, d));
                lf = __fadd_rn(lf, __shfl_xor_sync(FULL, lf, d));
            }
            if (!mv)
                continue;
            if (tx == 0) {
                const long long mt = (long long)M * T, at = m * T + tn;
                x_st(P + at, lm);
                x_st(P + mt + at, ls);
                x_st(P + 2 * mt + at, lf);
            }
            const long long yr = (long long)x_ldg(y + m) - off - n0 - tx * 2;
#pragma unroll
            for (int j = 0; j < 2; j++)
                if (yr == j && n0 + tx * 2 + j < N)
                    x_st(zy + m, acc[i][j]);
        }
    }
};

#endif /* !KUDA_SIM */

#ifdef __cplusplus
extern "C" {
#endif

__global__ void x_ce_p1_tile(const float *__restrict__ A, const float *__restrict__ B,
                             float *__restrict__ Z, int M, int N, int K,
                             const int *__restrict__ y, int off, float *__restrict__ P,
                             float *__restrict__ zy)
{
#ifdef KUDA_SIM
    const long long T = N > 0 ? ((long long)N + XCP_TW - 1) / XCP_TW : 0;
    const long long cnt = M > 0 ? (long long)M * T : 0;
    const long long step = (long long)gridDim.x * (long long)blockDim.x;
    long long i;

    for (i = X_GID; i < cnt; i += step) {
        const long long m = i / T, t = i % T, n0 = t * XCP_TW;
        const int nv = (int)((long long)N - n0 < XCP_TW ? (long long)N - n0 : XCP_TW);
        const long long yr = (long long)y[m] - off - n0;
        float z[XCP_TW], tm, ts, tf;
        int c, k;

        for (c = 0; c < nv; c++) {
            const float *a = A + m * K, *b = B + (n0 + c) * K;
            float acc = 0.0f;
            for (k = 0; k < K; k++)
                acc += a[k] * b[k];
            z[c] = acc;
            if (Z)
                Z[m * N + n0 + c] = acc;
        }
        xcp_row_ref(z, nv, &tm, &ts, &tf);
        P[m * T + t] = tm;
        P[(long long)M * T + m * T + t] = ts;
        P[2 * (long long)M * T + m * T + t] = tf;
        if (yr >= 0 && yr < nv)
            zy[m] = z[yr];
    }
#else
    if (blockDim.x != XGT_NTH || M <= 0 || N <= 0)
        return;
    const xcp_epi e = { Z, M, N, y, off, P, zy, ((long long)N + XCP_TW - 1) / XCP_TW };
    xgt_gemm_epi<XGT_NT, 64, XCP_TW, 4, 2>(A, B, M, N, K, e);
#endif
}

#ifdef __cplusplus
}
#endif
