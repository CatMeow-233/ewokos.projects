/*
 * x_lse_fold.cu - EXPERIMENTAL (ops_x): second kernel of the fused CE
 * pass 1 (llmx_dev_ce with LLMX_DEV_FUSED_P1=1).  Folds the tile partials
 * that x_ce_p1_tile wrote for one chunk into the running per-row state.
 *
 * P is the planar table of x_ce_p1_tile for rows x T tiles: tile maxima
 * P[r*T + t], tile sums P[rows*T + r*T + t], flags P[2*rows*T + r*T + t].
 * For every row r < rows, in the order of x_ce_p1.h (xlf_row_ref: 256 lanes
 * fold t = lane, lane + 256, ... with the online-LSE combine, then a fixed
 * tree over the lanes):
 *
 *   (mx[r], s[r]) = comb((mx[r], s[r]), fold of the row's T partials)
 *   fin[r]        = fin[r] + sum of the row's flags   (+0 or NaN)
 *
 * The caller initialises mx = -inf, s = 0, fin = 0 once (kuMemsetD32), as for
 * x_lse_acc; final LSE (host, double) = s > 0 ? mx + log(s) : -inf, and a
 * non-finite fin marks a row with a non-finite logit.  A fold whose maximum
 * is -inf (T <= 0) leaves (mx, s) unchanged.
 *
 * Launch: 1-D, block exactly 256 (any other blockDim.x is a no-op), any
 * grid (CTA b takes rows b, b + gridDim.x, ...; llmx_dev launches one CTA
 * per row).  rows <= 0 is a no-op.
 * Aliasing: mx, s and fin must not overlap each other or P.
 * C twin (sim): thread r = X_GID, r + gridDim.x * blockDim.x, ... runs
 * xlf_row_ref for row r.
 *
 * Params: (const float *P, int rows, int T, float *mx, float *s, float *fin),
 * param sizes [8,4,4,8,8,8].
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#else
#include "x_gpu.h"
#endif
#include "x_ce_p1.h"

#ifndef KUDA_SIM

/* comb of x_ce_p1.h with the _rn intrinsics */
static __device__ __forceinline__ void xlf_comb(float &am, float &as, float bm, float bs)
{
    if (bm == -INFINITY)
        return;
    if (am == -INFINITY) {
        am = bm;
        as = bs;
        return;
    }
    const float m = bm > am ? bm : am;
    const float x = __fmul_rn(as, expf(__fsub_rn(am, m)));
    const float y = __fmul_rn(bs, expf(__fsub_rn(bm, m)));
    as = __fadd_rn(x, y);
    am = m;
}

#endif /* !KUDA_SIM */

#ifdef __cplusplus
extern "C" {
#endif

__global__ void x_lse_fold(const float *__restrict__ P, int rows, int T,
                           float *__restrict__ mx, float *__restrict__ s,
                           float *__restrict__ fin)
{
#ifdef KUDA_SIM
    const long long step = (long long)gridDim.x * (long long)blockDim.x;
    const long long nt = T > 0 ? T : 0, mt = (long long)(rows > 0 ? rows : 0) * nt;
    long long r;

    for (r = X_GID; r < rows; r += step)
        xlf_row_ref(P + r * nt, P + mt + r * nt, P + 2 * mt + r * nt, (int)nt, mx + r, s + r,
                    fin + r);
#else
    X_SHARED(float, sm, XLF_LANES);
    X_SHARED(float, ss, XLF_LANES);
    X_SHARED(float, sf, XLF_LANES);

    if (blockDim.x != XLF_LANES || rows <= 0)
        return;
    const int tid = (int)threadIdx.x;
    const long long nt = T > 0 ? T : 0, mt = (long long)rows * nt;
    for (long long r = blockIdx.x; r < rows; r += gridDim.x) {
        float m = -INFINITY, a = 0.0f, f = 0.0f;
        for (long long t = tid; t < nt; t += XLF_LANES) {
            xlf_comb(m, a, x_ldg(P + r * nt + t), x_ldg(P + mt + r * nt + t));
            f = __fadd_rn(f, x_ldg(P + 2 * mt + r * nt + t));
        }
        sm[tid] = m;
        ss[tid] = a;
        sf[tid] = f;
        __syncthreads();
        for (int d = XLF_LANES / 2; d > 0; d >>= 1) {
            if (tid < d) {
                float bm = sm[tid], bs = ss[tid];
                xlf_comb(bm, bs, sm[tid + d], ss[tid + d]);
                sm[tid] = bm;
                ss[tid] = bs;
                sf[tid] = __fadd_rn(sf[tid], sf[tid + d]);
            }
            __syncthreads();
        }
        if (tid == 0) {
            float rm = x_ld(mx + r), rs = x_ld(s + r);
            xlf_comb(rm, rs, sm[0], ss[0]);
            x_st(mx + r, rm);
            x_st(s + r, rs);
            x_st(fin + r, __fadd_rn(x_ld(fin + r), sf[0]));
        }
        __syncthreads();   /* sm/ss/sf are reused by the next row */
    }
#endif
}

#ifdef __cplusplus
}
#endif
