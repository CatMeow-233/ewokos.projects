/*
 * x_xquant.cu - EXPERIMENTAL (ops_x): the fixed-point digits of T columns
 * of x for the multi-column kernels x_q4k_gemm.cu and x_q6k_gemm.cu.
 *
 * Params: (const float *x, uint8_t *dig, int T, int K)
 * param sizes [8,8,4,4].
 * x holds T columns of K floats (column t at x + t * K); K is a multiple of
 * 256 (the rest of K is ignored); x and dig are 16-byte aligned (the
 * adapter in llm/experimental/engine/llm_x_mv.inc checks it).  dig receives
 * T * (K / 256) slots of XMV_DIG = 1280 bytes, slot (t, b) at
 * dig + (t * (K / 256) + b) * 1280: exactly the bytes xmv_quant
 * (x_mv_ring.h) writes into a warp's digit slot for super-block b of
 * column t, with the Q4_K min sums and the step in the padding and every
 * other padding byte 0.  The single-column GEMVs quantize their x in the
 * warp; the multi-column kernels read these slots instead, so one column's
 * digits are made once per launch, not once per row group.
 *
 * Launch: 1-D grid, block 128 (four warps; one warp per item (t, b),
 * grid-stride; larger blocks are allowed, the extra warps only join no
 * barrier and do nothing).  Shared memory: 9216 bytes static.
 *
 * GPU body: per item the warp copies the 256 floats into shared memory
 * (x_ldg, 8 per lane), zeroes the slot, runs xmv_quant with the min sums,
 * and stores the 80 16-byte words of the slot.
 *
 * C twin (sim): does nothing.  The C twins of x_q4k_gemm and x_q6k_gemm
 * read x itself (the scalar order of the stable twins), not the digits.
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#else
#include "x_gpu.h"
#endif
#include "x_mv_ring.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void x_xquant(const float *x, uint8_t *dig, int T, int K)
{
    (void)x;
    (void)dig;
    (void)T;
    (void)K;
}
#else /* GPU body */

__global__ void XMV_BOUNDS
x_xquant(const float *__restrict__ x, uint8_t *__restrict__ dig, int T, int K)
{
    X_SHARED(uint4, s_x, XMV_NW * (XMV_XB / 16));
    X_SHARED(uint4, s_slot, XMV_NW * (XMV_DIG / 16));
    const int wid = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    x_griddep_wait();
    if (wid >= XMV_NW)
        return;
    const int nb = K > 0 ? K >> 8 : 0;
    const long long items = T > 0 ? (long long)T * nb : 0;
    X_SPTR(uint4) xs = s_x + wid * (XMV_XB / 16);
    X_SPTR(uint4) sl = s_slot + wid * (XMV_DIG / 16);
    for (long long it = (long long)blockIdx.x * XMV_NW + wid; it < items;
         it += (long long)gridDim.x * XMV_NW) {
        long long t = it / nb, b = it - t * nb;
        const float4 *src = (const float4 *)(x + t * K + b * 256);
        /* the previous item's stores read the slot: order them first */
        __syncwarp();
        float4 v0 = x_ldg(src + 2 * lane), v1 = x_ldg(src + 2 * lane + 1);
        X_SPTR(float4) xf = X_SCAST(float4, xs);
        xf[2 * lane] = v0;
        xf[2 * lane + 1] = v1;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = lane; i < XMV_DIG / 16; i += 32)
            if (!X_MV_MUT(23))
                sl[i] = z;
        __syncwarp();
        xmv_quant(xf, X_SCAST(uint2, sl), X_SCAST(float, sl), lane, 1);
        uint4 *dst = (uint4 *)(dig + it * (long long)XMV_DIG);
        for (int i = lane; i < XMV_DIG / 16; i += 32) {
            uint4 w = sl[i];
            x_st(dst + i, w);
        }
    }
}
#endif /* GPU body */

#ifdef __cplusplus
}
#endif
