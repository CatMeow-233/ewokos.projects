/*
 * q6k_row.cu - dequantize one row of a Q6_K [K, N] tensor to fp32 y[K]
 * (embedding lookup).  One thread per 256-weight super-block.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__global__ void q6k_row(const uint8_t *W, float *y, int row, int K)
{
    int nb = K / 256;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nt = gridDim.x * blockDim.x;
    for (int e = tid; e < nb * 64; e += nt) {
        int b = e >> 6, nh = (e >> 5) & 1, l = e & 31;
        int is = l >> 4;
        const uint8_t *blk = W + ((size_t)row * nb + b) * 210;
        float d = qk_h2f(qk_rd16(blk + 208));
        const uint8_t *ql = blk + nh * 64;
        const uint8_t *qh = blk + 128 + nh * 32;
        const int8_t *sc = (const int8_t *)(blk + 192) + nh * 8;
        float *yb = y + b * 256 + nh * 128 + l;
        yb[0]  = d * (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0);
        yb[32] = d * (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1);
        yb[64] = d * (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2);
        yb[96] = d * (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3);
    }
}

__global__ void q6k_rowr(const uint8_t *W, float *y, int row, int K)
{
    int nb = K / 256;
    int rg = row >> 4, gr = row & 15;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nt = gridDim.x * blockDim.x;
    for (int e = tid; e < nb * 64; e += nt) {
        int b = e >> 6, nh = (e >> 5) & 1, l = e & 31;
        int is = l >> 4;
        const uint8_t *G = W + ((size_t)rg * nb + b) * 3360;
        float d = qk_h2f(qk_rd16(G + 256 + gr * 2));
        const int8_t *sc = (const int8_t *)(G + gr * 16) + nh * 8;
        float *yb = y + b * 256 + nh * 128 + l;
        yb[0]  = d * (float)sc[is]     * (float)qk_q6qr(G, gr, nh, l, 0);
        yb[32] = d * (float)sc[is + 2] * (float)qk_q6qr(G, gr, nh, l, 1);
        yb[64] = d * (float)sc[is + 4] * (float)qk_q6qr(G, gr, nh, l, 2);
        yb[96] = d * (float)sc[is + 6] * (float)qk_q6qr(G, gr, nh, l, 3);
    }
}

#ifdef __cplusplus
}
#endif