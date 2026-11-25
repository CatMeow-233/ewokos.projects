/*
 * q6k_gemv.cu - y = W * x with W in ggml Q6_K blocks, row-major [N, K].
 * One thread per output row; K must be a multiple of 256.  Super-block
 * (210 B = 256 weights) dequantized on the fly, no per-thread scratch.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__global__ void q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    int nb = K / 256;
    const uint8_t *row = W + (size_t)i * nb * 210;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 210;
        float d = qk_h2f(qk_rd16(blk + 208));
        const float *xb = x + b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t *ql = blk + n / 2;
            const uint8_t *qh = blk + 128 + n / 4;
            const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float dot = (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0) * xb[n + l]
                          + (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1) * xb[n + l + 32]
                          + (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2) * xb[n + l + 64]
                          + (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3) * xb[n + l + 96];
                acc += d * dot;
            }
        }
    }
    y[i] = acc;
}

#ifdef __cplusplus
}
#endif