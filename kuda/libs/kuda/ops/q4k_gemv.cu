/*
 * q4k_gemv.cu - y = W * x with W in ggml Q4_K blocks, row-major [N, K].
 * One thread per output row; K must be a multiple of 256.  Each super-block
 * (144 B = 256 weights) is dequantized on the fly into the dot product, so
 * no per-thread scratch (local memory) is needed.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    int nb = K / 256;
    const uint8_t *row = W + (size_t)i * nb * 144;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 144;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            const uint8_t *q = qs + (j / 2) * 32;
            const float *xj = xb + j * 32;
            if (j & 1) {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] >> 4) - mm) * xj[l];
            } else {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] & 0xF) - mm) * xj[l];
            }
        }
    }
    y[i] = acc;
}

#ifdef __cplusplus
}
#endif