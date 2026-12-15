/*
 * q8_0_gemv.cu - y = W * x with W in ggml Q8_0 blocks (34 B = 32 weights),
 * plus q8_0_row embedding row dequantization.
 * Compiled natively by kudacc (--target spacemit.k3) to RV64GCV + Zfh.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__device__ static inline float q8_0_row_dot(const uint8_t *row, const float *x,
                                            int nb)
{
    float vsum[32];
    for (int l = 0; l < 32; l++)
        vsum[l] = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 34;
        float d = qk_h2f(qk_rd16(blk));
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xb = x + (size_t)b * 32;
        for (int l = 0; l < 32; l++)
            vsum[l] += (d * (float)qs[l]) * xb[l];
    }
    float acc = 0.0f;
    for (int l = 0; l < 32; l++)
        acc += vsum[l];
    return acc;
}

__global__ void q8_0_gemv(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int nb = K >> 5;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q8_0_row_dot(W + (size_t)i * (size_t)nb * 34, x, nb);
}

__global__ void q8_0_row(const uint8_t *W, float *y, int row, int K)
{
    int nb = K >> 5;
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * (size_t)nb + (size_t)b) * 34;
    float d = qk_h2f(qk_rd16(blk));
    const int8_t *qs = (const int8_t *)(blk + 2);
    float *yb = y + (size_t)b * 32;
    for (int l = 0; l < 32; l++)
        yb[l] = d * (float)qs[l];
}

#ifdef __cplusplus
}
#endif
