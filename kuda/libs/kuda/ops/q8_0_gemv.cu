/*
 * GGUF Q8_0: each 32 weights occupy 34 bytes (FP16 scale, 32 signed bytes).
 * CUDA assigns a warp to each row. Four 8-lane groups decode consecutive
 * blocks, with each lane consuming four weights and four activations.
 */
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__global__ void q8_0_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    if (K <= 0 || K % 32)
        return;
    int nb = K / 32;
#ifdef __NVCC__
    int lane = threadIdx.x & 31;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int col = (lane & 7) * 4;
    if (warp >= N)
        return;
    const uint8_t *row = W + (size_t)warp * nb * 34;
    float sum = 0.0f;
    for (int b = lane / 8; b < nb; b += 4) {
        const uint8_t *block = row + (size_t)b * 34;
        /* The GGUF blocks and slices are only two-byte aligned. */
        const char2 *q = (const char2 *)(block + 2 + col);
        char2 a = q[0], c = q[1];
        float4 v = ((const float4 *)(x + b * 32 + col))[0];
        float dot = a.x * v.x + a.y * v.y + c.x * v.z + c.y * v.w;
        sum += qk_h2f_hw(qk_rd16(block)) * dot;
    }
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0)
        y[warp] = sum;
#elif defined(KUDA_SIM)
    /* The SIM descriptor invokes the entire launch once. */
    for (int r = 0; r < N; r++) {
        const uint8_t *row = W + (size_t)r * nb * 34;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *block = row + (size_t)b * 34;
            float d = qk_packed_h2f(qk_rd16(block));
            const int8_t *q = (const int8_t *)(block + 2);
            for (int col = 0; col < 32; col++)
                sum += (d * q[col]) * x[b * 32 + col];
        }
        y[r] = sum;
    }
#else
    /* Grid-stride warp-per-row path for kudacc, matching the N*32 launch
     * geometry in llm.c / packed_ops.c and gemv.cu's shuffle reduction. */
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int sub = lane >> 3;
    int col = (lane & 7) << 2;
    for (int r = warp; r < N; r += nw) {
        const uint8_t *row = W + (size_t)r * nb * 34;
        float sum = 0.0f;
        for (int b = sub; b < nb; b += 4) {
            const uint8_t *block = row + (size_t)b * 34;
            float d = qk_packed_h2f(qk_rd16(block));
            const int8_t *q = (const int8_t *)(block + 2 + col);
            const float *v = x + b * 32 + col;
            float dot = (float)q[0] * v[0] + (float)q[1] * v[1] +
                        (float)q[2] * v[2] + (float)q[3] * v[3];
            sum += d * dot;
        }
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane == 0)
            y[r] = sum;
    }
#endif
}

/* Embedding lookup, including a Q8_0 table shared with the output head. */
__global__ void q8_0_row(const uint8_t *W, float *y, int row, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K || K % 32)
        return;
    const uint8_t *block = W + ((size_t)row * (K / 32) + i / 32) * 34;
    const int8_t *q = (const int8_t *)(block + 2);
    float d = qk_packed_h2f(qk_rd16(block));
    y[i] = d * q[i % 32];
}

#ifdef __cplusplus
}
#endif
