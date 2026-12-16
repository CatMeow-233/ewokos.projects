/*
 * GGUF Q5_K: 256 weights in 176 bytes, with eight scale/min groups.
 * CUDA assigns a warp to each row and one lane to each column of a group.
 * All eight groups share the same 32-byte high-bit plane.
 */
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

// v3d_grid_stride
__global__ void q5k_gemv(const uint8_t *W, const float *x, float *y,
                        int N, int K)
{
    if (K <= 0 || K % 256)
        return;
    int nb = K / 256;
#ifdef __NVCC__
    int lane = threadIdx.x & 31;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= N)
        return;
    const uint8_t *row = W + (size_t)warp * nb * 176;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *block = row + (size_t)b * 176;
        /* The 176-byte blocks preserve the matrix's 16-byte alignment. */
        uint4 header = ((const uint4 *)block)[0];
        float d = qk_h2f_hw(header.x);
        float dmin = qk_h2f_hw(header.x >> 16);
        unsigned high = block[16 + lane];
        const float *v = x + b * 256 + lane;
        #pragma unroll
        for (int pair = 0; pair < 4; pair++) {
            unsigned low = block[48 + pair * 32 + lane];
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                int group = pair * 2 + half;
                float s, m;
                qk_scale_min_w(header.y, header.z, header.w, group, &s, &m);
                unsigned q = ((low >> (half * 4)) & 15) |
                             (((high >> group) & 1) << 4);
                sum += ((d * s) * q - dmin * m) * v[group * 32];
            }
        }
    }
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0)
        y[warp] = sum;
#elif defined(KUDA_SIM)
    for (int r = 0; r < N; r++) {
        const uint8_t *row = W + (size_t)r * nb * 176;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
        const uint8_t *block = row + (size_t)b * 176;
            float d = qk_packed_h2f(qk_rd16(block));
            float dmin = qk_packed_h2f(qk_rd16(block + 2));
            for (int group = 0; group < 8; group++) {
                float s, m;
                qk_scale_min(block + 4, group, &s, &m);
                float ds = d * s, mm = dmin * m;
                const uint8_t *low = block + 48 + (group / 2) * 32;
                for (int lane = 0; lane < 32; lane++) {
                    unsigned q = ((low[lane] >> ((group & 1) * 4)) & 15) |
                                 (((block[16 + lane] >> group) & 1) << 4);
                    sum += (ds * q - mm) * x[b * 256 + group * 32 + lane];
                }
            }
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
    for (int r = warp; r < N; r += nw) {
        const uint8_t *row = W + (size_t)r * nb * 176;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *block = row + (size_t)b * 176;
            float d = qk_packed_h2f(qk_rd16(block));
            float dmin = qk_packed_h2f(qk_rd16(block + 2));
            unsigned high = block[16 + lane];
            const float *v = x + b * 256 + lane;
            for (int pair = 0; pair < 4; pair++) {
                unsigned low = block[48 + pair * 32 + lane];
                for (int h = 0; h < 2; h++) {
                    int group = pair * 2 + h;
                    float s, m;
                    qk_scale_min(block + 4, group, &s, &m);
                    unsigned q = ((low >> (h * 4)) & 15u) |
                                 (((high >> group) & 1u) << 4);
                    sum += ((d * s) * (float)q - dmin * m) * v[group * 32];
                }
            }
        }
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane == 0)
            y[r] = sum;
    }
#endif
}

#ifdef __cplusplus
}
#endif
