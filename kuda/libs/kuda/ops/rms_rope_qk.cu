/*
 * rms_rope_qk.cu - fused per-head RMS norm + NeoX rope for query/key rows.
 * One block per row (rows_q q rows followed by rows_k k rows), blockDim 64.
 * neox == 0 rotates interleaved pairs, neox != 0 rotates split halves.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void rms_rope_qk(float *xq, const float *gq, int rows_q, int heads_q,
                            float *xk, const float *gk, int rows_k, int heads_k,
                            int cols, int pos0, float base, const float *ff,
                            int neox, float eps)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows_q + rows_k)
        return;
    float *x;
    const float *g;
    int heads, r;
    if (row < rows_q) {
        x = xq; g = gq; heads = heads_q; r = row;
    } else {
        x = xk; g = gk; heads = heads_k; r = row - rows_q;
    }
    float *p = x + (size_t)r * cols;
    float ss = 0.0f;
    for (int j = 0; j < cols; j++)
        ss += p[j] * p[j];
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    int half = cols / 2;
    int pos = pos0 + r / heads;
    for (int j = 0; j < half; j++) {
        float freq = powf(base, -(float)(2 * j) / (float)cols);
        if (ff)
            freq /= ff[j];
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        int i0 = neox ? j : 2 * j;
        int i1 = neox ? j + half : 2 * j + 1;
        float y0 = g[i0] * (p[i0] * inv);
        float y1 = g[i1] * (p[i1] * inv);
        p[i0] = y0 * c - y1 * s;
        p[i1] = y0 * s + y1 * c;
    }
}
#else
__device__ __forceinline__ void rms_rope_qk_body(float *xq, const float *gq, int rows_q, int heads_q,
                                                float *xk, const float *gk, int rows_k, int heads_k,
                                                int cols, int pos0, float base, const float *ff,
                                                int neox, float eps)
{
    int tid = threadIdx.x;
    int row = blockIdx.x;
    if (row >= rows_q + rows_k)
        return;
    float *x;
    const float *g;
    int heads, r;
    if (row < rows_q) {
        x = xq; g = gq; heads = heads_q; r = row;
    } else {
        x = xk; g = gk; heads = heads_k; r = row - rows_q;
    }
    float *p = x + (size_t)r * cols;
    float ss = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        float v = p[j];
        ss += v * v;
    }
    __shared__ float red[32];
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0)
        red[wid] = ss;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        float v = (lane < nw) ? red[lane] : 0.0f;
        for (int o = 16; o; o >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0)
            red[0] = v;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / (float)cols + eps);
    int half = cols / 2;
    int pos = pos0 + r / heads;
    for (int j = tid; j < half; j += blockDim.x) {
        float freq = powf(base, -(float)(2 * j) / (float)cols);
        if (ff)
            freq /= ff[j];
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        int i0 = neox ? j : 2 * j;
        int i1 = neox ? j + half : 2 * j + 1;
        float y0 = g[i0] * (p[i0] * inv);
        float y1 = g[i1] * (p[i1] * inv);
        p[i0] = y0 * c - y1 * s;
        p[i1] = y0 * s + y1 * c;
    }
}

__global__ void rms_rope_qk(float *xq, const float *gq, int rows_q, int heads_q,
                            float *xk, const float *gk, int rows_k, int heads_k,
                            int cols, int pos0, float base, const float *ff,
                            int neox, float eps)
{
    rms_rope_qk_body(xq, gq, rows_q, heads_q, xk, gk, rows_k, heads_k,
                     cols, pos0, base, ff, neox, eps);
}

#if !defined(KUDACC_QC) && !defined(KUDACC_PORTABLE)
__global__ void rms_rope_qkv(float *xq, const float *gq, float *xk, const float *gk,
                             float *xv, const float *gv, int heads_q, int heads_k,
                             int cols, int pos0, float base, const float *ff,
                             int neox, float eps)
{
    if (blockIdx.x < heads_q + heads_k) {
        rms_rope_qk_body(xq, gq, heads_q, heads_q, xk, gk, heads_k, heads_k,
                         cols, pos0, base, ff, neox, eps);
        return;
    }
    int row = blockIdx.x - heads_q - heads_k;
    if (row >= heads_k)
        return;
    /* Only Q/K rotate; V must preserve the value basis. */
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float *p = xv + (size_t)row * cols;
    const float4 *p4 = (const float4 *)p, *g4 = (const float4 *)gv;
    float ss = 0.0f;
    if (tid < 64) {
        for (int j = tid; j < cols >> 2; j += 64) {
            float4 v = p4[j];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    __shared__ float red[32];
    __syncthreads();
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0 && wid < 2)
        red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float total = lane < 2 ? red[lane] : 0.0f;
        for (int o = 16; o; o >>= 1)
            total += __shfl_down_sync(0xffffffffu, total, o);
        if (lane == 0)
            red[0] = total;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / (float)cols + eps);
    if (tid < 64) {
        for (int j = tid; j < cols >> 2; j += 64) {
            float4 v = p4[j], g = g4[j];
            ((float4 *)p)[j] = make_float4(v.x * inv * g.x, v.y * inv * g.y,
                                         v.z * inv * g.z, v.w * inv * g.w);
        }
    }
}
#endif
#endif


#ifdef KUDA_SIM
__global__ void gemv_f32_gelu(const float *W, const float *x, float *y,
                              const float *g, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const float *w = W + (size_t)i * K;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += w[k] * x[k];
    float v = acc;
    float t = (0.044715f * v) * v;
    float inner = 0.7978845608f * fmaf(v, t, v);
    y[i] = 0.5f * v * (1.0f + tanhf(inner)) * g[i];
}
#else
__global__ void gemv_f32_gelu(const float *W, const float *x, float *y,
                              const float *g, int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int vec = (K & 3) == 0 && (((uintptr_t)W | (uintptr_t)x) & 15) == 0;
    for (int i = warp; i < N; i += nw) {
        const float *w = W + (size_t)i * K;
        float acc = 0.0f;
        if (vec) {
            const float4 *w4 = (const float4 *)w;
            const float4 *x4 = (const float4 *)x;
            for (int j = lane; j < K >> 2; j += 32) {
                float4 a = w4[j], b = x4[j];
                acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int k = lane; k < K; k += 32)
                acc += w[k] * x[k];
        }
        for (int o = 16; o; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            float v = acc;
            float t = (0.044715f * v) * v;
            float inner = 0.7978845608f * fmaf(v, t, v);
            y[i] = 0.5f * v * (1.0f + tanhf(inner)) * g[i];
        }
    }
}
#endif


#ifdef __cplusplus
}
#endif
