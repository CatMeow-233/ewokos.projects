/*
 * attention_decode_gqa.cu - single-query grouped-query attention over a KV
 * cache.  Like attention_decode.cu but q/out have `heads` heads while the
 * K/V cache has `kv_heads` (heads must be a multiple of kv_heads); query
 * head h attends with kv head h * kv_heads / heads.
 *
 * Launch gridDim.x == heads with blockDim.x in {128, 256} for the
 * block-per-head path (GPU: warp per position for the scores with float4
 * lanes over hd, smem softmax with block reductions, output accumulated by
 * groups of hd lanes; requires plen <= 2048, hd <= 128, blockDim % hd == 0).
 * Any other config runs the legacy one-thread-per-head path (three
 * recomputed passes, no scratch).  The sim twin accepts both configs and
 * computes each head scalar-wise on thread 0 of its block.
 *
 * attention_decode_gqa_sc adds Gemma-2 style attention logit softcapping:
 * score = cap * tanh(score / cap) after scaling (cap <= 0 disables, which
 * is exactly the plain attention_decode_gqa path).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
typedef struct { float x, y, z, w; } float4;
static float4 make_float4(float a, float b, float c, float d)
{
    float4 r = { a, b, c, d };
    return r;
}
#endif
#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GQA_MAX_PLEN 2048
#define GQA_MAX_HD 128

__device__ static inline int gqa_block_per_head(int heads, int hd, int plen)
{
    return gridDim.x == (unsigned)heads &&
           (blockDim.x == 128 || blockDim.x == 256) && blockDim.y == 1 &&
           plen <= GQA_MAX_PLEN && hd <= GQA_MAX_HD && (blockDim.x % hd) == 0;
}

__device__ static inline float gqa_cap(float s, float cap)
{
    return cap > 0.0f ? cap * tanhf(s / cap) : s;
}

__device__ static void gqa_head_scalar(const float *q, const float *K,
                                       const float *V, float *out, int h,
                                       int heads, int kv_heads, int hd,
                                       int plen, float scale, float cap)
{
    int kvh = h * kv_heads / heads;
    const float *qh = q + h * hd;

    float m = -3.402823466e38f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        s = gqa_cap(s * scale, cap);
        if (s > m)
            m = s;
    }

    float sum = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        sum += expf(gqa_cap(s * scale, cap) - m);
    }

    float *oh = out + h * hd;
    for (int d = 0; d < hd; d++)
        oh[d] = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        float w = expf(gqa_cap(s * scale, cap) - m) / sum;
        const float *vp = V + ((size_t)p * kv_heads + kvh) * hd;
        for (int d = 0; d < hd; d++)
            oh[d] += w * vp[d];
    }
}

#ifdef KUDA_SIM
__device__ static void gqa_body(const float *q, const float *K,
                                const float *V, float *out, int heads,
                                int kv_heads, int hd, int plen,
                                float scale, float cap)
{
    int h;
    if (gqa_block_per_head(heads, hd, plen)) {
        if (threadIdx.x != 0)
            return;
        h = blockIdx.x;
    } else {
        h = blockIdx.x * blockDim.x + threadIdx.x;
        if (h >= heads)
            return;
    }
    gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen, scale, cap);
}
#else
__device__ __forceinline__ float gqa_warp_reduce(float v, int is_max)
{
    for (int o = 16; o; o >>= 1) {
        float w = __shfl_down_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, w) : v + w;
    }
    return v;
}

__device__ __forceinline__ float gqa_block_reduce(float v, float *red, int is_max)
{
    __syncthreads();
    v = gqa_warp_reduce(v, is_max);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0)
        red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        v = (lane < nw) ? red[lane] : (is_max ? -INFINITY : 0.0f);
        v = gqa_warp_reduce(v, is_max);
        if (lane == 0)
            red[0] = v;
    }
    __syncthreads();
    return red[0];
}

__device__ static void gqa_body(const float *q, const float *K,
                                const float *V, float *out, int heads,
                                int kv_heads, int hd, int plen,
                                float scale, float cap)
{
    if (gqa_block_per_head(heads, hd, plen)) {
        __shared__ float sc[GQA_MAX_PLEN];
        __shared__ __align__(16) float qh[GQA_MAX_HD];
        __shared__ float partial[256];
        __shared__ float red[32];
        int h = blockIdx.x;
        int kvh = h * kv_heads / heads;
        int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
        int nwarp = blockDim.x >> 5;
        for (int d = tid; d < hd; d += blockDim.x)
            qh[d] = q[h * hd + d];
        __syncthreads();
        /* scores: warp per position, lanes stride over hd */
        int vec = (hd & 3) == 0 && ((uintptr_t)K & 15) == 0;
        for (int p = wid; p < plen; p += nwarp) {
            const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
            float s = 0.0f;
            if (vec) {
                const float4 *kp4 = (const float4 *)kp;
                const float4 *qh4 = (const float4 *)qh;
                for (int d = lane; d < hd >> 2; d += 32) {
                    float4 a = kp4[d], b = qh4[d];
                    s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            } else {
                for (int d = lane; d < hd; d += 32)
                    s += kp[d] * qh[d];
            }
            s = gqa_warp_reduce(s, 0);
            if (lane == 0)
                sc[p] = gqa_cap(s * scale, cap);
        }
        __syncthreads();
        float m = -INFINITY;
        for (int p = tid; p < plen; p += blockDim.x)
            m = fmaxf(m, sc[p]);
        m = gqa_block_reduce(m, red, 1);
        float sum = 0.0f;
        for (int p = tid; p < plen; p += blockDim.x) {
            float e = expf(sc[p] - m);
            sc[p] = e;
            sum += e;
        }
        sum = gqa_block_reduce(sum, red, 0);
        float inv = 1.0f / sum;
        __syncthreads();
        /* output: groups of hd lanes, each group sums a position subset */
        int groups = blockDim.x / hd;
        int g = tid / hd, d = tid % hd;
        float acc = 0.0f;
        for (int p = g; p < plen; p += groups)
            acc += sc[p] * V[((size_t)p * kv_heads + kvh) * hd + d];
        partial[tid] = acc * inv;
        __syncthreads();
        if (tid < hd) {
            float o = 0.0f;
            for (int gg = 0; gg < groups; gg++)
                o += partial[gg * hd + tid];
            out[h * hd + tid] = o;
        }
        return;
    }
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads)
        return;
    gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen, scale, cap);
}
#endif

__global__ void attention_decode_gqa(const float *q, const float *K,
                                     const float *V, float *out, int heads,
                                     int kv_heads, int hd, int plen,
                                     int maxpos, float scale)
{
    (void)maxpos;
    gqa_body(q, K, V, out, heads, kv_heads, hd, plen, scale, 0.0f);
}

/* Block-per-head online softmax: warps split the positions, one pass over
 * K/V, partial (m, l, acc) merged through shared memory.  4.6 KB of smem
 * (the three-pass path above needs 9 KB, and the carve-out squeezes L1).
 * Launch gridDim.x == heads, blockDim.x a multiple of 32; hd <= 128, %4 == 0. */
#ifndef KUDA_SIM
__device__ __forceinline__ float gqa2_wsum(float v)
{
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ static void gqa2_body(const float *q, const float *K,
                                 const float *V, float *out, int heads,
                                 int kv_heads, int hd, int plen,
                                 float scale, float cap)
{
    __shared__ __align__(16) float qh[GQA_MAX_HD];
    __shared__ float pm[8], pl[8];
    __shared__ float pa[8][GQA_MAX_HD];
    int h = blockIdx.x;
    if (h >= heads)
        return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nwarp = blockDim.x >> 5;
    int kvh = h * kv_heads / heads;
    if (hd > 128 || (hd & 3) != 0) {
        if (tid == 0)
            gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen,
                            scale, cap);
        return;
    }
    int nd = hd >> 2;
    for (int d = tid; d < hd; d += blockDim.x)
        qh[d] = q[h * hd + d];
    __syncthreads();
    const float4 *qh4 = (const float4 *)qh;
    float4 q0 = qh4[lane < nd ? lane : 0];
    float m = -INFINITY, l = 0.0f;
    float a0x = 0, a0y = 0, a0z = 0, a0w = 0;
    for (int p = wid; p < plen; p += nwarp) {
        const float4 *kp = (const float4 *)(K + ((size_t)p * kv_heads + kvh) * hd);
        float4 k0 = lane < nd ? kp[lane] : make_float4(0, 0, 0, 0);
        float s = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
        s = gqa_cap(gqa2_wsum(s) * scale, cap);
        float mn = fmaxf(m, s);
        float r = expf(m - mn), e = expf(s - mn);
        l = l * r + e;
        const float4 *vp = (const float4 *)(V + ((size_t)p * kv_heads + kvh) * hd);
        float4 v0 = lane < nd ? vp[lane] : make_float4(0, 0, 0, 0);
        a0x = a0x * r + e * v0.x; a0y = a0y * r + e * v0.y;
        a0z = a0z * r + e * v0.z; a0w = a0w * r + e * v0.w;
        m = mn;
    }
    if (lane == 0) {
        pm[wid] = m;
        pl[wid] = l;
    }
    if (lane < nd) {
        pa[wid][lane * 4 + 0] = a0x;
        pa[wid][lane * 4 + 1] = a0y;
        pa[wid][lane * 4 + 2] = a0z;
        pa[wid][lane * 4 + 3] = a0w;
    }
    __syncthreads();
    if (tid < hd) {
        float M = pm[0];
        for (int w = 1; w < nwarp; w++)
            M = fmaxf(M, pm[w]);
        float acc = 0.0f, L = 0.0f;
        for (int w = 0; w < nwarp; w++) {
            float r = expf(pm[w] - M);
            acc += r * pa[w][tid];
            L += r * pl[w];
        }
        out[h * hd + tid] = acc / L;
    }
}
#endif

__global__ void attention_decode_gqa2(const float *q, const float *K,
                                      const float *V, float *out, int heads,
                                      int kv_heads, int hd, int plen,
                                      int maxpos, float scale)
{
    (void)maxpos;
#ifdef KUDA_SIM
    /* lane-parallel twin of the GPU block-per-head online-softmax path:
     * same float4 lane mapping, butterfly sum order, position split and
     * partial merge as gqa2_body */
    {
        int h = blockIdx.x;
        if (h >= heads)
            return;
        if (hd > 128 || (hd & 3) != 0 || plen > GQA_MAX_PLEN) {
            if (threadIdx.x == 0)
                gqa_head_scalar(q, K, V, out, h, heads, kv_heads, hd, plen,
                                scale, 0.0f);
            return;
        }
        int kvh = h * kv_heads / heads, nd = hd >> 2;
        int nwarp = blockDim.x >> 5;
        float qh[GQA_MAX_HD];
        for (int d = 0; d < hd; d++)
            qh[d] = q[h * hd + d];
        const float4 *qh4 = (const float4 *)qh;
        float pm[8], pl[8], pa[8][GQA_MAX_HD];
        for (int w = 0; w < nwarp; w++) {
            pm[w] = -INFINITY;
            pl[w] = 0.0f;
            for (int d = 0; d < hd; d++)
                pa[w][d] = 0.0f;
        }
        for (int p = 0; p < plen; p++) {
            int w = p % nwarp;
            const float4 *kp = (const float4 *)(K + ((size_t)p * kv_heads + kvh) * hd);
            const float4 *vp = (const float4 *)(V + ((size_t)p * kv_heads + kvh) * hd);
            float sv[32];
            for (int lane = 0; lane < 32; lane++) {
                float4 q0 = qh4[lane < nd ? lane : 0];
                float4 k0 = lane < nd ? kp[lane] : make_float4(0, 0, 0, 0);
                sv[lane] = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
            }
            for (int o = 16; o; o >>= 1) {
                float tv[32];
                for (int lane = 0; lane < 32; lane++)
                    tv[lane] = sv[lane] + sv[lane ^ o];
                for (int lane = 0; lane < 32; lane++)
                    sv[lane] = tv[lane];
            }
            float s = gqa_cap(sv[0] * scale, 0.0f);
            float mn = fmaxf(pm[w], s);
            float r = expf(pm[w] - mn), e = expf(s - mn);
            pl[w] = pl[w] * r + e;
            for (int lane = 0; lane < nd; lane++) {
                float4 v0 = vp[lane];
                pa[w][lane * 4 + 0] = pa[w][lane * 4 + 0] * r + e * v0.x;
                pa[w][lane * 4 + 1] = pa[w][lane * 4 + 1] * r + e * v0.y;
                pa[w][lane * 4 + 2] = pa[w][lane * 4 + 2] * r + e * v0.z;
                pa[w][lane * 4 + 3] = pa[w][lane * 4 + 3] * r + e * v0.w;
            }
            pm[w] = mn;
        }
        float M = pm[0];
        for (int w = 1; w < nwarp; w++)
            M = fmaxf(M, pm[w]);
        for (int d = 0; d < hd; d++) {
            float acc = 0.0f, L = 0.0f;
            for (int w = 0; w < nwarp; w++) {
                float r = expf(pm[w] - M);
                acc += r * pa[w][d];
                L += r * pl[w];
            }
            out[h * hd + d] = acc / L;
        }
    }
#else
    if (hd > 128 || (hd & 3) != 0 || plen > GQA_MAX_PLEN) {
        gqa_body(q, K, V, out, heads, kv_heads, hd, plen, scale, 0.0f);
        return;
    }
    gqa2_body(q, K, V, out, heads, kv_heads, hd, plen, scale, 0.0f);
#endif
}

__global__ void attention_decode_gqa_sc(const float *q, const float *K,
                                        const float *V, float *out, int heads,
                                        int kv_heads, int hd, int plen,
                                        int maxpos, float scale, float softcap)
{
    (void)maxpos;
    gqa_body(q, K, V, out, heads, kv_heads, hd, plen, scale, softcap);
}

#ifdef __cplusplus
}
#endif