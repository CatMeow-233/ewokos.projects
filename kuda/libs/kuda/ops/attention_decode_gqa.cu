/*
 * attention_decode_gqa.cu - single-query grouped-query attention over a KV
 * cache.  Like attention_decode.cu but q/out have `heads` heads while the
 * K/V cache has `kv_heads` (heads must be a multiple of kv_heads); query
 * head h attends with kv head h * kv_heads / heads.  One thread per query
 * head, three passes, no per-thread scratch.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void attention_decode_gqa(const float *q, const float *K,
                                     const float *V, float *out, int heads,
                                     int kv_heads, int hd, int plen,
                                     int maxpos, float scale)
{
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads)
        return;
    (void)maxpos;
    int kvh = h * kv_heads / heads;
    const float *qh = q + h * hd;

    float m = -3.402823466e38f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        s *= scale;
        if (s > m)
            m = s;
    }

    float sum = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        sum += expf(s * scale - m);
    }

    float *oh = out + h * hd;
    for (int d = 0; d < hd; d++)
        oh[d] = 0.0f;
    for (int p = 0; p < plen; p++) {
        const float *kp = K + ((size_t)p * kv_heads + kvh) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++)
            s += kp[d] * qh[d];
        float w = expf(s * scale - m) / sum;
        const float *vp = V + ((size_t)p * kv_heads + kvh) * hd;
        for (int d = 0; d < hd; d++)
            oh[d] += w * vp[d];
    }
}

#ifdef __cplusplus
}
#endif