/* scale_probe.cu - diagnostic: expose qk_scale_min's extracted scale/min so a
 * dequant mismatch can be attributed to the extraction rather than the dot.
 * Test-only kernel; not part of the operator set. */
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__global__ void scale_probe(const uint8_t *sc, float *s, float *m, int n)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    float a, b;
    qk_scale_min(sc, j, &a, &b);
    s[j] = a;
    m[j] = b;
}

/* byte_probe: the raw byte load + mask chain, no scale_min wrapper. */
__global__ void byte_probe(const uint8_t *p, float *o, int n)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    o[j] = (float)(p[j] & 63);
}

#ifdef __cplusplus
}
#endif