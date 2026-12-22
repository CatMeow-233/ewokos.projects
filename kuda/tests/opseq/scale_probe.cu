/* scale_probe.cu - diagnostic: expose qk_scale_min's extracted scale/min so a
 * dequant mismatch can be attributed to the extraction rather than the dot.
 * Test-only kernel; not part of the operator set. */
#include "quant.h"
#include <math.h>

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

__global__ void div_range(const float *a, const float *b, float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = a[i] / b[i];
}

__global__ void imad_forms(const uint32_t *a, const uint32_t *b,
                           const uint32_t *c, uint32_t *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i * 3] = a[i] * b[i] + c[i];
        y[i * 3 + 1] = a[i] * 16u + c[i];
        y[i * 3 + 2] = a[i] * b[i] + 17u;
    }
}

__global__ void exp_range(const float *x, float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = expf(x[i]);
}

__global__ void div_branch(const int32_t *a, int32_t *y,
                           int divisor, int selector, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int x = a[i];
    if (selector < divisor)
        y[i] = x / divisor;
    else
        y[i] = (x + 1) / divisor;
}

__global__ void div_signs(const int32_t *a, uint32_t *y, int divisor, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i * 2] = (uint32_t)(a[i] / divisor);
        y[i * 2 + 1] = (uint32_t)a[i] / (uint32_t)divisor;
    }
}

__global__ void div_vectors(const int32_t *a, const int32_t *d,
                            uint32_t *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int32_t x = a[i], divisor = d[i];
        y[i * 4] = (uint32_t)(x / divisor);
        y[i * 4 + 1] = (uint32_t)(x % divisor);
        y[i * 4 + 2] = (uint32_t)x / (uint32_t)divisor;
        y[i * 4 + 3] = (uint32_t)x % (uint32_t)divisor;
    }
}

__global__ void coord_y(uint32_t *y)
{
    unsigned i = blockIdx.y * blockDim.y + threadIdx.y;
    y[i] = i + 17u;
}

__global__ void coord_z(uint32_t *y)
{
    unsigned i = blockIdx.z * blockDim.z + threadIdx.z;
    y[i] = i + 17u;
}

__global__ void imma_accum(uint32_t *y, const uint32_t *a, const uint32_t *b, int z)
{
    int i = threadIdx.x;
    uint32_t a0 = a[i * 4], a1 = a[i * 4 + 1];
    uint32_t a2 = a[i * 4 + 2], a3 = a[i * 4 + 3];
    uint32_t b0 = b[i * 2], b1 = b[i * 2 + 1];
    int c0, c1, c2, c3;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
    y[i * 4] = (uint32_t)c0; y[i * 4 + 1] = (uint32_t)c1;
    y[i * 4 + 2] = (uint32_t)c2; y[i * 4 + 3] = (uint32_t)c3;
}

__global__ void imma_read_hold(uint32_t *y, const uint32_t *a, const uint32_t *b)
{
    int i = threadIdx.x;
    uint32_t a0 = a[i * 4], a1 = a[i * 4 + 1];
    uint32_t a2 = a[i * 4 + 2], a3 = a[i * 4 + 3];
    uint32_t b0 = b[i * 2], b1 = b[i * 2 + 1];
    int c0, c1, c2, c3;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
    y[i * 4] = (uint32_t)c0; y[i * 4 + 1] = (uint32_t)c1;
    y[i * 4 + 2] = (uint32_t)c2; y[i * 4 + 3] = (uint32_t)c3;
}

__global__ void imma8_read_hold(uint32_t *y, const uint32_t *a, const uint32_t *b)
{
    int i = threadIdx.x;
    uint32_t a0 = a[i * 4], a1 = a[i * 4 + 1];
    uint32_t a2 = a[i * 4 + 2], a3 = a[i * 4 + 3];
    uint32_t b0 = b[i * 2], b1 = b[i * 2 + 1];
    int c0, c1, c2, c3;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
    y[i * 4] = (uint32_t)c0; y[i * 4 + 1] = (uint32_t)c1;
    y[i * 4 + 2] = (uint32_t)c2; y[i * 4 + 3] = (uint32_t)c3;
}

__global__ void i2fp_latency(const int32_t *x, const float *b, float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        for (int r = 0; r < 4; r++) {
            int value = x[i] ^ (r * 0x13579bdf);
            y[i * 8 + r * 2] = (float)value + b[i];
            y[i * 8 + r * 2 + 1] = (float)(uint32_t)value + b[i];
        }
    }
}

__global__ void half_words(const uint32_t *x, float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t packed = x[i];
        y[i * 2] = qk_packed_h2f((uint16_t)packed);
        y[i * 2 + 1] = qk_packed_h2f((uint16_t)(packed >> 16));
    }
}

__global__ void shuffle_dynamic(const uint32_t *x, uint32_t *y, int delta)
{
    int lane = threadIdx.x & 31;
    y[lane] = __shfl_xor_sync(0xffffffffu, x[lane], delta);
}

__global__ void shuffle_fixed(const uint32_t *x, uint32_t *y)
{
    int lane = threadIdx.x & 31;
    y[lane] = __shfl_xor_sync(0xffffffffu, x[lane], 4);
}

#ifdef __cplusplus
}
#endif