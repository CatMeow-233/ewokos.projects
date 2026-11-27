/*
 * q4k_gemv.cu - y = W * x with W in ggml Q4_K blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (144 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * GPU: the 4-bit integer tensor-core op (IMMA.16864.u4.s4).  A warp owns 16
 * rows and the raw quant words ARE the A operand, so a weight costs no
 * conversion at all (logic and shift ops issue at a quarter of the FMA rate
 * on GA10B and were the whole cost of a float formulation).  x is quantized
 * per super-block to 32-bit fixed point (exact to 2^-31 of the largest
 * element) and split into 8 balanced radix-16 digits, one per B column; the
 * low-nibble weights of a 32-byte quant pair sit in the even nibbles and the
 * high-nibble ones in the odd nibbles, so masking A picks the sub-block.
 * The 16 x 8 products come back as integers and are scaled per sub-block in
 * integer arithmetic; only the row total is converted to float.  The digit
 * table depends on x only: every block of threads builds it once per
 * segment of super-blocks into shared memory (a larger table costs L1 cache).
 *
 * Any 1D launch works (grid-stride over 16-row groups, one warp each);
 * about 16 blocks of 256 threads saturate the memory bus.  The sim twin is
 * the scalar float reference on lane 0 of each warp (one warp per row).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

__device__ static inline float q4k_row_dot(const uint8_t *row, const float *x,
                                           int nb)
{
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
    return acc;
}

__device__ static inline float q4kr_row_dot(const uint8_t *W, const float *x,
                                            int row, int nb)
{
    int rg = row >> 4, gr = row & 15, half = gr >> 3;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *G = W + ((size_t)rg * nb + b) * 2304;
        const uint8_t *blk = G + gr * 16;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            for (int l = 0; l < 32; l++) {
                int lane = (gr & 7) * 4 + l / 8;
                const uint8_t *q = G + 256 + (j / 2) * 512 + half * 256 +
                                   lane * 8 + (l & 7);
                int v = (j & 1) ? (*q >> 4) : (*q & 0xF);
                acc += (ds * (float)v - mm) * xb[j * 32 + l];
            }
        }
    }
    return acc;
}

#ifndef KUDA_SIM
__device__ static inline void q4k_rope_rows(float *y, int N,
                                            const float *cs, int hd)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nw = (gridDim.x * blockDim.x) >> 5;
    for (int i = (tid >> 5) * 2; i < N; i += nw * 2) {
        int j = (i % hd) >> 1;
        float a = y[i], b = y[i + 1];
        float c = cs[2 * j], s = cs[2 * j + 1];
        y[i] = a * c - b * s;
        y[i + 1] = a * s + b * c;
    }
}
#endif

#ifdef KUDA_SIM
__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q4k_row_dot(W + (size_t)i * nb * 144, x, nb);
}

__global__ void q4k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N0; i += nw)
        y0[i] = q4k_row_dot(W0 + (size_t)i * nb * 144, x, nb);
    for (int i = warp; i < N1; i += nw)
        y1[i] = q4k_row_dot(W1 + (size_t)i * nb * 144, x, nb);
    for (int i = warp; i < N2; i += nw)
        y2[i] = q4k_row_dot(W2 + (size_t)i * nb * 144, x, nb);
}

__global__ void q4k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q4kr_row_dot(W, x, i, nb);
}

__global__ void q4k_gemv3r(const uint8_t *W0, float *y0, int N0,
                           const uint8_t *W1, float *y1, int N1,
                           const uint8_t *W2, float *y2, int N2,
                           const float *x, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N0; i += nw)
        y0[i] = q4kr_row_dot(W0, x, i, nb);
    for (int i = warp; i < N1; i += nw)
        y1[i] = q4kr_row_dot(W1, x, i, nb);
    for (int i = warp; i < N2; i += nw)
        y2[i] = q4kr_row_dot(W2, x, i, nb);
}

__global__ void q4k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                                const uint8_t *W1, float *y1, int N1,
                                const uint8_t *W2, float *y2, int N2,
                                const float *x, int K,
                                const float *cs, int hd)
{
    int nb = K / 256;
    for (int i = 0; i < N0; i++)
        y0[i] = q4kr_row_dot(W0, x, i, nb);
    for (int i = 0; i < N1; i++)
        y1[i] = q4kr_row_dot(W1, x, i, nb);
    for (int i = 0; i < N2; i++)
        y2[i] = q4kr_row_dot(W2, x, i, nb);
    if (cs) {
        for (int m = 0; m < 2; m++) {
            float *y = m ? y1 : y0;
            int N = m ? N1 : N0;
            for (int i = 0; i < N; i += 2) {
                int j = i % hd;
                float a = y[i], b = y[i + 1];
                float c = cs[j], s = cs[j + 1];
                y[i] = a * c - b * s;
                y[i + 1] = a * s + b * c;
            }
        }
    }
}

float q4kr_row_dot_sim(const uint8_t *W, const float *x, int row, int nb)
{
    return q4kr_row_dot(W, x, row, nb);
}
#else
}
#define T4_LIM 1996488704.0f         /* 0x77000000: |fixed point| bound */

#define T4_IMMA(c, a, b, z) asm volatile( \
    "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" \
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) \
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(z))

/* 6-bit scale of sub-block j (constant j) from the header words */
__device__ static inline int t4_scale(uint4 h, int j)
{
    if (j < 4)
        return (int)((h.y >> (8 * j)) & 63u);
    int sh = 8 * (j - 4);
    return (int)(((h.w >> sh) & 0xFu) | (((h.y >> sh) >> 6 & 3u) << 4));
}

/* 6-bit min of sub-block 2t+c of the lane (t = lane & 3, variable) */
__device__ static inline float t4_min(uint4 h, int t, int c)
{
    int sh = 16 * (t & 1) + 8 * c;
    uint32_t lo = (h.z >> sh) & 63u;
    uint32_t hi = ((h.w >> sh) >> 4 & 0xFu) | (((h.z >> sh) >> 6 & 3u) << 4);
    return (float)(t < 2 ? lo : hi);
}

#define T4_PAIR(p) do { \
    uint2 w0 = packed ? *(const uint2 *)(B0 + 512 * (p)) : \
                        *(const uint2 *)(B0 + 16 + 32 * (p) + 8 * t); \
    uint2 w1 = packed ? *(const uint2 *)(B1 + 512 * (p)) : \
                        *(const uint2 *)(B1 + 16 + 32 * (p) + 8 * t); \
    uint2 bb = BT[(b * 4 + (p)) * 32 + lane]; \
    uint32_t al[4] = { w0.x & 0x0f0f0f0fu, w1.x & 0x0f0f0f0fu, \
                       w0.y & 0x0f0f0f0fu, w1.y & 0x0f0f0f0fu }; \
    uint32_t ah[4] = { w0.x & 0xf0f0f0f0u, w1.x & 0xf0f0f0f0u, \
                       w0.y & 0xf0f0f0f0u, w1.y & 0xf0f0f0f0u }; \
    int c[4]; \
    T4_IMMA(c, al, bb, zero); \
    acc0 += t4_scale(h0, 2 * (p)) * (c[0] + 16 * c[1]); \
    acc1 += t4_scale(h1, 2 * (p)) * (c[2] + 16 * c[3]); \
    T4_IMMA(c, ah, bb, zero); \
    acc0 += t4_scale(h0, 2 * (p) + 1) * (c[0] + 16 * c[1]); \
    acc1 += t4_scale(h1, 2 * (p) + 1) * (c[2] + 16 * c[3]); \
} while (0)

/* Up to three matrices against the same x in one launch (q/k/v, gate/up):
 * the digit tables are built once and the 16-row groups of the matrices are
 * simply concatenated.  Unused matrices have N = 0. */
template<int SEG>
__device__ __forceinline__ void t4_run(const uint8_t *W0, float *y0, int N0,
                                       const uint8_t *W1, float *y1, int N1,
                                       const uint8_t *W2, float *y2, int N2,
                                       const float *x, int K, int packed,
                                       const float *cs, int hd)
{
    __shared__ uint2 BT[SEG * 4 * 32];
    __shared__ float X[SEG * 8];
    __shared__ float M[SEG * 8];
    __shared__ float QS[SEG];
    __shared__ float XS[SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if ((((uintptr_t)W0 | (uintptr_t)W1 | (uintptr_t)W2 | (uintptr_t)x) & 15) != 0 ||
        (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int i = warp; i < N0; i += nw)
            y0[i] = packed ? q4kr_row_dot(W0, x, i, nb) :
                             q4k_row_dot(W0 + (size_t)i * nb * 144, x, nb);
        for (int i = warp; i < N1; i += nw)
            y1[i] = packed ? q4kr_row_dot(W1, x, i, nb) :
                             q4k_row_dot(W1 + (size_t)i * nb * 144, x, nb);
        for (int i = warp; i < N2; i += nw)
            y2[i] = packed ? q4kr_row_dot(W2, x, i, nb) :
                             q4k_row_dot(W2 + (size_t)i * nb * 144, x, nb);
        if (cs) {
            q4k_rope_rows(y0, N0, cs, hd);
            q4k_rope_rows(y1, N1, cs, hd);
        }
        return;
    }
    int G0 = (N0 + 15) / 16, G1 = (N1 + 15) / 16, G2 = (N2 + 15) / 16;
    int groups = G0 + G1 + G2;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = t == 0 ? 1.0f : t == 1 ? 256.0f : t == 2 ? 65536.0f : 16777216.0f;
    int zero = 0;
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        const float *xs0 = x + sb0 * 256;
        for (int j = threadIdx.x; j < ns * 8; j += blockDim.x) {
            const float4 *p = (const float4 *)(xs0 + j * 32);
            float s = 0.0f, m = 0.0f;
            for (int i = 0; i < 8; i++) {
                float4 v = p[i];
                s += (v.x + v.y) + (v.z + v.w);
                m = fmaxf(fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y))),
                          fmaxf(fabsf(v.z), fabsf(v.w)));
            }
            X[j] = s;
            M[j] = m;
        }
        __syncthreads();
        for (int b = threadIdx.x; b < ns; b += blockDim.x) {
            float m = 0.0f;
            for (int i = 0; i < 8; i++)
                m = fmaxf(m, M[b * 8 + i]);
            QS[b] = m > 0.0f ? T4_LIM / m : 0.0f;
            XS[b] = m / T4_LIM;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < ns * 16; e += blockDim.x) {
            int b = e >> 4, p = (e >> 2) & 3, tt = e & 3;
            float qs = QS[b];
            const float *xl = xs0 + b * 256 + (2 * p) * 32 + 8 * tt;
            const float *xh = xl + 32;
            /* byte k of ev[i] / od[i]: digits 2k / 2k+1 of the low-nibble
             * weight's x (low nibble) and the high-nibble weight's x */
            uint32_t ev[8], od[8];
            for (int i = 0; i < 8; i++) {
                uint32_t l = ((uint32_t)__float2int_rn(xl[i] * qs) + 0x88888888u) ^ 0x88888888u;
                uint32_t h = ((uint32_t)__float2int_rn(xh[i] * qs) + 0x88888888u) ^ 0x88888888u;
                ev[i] = (l & 0x0f0f0f0fu) | ((h << 4) & 0xf0f0f0f0u);
                od[i] = ((l >> 4) & 0x0f0f0f0fu) | (h & 0xf0f0f0f0u);
            }
            for (int n = 0; n < 8; n++) {
                const uint32_t *v = (n & 1) ? od : ev;
                uint32_t sel = (uint32_t)(n >> 1) | ((uint32_t)(4 + (n >> 1)) << 4);
                uint32_t b0 = __byte_perm(__byte_perm(v[0], v[1], sel),
                                          __byte_perm(v[2], v[3], sel), 0x5410u);
                uint32_t b1 = __byte_perm(__byte_perm(v[4], v[5], sel),
                                          __byte_perm(v[6], v[7], sel), 0x5410u);
                BT[(b * 4 + p) * 32 + n * 4 + tt] = make_uint2(b0, b1);
            }
        }
        __syncthreads();
        for (int rg = warp; rg < groups; rg += nw) {
            const uint8_t *W = W0;
            float *y = y0;
            int N = N0, lg = rg;
            if (lg >= G0) {
                lg -= G0; W = W1; y = y1; N = N1;
                if (lg >= G1) {
                    lg -= G1; W = W2; y = y2; N = N2;
                }
            }
            int i0 = lg * 16 + g, i1 = i0 + 8;
            int r0 = i0 < N ? i0 : N - 1, r1 = i1 < N ? i1 : N - 1;
            const float *rcs = rg < G0 + G1 ? cs : NULL;
            float ra0 = 0.0f, ra1 = 0.0f;
            for (int b = 0; b < ns; b++) {
                const uint8_t *B0, *B1;
                uint4 h0, h1;
                if (packed) {
                    const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 2304;
                    h0 = *((const uint4 *)G + g);
                    h1 = *((const uint4 *)G + g + 8);
                    B0 = G + 256 + lane * 8;
                    B1 = B0 + 256;
                } else {
                    B0 = W + ((size_t)r0 * nb + sb0 + b) * 144;
                    B1 = W + ((size_t)r1 * nb + sb0 + b) * 144;
                    h0 = *(const uint4 *)B0;
                    h1 = *(const uint4 *)B1;
                }
                int acc0 = 0, acc1 = 0;
                T4_PAIR(0);
                T4_PAIR(1);
                T4_PAIR(2);
                T4_PAIR(3);
                float xa = X[b * 8 + 2 * t], xb = X[b * 8 + 2 * t + 1];
                float mt0 = t4_min(h0, t, 0) * xa + t4_min(h0, t, 1) * xb;
                float mt1 = t4_min(h1, t, 0) * xa + t4_min(h1, t, 1) * xb;
                float sc = XS[b] * pw;
                ra0 += qk_h2f_hw(h0.x & 0xffffu) * (sc * (float)acc0) -
                       qk_h2f_hw(h0.x >> 16) * mt0;
                ra1 += qk_h2f_hw(h1.x & 0xffffu) * (sc * (float)acc1) -
                       qk_h2f_hw(h1.x >> 16) * mt1;
            }
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 1);
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 2);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 1);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 2);
            if (t == 0) {
                if (rcs && sb0 + ns == nb) {
                    float rb0 = __shfl_xor_sync(0x11111111u, ra0, 4);
                    float rb1 = __shfl_xor_sync(0x11111111u, ra1, 4);
                    if ((g & 1) == 0) {
                        if (i0 < N) {
                            float a = sb0 ? y[i0] + ra0 : ra0;
                            float b = sb0 ? y[i0 + 1] + rb0 : rb0;
                            int j = i0 % hd;
                            float c = rcs[j], s = rcs[j + 1];
                            y[i0] = a * c - b * s;
                            y[i0 + 1] = a * s + b * c;
                        }
                        if (i1 < N) {
                            float a = sb0 ? y[i1] + ra1 : ra1;
                            float b = sb0 ? y[i1 + 1] + rb1 : rb1;
                            int j = i1 % hd;
                            float c = rcs[j], s = rcs[j + 1];
                            y[i1] = a * c - b * s;
                            y[i1 + 1] = a * s + b * c;
                        }
                    }
                } else {
                    if (i0 < N)
                        y[i0] = sb0 ? y[i0] + ra0 : ra0;
                    if (i1 < N)
                        y[i1] = sb0 ? y[i1] + ra1 : ra1;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" {

__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    t4_run<32>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 0, NULL, 0);
}

__global__ void q4k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    t4_run<32>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 0, NULL, 0);
}

/* Upload-time layout: [16-row group][super-block][16 headers][4 pairs of
 * 256-byte lane arrays].  Both quant loads then cover 256 consecutive bytes
 * per warp instead of 16 independent 32-byte row segments. */
__global__ void q4k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    t4_run<32>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 1, NULL, 0);
}

__global__ void q4k_gemv3r(const uint8_t *W0, float *y0, int N0,
                           const uint8_t *W1, float *y1, int N1,
                           const uint8_t *W2, float *y2, int N2,
                           const float *x, int K)
{
    t4_run<32>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 1, NULL, 0);
}

__global__ void q4k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                                const uint8_t *W1, float *y1, int N1,
                                const uint8_t *W2, float *y2, int N2,
                                const float *x, int K,
                                const float *cs, int hd)
{
    t4_run<16>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 1, cs, hd);
}
#endif

#ifdef __cplusplus
}
#endif
