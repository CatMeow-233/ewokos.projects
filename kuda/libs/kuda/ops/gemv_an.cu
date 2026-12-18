/*
 * gemv_an.cu - packed quantized GEMVs that also do the residual add + RMS
 * norm producing their x:  s = a + b;  x = gamma * s / sqrt(mean(s^2) + eps).
 * Every block rebuilds x in shared memory with add_rmsnorm's arithmetic for a
 * 256-thread launch; block 0 stores s.  Needs K <= KMAX (a no-op beyond it),
 * K % 256 == 0, 16-byte aligned a/b/s/gamma, blocks of >= 256 threads, s not
 * aliasing a/b.  cs == NULL skips the rope (qk_norm models rope after norm).
 * Two shared-memory sizes are instantiated: 2048 (llama-class E) and 2560
 * (qwen3-4b-class E); the 2048 kernels keep their original codegen.
 * The nvcc aggregation TU includes this file after q4k/q6k/q46k_gemv.cu.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#include "kernels.h"
#endif
#include <stdint.h>
#include <math.h>

#define GEMV_AN_KMAX 2048
#define GEMV_AN_KMAX2 2560

#ifdef KUDA_SIM

static float an_xn[GEMV_AN_KMAX2];

static void an_sim(const float *res, const float *add, float *s,
                   const float *gamma, int K, float eps)
{
    float ss = 0.0f;
    for (int j = 0; j < K; j++) {
        s[j] = res[j] + add[j];
        ss += s[j] * s[j];
    }
    float inv = 1.0f / sqrtf(ss / (float)K + eps);
    for (int j = 0; j < K; j++)
        an_xn[j] = gamma[j] * s[j] * inv;
}

#define SIM_ROPE_AN(fn, base, kmax) \
void fn(const uint8_t *W0, float *y0, int N0, \
        const uint8_t *W1, float *y1, int N1, \
        const uint8_t *W2, float *y2, int N2, \
        const float *res, const float *add, float *s, \
        const float *gamma, int K, float eps, \
        const float *cs, int hd) \
{ \
    if (K > kmax) \
        return; \
    an_sim(res, add, s, gamma, K, eps); \
    base(W0, y0, N0, W1, y1, N1, W2, y2, N2, an_xn, K, cs, hd); \
}

SIM_ROPE_AN(q4k_gemv3r_rope_an, q4k_gemv3r_rope, GEMV_AN_KMAX)
SIM_ROPE_AN(q4k_gemv3r_rope_an_2560, q4k_gemv3r_rope, GEMV_AN_KMAX2)
SIM_ROPE_AN(q4q6k_gemv3r_rope_an, q4q6k_gemv3r_rope, GEMV_AN_KMAX)
SIM_ROPE_AN(q4q6k_gemv3r_rope_an_2560, q4q6k_gemv3r_rope, GEMV_AN_KMAX2)

#define SIM_FFN_AN(fn, kmax) \
void fn(const uint8_t *Wg, const uint8_t *Wu, float *h, int N, \
        const float *res, const float *add, float *s, \
        const float *gamma, int K, float eps) \
{ \
    int nb = K / 256; \
    if (K > kmax) \
        return; \
    an_sim(res, add, s, gamma, K, eps); \
    for (int i = 0; i < N; i++) { \
        float v = q4kr_row_dot_sim(Wg, an_xn, i, nb); \
        float u = q4kr_row_dot_sim(Wu, an_xn, i, nb); \
        h[i] = v / (1.0f + expf(-v)) * u; \
    } \
}

SIM_FFN_AN(q4k_ffn_an, GEMV_AN_KMAX)
SIM_FFN_AN(q4k_ffn_an_2560, GEMV_AN_KMAX2)

#elif defined(KUDACC_QC)
/* Portable Adreno fused kernels on the STANDARD (unpacked) weight layout.
 * The CUDA bodies above need tensor-core PTX, so the QC image gets its own
 * transcriptions of the cooperative digit-table kernels it already runs:
 *   q/k  -> q4k_gemv3   (8 rows/warp, no super-block split)
 *   gate -> q4k_gemvr8s1 (same per-lane FP order as q4k_gemv3)
 *   v/up -> q6k_gemv    (4 rows per 64-thread slice, 4 super-block segs)
 *   norm -> add_rmsnorm (256-thread 16x16 shared reduction)
 *   rope -> rope_qk, silu -> silu_mul (same FP op order, no FMA contraction)
 * Every workgroup rebuilds x in shared XN with add_rmsnorm's exact arithmetic
 * (block 0 stores s), then runs the GEMV phases reading XN.  Q4 workgroups
 * (2*nch+3 barriers) and Q6 workgroups (4 barriers) are split statically by
 * blockIdx so every __syncthreads is workgroup-uniform.  256 threads: the Q4
 * phase is 8 warps x 8 rows (64 rows/workgroup), the Q6 phase 4 slices x 4
 * rows (16 rows/workgroup).  Greedy decode ids stay bit-identical. */
#include "quant.h"

#define AN_KMAX 2048

__device__ static inline uint32_t an_w32(const uint8_t *p, uint32_t bo)
{
    return *(const uint32_t *)(p + bo);
}

/* add_rmsnorm QC transcription: y -> shared XN, s stored by block 0 only.
 * Uses the kernel-level li (uint32_t, 0..255); ends with a barrier so the
 * GEMV phases see XN. */
#define AN_NORM()                                                             \
    do {                                                                      \
        uint32_t n_ = (uint32_t)K;                                            \
        float ss = 0.0f;                                                      \
        for (uint32_t j = li * 8u; j < n_; j += 2048u) {                      \
            if (j + 8u <= n_) {                                               \
                float v0 = res[j] + add[j], v1 = res[j + 1u] + add[j + 1u];   \
                float v2 = res[j + 2u] + add[j + 2u], v3 = res[j + 3u] + add[j + 3u]; \
                float v4 = res[j + 4u] + add[j + 4u], v5 = res[j + 5u] + add[j + 5u]; \
                float v6 = res[j + 6u] + add[j + 6u], v7 = res[j + 7u] + add[j + 7u]; \
                if (blockIdx.x == 0u) {                                       \
                    s[j] = v0; s[j + 1u] = v1; s[j + 2u] = v2; s[j + 3u] = v3; \
                    s[j + 4u] = v4; s[j + 5u] = v5; s[j + 6u] = v6; s[j + 7u] = v7; \
                }                                                             \
                ss += ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +           \
                      ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));            \
            } else {                                                          \
                for (uint32_t i = j; i < n_; i++) {                           \
                    float v = res[i] + add[i];                                \
                    if (blockIdx.x == 0u)                                     \
                        s[i] = v;                                             \
                    ss += v * v;                                              \
                }                                                             \
            }                                                                 \
        }                                                                     \
        red[li] = ss;                                                         \
        __syncthreads();                                                      \
        if (li < 16u) {                                                       \
            float t = 0.0f;                                                   \
            for (uint32_t i = 0u; i < 16u; i++)                               \
                t += red[li * 16u + i];                                       \
            red2[li] = t;                                                     \
        }                                                                     \
        __syncthreads();                                                      \
        float tot = 0.0f;                                                     \
        for (uint32_t i = 0u; i < 16u; i++)                                   \
            tot += red2[i];                                                   \
        float inv = rsqrtf(tot / (float)K + eps);                             \
        for (uint32_t j = li * 8u; j < n_; j += 2048u) {                      \
            if (j + 8u <= n_) {                                               \
                XN[j] = gamma[j] * (res[j] + add[j]) * inv;                   \
                XN[j + 1u] = gamma[j + 1u] * (res[j + 1u] + add[j + 1u]) * inv; \
                XN[j + 2u] = gamma[j + 2u] * (res[j + 2u] + add[j + 2u]) * inv; \
                XN[j + 3u] = gamma[j + 3u] * (res[j + 3u] + add[j + 3u]) * inv; \
                XN[j + 4u] = gamma[j + 4u] * (res[j + 4u] + add[j + 4u]) * inv; \
                XN[j + 5u] = gamma[j + 5u] * (res[j + 5u] + add[j + 5u]) * inv; \
                XN[j + 6u] = gamma[j + 6u] * (res[j + 6u] + add[j + 6u]) * inv; \
                XN[j + 7u] = gamma[j + 7u] * (res[j + 7u] + add[j + 7u]) * inv; \
            } else {                                                          \
                for (uint32_t i = j; i < n_; i++)                             \
                    XN[i] = gamma[i] * (res[i] + add[i]) * inv;               \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
    } while (0)

/* q4k_gemv3 / q4k_gemvr8s1 body, 8 warps x 8 rows, x from shared XN.  The
 * final row sums land in DST[row - BASE] (shared RS/GS) instead of global y.
 * Kernel-level locals: li lane grp unb m xbase nch tbase tm sha hi smask
 * hmask tbl_l trl.  Ends with a barrier. */
#define AN_Q4_BODY(W, N, BASE, DST)                                           \
    do {                                                                      \
        uint32_t n = (uint32_t)(N);                                           \
        uint32_t last = n - 1u;                                               \
        uint32_t rb = (BASE) + grp * 8u;                                      \
        uint32_t o0 = (rb + 0u < last ? rb + 0u : last) * unb * 36u;          \
        float a0 = 0.0f;                                                      \
        uint32_t o1 = (rb + 1u < last ? rb + 1u : last) * unb * 36u;          \
        float a1 = 0.0f;                                                      \
        uint32_t o2 = (rb + 2u < last ? rb + 2u : last) * unb * 36u;          \
        float a2 = 0.0f;                                                      \
        uint32_t o3 = (rb + 3u < last ? rb + 3u : last) * unb * 36u;          \
        float a3 = 0.0f;                                                      \
        uint32_t o4 = (rb + 4u < last ? rb + 4u : last) * unb * 36u;          \
        float a4 = 0.0f;                                                      \
        uint32_t o5 = (rb + 5u < last ? rb + 5u : last) * unb * 36u;          \
        float a5 = 0.0f;                                                      \
        uint32_t o6 = (rb + 6u < last ? rb + 6u : last) * unb * 36u;          \
        float a6 = 0.0f;                                                      \
        uint32_t o7 = (rb + 7u < last ? rb + 7u : last) * unb * 36u;          \
        float a7 = 0.0f;                                                      \
        uint32_t pt0 = (rb + trl < last ? rb + trl : last) * unb * 36u;       \
        uint32_t pt1 = (rb + trl + 4u < last ? rb + trl + 4u : last) * unb * 36u; \
        uint32_t xo = xbase;                                                  \
        uint32_t bo = 0u;                                                     \
        for (uint32_t ch = 0u; ch < nch; ch++) {                              \
            uint32_t cb = ch * 2u;                                            \
            uint32_t tblk = (cb + tbl_l < unb ? cb + tbl_l : unb - 1u) * 36u; \
            {                                                                 \
                uint32_t p = (pt0 + tblk) * 4u;                               \
                uint32_t h0 = an_w32(W, p), h1 = an_w32(W, p + 4u), h2 = an_w32(W, p + 8u), h3 = an_w32(W, p + 12u); \
                uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;     \
                uint32_t xs = hi ? cc : ca;                                   \
                uint32_t xn = hi ? cc >> 4 : cb2;                             \
                uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);             \
                uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);            \
                uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);     \
                uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);    \
                float d = qk_h2f((uint16_t)(h0 & 65535u));                    \
                float dmin = qk_h2f((uint16_t)(h0 >> 16));                    \
                uint32_t tq = tbase + lane * 4u;                              \
                red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1; \
                red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1; \
            }                                                                 \
            {                                                                 \
                uint32_t p = (pt1 + tblk) * 4u;                               \
                uint32_t h0 = an_w32(W, p), h1 = an_w32(W, p + 4u), h2 = an_w32(W, p + 8u), h3 = an_w32(W, p + 12u); \
                uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;     \
                uint32_t xs = hi ? cc : ca;                                   \
                uint32_t xn = hi ? cc >> 4 : cb2;                             \
                uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);             \
                uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);            \
                uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);     \
                uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);    \
                float d = qk_h2f((uint16_t)(h0 & 65535u));                    \
                float dmin = qk_h2f((uint16_t)(h0 >> 16));                    \
                uint32_t tq = tbase + (lane + 32u) * 4u;                      \
                red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1; \
                red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1; \
            }                                                                 \
            __syncthreads();                                                  \
            uint32_t cend = cb + 2u < unb ? cb + 2u : unb;                    \
            uint32_t tp = tbase + m * 4u;                                     \
            for (uint32_t b = cb; b < cend; b++) {                            \
                float xl0 = XN[xo + 0u], xl1 = XN[xo + 1u];                   \
                float xl2 = XN[xo + 2u], xl3 = XN[xo + 3u];                   \
                float xh0 = XN[xo + 32u], xh1 = XN[xo + 33u];                 \
                float xh2 = XN[xo + 34u], xh3 = XN[xo + 35u];                 \
                float sxl = ((xl0 + xl1) + (xl2 + xl3));                      \
                float sxh = ((xh0 + xh1) + (xh2 + xh3));                      \
                {                                                             \
                    uint32_t q = an_w32(W, (o0 + bo + 4u + lane) * 4u);       \
                    uint32_t tq = tp + 0u;                                    \
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                    a0 += (red[tq] * t0 + red[tq + 1u] * t1) -                \
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);          \
                }                                                             \
                {                                                             \
                    uint32_t q = an_w32(W, (o1 + bo + 4u + lane) * 4u);       \
                    uint32_t tq = tp + 32u;                                   \
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                    a1 += (red[tq] * t0 + red[tq + 1u] * t1) -                \
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);          \
                }                                                             \
                {                                                             \
                    uint32_t q = an_w32(W, (o2 + bo + 4u + lane) * 4u);       \
                    uint32_t tq = tp + 64u;                                   \
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                    a2 += (red[tq] * t0 + red[tq + 1u] * t1) -                \
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);          \
                }                                                             \
                {                                                             \
                    uint32_t q = an_w32(W, (o3 + bo + 4u + lane) * 4u);       \
                    uint32_t tq = tp + 96u;                                   \
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                    a3 += (red[tq] * t0 + red[tq + 1u] * t1) -                \
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);          \
                }                                                             \
                {                                                             \
                    uint32_t q = an_w32(W, (o4 + bo + 4u + lane) * 4u);       \
                    uint32_t tq = tp + 128u;                                  \
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                    a4 += (red[tq] * t0 + red[tq + 1u] * t1) -                \
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);          \
                }                                                             \
                {                                                             \
                    uint32_t q = an_w32(W, (o5 + bo + 4u + lane) * 4u);       \
                    uint32_t tq = tp + 160u;                                  \
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                    a5 += (red[tq] * t0 + red[tq + 1u] * t1) -                \
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);          \
                }                                                             \
                {                                                             \
                    uint32_t q = an_w32(W, (o6 + bo + 4u + lane) * 4u);       \
                    uint32_t tq = tp + 192u;                                  \
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                    a6 += (red[tq] * t0 + red[tq + 1u] * t1) -                \
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);          \
                }                                                             \
                {                                                             \
                    uint32_t q = an_w32(W, (o7 + bo + 4u + lane) * 4u);       \
                    uint32_t tq = tp + 224u;                                  \
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                    a7 += (red[tq] * t0 + red[tq + 1u] * t1) -                \
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);          \
                }                                                             \
                xo += 256u; bo += 36u; tp += 16u;                             \
            }                                                                 \
            __syncthreads();                                                  \
        }                                                                     \
        red[li * 8u + 0u] = a0;                                               \
        red[li * 8u + 1u] = a1;                                               \
        red[li * 8u + 2u] = a2;                                               \
        red[li * 8u + 3u] = a3;                                               \
        red[li * 8u + 4u] = a4;                                               \
        red[li * 8u + 5u] = a5;                                               \
        red[li * 8u + 6u] = a6;                                               \
        red[li * 8u + 7u] = a7;                                               \
        __syncthreads();                                                      \
        uint32_t pr = lane & 7u;                                              \
        uint32_t pb = (li - pr) * 8u + pr;                                    \
        float ps = (((red[pb + 0u] + red[pb + 8u]) + (red[pb + 16u] + red[pb + 24u])) + ((red[pb + 32u] + red[pb + 40u]) + (red[pb + 48u] + red[pb + 56u]))); \
        red[li * 8u + pr] = ps;                                               \
        __syncthreads();                                                      \
        if (lane < 8u) {                                                      \
            uint32_t row = rb + lane;                                         \
            if (row < n) {                                                    \
                uint32_t sb = li * 8u + lane;                                 \
                DST[row - (BASE)] = ((red[sb + 0u] + red[sb + 64u]) + (red[sb + 128u] + red[sb + 192u])); \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
    } while (0)

/* q6k_gemv body for one 64-thread slice (4 rows), x from shared XN, red
 * region at ROFF.  Row loads clamp to the last row so out-of-range slices
 * still reach every barrier; stores are guarded.  Kernel-level locals:
 * unb li4 lane6 seg xbase6 aoff hoff soff ssh.  Ends with a barrier. */
#define AN_Q6_BODY(W, N, RB, ROFF, DST, BASE)                                 \
    do {                                                                      \
        uint32_t n = (uint32_t)(N);                                           \
        uint32_t last = n - 1u;                                               \
        uint32_t rowb = (RB);                                                 \
        uint32_t b0 = seg * unb / 4u;                                         \
        uint32_t b1 = (seg + 1u) * unb / 4u;                                  \
        uint32_t U = unb * 210u;                                              \
        uint32_t ob = rowb * U;                                               \
        uint32_t oL = last * U;                                               \
        uint32_t o0 = ob + 0u * U < oL ? ob + 0u * U : oL;                    \
        float a0 = 0.0f;                                                      \
        uint32_t o1 = ob + 1u * U < oL ? ob + 1u * U : oL;                    \
        float a1 = 0.0f;                                                      \
        uint32_t o2 = ob + 2u * U < oL ? ob + 2u * U : oL;                    \
        float a2 = 0.0f;                                                      \
        uint32_t o3 = ob + 3u * U < oL ? ob + 3u * U : oL;                    \
        float a3 = 0.0f;                                                      \
        uint32_t xo = xbase6 + b0 * 256u;                                     \
        uint32_t bo = b0 * 210u;                                              \
        for (uint32_t b = b0; b < b1; b++) {                                  \
            float x0_0 = XN[xo + 0u], x0_1 = XN[xo + 1u], x0_2 = XN[xo + 2u], x0_3 = XN[xo + 3u]; \
            float sx0 = ((x0_0 + x0_1) + (x0_2 + x0_3));                      \
            float x1_0 = XN[xo + 32u], x1_1 = XN[xo + 33u], x1_2 = XN[xo + 34u], x1_3 = XN[xo + 35u]; \
            float sx1 = ((x1_0 + x1_1) + (x1_2 + x1_3));                      \
            float x2_0 = XN[xo + 64u], x2_1 = XN[xo + 65u], x2_2 = XN[xo + 66u], x2_3 = XN[xo + 67u]; \
            float sx2 = ((x2_0 + x2_1) + (x2_2 + x2_3));                      \
            float x3_0 = XN[xo + 96u], x3_1 = XN[xo + 97u], x3_2 = XN[xo + 98u], x3_3 = XN[xo + 99u]; \
            float sx3 = ((x3_0 + x3_1) + (x3_2 + x3_3));                      \
            {                                                                 \
                uint32_t blk = o0 + bo;                                       \
                uint32_t p = blk >> 2;                                        \
                uint32_t odd = (blk & 2u) != 0u;                              \
                uint32_t qar0 = an_w32(W, (p + aoff + 0u) * 4u), qar1 = an_w32(W, (p + aoff + 1u) * 4u); \
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;      \
                uint32_t qbr0 = an_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = an_w32(W, (p + aoff + 8u + 1u) * 4u); \
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;      \
                uint32_t qhr0 = an_w32(W, (p + hoff + 0u) * 4u), qhr1 = an_w32(W, (p + hoff + 1u) * 4u); \
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;      \
                uint32_t sr0 = an_w32(W, (p + soff + 0u) * 4u), sr1 = an_w32(W, (p + soff + 1u) * 4u), sr2 = an_w32(W, (p + soff + 2u) * 4u); \
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;         \
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;         \
                uint32_t dw = an_w32(W, (p + 52u) * 4u);                      \
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));   \
                sc0 >>= ssh; sc1 >>= ssh;                                     \
                float f0 = d * (float)((int)(sc0 << 24) >> 24);               \
                float f1 = d * (float)((int)(sc0 << 8) >> 24);                \
                float f2 = d * (float)((int)(sc1 << 24) >> 24);               \
                float f3 = d * (float)((int)(sc1 << 8) >> 24);                \
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u); \
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3)); \
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u); \
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3)); \
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u); \
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3)); \
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u); \
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3)); \
                a0 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +   \
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));    \
            }                                                                 \
            {                                                                 \
                uint32_t blk = o1 + bo;                                       \
                uint32_t p = blk >> 2;                                        \
                uint32_t odd = (blk & 2u) != 0u;                              \
                uint32_t qar0 = an_w32(W, (p + aoff + 0u) * 4u), qar1 = an_w32(W, (p + aoff + 1u) * 4u); \
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;      \
                uint32_t qbr0 = an_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = an_w32(W, (p + aoff + 8u + 1u) * 4u); \
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;      \
                uint32_t qhr0 = an_w32(W, (p + hoff + 0u) * 4u), qhr1 = an_w32(W, (p + hoff + 1u) * 4u); \
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;      \
                uint32_t sr0 = an_w32(W, (p + soff + 0u) * 4u), sr1 = an_w32(W, (p + soff + 1u) * 4u), sr2 = an_w32(W, (p + soff + 2u) * 4u); \
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;         \
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;         \
                uint32_t dw = an_w32(W, (p + 52u) * 4u);                      \
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));   \
                sc0 >>= ssh; sc1 >>= ssh;                                     \
                float f0 = d * (float)((int)(sc0 << 24) >> 24);               \
                float f1 = d * (float)((int)(sc0 << 8) >> 24);                \
                float f2 = d * (float)((int)(sc1 << 24) >> 24);               \
                float f3 = d * (float)((int)(sc1 << 8) >> 24);                \
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u); \
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3)); \
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u); \
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3)); \
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u); \
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3)); \
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u); \
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3)); \
                a1 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +   \
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));    \
            }                                                                 \
            {                                                                 \
                uint32_t blk = o2 + bo;                                       \
                uint32_t p = blk >> 2;                                        \
                uint32_t odd = (blk & 2u) != 0u;                              \
                uint32_t qar0 = an_w32(W, (p + aoff + 0u) * 4u), qar1 = an_w32(W, (p + aoff + 1u) * 4u); \
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;      \
                uint32_t qbr0 = an_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = an_w32(W, (p + aoff + 8u + 1u) * 4u); \
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;      \
                uint32_t qhr0 = an_w32(W, (p + hoff + 0u) * 4u), qhr1 = an_w32(W, (p + hoff + 1u) * 4u); \
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;      \
                uint32_t sr0 = an_w32(W, (p + soff + 0u) * 4u), sr1 = an_w32(W, (p + soff + 1u) * 4u), sr2 = an_w32(W, (p + soff + 2u) * 4u); \
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;         \
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;         \
                uint32_t dw = an_w32(W, (p + 52u) * 4u);                      \
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));   \
                sc0 >>= ssh; sc1 >>= ssh;                                     \
                float f0 = d * (float)((int)(sc0 << 24) >> 24);               \
                float f1 = d * (float)((int)(sc0 << 8) >> 24);                \
                float f2 = d * (float)((int)(sc1 << 24) >> 24);               \
                float f3 = d * (float)((int)(sc1 << 8) >> 24);                \
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u); \
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3)); \
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u); \
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3)); \
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u); \
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3)); \
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u); \
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3)); \
                a2 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +   \
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));    \
            }                                                                 \
            {                                                                 \
                uint32_t blk = o3 + bo;                                       \
                uint32_t p = blk >> 2;                                        \
                uint32_t odd = (blk & 2u) != 0u;                              \
                uint32_t qar0 = an_w32(W, (p + aoff + 0u) * 4u), qar1 = an_w32(W, (p + aoff + 1u) * 4u); \
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;      \
                uint32_t qbr0 = an_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = an_w32(W, (p + aoff + 8u + 1u) * 4u); \
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;      \
                uint32_t qhr0 = an_w32(W, (p + hoff + 0u) * 4u), qhr1 = an_w32(W, (p + hoff + 1u) * 4u); \
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;      \
                uint32_t sr0 = an_w32(W, (p + soff + 0u) * 4u), sr1 = an_w32(W, (p + soff + 1u) * 4u), sr2 = an_w32(W, (p + soff + 2u) * 4u); \
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;         \
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;         \
                uint32_t dw = an_w32(W, (p + 52u) * 4u);                      \
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));   \
                sc0 >>= ssh; sc1 >>= ssh;                                     \
                float f0 = d * (float)((int)(sc0 << 24) >> 24);               \
                float f1 = d * (float)((int)(sc0 << 8) >> 24);                \
                float f2 = d * (float)((int)(sc1 << 24) >> 24);               \
                float f3 = d * (float)((int)(sc1 << 8) >> 24);                \
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u); \
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3)); \
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u); \
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3)); \
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u); \
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3)); \
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u); \
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3)); \
                a3 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +   \
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));    \
            }                                                                 \
            xo += 256u;                                                       \
            bo += 210u;                                                       \
        }                                                                     \
        red[(ROFF) + li4 * 4u + 0u] = a0;                                     \
        red[(ROFF) + li4 * 4u + 1u] = a1;                                     \
        red[(ROFF) + li4 * 4u + 2u] = a2;                                     \
        red[(ROFF) + li4 * 4u + 3u] = a3;                                     \
        __syncthreads();                                                      \
        uint32_t pr = lane6 & 3u;                                             \
        uint32_t pb = (li4 - pr) * 4u + pr;                                   \
        float ps = ((red[(ROFF) + pb + 0u] + red[(ROFF) + pb + 4u]) + (red[(ROFF) + pb + 8u] + red[(ROFF) + pb + 12u])); \
        red[(ROFF) + li4 * 4u + pr] = ps;                                     \
        __syncthreads();                                                      \
        if (lane6 < 4u) {                                                     \
            uint32_t sb = li4 * 4u + lane6;                                   \
            float pg = ((red[(ROFF) + sb + 0u] + red[(ROFF) + sb + 16u]) + (red[(ROFF) + sb + 32u] + red[(ROFF) + sb + 48u])); \
            red[(ROFF) + sb] = pg;                                            \
        }                                                                     \
        __syncthreads();                                                      \
        if (seg == 0u && lane6 < 4u) {                                        \
            uint32_t row = rowb + lane6;                                      \
            if (row < n) {                                                    \
                uint32_t sb = li4 * 4u + lane6;                               \
                DST[row - (BASE)] = ((red[(ROFF) + sb + 0u] + red[(ROFF) + sb + 64u]) + (red[(ROFF) + sb + 128u] + red[(ROFF) + sb + 192u])); \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
    } while (0)

/* rope_qk transcription for the 64 rows of one Q4 workgroup (hd | 64, heads
 * aligned): 32 pairs, one thread per pair, decode position pos0 for every
 * row.  Row sums come from RS; rotated values go straight to global Y.  The
 * engine gates this on models without rope_freqs, so ff scaling is absent
 * (rope_qk with ff == NULL). */
#define AN_ROPE(Y, N, WBASE)                                                  \
    do {                                                                      \
        if (threadIdx.x < 32u) {                                              \
            uint32_t p = threadIdx.x;                                         \
            uint32_t half = (uint32_t)hd / 2u;                                \
            uint32_t j = p % half;                                            \
            uint32_t r0, r1;                                                  \
            if (neox) {                                                       \
                r0 = (p / half) * (uint32_t)hd + j;                           \
                r1 = r0 + half;                                               \
            } else {                                                          \
                r0 = 2u * p;                                                  \
                r1 = r0 + 1u;                                                 \
            }                                                                 \
            uint32_t g0 = (WBASE) + r0, g1 = (WBASE) + r1;                    \
            if (g0 < (uint32_t)(N) && g1 < (uint32_t)(N)) {                   \
                float freq = powf(theta, -(float)(2 * j) / (float)hd);        \
                float ang = (float)pos0 * freq;                               \
                float c = cosf(ang), sn = sinf(ang);                          \
                float x0 = RS[r0], x1 = RS[r1];                               \
                Y[g0] = x0 * c - x1 * sn;                                     \
                Y[g1] = x0 * sn + x1 * c;                                     \
            }                                                                 \
        }                                                                     \
    } while (0)

extern "C" {

/* fused add+rmsnorm + q/k (Q4_K) + rope, standard weight layout.  The QC
 * blob carries at most 8 SSBOs (W0/y0/W1/y1/res/add/s/gamma), so v (Q6_K)
 * runs as a separate q6k_gemv_an launch that rebuilds the same normalized x
 * from the residual sum s this kernel stores.  Grid: ceil(N0/64)+ceil(N1/64)
 * Q4 workgroups; hd must divide 64 (rope pairs stay inside a workgroup). */
__global__ void __launch_bounds__(256) q4k_qk_rope_an(
        const uint8_t *W0, float *y0, int N0,
        const uint8_t *W1, float *y1, int N1,
        const float *res, const float *add, float *s,
        const float *gamma, int K, float eps,
        int pos0, float theta, int neox, int hd)
{
    __shared__ float XN[AN_KMAX];
    __shared__ float red[2048];
    __shared__ float red2[16];
    __shared__ float RS[64];
    if (K > AN_KMAX)
        return;
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 31u;
    uint32_t grp = li >> 5;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t m = lane >> 3;
    uint32_t xbase = m * 64u + (lane & 7u) * 4u;
    uint32_t nch = (unb + 1u) / 2u;
    uint32_t tbase = grp * 256u;
    uint32_t tm = lane & 3u;
    uint32_t sha = (tm & 1u) * 16u;
    uint32_t hi = tm >= 2u;
    uint32_t smask = hi ? 15u : 63u;
    uint32_t hmask = hi ? 48u : 0u;
    uint32_t tbl_l = (lane >> 2) & 1u;
    uint32_t trl = lane >> 3;
    AN_NORM();
    uint32_t gq = ((uint32_t)N0 + 63u) / 64u;
    uint32_t bid = blockIdx.x;
    if (bid < gq) {
        uint32_t wbase = bid * 64u;
        AN_Q4_BODY(W0, N0, wbase, RS);
        AN_ROPE(y0, N0, wbase);
    } else {
        uint32_t wbase = (bid - gq) * 64u;
        AN_Q4_BODY(W1, N1, wbase, RS);
        AN_ROPE(y1, N1, wbase);
    }
}

/* same fused add+rmsnorm + q/k (Q4_K) as q4k_qk_rope_an, but rope-less:
 * the row sums go straight to global y.  For models whose rope needs the
 * rope_freqs scaling table (a 9th SSBO the blob cannot carry) or a per-head
 * qk_norm before rope: the engine runs the regular rope_qk afterwards. */
__global__ void __launch_bounds__(256) q4k_qk_an(
        const uint8_t *W0, float *y0, int N0,
        const uint8_t *W1, float *y1, int N1,
        const float *res, const float *add, float *s,
        const float *gamma, int K, float eps)
{
    __shared__ float XN[AN_KMAX];
    __shared__ float red[2048];
    __shared__ float red2[16];
    __shared__ float RS[64];
    if (K > AN_KMAX)
        return;
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 31u;
    uint32_t grp = li >> 5;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t m = lane >> 3;
    uint32_t xbase = m * 64u + (lane & 7u) * 4u;
    uint32_t nch = (unb + 1u) / 2u;
    uint32_t tbase = grp * 256u;
    uint32_t tm = lane & 3u;
    uint32_t sha = (tm & 1u) * 16u;
    uint32_t hi = tm >= 2u;
    uint32_t smask = hi ? 15u : 63u;
    uint32_t hmask = hi ? 48u : 0u;
    uint32_t tbl_l = (lane >> 2) & 1u;
    uint32_t trl = lane >> 3;
    AN_NORM();
    uint32_t gq = ((uint32_t)N0 + 63u) / 64u;
    uint32_t bid = blockIdx.x;
    if (bid < gq) {
        uint32_t wbase = bid * 64u;
        AN_Q4_BODY(W0, N0, wbase, RS);
        if (li < 64u) {
            uint32_t g = wbase + li;
            if (g < (uint32_t)N0)
                y0[g] = RS[li];
        }
    } else {
        uint32_t wbase = (bid - gq) * 64u;
        AN_Q4_BODY(W1, N1, wbase, RS);
        if (li < 64u) {
            uint32_t g = wbase + li;
            if (g < (uint32_t)N1)
                y1[g] = RS[li];
        }
    }
}

/* add_rmsnorm's arithmetic reading the already-stored residual sum s (which
 * holds the exact a+b floats): gamma[j]*s[j]*inv is bit-identical to
 * add_rmsnorm's gamma[j]*(a[j]+b[j])*inv, and the ss reduction sees the same
 * values in the same order.  y -> shared XN; no s store.  Ends with a
 * barrier.  Uses kernel-level li, K, eps, s, gamma, XN, red, red2. */
#define AN_NORM_S()                                                           \
    do {                                                                      \
        uint32_t n_ = (uint32_t)K;                                            \
        float ss = 0.0f;                                                      \
        for (uint32_t j = li * 8u; j < n_; j += 2048u) {                      \
            if (j + 8u <= n_) {                                               \
                float v0 = s[j], v1 = s[j + 1u];                              \
                float v2 = s[j + 2u], v3 = s[j + 3u];                         \
                float v4 = s[j + 4u], v5 = s[j + 5u];                         \
                float v6 = s[j + 6u], v7 = s[j + 7u];                         \
                ss += ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +           \
                      ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));            \
            } else {                                                          \
                for (uint32_t i = j; i < n_; i++) {                           \
                    float v = s[i];                                           \
                    ss += v * v;                                              \
                }                                                             \
            }                                                                 \
        }                                                                     \
        red[li] = ss;                                                         \
        __syncthreads();                                                      \
        if (li < 16u) {                                                       \
            float t = 0.0f;                                                   \
            for (uint32_t i = 0u; i < 16u; i++)                               \
                t += red[li * 16u + i];                                       \
            red2[li] = t;                                                     \
        }                                                                     \
        __syncthreads();                                                      \
        float tot = 0.0f;                                                     \
        for (uint32_t i = 0u; i < 16u; i++)                                   \
            tot += red2[i];                                                   \
        float inv = rsqrtf(tot / (float)K + eps);                             \
        for (uint32_t j = li * 8u; j < n_; j += 2048u) {                      \
            if (j + 8u <= n_) {                                               \
                XN[j] = gamma[j] * s[j] * inv;                                \
                XN[j + 1u] = gamma[j + 1u] * s[j + 1u] * inv;                 \
                XN[j + 2u] = gamma[j + 2u] * s[j + 2u] * inv;                 \
                XN[j + 3u] = gamma[j + 3u] * s[j + 3u] * inv;                 \
                XN[j + 4u] = gamma[j + 4u] * s[j + 4u] * inv;                 \
                XN[j + 5u] = gamma[j + 5u] * s[j + 5u] * inv;                 \
                XN[j + 6u] = gamma[j + 6u] * s[j + 6u] * inv;                 \
                XN[j + 7u] = gamma[j + 7u] * s[j + 7u] * inv;                 \
            } else {                                                          \
                for (uint32_t i = j; i < n_; i++)                             \
                    XN[i] = gamma[i] * s[i] * inv;                            \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
    } while (0)

/* fused rmsnorm(from the residual sum s) + Q6_K v GEMV, standard layout.
 * Companion to q4k_qk_rope_an: rebuilds the identical normalized x from s
 * (4 SSBOs: W/y/s/gamma).  Grid: ceil(N/16) workgroups of 4 slices x 4 rows. */
__global__ void __launch_bounds__(256) q6k_gemv_an(
        const uint8_t *W, float *y, int N,
        const float *s, const float *gamma, int K, float eps)
{
    __shared__ float XN[AN_KMAX];
    __shared__ float red[2048];
    __shared__ float red2[16];
    if (K > AN_KMAX)
        return;
    uint32_t li = threadIdx.x;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t slice = li >> 6;
    uint32_t li4 = li & 63u;
    uint32_t lane6 = li4 & 15u;
    uint32_t seg = (li4 >> 4) & 3u;
    uint32_t g6 = lane6 >> 3;
    uint32_t l06 = (lane6 & 7u) * 4u;
    uint32_t xbase6 = g6 * 128u + l06;
    uint32_t aoff = g6 * 16u + (lane6 & 7u);
    uint32_t hoff = 32u + g6 * 8u + (lane6 & 7u);
    uint32_t soff = 48u + g6 * 2u;
    uint32_t ssh = (l06 >> 4) * 8u;
    AN_NORM_S();
    uint32_t rb = blockIdx.x * 16u + slice * 4u;
    AN_Q6_BODY(W, N, rb, slice * 256u, y, 0u);
}

/* fused add+rmsnorm + gate (Q4_K) + up (Q6_K) + silu*mul, standard layout.
 * Grid: ceil(N/64) workgroups; each does 64 gate rows (8 warps x 8), then 4
 * chunks of 16 up rows (4 slices x 4), then h = silu(g) * u per row. */
__global__ void __launch_bounds__(256) q4q6k_ffn_an(
        const uint8_t *Wg, const uint8_t *Wu, float *h, int N,
        const float *res, const float *add, float *s,
        const float *gamma, int K, float eps)
{
    __shared__ float XN[AN_KMAX];
    __shared__ float red[2048];
    __shared__ float red2[16];
    __shared__ float GS[64];
    __shared__ float US[64];
    if (K > AN_KMAX)
        return;
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 31u;
    uint32_t grp = li >> 5;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t m = lane >> 3;
    uint32_t xbase = m * 64u + (lane & 7u) * 4u;
    uint32_t nch = (unb + 1u) / 2u;
    uint32_t tbase = grp * 256u;
    uint32_t tm = lane & 3u;
    uint32_t sha = (tm & 1u) * 16u;
    uint32_t hi = tm >= 2u;
    uint32_t smask = hi ? 15u : 63u;
    uint32_t hmask = hi ? 48u : 0u;
    uint32_t tbl_l = (lane >> 2) & 1u;
    uint32_t trl = lane >> 3;
    AN_NORM();
    uint32_t wgbase = blockIdx.x * 64u;
    AN_Q4_BODY(Wg, N, wgbase, GS);
    {
        uint32_t slice = li >> 6;
        uint32_t li4 = li & 63u;
        uint32_t lane6 = li4 & 15u;
        uint32_t seg = (li4 >> 4) & 3u;
        uint32_t g6 = lane6 >> 3;
        uint32_t l06 = (lane6 & 7u) * 4u;
        uint32_t xbase6 = g6 * 128u + l06;
        uint32_t aoff = g6 * 16u + (lane6 & 7u);
        uint32_t hoff = 32u + g6 * 8u + (lane6 & 7u);
        uint32_t soff = 48u + g6 * 2u;
        uint32_t ssh = (l06 >> 4) * 8u;
        for (uint32_t ch = 0u; ch < 4u; ch++) {
            uint32_t rb = wgbase + ch * 16u + slice * 4u;
            AN_Q6_BODY(Wu, N, rb, slice * 256u, US, wgbase);
        }
    }
    if (li < 64u) {
        uint32_t row = wgbase + li;
        if (row < (uint32_t)N) {
            float v = GS[li], u = US[li];
            float d = 1.0f + expf(-v);
            h[row] = (d == INFINITY ? v * 0.0f : v / d) * u;
        }
    }
}

}

#else

template<bool FFN>
__device__ __forceinline__ void an_build(const float *res, const float *add,
                                         float *s, const float *gamma, int K,
                                         float eps, float *xn, float *red,
                                         float *xsum, float *xmax)
{
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float4 *a4 = (const float4 *)res, *b4 = (const float4 *)add;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)s, *x4 = (float4 *)xn;
    float ss = 0.0f;
    if (tid < 256) {
        for (int j = tid; j < K >> 2; j += 256) {
            float4 u = a4[j], v = b4[j];
            float4 w = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
            x4[j] = w;
            if (blockIdx.x == 0)
                s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0 && wid < 8)
        red[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    if (tid < 256) {
        if (FFN) {
            for (int k = tid; k < K >> 2; k += 256) {
                float4 w = x4[k], g = g4[k];
                float4 v = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                       w.z * inv * g.z, w.w * inv * g.w);
                x4[k] = v;
                float sm = (v.x + v.y) + (v.z + v.w);
                float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                fmaxf(fabsf(v.z), fabsf(v.w)));
                int base = lane & ~7;
                for (int i = 1; i < 8; i++) {
                    float os = __shfl_sync(0xffffffffu, sm, base + i);
                    float om = __shfl_sync(0xffffffffu, m, base + i);
                    if (lane == base) {
                        sm += os;
                        m = fmaxf(m, om);
                    }
                }
                if (lane == base) {
                    xsum[k >> 3] = sm;
                    xmax[k >> 3] = m;
                }
            }
        } else {
            for (int j = tid; j < K >> 2; j += 256) {
                float4 w = x4[j], g = g4[j];
                x4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                    w.z * inv * g.z, w.w * inv * g.w);
            }
        }
    }
    __syncthreads();
}

#define ROPE_AN_PARAMS \
    const uint8_t *W0, float *y0, int N0, \
    const uint8_t *W1, float *y1, int N1, \
    const uint8_t *W2, float *y2, int N2, \
    const float *res, const float *add, float *s, \
    const float *gamma, int K, float eps, \
    const float *cs, int hd

#define ROPE_AN_ARGS W0, y0, N0, W1, y1, N1, W2, y2, N2, res, add, s, \
                     gamma, K, eps, cs, hd

template<int KMAX>
__device__ __forceinline__ void q4k_rope_an_body(ROPE_AN_PARAMS)
{
    __shared__ __align__(16) float XN[KMAX];
    __shared__ float red[8];
    if (K > KMAX)
        return;
    an_build<false>(res, add, s, gamma, K, eps, XN, red, NULL, NULL);
    t4_run<8, 1>(W0, y0, N0, W1, y1, N1, W2, y2, N2, XN, K, 1, cs, hd, NULL);
}

template<int KMAX>
__device__ __forceinline__ void q4q6_rope_an_body(ROPE_AN_PARAMS)
{
    __shared__ __align__(16) float XN[KMAX];
    __shared__ float red[8];
    if (K > KMAX)
        return;
    an_build<false>(res, add, s, gamma, K, eps, XN, red, NULL, NULL);
    int wpb = blockDim.x >> 5;
    int g4 = (N0 + 15) / 16 + (N1 + 15) / 16;
    int b4 = (g4 + wpb - 1) / wpb;
    if (blockIdx.x < b4) {
        t4_run<8, 1>(W0, y0, N0, W1, y1, N1, NULL, NULL, 0, XN, K, 1, cs, hd, NULL);
    } else {
        t6_run_at<8>(W2, y2, N2, NULL, NULL, 0, NULL, NULL, 0,
                     XN, K, 1, b4 * wpb);
    }
}

/* gate and up rows of a 16-row group share a warp: h = silu(gate) * up */
template<int KMAX>
__device__ __forceinline__ void q4k_ffn_an_body(const uint8_t *Wg,
                                                const uint8_t *Wu, float *h,
                                                int N, const float *res,
                                                const float *add, float *s,
                                                const float *gamma, int K,
                                                float eps)
{
    __shared__ __align__(16) float XN[KMAX];
    __shared__ float red[8];
    __shared__ uint2 BT[KMAX / 256 * 4 * 32];
    __shared__ float X[KMAX / 256 * 8];
    __shared__ float M[KMAX / 256 * 8];
    __shared__ float XS[KMAX / 256];
    if (K > KMAX)
        return;
    an_build<true>(res, add, s, gamma, K, eps, XN, red, X, M);
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    int groups = (N + 15) / 16;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = t == 0 ? 1.0f : t == 1 ? 256.0f : t == 2 ? 65536.0f : 16777216.0f;
    int zero = 0;
    const int packed = 1;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float m = 0.0f;
        for (int i = 0; i < 8; i++)
            m = fmaxf(m, M[b * 8 + i]);
        XS[b] = m / T4_LIM;
    }
    for (int e = threadIdx.x; e < nb * 16; e += blockDim.x) {
        int b = e >> 4, p = (e >> 2) & 3, tt = e & 3;
        float m = M[b * 8 + (e & 7)];
        unsigned qmask = 0xffu << (threadIdx.x & 24);
        for (int o = 1; o < 8; o <<= 1)
            m = fmaxf(m, __shfl_xor_sync(qmask, m, o));
        float qs = m > 0.0f ? T4_LIM / m : 0.0f;
        const float *xl = XN + b * 256 + (2 * p) * 32 + 8 * tt;
        const float *xh = xl + 32;
        uint32_t ev[8], od[8];
        for (int i = 0; i < 8; i++) {
            uint32_t l = ((uint32_t)__float2int_rn(xl[i] * qs) + 0x88888888u) ^ 0x88888888u;
            uint32_t hh = ((uint32_t)__float2int_rn(xh[i] * qs) + 0x88888888u) ^ 0x88888888u;
            ev[i] = (l & 0x0f0f0f0fu) | ((hh << 4) & 0xf0f0f0f0u);
            od[i] = ((l >> 4) & 0x0f0f0f0fu) | (hh & 0xf0f0f0f0u);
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
    for (int lg = warp; lg < groups; lg += nw) {
        float r0[2], r1[2];
        for (int m = 0; m < 2; m++) {
            const uint8_t *W = m ? Wu : Wg;
            float ra0 = 0.0f, ra1 = 0.0f;
            for (int b = 0; b < nb; b++) {
                const uint8_t *G = W + ((size_t)lg * nb + b) * 2304;
                uint4 h0 = *((const uint4 *)G + g);
                uint4 h1 = *((const uint4 *)G + g + 8);
                const uint8_t *B0 = G + 256 + lane * 8;
                const uint8_t *B1 = B0 + 256;
                int acc0 = 0, acc1 = 0;
                T4_PAIR(0);
                T4_PAIR(1);
                T4_PAIR(2);
                T4_PAIR(3);
                float xa = X[b * 8 + 2 * t], xb = X[b * 8 + 2 * t + 1];
                uint32_t ms0 = t4_msrc(h0, t), ms1 = t4_msrc(h1, t);
                float mt0 = t4_minf(ms0, t, 0) * xa + t4_minf(ms0, t, 1) * xb;
                float mt1 = t4_minf(ms1, t, 0) * xa + t4_minf(ms1, t, 1) * xb;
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
            r0[m] = ra0;
            r1[m] = ra1;
        }
        if (t == 0) {
            int i0 = lg * 16 + g, i1 = i0 + 8;
            if (i0 < N) {
                float d = 1.0f + expf(-r0[0]);
                h[i0] = (d == INFINITY ? r0[0] * 0.0f : r0[0] / d) * r0[1];
            }
            if (i1 < N) {
                float d = 1.0f + expf(-r1[0]);
                h[i1] = (d == INFINITY ? r1[0] * 0.0f : r1[0] / d) * r1[1];
            }
        }
    }
}

extern "C" {

__global__ void q4k_gemv3r_rope_an(ROPE_AN_PARAMS)
{
    q4k_rope_an_body<GEMV_AN_KMAX>(ROPE_AN_ARGS);
}

__global__ void q4k_gemv3r_rope_an_2560(ROPE_AN_PARAMS)
{
    q4k_rope_an_body<GEMV_AN_KMAX2>(ROPE_AN_ARGS);
}

__global__ void q4q6k_gemv3r_rope_an(ROPE_AN_PARAMS)
{
    q4q6_rope_an_body<GEMV_AN_KMAX>(ROPE_AN_ARGS);
}

__global__ void q4q6k_gemv3r_rope_an_2560(ROPE_AN_PARAMS)
{
    q4q6_rope_an_body<GEMV_AN_KMAX2>(ROPE_AN_ARGS);
}

__global__ void q4k_ffn_an(const uint8_t *Wg, const uint8_t *Wu, float *h, int N,
                           const float *res, const float *add, float *s,
                           const float *gamma, int K, float eps)
{
    q4k_ffn_an_body<GEMV_AN_KMAX>(Wg, Wu, h, N, res, add, s, gamma, K, eps);
}

__global__ void q4k_ffn_an_2560(const uint8_t *Wg, const uint8_t *Wu, float *h,
                                int N, const float *res, const float *add,
                                float *s, const float *gamma, int K, float eps)
{
    q4k_ffn_an_body<GEMV_AN_KMAX2>(Wg, Wu, h, N, res, add, s, gamma, K, eps);
}

}
#endif