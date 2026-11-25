/*
 * qwen_ops_test.c - host checks for the Qwen3 operator set (q4k/q6k gemv+row,
 * rope_neox, attention_decode_gqa).  Drives the single-source C twins
 * directly through the sim shim globals; references are double precision.
 * The quantized references are transcribed independently from ggml, and the
 * block dequantizers are additionally cross-checked against projects/qwen's
 * ggml_dequantize (three-way consistency).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "kuda_sim_shim.h"
#include "kernels.h"
#include "fp16.h"
#include <gguf.h>

struct kuda_sim_dim3 kuda_sim_threadIdx, kuda_sim_blockIdx;
struct kuda_sim_dim3 kuda_sim_blockDim, kuda_sim_gridDim;

static int n_pass, n_fail;
#define CHECK(cond, ...) do { \
    if (cond) { n_pass++; } \
    else { n_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
           printf(__VA_ARGS__); printf("\n"); } \
} while (0)

static uint32_t lcg = 12345;
static float frand(void)
{
    lcg = lcg * 1664525u + 1013904223u;
    return (float)(lcg >> 8) / 16777216.0f - 0.5f;
}

/* ---- independent double-precision block dequant (ggml transcription) ---- */

static double h2d(uint16_t h) { return (double)h2f(h); }

static void deq_q4k_d(const uint8_t *b, double *y)
{
    double d = h2d((uint16_t)(b[0] | b[1] << 8));
    double mn = h2d((uint16_t)(b[2] | b[3] << 8));
    const uint8_t *sc = b + 4, *q = b + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint32_t s0, m0, s1, m1;
        if (is < 4) {
            s0 = sc[is] & 63; m0 = sc[is + 4] & 63;
        } else {
            s0 = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
            m0 = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
        }
        if (is + 1 < 4) {
            s1 = sc[is + 1] & 63; m1 = sc[is + 5] & 63;
        } else {
            s1 = (sc[is + 5] & 0xF) | ((sc[is - 3] >> 6) << 4);
            m1 = (sc[is + 5] >> 4) | ((sc[is + 1] >> 6) << 4);
        }
        for (int l = 0; l < 32; l++)
            y[j + l] = d * s0 * (q[l] & 0xF) - mn * m0;
        for (int l = 0; l < 32; l++)
            y[j + 32 + l] = d * s1 * (q[l] >> 4) - mn * m1;
        q += 32;
        is += 2;
    }
}

static void deq_q6k_d(const uint8_t *b, double *y)
{
    const uint8_t *ql = b, *qh = b + 128;
    const int8_t *sc = (const int8_t *)(b + 192);
    double d = h2d((uint16_t)(b[208] | b[209] << 8));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l]      = d * sc[is]     * q1;
            y[n + l + 32] = d * sc[is + 2] * q2;
            y[n + l + 64] = d * sc[is + 4] * q3;
            y[n + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

/* ---- random block generators (all fields in legal ranges) ---- */

static void gen_q4k(uint8_t *b)
{
    uint16_t d = f2h(0.005f + frand() * 0.02f);
    uint16_t dm = f2h(0.001f + frand() * 0.01f);
    memcpy(b, &d, 2);
    memcpy(b + 2, &dm, 2);
    for (int i = 0; i < 12; i++)
        b[4 + i] = (uint8_t)(lcg >> 16);
    for (int i = 0; i < 128; i++)
        b[16 + i] = (uint8_t)(lcg >> 16);
}

static void gen_q6k(uint8_t *b)
{
    for (int i = 0; i < 192; i++)
        b[i] = (uint8_t)(lcg >> 16);
    for (int i = 0; i < 16; i++)
        b[192 + i] = (uint8_t)(int8_t)((lcg >> 16) % 15 - 7);
    uint16_t d = f2h(0.002f + frand() * 0.01f);
    memcpy(b + 208, &d, 2);
}

/* ---- twin launch harness ---- */

#define RUN1D(call, n, block) do { \
    int _n = (n), _b = (block); \
    kuda_sim_gridDim.x = (unsigned)((_n + _b - 1) / _b); \
    kuda_sim_blockDim.x = (unsigned)_b; \
    for (unsigned _bi = 0; _bi < kuda_sim_gridDim.x; _bi++) { \
        kuda_sim_blockIdx.x = _bi; \
        for (unsigned _t = 0; _t < kuda_sim_blockDim.x; _t++) { \
            kuda_sim_threadIdx.x = _t; \
            call; \
        } \
    } \
} while (0)

static void test_q4k_gemv(void)
{
    enum { N = 9, K = 512, NB = K / 256 };
    static uint8_t W[N * NB * 144];
    static float x[K], y[N];
    static double wd[N * K], ref[N];
    for (int i = 0; i < N * NB; i++)
        gen_q4k(W + i * 144);
    for (int k = 0; k < K; k++)
        x[k] = frand();
    for (int i = 0; i < N; i++) {
        for (int b = 0; b < NB; b++)
            deq_q4k_d(W + (i * NB + b) * 144, wd + i * K + b * 256);
        double acc = 0;
        for (int k = 0; k < K; k++)
            acc += wd[i * K + k] * x[k];
        ref[i] = acc;
    }
    RUN1D(q4k_gemv(W, x, y, N, K), N, 64);
    double m = 0;
    for (int i = 0; i < N; i++) {
        double d = fabs(y[i] - ref[i]);
        if (d > m) m = d;
    }
    CHECK(m < 5e-4, "q4k_gemv max_err %.3g", m);

    /* cross-check projects/qwen dequantizer block-by-block */
    static float fq[256];
    double mc = 0;
    for (int i = 0; i < N * NB; i++) {
        CHECK(ggml_dequantize(GGML_TYPE_Q4_K, W + i * 144, fq, 256) == 0,
              "qwen deq q4k rc");
        for (int l = 0; l < 256; l++) {
            double d = fabs(fq[l] - wd[(i / NB) * K + (i % NB) * 256 + l]);
            if (d > mc) mc = d;
        }
    }
    CHECK(mc < 1e-6, "q4k dequant cross-check %.3g", mc);
}

static void test_q6k_gemv(void)
{
    enum { N = 7, K = 768, NB = K / 256 };
    static uint8_t W[N * NB * 210];
    static float x[K], y[N];
    static double wd[N * K], ref[N];
    for (int i = 0; i < N * NB; i++)
        gen_q6k(W + i * 210);
    for (int k = 0; k < K; k++)
        x[k] = frand();
    for (int i = 0; i < N; i++) {
        for (int b = 0; b < NB; b++)
            deq_q6k_d(W + (i * NB + b) * 210, wd + i * K + b * 256);
        double acc = 0;
        for (int k = 0; k < K; k++)
            acc += wd[i * K + k] * x[k];
        ref[i] = acc;
    }
    RUN1D(q6k_gemv(W, x, y, N, K), N, 64);
    double m = 0;
    for (int i = 0; i < N; i++) {
        double d = fabs(y[i] - ref[i]);
        if (d > m) m = d;
    }
    CHECK(m < 5e-4, "q6k_gemv max_err %.3g", m);

    static float fq[256];
    double mc = 0;
    for (int i = 0; i < N * NB; i++) {
        CHECK(ggml_dequantize(GGML_TYPE_Q6_K, W + i * 210, fq, 256) == 0,
              "qwen deq q6k rc");
        for (int l = 0; l < 256; l++) {
            double d = fabs(fq[l] - wd[(i / NB) * K + (i % NB) * 256 + l]);
            if (d > mc) mc = d;
        }
    }
    CHECK(mc < 1e-6, "q6k dequant cross-check %.3g", mc);
}

static void test_rows(void)
{
    enum { K = 512, NB = K / 256, ROWS = 5 };
    static uint8_t W4[ROWS * NB * 144], W6[ROWS * NB * 210];
    static float y[K];
    static double ref[K];
    for (int i = 0; i < ROWS * NB; i++) {
        gen_q4k(W4 + i * 144);
        gen_q6k(W6 + i * 210);
    }
    for (int r = 0; r < ROWS; r++) {
        for (int b = 0; b < NB; b++)
            deq_q4k_d(W4 + (r * NB + b) * 144, ref + b * 256);
        RUN1D(q4k_row(W4, y, r, K), NB, 64);
        double m = 0;
        for (int k = 0; k < K; k++) {
            double d = fabs(y[k] - ref[k]);
            if (d > m) m = d;
        }
        CHECK(m < 1e-6, "q4k_row row %d err %.3g", r, m);
        for (int b = 0; b < NB; b++)
            deq_q6k_d(W6 + (r * NB + b) * 210, ref + b * 256);
        RUN1D(q6k_row(W6, y, r, K), NB, 64);
        m = 0;
        for (int k = 0; k < K; k++) {
            double d = fabs(y[k] - ref[k]);
            if (d > m) m = d;
        }
        CHECK(m < 1e-6, "q6k_row row %d err %.3g", r, m);
    }
}

static void test_rope_neox(void)
{
    enum { ROWS = 6, COLS = 8, HEADS = 3, POS0 = 3 };
    const float base = 5000000.0f;
    static float x[ROWS * COLS];
    static double ref[ROWS * COLS];
    for (int i = 0; i < ROWS * COLS; i++) {
        x[i] = frand();
        ref[i] = x[i];
    }
    for (int r = 0; r < ROWS; r++) {
        int pos = POS0 + r / HEADS;
        for (int j = 0; j < COLS / 2; j++) {
            double freq = pow((double)base, -(double)(2 * j) / COLS);
            double ang = pos * freq;
            double c = cos(ang), s = sin(ang);
            double x0 = ref[r * COLS + j], x1 = ref[r * COLS + j + COLS / 2];
            ref[r * COLS + j] = x0 * c - x1 * s;
            ref[r * COLS + j + COLS / 2] = x0 * s + x1 * c;
        }
    }
    RUN1D(rope_neox(x, ROWS, COLS, HEADS, POS0, base), ROWS * (COLS / 2), 64);
    double m = 0;
    for (int i = 0; i < ROWS * COLS; i++) {
        double d = fabs(x[i] - ref[i]);
        if (d > m) m = d;
    }
    CHECK(m < 2e-5, "rope_neox err %.3g", m);
}

static void test_gqa(void)
{
    enum { H = 8, KVH = 2, HD = 16, PLEN = 5, MAXPOS = 8 };
    static float q[H * HD], Kc[MAXPOS * KVH * HD], Vc[MAXPOS * KVH * HD];
    static float out[H * HD];
    static double ref[H * HD];
    const float scale = 1.0f / sqrtf((float)HD);
    for (int i = 0; i < H * HD; i++)
        q[i] = frand();
    for (int i = 0; i < MAXPOS * KVH * HD; i++) {
        Kc[i] = frand();
        Vc[i] = frand();
    }
    for (int h = 0; h < H; h++) {
        int kvh = h * KVH / H;
        double scores[PLEN], m = -1e300, sum = 0;
        for (int p = 0; p < PLEN; p++) {
            double s = 0;
            for (int d = 0; d < HD; d++)
                s += (double)Kc[(p * KVH + kvh) * HD + d] * q[h * HD + d];
            scores[p] = s * scale;
            if (scores[p] > m) m = scores[p];
        }
        for (int p = 0; p < PLEN; p++) {
            scores[p] = exp(scores[p] - m);
            sum += scores[p];
        }
        for (int d = 0; d < HD; d++) {
            double acc = 0;
            for (int p = 0; p < PLEN; p++)
                acc += scores[p] / sum * Vc[(p * KVH + kvh) * HD + d];
            ref[h * HD + d] = acc;
        }
    }
    RUN1D(attention_decode_gqa(q, Kc, Vc, out, H, KVH, HD, PLEN, MAXPOS, scale),
          H, 64);
    double m = 0;
    for (int i = 0; i < H * HD; i++) {
        double d = fabs(out[i] - ref[i]);
        if (d > m) m = d;
    }
    CHECK(m < 2e-5, "attention_decode_gqa err %.3g", m);

    /* kv_heads == heads degenerates to plain MHA */
    static float K2[MAXPOS * H * HD], V2[MAXPOS * H * HD], out2[H * HD];
    for (int p = 0; p < MAXPOS; p++)
        for (int h = 0; h < H; h++)
            for (int d = 0; d < HD; d++) {
                K2[(p * H + h) * HD + d] = Kc[(p * KVH + h * KVH / H) * HD + d];
                V2[(p * H + h) * HD + d] = Vc[(p * KVH + h * KVH / H) * HD + d];
            }
    RUN1D(attention_decode_gqa(q, K2, V2, out2, H, H, HD, PLEN, MAXPOS, scale),
          H, 64);
    m = 0;
    for (int i = 0; i < H * HD; i++) {
        double d = fabs(out2[i] - ref[i]);
        if (d > m) m = d;
    }
    CHECK(m < 2e-5, "gqa==mha degenerate err %.3g", m);
}

int main(void)
{
    test_q4k_gemv();
    test_q6k_gemv();
    test_rows();
    test_rope_neox();
    test_gqa();
    printf("qwen_ops_test: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}