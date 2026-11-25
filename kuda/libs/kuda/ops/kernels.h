/*
 * kernels.h - C prototypes of the single-source operator kernels.
 * Under nvcc the .cu files define these as extern "C" __global__ functions;
 * under -DKUDA_SIM they are plain C functions driven by the sim harness.
 */
#ifndef KUDA_OPS_KERNELS_H
#define KUDA_OPS_KERNELS_H

#include <stdint.h>

void vec_add(const float *a, const float *b, float *c, int n);
void gemm(const float *A, const float *B, const float *bias, float *C,
          int M, int N, int K);
void layernorm(const float *x, const float *gamma, const float *beta, float *y,
               int rows, int cols, float eps);
void softmax(const float *x, float *y, int rows, int cols);
void gelu(float *x, int n);
void rmsnorm(const float *x, const float *gamma, float *y,
             int rows, int cols, float eps);
void rope(float *x, int rows, int cols, int heads, int pos0, float base);
void vec_mul(const float *a, const float *b, float *c, int n);
void silu(float *x, int n);
void gemv(const float *W, const float *x, const float *bias, float *y,
          int N, int K);
void attention_decode(const float *q, const float *K, const float *V,
                      float *out, int heads, int hd, int plen, int maxpos,
                      float scale);

/* Qwen3 set: ggml Q4_K/Q6_K quantized GEMV (W row-major [N,K], K%256==0),
 * quantized embedding-row dequant, NeoX split-half rope, GQA decode. */
void q4k_gemv(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemv(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_row(const uint8_t *W, float *y, int row, int K);
void q6k_row(const uint8_t *W, float *y, int row, int K);
void rope_neox(float *x, int rows, int cols, int heads, int pos0, float base);
void attention_decode_gqa(const float *q, const float *K, const float *V,
                          float *out, int heads, int kv_heads, int hd,
                          int plen, int maxpos, float scale);

#endif /* KUDA_OPS_KERNELS_H */