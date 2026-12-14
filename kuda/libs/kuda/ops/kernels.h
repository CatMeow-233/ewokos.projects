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

void q4k_gemv(const uint8_t *W, const float *x, float *y, int N, int K);
void q8_0_gemv(const uint8_t *W, const float *x, float *y, int N, int K);
void q5k_gemv(const uint8_t *W, const float *x, float *y, int N, int K);
void q8_0_row(const uint8_t *W, float *y, int row, int K);
void q4k_gemvr(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemv2r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvc3r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvc6r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvc8r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvc8r2(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_gemvc7r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemv(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvr(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemv2r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvc3r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvc6r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvc8r(const uint8_t *W, const float *x, float *y, int N, int K);
void q6k_gemvc7r(const uint8_t *W, const float *x, float *y, int N, int K);
void q4k_row(const uint8_t *W, float *y, int row, int K);
void q4k_rowr(const uint8_t *W, float *y, int row, int K);
void q6k_row(const uint8_t *W, float *y, int row, int K);
void q6k_rowr(const uint8_t *W, float *y, int row, int K);
void q5k_row(const uint8_t *W, float *y, int row, int K);
void scale_f32(float *x, const float *scale, int n);
void rms_add(const float *x, const float *gamma, const float *r, float *y,
             int rows, int cols, float eps);
void gelu_mul(const float *g, const float *u, float *h, int n);
void rms_add_scale(const float *x, const float *gamma, const float *r,
                   const float *s, float *y, int rows, int cols, float eps);
void rms_add_scale_norm(const float *x, const float *gamma, const float *r,
                        const float *s, float *y, const float *g2, float *y2,
                        int rows, int cols, float eps);
void rope_neox(float *x, int rows, int cols, int heads, int pos0, float base);
void rope_neox_scaled(float *x, int rows, int cols, int heads, int pos0,
                      float base, const float *ff);
void rope_scaled(float *x, int rows, int cols, int heads, int pos0,
                 float base, const float *ff);
void attention_decode_gqa(const float *q, const float *K, const float *V,
                          float *out, int heads, int kv_heads, int hd,
                          int plen, int maxpos, float scale);
void attention_decode_gqa_rows(const float *q, const float *K, const float *V,
                               float *out, int heads, int kv_heads, int hd,
                               int plen, int maxpos, float scale);
void attention_decode_gqa_sc(const float *q, const float *K, const float *V,
                             float *out, int heads, int kv_heads, int hd,
                             int plen, int maxpos, float scale, float softcap);
void attention_decode_gqa2(const float *q, const float *K, const float *V,
                           float *out, int heads, int kv_heads, int hd,
                           int plen, int maxpos, float scale);
void attention_decode_gqa3(const float *q, const float *K, const float *V,
                           float *out, int heads, int kv_heads, int hd,
                           int plen, int maxpos, float scale);

void q4k_gemv3(const uint8_t *W0, float *y0, int N0,
               const uint8_t *W1, float *y1, int N1,
               const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q4k_gemv3r(const uint8_t *W0, float *y0, int N0,
                const uint8_t *W1, float *y1, int N1,
                const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q4k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                     const uint8_t *W1, float *y1, int N1,
                     const uint8_t *W2, float *y2, int N2, const float *x, int K,
                     const float *cs, int hd);
void q6k_gemv3(const uint8_t *W0, float *y0, int N0,
               const uint8_t *W1, float *y1, int N1,
               const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q6k_gemv3r(const uint8_t *W0, float *y0, int N0,
                const uint8_t *W1, float *y1, int N1,
                const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q4q6k_gemv3r(const uint8_t *W0, float *y0, int N0,
                  const uint8_t *W1, float *y1, int N1,
                  const uint8_t *W2, float *y2, int N2, const float *x, int K);
void q4q6k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                       const uint8_t *W1, float *y1, int N1,
                       const uint8_t *W2, float *y2, int N2, const float *x, int K,
                       const float *cs, int hd);
float q4kr_row_dot_sim(const uint8_t *W, const float *x, int row, int nb);
float q6kr_row_dot_sim(const uint8_t *W, const float *x, int row, int nb);
/* i-quant expert GEMV: grid points at the uploaded 8192-byte iq2s_grid
 * codebook (1024 little-endian uint64 entries), same bytes iquant.c reads */
void iq2s_gemv(const uint8_t *W, const float *x, float *y, int N, int K,
               const uint8_t *grid);
float iq2s_row_dot_sim(const uint8_t *row, const float *x, int nb,
                       const uint8_t *grid);
/* group GEMV (q4o matvec_group): count [N,K] IQ2_S matrices at byte offsets
 * w_off[m] in one buffer, member m reads x + x_off[m] bytes, y receives
 * count*N rows.  Per-row FP order == iq2s_gemv (group == per-expert
 * bit-exact, the encapsulation gate). */
void iq2s_gemv_group(const uint8_t *W, const uint32_t *w_off,
                     const float *x, const uint32_t *x_off, float *y,
                     int N, int K, int count, const uint8_t *grid);
/* rest of the i-quant GEMV family (same uploaded-codebook rule; ksigns is
 * the 128-byte ksigns_iq2xs table, kv the 16-byte kvalues_iq4nl table).
 * All but iq4nl use 256-weight super-blocks; iq4nl uses 32-weight blocks. */
void iq2xxs_gemv(const uint8_t *W, const float *x, float *y, int N, int K,
                 const uint8_t *grid, const uint8_t *ksigns);
float iq2xxs_row_dot_sim(const uint8_t *row, const float *x, int nb,
                         const uint8_t *grid, const uint8_t *ksigns);
void iq2xs_gemv(const uint8_t *W, const float *x, float *y, int N, int K,
                const uint8_t *grid, const uint8_t *ksigns);
float iq2xs_row_dot_sim(const uint8_t *row, const float *x, int nb,
                        const uint8_t *grid, const uint8_t *ksigns);
void iq3xxs_gemv(const uint8_t *W, const float *x, float *y, int N, int K,
                 const uint8_t *grid, const uint8_t *ksigns);
float iq3xxs_row_dot_sim(const uint8_t *row, const float *x, int nb,
                         const uint8_t *grid, const uint8_t *ksigns);
void iq3s_gemv(const uint8_t *W, const float *x, float *y, int N, int K,
               const uint8_t *grid);
float iq3s_row_dot_sim(const uint8_t *row, const float *x, int nb,
                       const uint8_t *grid);
void iq1s_gemv(const uint8_t *W, const float *x, float *y, int N, int K,
               const uint8_t *grid);
float iq1s_row_dot_sim(const uint8_t *row, const float *x, int nb,
                       const uint8_t *grid);
void iq1m_gemv(const uint8_t *W, const float *x, float *y, int N, int K,
               const uint8_t *grid);
float iq1m_row_dot_sim(const uint8_t *row, const float *x, int nb,
                       const uint8_t *grid);
void iq4xs_gemv(const uint8_t *W, const float *x, float *y, int N, int K,
                const uint8_t *kv);
float iq4xs_row_dot_sim(const uint8_t *row, const float *x, int nb,
                        const uint8_t *kv);
void iq4nl_gemv(const uint8_t *W, const float *x, float *y, int N, int K,
                const uint8_t *kv);
float iq4nl_row_dot_sim(const uint8_t *row, const float *x, int nb,
                        const uint8_t *kv);
void add_rmsnorm(const float *a, const float *b, float *s, const float *gamma,
                 float *y, int cols, float eps);
void add_rmsnorm_rows(const float *a, const float *b, float *s,
                      const float *gamma, float *y, int cols, float eps);
void silu_mul(const float *g, const float *u, float *h, int n);
void q4k_gemv3r_rope_an(const uint8_t *W0, float *y0, int N0,
                        const uint8_t *W1, float *y1, int N1,
                        const uint8_t *W2, float *y2, int N2,
                        const float *res, const float *add, float *s,
                        const float *gamma, int K, float eps,
                        const float *cs, int hd);
void q4q6k_gemv3r_rope_an(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *res, const float *add, float *s,
                          const float *gamma, int K, float eps,
                          const float *cs, int hd);
void q4k_ffn_an(const uint8_t *Wg, const uint8_t *Wu, float *h, int N,
                const float *res, const float *add, float *s,
                const float *gamma, int K, float eps);
void q4k_gemv3r_rope_an_2560(const uint8_t *W0, float *y0, int N0,
                             const uint8_t *W1, float *y1, int N1,
                             const uint8_t *W2, float *y2, int N2,
                             const float *res, const float *add, float *s,
                             const float *gamma, int K, float eps,
                             const float *cs, int hd);
void q4q6k_gemv3r_rope_an_2560(const uint8_t *W0, float *y0, int N0,
                               const uint8_t *W1, float *y1, int N1,
                               const uint8_t *W2, float *y2, int N2,
                               const float *res, const float *add, float *s,
                               const float *gamma, int K, float eps,
                               const float *cs, int hd);
void q4k_ffn_an_2560(const uint8_t *Wg, const uint8_t *Wu, float *h, int N,
                     const float *res, const float *add, float *s,
                     const float *gamma, int K, float eps);
void rope_qk(float *xq, int rows_q, int heads_q, float *xk, int rows_k,
             int heads_k, int cols, int pos0, float base, const float *ff,
             int neox);
void argmax_f32(const float *x, int n, int *out);

/* Qwen3.5 linear attention (gated delta net) and gated full attention */
void ssm_conv_silu(const float *x, float *state, const float *w, float *y,
                   float *snap, int T, int C, int K);
void gdn_step(const float *qkv, const float *alpha, const float *beta,
              const float *dt, const float *a, float *state, float *out,
              float *snap, int T, int Hk, int Hv, int S, float eps);
void rope_neox_part(float *x, int rows, int cols, int heads, int pos0,
                    float base, int n_rot);
void sigmoid_mul(const float *x, const float *g, float *y, int n);

#endif /* KUDA_OPS_KERNELS_H */
