/*
 * xkernels.h - C prototypes of the EXPERIMENTAL ops_x kernels (sim twins)
 * and the sim descriptor module that binds them.
 *
 * Under nvcc the x_*.cu files define these as extern "C" __global__
 * functions inside ops_x.cubin; under -DKUDA_SIM they are plain C functions
 * driven by the sim harness.  Sim builds load the module with
 * kuModuleLoadData(&mod, &kuda_sim_module_ops_x); real-CUDA builds load
 * ops_x.cubin with kuModuleLoad.  Semantics, launch shapes and aliasing
 * rules are documented in the header of each x_<name>.cu.
 */
#ifndef KUDA_XKERNELS_H
#define KUDA_XKERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct kuda_sim_module; /* kuda_sim.h */

/* C[m,n]  = sum_k A[m,k]*B[n,k]   thread per (m,n)                 [8,8,8,4,4,4] */
void x_gemm_nt(const float *A, const float *B, float *C, int M, int N, int K);
/* C[m,n] += sum_k A[m,k]*B[k,n]   thread per (m,n)                 [8,8,8,4,4,4] */
void x_gemm_nn_acc(const float *A, const float *B, float *C, int M, int N, int K);
/* C[m,n]  = sum_k A[k,m]*B[k,n]   thread per (m,n)                 [8,8,8,4,4,4] */
void x_gemm_tn(const float *A, const float *B, float *C, int M, int N, int K);
/* tiled forms of the three GEMMs above: same parameters and result rule,
 * GPU body + twin (x_gemm_tile.h); block 256, any 1-D grid  [8,8,8,4,4,4] */
void x_gemm_nt_tile(const float *A, const float *B, float *C, int M, int N, int K);
void x_gemm_nn_acc_tile(const float *A, const float *B, float *C, int M, int N, int K);
void x_gemm_tn_tile(const float *A, const float *B, float *C, int M, int N, int K);
/* fused CE pass 1 (x_ce_p1.h): logits tile by tile (rule of x_gemm_tile.h),
 * per (row, 32-column tile) max / sum exp / finite flag into the planar
 * table P, target logit into zy, logits into Z when Z != NULL; GPU body +
 * twin, block 256, any 1-D grid            [8,8,8,4,4,4,8,4,8,8] */
void x_ce_p1_tile(const float *A, const float *B, float *Z, int M, int N, int K,
                  const int *y, int off, float *P, float *zy);
/* fold the P table of x_ce_p1_tile into (mx, s, fin) per row (x_ce_p1.h);
 * GPU body + twin, block 256, CTA per row  [8,4,4,8,8,8] */
void x_lse_fold(const float *P, int rows, int T, float *mx, float *s, float *fin);
/* online LSE state (mx, s) += chunk Z  thread per row              [8,4,4,8,8] */
void x_lse_acc(const float *Z, int rows, int cols, float *mx, float *s);
/* out[r*k+i] = Z[r, idx-off] if in window   thread per (r,i)       [8,4,4,8,4,4,8] */
void x_gather(const float *Z, int rows, int cols, const int *idx, int k,
              int off, float *out);
/* Z = expf(Z - lse[r]) * coef[r]   thread per (r,c)                [8,4,4,8,8] */
void x_softmax_scale(float *Z, int rows, int cols, const float *lse,
                     const float *coef);
/* Z[r, idx-off] += val if in window   thread per row, serial       [8,4,4,8,4,4,8] */
void x_scatter_add(float *Z, int rows, int cols, const int *idx, int k,
                   int off, const float *val);
/* Z[r, idx-off]  = val if in window   thread per row, serial       [8,4,4,8,4,4,8] */
void x_scatter_set(float *Z, int rows, int cols, const int *idx, int k,
                   int off, const float *val);
/* split-position GQA decode attention, last-CTA merge (GPU body + twin;
 * grid kv_heads * nsplit, block 32..256)    [8,8,8,8,4,4,4,4,4,4,8,4,8] */
void x_attn_split(const float *q, const float *K, const float *V, float *out,
                  int heads, int kv_heads, int hd, int plen, int maxpos,
                  float scale, float *ws, int nsplit, const int *plen_dev);

/* y = W x for up to three packed Q4_K / Q6_K matrices, split-K ring GEMV,
 * optional fused argmax over matrix 0 (GPU body + twin; block 128, grid at
 * most occupancy x SMs)              [8,8,4,8,8,4,8,8,4,8,4,4,4,8,4] */
void x_q4k_mv(const uint8_t *W0, float *y0, int N0, const uint8_t *W1,
              float *y1, int N1, const uint8_t *W2, float *y2, int N2,
              const float *x, int K, int ks, int row0,
              unsigned long long *amx, int fin);
void x_q6k_mv(const uint8_t *W0, float *y0, int N0, const uint8_t *W1,
              float *y1, int N1, const uint8_t *W2, float *y2, int N2,
              const float *x, int K, int ks, int row0,
              unsigned long long *amx, int fin);
/* exact argmax (argmax_f32 rule), multi-CTA, last-CTA ticket in ws[0..1]
 * (GPU body + twin; block 256, any grid)                           [8,4,8,8] */
void x_argmax(const float *x, int n, int *out, unsigned long long *ws);
/* digit slots of T columns of x for x_q4k_gemm / x_q6k_gemm (GPU body;
 * the twin writes only check tags; block 128, any grid)          [8,8,4,4] */
void x_xquant(const float *x, uint8_t *dig, int T, int K);
/* Y = W X for T columns against one packed Q4_K / Q6_K matrix, from the
 * digit slots of x_xquant (GPU body; the twin runs x_q4k_mv / x_q6k_mv's
 * twin per column of x and checks the tags; block 128, any grid)
 *                                                  [8,8,8,8,4,4,4,4] */
void x_q4k_gemm(const uint8_t *W, const float *x, const uint8_t *dig, float *y,
                int T, int N, int K, int ks);
void x_q6k_gemm(const uint8_t *W, const float *x, const uint8_t *dig, float *y,
                int T, int N, int K, int ks);

/* Descriptor module of the kernels above (sim_xkernels.c). */
extern const struct kuda_sim_module kuda_sim_module_ops_x;

#ifdef __cplusplus
}
#endif

#endif /* KUDA_XKERNELS_H */
