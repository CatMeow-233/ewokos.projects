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

/* Descriptor module of the kernels above (sim_xkernels.c). */
extern const struct kuda_sim_module kuda_sim_module_ops_x;

#ifdef __cplusplus
}
#endif

#endif /* KUDA_XKERNELS_H */
