/*
 * llmx_speed.h - EXPERIMENTAL training/deployment primitives ("speed" set).
 * Not part of the stable API; may change or disappear between commits.
 *
 *   1. RMSNorm weight folding          (exact graph rewrite)
 *   2. chunked linear cross-entropy    (never materialises N x V logits)
 *   3. top-K + tail-bucket KL          (distillation loss from K logits + logZ)
 *
 * Conventions: N positions, V vocabulary, E hidden size.  H[N*E] and W[V*E]
 * are row-major; logits z_n = W h_n; `chunk` = number of W rows per step.
 * Host reference functions (llmx_ref_*) compute in double and are the ground
 * truth for the tests; device functions (llmx_dev_*) compute in f32 on a
 * libkuda device (CPU sim or real CUDA through the Route B1 shim) with the
 * experimental kernel module ops_x.  Losses and gradients are MEANS over N.
 *
 * All int-returning functions return 0 on success and -1 on error (bad
 * argument, out-of-range id, I/O or device failure); outputs are undefined
 * after an error.  Optional output pointers may be NULL.
 */
#ifndef LLMX_SPEED_H
#define LLMX_SPEED_H

#include <stddef.h>
#include <stdint.h>
#include <kuda.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLMX_SPEED_API_VERSION 1
int llmx_speed_api_version(void);

/* ------------------------------------------------------------------ */
/* 1. RMSNorm weight folding                                           */
/*    Linear_W(RMSNorm_g(x)) == (W diag(g)) (x / sqrt(mean(x^2)+eps))  */
/* ------------------------------------------------------------------ */

/* W[rows*cols] row-major, cols = input features: W[r][j] *= g[j]. */
void llmx_fold_cols_f64(double *W, size_t rows, size_t cols, const double *g);
void llmx_fold_cols_f32(float *W, size_t rows, size_t cols, const float *g);

typedef struct {
    char arch[32];        /* general.architecture of the input */
    int n_layers;
    int norms_folded;     /* norm tensors folded into their consumers and reset to 1.0 */
    int linears_folded;   /* linear tensors rewritten */
    int norms_skipped;    /* norm tensors left untouched (reason given through `log`) */
    int refused;          /* 1: architecture not supported, nothing written */
} llmx_fold_report;

/* Optional line sink: one human-readable line per decision. */
typedef void (*llmx_log_fn)(void *user, const char *line);

/* Write a copy of the GGUF at in_path to out_path with every eligible
 * RMSNorm weight folded into the Linear layers that consume it.  Tensor
 * sizes, types, offsets and metadata are unchanged.  A norm is folded only
 * if it and ALL of its consumers are F32 (all-or-nothing); otherwise it is
 * skipped.  Supported architectures: llama, mistral, qwen2, qwen3, phi3;
 * anything else is refused (-1, rep->refused = 1, out_path not created).
 * Returns 0 also when nothing was eligible (the output is then a plain copy). */
int llmx_fold_gguf(const char *in_path, const char *out_path,
                   llmx_fold_report *rep, llmx_log_fn log, void *user);

/* ------------------------------------------------------------------ */
/* 2. Chunked linear cross-entropy                                     */
/*    L = (1/N) sum_n ( LSE_v(z_n) - z_n[y_n] )                        */
/*    dL/dz = (softmax(z_n) - onehot(y_n)) / N                         */
/*    gH = dL/dH [N*E],  gW = dL/dW [V*E]                              */
/* ------------------------------------------------------------------ */

/* Materialises the full N x V logits (baseline). */
int llmx_ref_ce_full(const double *H, const double *W, const int *y,
                     size_t N, size_t V, size_t E,
                     double *loss, double *gH, double *gW);
/* Online log-sum-exp over vocabulary chunks; peak N x min(chunk, V) logits. */
int llmx_ref_ce_chunked(const double *H, const double *W, const int *y,
                        size_t N, size_t V, size_t E, size_t chunk,
                        double *loss, double *gH, double *gW);

/* ------------------------------------------------------------------ */
/* 3. Top-K + tail-bucket KL                                           */
/*    KL_tail = sum_{v in S} p_T(v) log(p_T(v)/p_S(v))                 */
/*            + p_T(tail) log(p_T(tail)/p_S(tail))                     */
/*    This is exactly the KL divergence between the (K+1)-outcome      */
/*    coarsenings of teacher and student ("K ids + one tail bucket").  */
/*    It is a LOWER BOUND of the full-vocabulary KL:                   */
/*      KL_full = KL_tail + p_T(tail) KL(p_T(.|tail) || p_S(.|tail)),  */
/*    with equality iff the conditional tail distributions coincide.   */
/* ------------------------------------------------------------------ */

/* Tolerance of the teacher-payload consistency check (see llmx_topk). */
#define LLMX_TEACHER_TOL 1e-2

/* Teacher payload.  All arrays are host arrays owned by the caller. */
typedef struct {
    size_t K;                 /* ids per position, 1 <= K <= V */
    const int *ids;           /* [N*K] distinct within a row, each in [0, V) */
    const double *logit;      /* [N*K] teacher logits at ids */
    const double *logZ;       /* [N]   teacher log-sum-exp over the FULL vocabulary */
    const double *log_ptail;  /* [N] or NULL: log p_T(tail) (-INFINITY allowed).
                               * NULL: derived as log(max(0, 1 - sum_S p_T)),
                               * which loses precision for tiny tails.  With
                               * K == V (empty tail) the tail mass is taken
                               * as 0, given or not (see below). */
} llmx_topk;
/*
 * Payload validation (every function taking an llmx_topk, host reference
 * and device path alike): besides the structural rules above (ids, NaN,
 * +inf teacher logits or log_ptail, non-finite logZ), a row whose buckets
 * are not a probability distribution is rejected (-1; the device path names
 * the row in llmx_dev_error).  With p_T(i) = exp(logit[i] - logZ), computed
 * in double, -INFINITY entries counting as probability 0, a row is rejected
 * when
 *   - some logit[i] - logZ > LLMX_TEACHER_TOL (a bucket clearly above 1);
 *   - log_ptail is given and log_ptail > LLMX_TEACHER_TOL;
 *   - log_ptail is given and |sum_S p_T(i) + exp(log_ptail) - 1| > LLMX_TEACHER_TOL;
 *   - log_ptail is NULL and sum_S p_T(i) > 1 + LLMX_TEACHER_TOL;
 *   - K == V, log_ptail is given and exp(log_ptail) > LLMX_TEACHER_TOL;
 *   - K == V, log_ptail is NULL and |sum_S p_T(i) - 1| > LLMX_TEACHER_TOL
 *     (no tail can take the missing mass; same outcome as log_ptail = -INFINITY).
 * K == V: the student tail is empty, so the teacher tail term is dropped:
 * a log_ptail that passes the rules above (tail mass at most
 * LLMX_TEACHER_TOL, e.g. the rounding residue log(1e-16) of a payload built
 * by another tool) is treated as zero mass, identically by the host
 * reference and the device path; the loss and gradients are those of
 * log_ptail = -INFINITY (or NULL).
 * The teacher is NOT renormalised.  Within the tolerance, the loss is the
 * formula above on the given buckets (with K == V: without the tail), and the returned gradient equals
 * d loss / d z only up to that inconsistency: it omits the term
 * p_S(u) (sum_S p_T(i) + p_T(tail) - 1) / N at every vocabulary entry u
 * (rounding level for a payload built by llmx_topk_from_logits).
 */

/* Build a payload from full teacher logits zT[N*V]: the K largest logits per
 * row (ties: lower id first), logZ and log_ptail computed with a masked
 * log-sum-exp.  ids[N*K], logit[N*K], logZ[N], log_ptail[N] are outputs. */
int llmx_topk_from_logits(const double *zT, size_t N, size_t V, size_t K,
                          int *ids, double *logit, double *logZ, double *log_ptail);

/* KL_tail with student logits z = W h (chunked internally); gH/gW as above. */
int llmx_ref_kl_tail(const double *H, const double *W, const llmx_topk *t,
                     size_t N, size_t V, size_t E, size_t chunk,
                     double *loss, double *gH, double *gW);

/* Test/analysis baselines on explicit logits zS[N*V] (and zT[N*V]).
 * gz[N*V] (optional) = d loss / d zS (for llmx_topk payloads: up to the
 * payload inconsistency described at llmx_topk). */
int llmx_ref_kl_tail_logits(const double *zS, const llmx_topk *t, size_t N, size_t V,
                            double *loss, double *gz);
int llmx_ref_kl_full_logits(const double *zS, const double *zT, size_t N, size_t V,
                            double *loss, double *gz);
/* Renormalised top-K KL (ignores the tail mass; the biased baseline). */
int llmx_ref_kl_topk_renorm_logits(const double *zS, const llmx_topk *t, size_t N, size_t V,
                                   double *loss);

/* ------------------------------------------------------------------ */
/* Device paths (f32, experimental kernel module ops_x)                */
/* ------------------------------------------------------------------ */

typedef struct llmx_dev llmx_dev;

/* ctx and stream are BORROWED (e.g. from llm_ext_device, or created by the
 * caller) and must outlive the handle.  module_path: path of ops_x.cubin on
 * real-CUDA builds; ignored on CPU-sim builds (KUDA_SIM), which load the
 * built-in descriptor module.  NULL on error (message on stdout). */
llmx_dev *llmx_dev_open(CUcontext ctx, CUstream stream, const char *module_path);
void llmx_dev_close(llmx_dev *d);
/* Text of the last error on this handle ("" if none). */
const char *llmx_dev_error(const llmx_dev *d);
/* 1 when the large GEMMs of this handle run as the _tile kernels
 * (LLMX_DEV_TILED / LLM_X5090, read in llmx_dev_open), else 0. */
int llmx_dev_tiled(const llmx_dev *d);
/* The opt-in parts of a handle, read once in llmx_dev_open (README 4.2):
 * LLMX_DEV_TILED (or LLM_X5090) -> TILED, LLMX_DEV_KEEP -> KEEP (scratch kept
 * between calls), LLMX_DEV_STORE_Z -> STORE_Z (pass-1 logits kept for pass
 * 2 when they fit LLMX_DEV_STORE_Z_MB), LLMX_DEV_FUSED_P1 -> FUSED_P1 (fused
 * CE pass 1; changes fp32 rounding). */
#define LLMX_DEV_MODE_TILED    1u
#define LLMX_DEV_MODE_KEEP     2u
#define LLMX_DEV_MODE_STORE_Z  4u
#define LLMX_DEV_MODE_FUSED_P1 8u
unsigned llmx_dev_modes(const llmx_dev *d);
/* LLMX_DEV_KEEP: release the cached device scratch (synchronises the stream
 * first); returns the bytes released (0 without LLMX_DEV_KEEP).  The next
 * call allocates again.  llmx_dev_close does this too. */
size_t llmx_dev_trim(llmx_dev *d);

/* Per-chunk weight-gradient sink: gWb is a device buffer [nrows*E] f32 with
 * dL/dW for rows [row0, row0+nrows), valid only during the call (the stream
 * is synchronised before the call).  Return non-zero to abort (-1). */
typedef int (*llmx_chunk_cb)(void *user, size_t row0, size_t nrows, CUdeviceptr gWb);

typedef struct {
    size_t chunks;             /* chunks per pass */
    size_t passes;             /* 1 (loss only) or 2 (loss + gradients) */
    size_t launches;           /* kernel launches issued */
    size_t peak_logit_bytes;   /* logits buffer: N * min(chunk, V) * 4, or
                                * N * V * 4 when stored_logits */
    size_t full_logit_bytes;   /* what an unchunked N x V buffer would need */
    size_t stored_logits;      /* 1: LLMX_DEV_STORE_Z kept the pass-1 logits
                                * and pass 2 ran no x_gemm_nt; else 0 */
} llmx_dev_stats;

/* H: device [N*E] f32, W: device [V*E] f32, y: host [N].
 * gH: device [N*E] f32 to overwrite with dL/dH, or 0 to skip.
 * cb: optional dL/dW sink.  With gH == 0 and cb == NULL only pass 1 runs. */
int llmx_dev_ce(llmx_dev *d, CUdeviceptr H, CUdeviceptr W, const int *y,
                size_t N, size_t V, size_t E, size_t chunk,
                double *loss, CUdeviceptr gH, llmx_chunk_cb cb, void *user,
                llmx_dev_stats *stats);

int llmx_dev_kl_tail(llmx_dev *d, CUdeviceptr H, CUdeviceptr W, const llmx_topk *t,
                     size_t N, size_t V, size_t E, size_t chunk,
                     double *loss, CUdeviceptr gH, llmx_chunk_cb cb, void *user,
                     llmx_dev_stats *stats);

#ifdef __cplusplus
}
#endif

#endif /* LLMX_SPEED_H */
