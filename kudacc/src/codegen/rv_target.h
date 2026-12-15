/*
 * rv_target.h - Target-pluggable RISC-V backend descriptor & matrix ISA hooks.
 *
 * Separates target-independent CUDA->RVV analysis and lowering from
 * vendor-specific matrix/ISA extensions (e.g. targets/spacemit_ime2.c).
 *
 *   Layer 1 (rv_analysis.c / rv_pass_qdot.c):
 *       AST Symbol Facts + normalization -> target-independent IR descriptors
 *       (rv_qdot_desc, and forward slots rv_qgemm_desc / rv_attn_desc).
 *   Layer 2 (rv_pass_qdot.c / rv_pass_spmd.c / rv_pass_red.c):
 *       Generic RV64GCV unroll-and-jam / VLA RVV lowering.
 *   Layer 3 (targets/ directory):
 *       Pluggable matrix/accelerator ISA lowering via operator-family vtables
 *       (target->qdot, target->qgemm, target->attn). Targets never walk raw
 *       kfe_stmt ASTs or mutate rvctx emission state.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDACC_RV_TARGET_H
#define KUDACC_RV_TARGET_H

#include <stdint.h>
#include "../kfe/kfe.h"
#include "rvk_image.h"

typedef enum {
    RV_TARGET_GENERIC_RV64GCV = 0, /* --target riscv64: pure portable RV64GCV, zero vendor opcodes */
    RV_TARGET_SPACEMIT_K3     = 1  /* --target spacemit.k3: SpacemiT K3 A100 (VLEN=1024 + IME2 + Zicbop) */
} rv_target_id;

/* Target-independent linear-index decomposition: ptr + sum(base[i]) + off + l */
typedef struct {
    const kfe_expr *base[4];
    int             nbase;
    int64_t         off;
} uj_idx_l;

/* Target-independent quantized dot-product precision class (derived from static range analysis) */
typedef enum {
    RV_QDOT_NONE    = 0,
    RV_QDOT_I4      = 1, /* weight span <= 15 (4-bit signed or shifted weights) */
    RV_QDOT_I8      = 2, /* weight span <= 255 (8-bit signed or shifted weights) */
    RV_QDOT_DP4A_I8 = 3  /* explicit CUDA __dp4a packed int8x4 x int8x4 dot */
} rv_qdot_mode;

/* Quantized dot-product inner loop form */
typedef enum {
    RV_QDOT_LOOP_BLOCK    = 0, /* inner for (l = 0; l < vec_len; l++) */
    RV_QDOT_LOOP_UNROLLED = 1, /* 4 or 8 manually unrolled __dp4a statements (no inner for) */
    RV_QDOT_LOOP_FLAT     = 2  /* single flat k-loop [0, K) tiled into 16B tiles at runtime */
} rv_qdot_loop_kind;

/* One additive affine-quantized dot term: (scale * (q - q_shift) +/- bias_eff) * x[idx] */
typedef struct {
    const kfe_expr *scale_f[4];
    int             n_scale_f;
    const kfe_expr *q_e;
    const kfe_expr *bias_e;       /* optional loop-invariant additive offset m or zero-point z */
    int             bias_neg;     /* 1 = subtracted (-m or -z), 0 = added (+m or +z) */
    int             bias_scale_n; /* # of leading scale_f[0..bias_scale_n-1] multiplying bias_e */
    int             q_shift;      /* constant integer shift subtracted from q_e to fit signed i4/i8 */
    const kfe_expr *x_ptr_e;
    uj_idx_l        x_idx;
} rv_qdot_term;

/* Target-independent quantized dot / generalized row-parallel matmul IR descriptor */
typedef struct {
    rv_qdot_mode      mode;         /* RV_QDOT_NONE / RV_QDOT_I4 / RV_QDOT_I8 / RV_QDOT_DP4A_I8 */
    rv_qdot_loop_kind loop_kind;    /* BLOCK / UNROLLED / FLAT */
    int               has_bias;     /* 1 = non-zero bias_e or q_shift on at least one term */
    int               elem_bytes;   /* 4 = packed int32 (__dp4a), 1 = scalar int8_t / float-dequant */
    int               nkeys;
    int               key_p[KUDA_RV_MAX_TILE_KEYS];     /* param indices in callee (or fn if inline) */
    int               key_const[KUDA_RV_MAX_TILE_KEYS]; /* 1 = kernel root param is const-qualified */
    int               all_keys_const;                   /* 1 = safe for cross-call weight Tile Cache */
    int               x_p;          /* activation param index in callee (or fn if inline) */
    const kfe_stmt   *vec_for;
    int               l_sym;
    int               vec_len;      /* 16 or 32 (or 4/8 int32 words for packed __dp4a) */
    int               nterms;
    rv_qdot_term      terms[8];
    const kfe_expr   *x_scale_f[4]; /* optional row-invariant activation scales (RV_QDOT_DP4A_I8) */
    int               n_x_scale_f;
    /* In-place statements & weight expressions when loop_kind == RV_QDOT_LOOP_UNROLLED */
    const kfe_stmt   *unrolled_st[8];
    const kfe_expr   *unrolled_q[8];
    /* Generalized batch/Prefill GEMM metadata (M = 1 for GEMV; M > 1 for batched Prefill) */
    int               m_batch;        /* 1 = GEMV, >1 = batched token rows sharing weight tiles */
    const kfe_expr   *x_row_stride_e; /* optional activation stride between batch rows (NULL for M=1) */
    const kfe_expr   *y_row_stride_e; /* optional output stride between batch rows (NULL for M=1) */
} rv_qdot_desc;

/* Forward-reserved Prefill Quantized GEMM descriptor (M > 1 weight-tile reuse) */
typedef struct {
    rv_qdot_desc      base;           /* shared weight/quantization/key description */
    const kfe_expr   *m_dim_e;        /* batch / token count M */
    const kfe_expr   *n_dim_e;        /* output channels N */
    const kfe_expr   *k_dim_e;        /* inner dimension K */
    int               tile_m_pref;    /* preferred M blocking (e.g. 4 or 8) */
} rv_qgemm_desc;

/* Forward-reserved Attention (Q*K^T + softmax + P*V) descriptor */
typedef struct {
    int               head_dim;       /* 64 / 128 / 256 (0 = dynamic) */
    int               is_fp16_kv;     /* 1 = FP16/Zvfh KV cache */
    int               is_gqa;         /* 1 = grouped-query attention */
    int               is_prefill;     /* 0 = decode (M=1), 1 = prefill (M>1) */
} rv_attn_desc;

/* Target-supplied tile geometry description for Layer-1 strip-extractor emission */
typedef struct {
    uint32_t tile_bytes;      /* bytes per 32-row tile (e.g. 512 / 576 / 640) */
    uint32_t scale_off;       /* byte offset of FP16[32] row scales (0 for IME2) */
    uint32_t bias_off;        /* byte offset of FP16[32] row biases (64 for IME2) */
    uint32_t weight_off;      /* byte offset of 32x16B quantized weights (0 / 64 / 128) */
    uint32_t group_elems;     /* activation elements per tile (32 for I4, 16 for I8/DP4A) */
    int      emit_fp16_hdr;   /* 1 = emit FP16 scale (and bias if qd->has_bias) */
    int      pack_i4_split16; /* 1 = pack 32 nibbles as lo=q[0..15], hi=q[16..31] */
} rv_qdot_tile_layout;

/* Forward declaration of internal emission bundle passed to target callbacks */
struct rv_qdot_emit_ctx;

/* Operator-family vtables (extensible to Prefill QGEMM & FP16 Attention) */
typedef struct {
    int  (*can_lower)(const rv_qdot_desc *qd, int strict_fp32, const char **reject_why);
    int  (*emit_helpers)(struct rv_qdot_emit_ctx *ectx, const rv_qdot_desc *qd);
    void (*emit_row_partition)(struct rv_qdot_emit_ctx *ectx, const rv_qdot_desc *qd);
    void (*emit_fastpath)(struct rv_qdot_emit_ctx *ectx, const rv_qdot_desc *qd);
} rv_target_qdot_ops;

typedef struct {
    int  (*can_lower)(const rv_qgemm_desc *qg, int strict_fp32, const char **reject_why);
    int  (*emit_helpers)(struct rv_qdot_emit_ctx *ectx, const rv_qgemm_desc *qg);
    void (*emit_fastpath)(struct rv_qdot_emit_ctx *ectx, const rv_qgemm_desc *qg);
} rv_target_qgemm_ops;

typedef struct {
    int  (*can_lower)(const rv_attn_desc *ad, int strict_fp32, const char **reject_why);
    void (*emit_fastpath)(void *ectx, const rv_attn_desc *ad);
} rv_target_attn_ops;

typedef struct rv_target_desc {
    rv_target_id id;
    const char  *name;
    const char  *default_march;      /* recommended -march string */

    /* Microarchitecture tuning parameters (zero vendor constants in generic passes) */
    int          has_zicbop;         /* 1 = emit __builtin_prefetch in streaming loops */
    int          prefetch_dist_f32;  /* prefetch lookahead bytes for FP32 GEMV (0 = off) */
    uint32_t     wide_vlenb;         /* runtime vlenb threshold for dual wide-VLEN path (0 = single VLA path) */
    const char  *uj_wide_lmul;       /* grid_unroll_jam wide-VLEN e32 LMUL (e.g. "m1") */
    const char  *uj_wide_qmul;       /* grid_unroll_jam wide-VLEN e8  QMUL (e.g. "mf4") */
    int          uj_wide_uf;         /* grid_unroll_jam wide-VLEN max unroll factor (e.g. 8) */
    const char  *uj_vla_lmul;        /* grid_unroll_jam VLA default e32 LMUL (e.g. "m2") */
    const char  *uj_vla_qmul;        /* grid_unroll_jam VLA default e8  QMUL (e.g. "mf2") */
    const char  *uj_vla_m4_lmul;     /* grid_unroll_jam VLA 1-acc vec32 e32 LMUL (e.g. "m4") */
    const char  *uj_vla_m4_qmul;     /* grid_unroll_jam VLA 1-acc vec32 e8  QMUL (e.g. "m1") */
    int          uj_vla_uf;          /* grid_unroll_jam VLA unroll factor (e.g. 4) */
    const char  *warp_dot_lmul;      /* warp_row_dot FP32 e32 LMUL ("m1"|"m2"|"m4") */
    int          warp_dot_unroll;    /* warp_row_dot row unroll factor (1..8) */
    const char  *argmax_lmul;        /* block_argmax_red e32 LMUL ("m1"|"m2"|"m4"|"m8") */
    uint32_t     cacheline_bytes;    /* split-reduction per-core slot stride in bytes (e.g. 64) */
    int          rowchunk_width;     /* m0_rowchunk same-row span buffer width (e.g. 64 or 32) */
    int          has_matrix_isa;     /* 1 = target provides specialized matrix ISA hooks */

    /* Pluggable operator-family hook tables */
    rv_target_qdot_ops  qdot;
    rv_target_qgemm_ops qgemm;
    rv_target_attn_ops  attn;
} rv_target_desc;

const rv_target_desc *rv_target_get(rv_target_id id);
const rv_target_desc *rv_target_by_name(const char *name);

#endif /* KUDACC_RV_TARGET_H */
