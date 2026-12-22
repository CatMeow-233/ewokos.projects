/*
 * rv_analysis.h - Shared lightweight AST Symbol Facts & pattern analysis layer
 *                 for all kudacc RISC-V codegen passes.
 *
 * Runs a single pass over a kfe_function (rv_analyze_func) to compute:
 *   - Def-Use / Single-Assignment (effectively-const) facts
 *   - Kernel-uniform and block-uniform classification
 *   - Thread/Block/Warp/Lane ID role classification
 *   - Pointer root-parameter tracking & const-ness + bidirectional alias closure
 *   - Static integer [lo, hi] range analysis (32/64-bit sound)
 *   - Shared warp reduction, mutation, and pure-1D predicates
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDACC_RV_ANALYSIS_H
#define KUDACC_RV_ANALYSIS_H

#include <stdint.h>
#include "../kfe/kfe.h"

/* Thread / block / warp / lane ID role inferred for single-assignment locals */
typedef enum {
    RV_TID_NONE = 0,
    RV_TID_TX,        /* threadIdx.x */
    RV_TID_TY,        /* threadIdx.y */
    RV_TID_TZ,        /* threadIdx.z */
    RV_TID_BX,        /* blockIdx.x */
    RV_TID_BY,        /* blockIdx.y */
    RV_TID_BZ,        /* blockIdx.z */
    RV_TID_BDIMX,     /* blockDim.x */
    RV_TID_GDIMX,     /* gridDim.x */
    RV_TID_GID1D,     /* blockIdx.x * blockDim.x + threadIdx.x */
    RV_TID_GSTRIDE,   /* gridDim.x * blockDim.x */
    RV_TID_WARP_ID,   /* threadIdx.x >> 5  or  threadIdx.x / 32 */
    RV_TID_LANE_ID,   /* threadIdx.x & 31  or  threadIdx.x % 32 */
    RV_TID_GWARP_ID,  /* gid >> 5  or  gid / 32 */
    RV_TID_GLANE_ID   /* gid & 31  or  gid % 32 */
} rv_tid_role;

/* Per-function Symbol Facts produced once by rv_analyze_func() */
typedef struct rv_fn_facts {
    const kfe_function *fn;
    uint16_t            write_count[KFE_MAX_SYMS];    /* post-init writes / addr-taken */
    uint8_t             is_mutated[KFE_MAX_SYMS];     /* 1 = mutated after declaration init */
    uint8_t             is_single_assign[KFE_MAX_SYMS]; /* 1 = param or effectively-const local */
    uint8_t             is_uniform[KFE_MAX_SYMS];     /* 1 = block-uniform (independent of threadIdx) */
    uint8_t             is_kern_uniform[KFE_MAX_SYMS];/* 1 = grid-uniform (independent of blockIdx & threadIdx) */
    uint8_t             tid_role[KFE_MAX_SYMS];       /* rv_tid_role */
    int16_t             ptr_root[KFE_MAX_SYMS];       /* root pointer param index, or -1 */
    uint8_t             ptr_root_const[KFE_MAX_SYMS]; /* 1 = root pointer param is const-qualified */
    const kfe_expr     *decl_init[KFE_MAX_SYMS];      /* unique S_DECL initializer, or NULL */
    const kfe_stmt     *decl_stmt[KFE_MAX_SYMS];      /* unique S_DECL statement, or NULL */
} rv_fn_facts;

/* Interprocedural feature scan result (barriers / shuffles / shared / atomics) */
typedef struct {
    int has_barrier;
    int has_shuffle;
    int has_shared;
    int has_atomic;
    int visited[256];
} scan_res;

/* Program lookup & builtin classification */
int  rv_find_struct_idx(kfe_program *p, const kfe_struct *st);
int  rv_find_func_idx(kfe_program *p, const kfe_function *fn);
int  rv_is_shfl_builtin(int id);
int  rv_is_warp_vote_builtin(int id);
int  rv_is_warp_collective_builtin(int id);
int  rv_is_atomic_builtin(int id);

/* Feature scanning */
void rv_scan_expr(kfe_program *prog, const kfe_expr *e, scan_res *r);
void rv_scan_stmt(kfe_program *prog, const kfe_stmt *st, scan_res *r);
int  rv_func_needs_sm(kfe_program *prog, const kfe_function *fn);
int  rv_stmt_has_yield(kfe_program *prog, const kfe_stmt *st);

/* Shared Symbol Facts builder & queries */
void rv_analyze_func(const kfe_function *fn, rv_fn_facts *out);
int  rv_facts_expr_ptr_root(const rv_fn_facts *f, const kfe_expr *e);
int  rv_facts_expr_is_uniform(const rv_fn_facts *f, const kfe_expr *e, int allow_block_idx);

/* Static integer [lo, hi] range analysis (32/64-bit sound) */
int  rv_eval_int_range_ex(const kfe_function *fn, const kfe_expr *e,
                          const uint8_t *has_v, const int64_t *vlo, const int64_t *vhi,
                          int64_t *lo_out, int64_t *hi_out);
int  rv_eval_int_range(const rv_fn_facts *f, const kfe_expr *e, int64_t *lo_out, int64_t *hi_out);

/* Shared AST predicates & pattern matchers */
int  rv_is_var_sym(const kfe_expr *e, int sym);
int  rv_is_cvar_x(const kfe_expr *e, int cvar);
int  rv_is_bx_bdimx_mul(const kfe_expr *e);
int  rv_is_gdim_bdim_mul(const kfe_expr *e);
int  rv_is_gid1d_expr(const kfe_expr *e);
int  rv_is_cvar_yz_expr(const kfe_expr *e);
int  rv_is_cvar_yz_stmt(const kfe_stmt *st);
int  rv_expr_uses_sym(const kfe_expr *e, int sym);
int  rv_stmt_uses_sym(const kfe_stmt *st, int sym);
int  rv_is_warp_shfl_call(const kfe_expr *e, int v_sym, int o_sym, int *is_xor_out);
int  rv_expr_only_syms(const kfe_expr *e, const uint8_t *allowed);
int  rv_expr_has_side_effect(const kfe_expr *e);
int  rv_expr_modifies_sym(const kfe_expr *e, int sym);
int  rv_stmt_modifies_sym(const kfe_stmt *st, int sym);
int  rv_stmt_modifies_sym_or_exits(const kfe_stmt *st, int sym);
int  rv_expr_modifies_any_in(const kfe_expr *e, const uint8_t *mask);
int  rv_stmt_contains_return(const kfe_stmt *st);
int  rv_expr_same_simple(const kfe_expr *a, const kfe_expr *b);

/* Shared warp / shift-div / lane-0 / butterfly reduction helpers */
int  rv_is_shr5_or_div32(const kfe_expr *e, int sym);
int  rv_is_and31_or_mod32(const kfe_expr *e, int sym);
int  rv_is_lane_eq0(const kfe_expr *e, int lane_sym);
int  rv_match_warp_sum_for(const kfe_stmt *st, int acc_sym);

/* Shared bidirectional pointer-alias closure & write-hazard checkers */
void rv_collect_ptr_syms(const kfe_function *fn, const kfe_expr *e, uint8_t *ptrs);
int  rv_alias_step_stmt(const kfe_function *fn, const kfe_stmt *st, uint8_t *ptrs);
void rv_alias_closure_stmts(const kfe_function *fn, const kfe_stmt *const *stmts, int nstmts,
                            uint8_t *ptrs);
int  rv_expr_writes_any_ptr(const kfe_expr *e, const uint8_t *ptrs);
int  rv_stmt_writes_any_ptr(const kfe_stmt *st, const uint8_t *ptrs);

/* Pure 1D linear gid checker for M0 fallback */
int  rv_m0_stmt_pure_linear_1d(const kfe_stmt *st);

/* Split 4-way additive expression ((a+b)+c)+d or (a+b)+(c+d) */
int  rv_f4_split_4sum(const kfe_expr *e, const kfe_expr *parts[4]);

#endif /* KUDACC_RV_ANALYSIS_H */
