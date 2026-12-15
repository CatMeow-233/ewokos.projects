/*
 * rv_c_internal.h - Internal shared types, explicit emission environments,
 *                   pass trace helpers, and cross-module entry points.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDACC_RV_C_INTERNAL_H
#define KUDACC_RV_C_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include "rv_c.h"
#include "rv_target.h"
#include "rv_analysis.h"

/* Dynamic string builder */
typedef struct {
    char   *buf;
    size_t  len, cap;
    int     failed;
    char    err[256];
} sbuf;

/* ---- M1 / SPMD cooperative state-machine metadata ------------------------ */
#define SM_MAX_SCOPES 64
#define SM_MAX_SHARED 64
#define SM_MAX_HOIST  256
#define SM_MAX_SWITCH 32

typedef struct {
    kfe_function   *fn;
    int             cid;
    int             parent_cid;
    const kfe_expr *call_expr;
    int             sym_is_shared[KFE_MAX_SYMS];
    int             sym_sh_id[KFE_MAX_SYMS];
    int             sym_alen[KFE_MAX_SYMS];
    int             used_ret_lbl;
    /* SPMD uniformity & induction metadata */
    uint8_t         sym_varying[KFE_MAX_SYMS];
    uint8_t         sym_is_tid[KFE_MAX_SYMS];
    uint8_t         sym_is_ty[KFE_MAX_SYMS];
    uint8_t         sym_is_tz[KFE_MAX_SYMS];
    uint8_t         sym_is_lane[KFE_MAX_SYMS];
    uint8_t         sym_is_glane[KFE_MAX_SYMS];
    uint8_t         sym_is_wid[KFE_MAX_SYMS];
    uint8_t         sym_is_gwarp[KFE_MAX_SYMS];
    uint8_t         sym_is_gid[KFE_MAX_SYMS];
    uint8_t         sym_is_gstride[KFE_MAX_SYMS];
    uint8_t         sym_loop_local[KFE_MAX_SYMS];
    uint8_t         sym_soa_arr[KFE_MAX_SYMS];    /* 1 = [LEN][1024] transposed SoA array */
    uint8_t         sym_wave_local[KFE_MAX_SYMS]; /* 1 = wave-local C register l_s<id> */
    uint8_t         sym_virtual[KFE_MAX_SYMS];    /* 1=tid, 2=lane, 3=wid, 4=tx, 5=ty, 6=tz, 7=pure vexpr */
    const kfe_expr *sym_vexpr[KFE_MAX_SYMS];      /* pure lane-index expression for sym_virtual==7 */
    const kfe_expr *sym_div_d[KFE_MAX_SYMS];      /* tid / D -> D */
    const kfe_expr *sym_mod_d[KFE_MAX_SYMS];      /* tid % D -> D */
    uint8_t         ret_varying;
} sm_scope;

typedef struct {
    kfe_type type;
    int      is_array;
    int      array_len;
} sm_shared_var;

typedef struct {
    int             cid;
    const kfe_expr *expr;
    int             is_call;    /* 1 = inlined callee, 0 = __shfl_* */
    int             target_id;  /* child_cid (call) or tmp_id (shfl) */
    kfe_type        type;
} sm_hoist_ent;

typedef struct sm_state {
    sm_scope        scopes[SM_MAX_SCOPES];
    int             nscopes;
    sm_shared_var   shared[SM_MAX_SHARED];
    int             nshared;
    uint32_t        shared_bytes;
    int             has_dyn_shared;
    int             uses_yz;
    sm_hoist_ent    hoist[SM_MAX_HOIST];
    int             nhoist;
    int             ntmps;
    int             nswitch;
    int             next_pc;
    int             cur_cid;
    const kfe_stmt *sw_stmts[SM_MAX_SWITCH];
    int             sw_ids[SM_MAX_SWITCH];
    int             nsw_map;
} sm_state;

/* ---- Explicit read-only symbol-binding environment (eliminates mutable uj_mode/fn) ---- */
typedef enum {
    RV_BIND_NORMAL = 0, /* s<sym> */
    RV_BIND_UJ     = 1  /* shared[sym] ? us_s<sym> : ur<lane>_s<sym> */
} rv_bind_mode;

typedef struct rv_emit_env {
    const kfe_function *fn;            /* active symbol table (defaults to c->fn if NULL) */
    rv_bind_mode        bind;          /* RV_BIND_NORMAL / RV_BIND_UJ */
    int                 uj_lane;       /* UJ lane index (0..7) */
    const uint8_t      *uj_shared;     /* UJ shared symbol bitmask */
    const uint8_t      *uj_fp16;       /* UJ fp16 symbol bitmask */
    int                 m0_acc_sym_p1; /* if > 0, sym == m0_acc_sym_p1-1 emits _acc_buf[_d] */
} rv_emit_env;

/* Emission context (no mutable UJ/m0 mode toggles; bound read-only via c->env) */
typedef struct {
    kfe_program        *prog;
    kfe_function       *fn;
    sbuf               *out;
    int                 in_kernel;
    int                 used_ret_lbl;
    sm_state           *sm;
    int                 spmd_mode;
    int                 spmd_uses_yz;
    uint8_t            *spmd_local;
    int                 spmd_wave_w0;
    int                 spmd_wave_open;
    int                 spmd_in_warp;
    int                 spmd_has_atomic;
    int                 spmd_contig_grid;
    int                 spmd_m0_ret;
    int                 spmd_grp_g_sym;
    int                 spmd_grp_d_sym;
    const rv_emit_env  *env; /* stack-scoped read-only binding env (NULL = default normal) */
} rvctx;

static inline const kfe_function *rv_active_fn(const rvctx *c)
{
    return (c->env && c->env->fn) ? c->env->fn : c->fn;
}

#define UJ_MAX_BSUMS 4

/* Generic unroll-and-jam plan shared across Layer-1 extraction & Layer-2 RVV */
typedef struct {
    const kfe_function *callee;
    int                 nacc;
    int                 acc_syms[4];
    int                 vec_len;    /* M: 16 or 32 (or 4/8 int32 words for is_dp4a) */
    const kfe_stmt     *main_for;
    uint8_t             shared[KFE_MAX_SYMS];
    uint8_t             fp16_sym[KFE_MAX_SYMS];
    int                 has_nested_for;
    int                 scalar_acc;
    int                 inline_body;
    /* Canonicalized block-local factored sums (up to 4, e.g. q6k_gemv a0..a3):
     * float bsum_k = 0; for(l) bsum_k += ...; acc += d_k * bsum_k */
    int                 n_bsums;
    int                 bsum_syms[UJ_MAX_BSUMS];
    const kfe_expr     *bsum_scale_e[UJ_MAX_BSUMS];
    const kfe_stmt     *bsum_decl_st[UJ_MAX_BSUMS];
    const kfe_stmt     *bsum_add_st[UJ_MAX_BSUMS];
    /* Canonicalized explicit CUDA __dp4a / scalar i8x8 / unrolled __dp4a / flat 1-loop i8 dot */
    int                 is_dp4a;
    rv_qdot_loop_kind   dp4a_loop_kind;
    int                 dp4a_elem_bytes; /* 4 = __dp4a word, 1 = scalar int8_t */
    int                 dp4a_isum_sym;
    const kfe_stmt     *dp4a_for;
    const kfe_expr     *dp4a_w_e;
    const kfe_expr     *dp4a_x_e;
    const kfe_expr     *dp4a_scale_e;
    const kfe_stmt     *dp4a_decl_st;
    const kfe_stmt     *dp4a_add_st;
    /* Manually unrolled __dp4a statements (4 or 8 words, no inner for) */
    int                 dp4a_n_unrolled;
    const kfe_stmt     *dp4a_unrolled_st[8];
    const kfe_expr     *dp4a_unrolled_w[8];
    const kfe_expr     *dp4a_unrolled_x[8];
} uj_plan;

/* Row-mapping mode normalized by try_emit_grid_unroll_jam */
typedef enum {
    UJ_MAP_GRID_STRIDE  = 0, /* for (i = gid; i < N; i += gdim*bdim) or warp-stride -> RVK_FLAG_GRID_STRIDE */
    UJ_MAP_ONE_THR_ROW  = 1, /* int i = gid; if (i >= N) return;                    -> RVK_FLAG_LINEAR_1D   */
    UJ_MAP_ONE_WARP_ROW = 2  /* int i = gid >> 5; if (i >= N) return;               -> RVK_FLAG_LINEAR_1D   */
} uj_row_map_t;

/* Bundle passed from Layer-1 (rv_pass_qdot.c) to Layer-3 target hooks */
typedef struct rv_qdot_emit_ctx {
    rvctx                        *c;
    kfe_function                 *fn;
    const kfe_function           *callee;
    const rv_fn_facts            *fn_facts;
    const kfe_stmt               *body;
    const kfe_stmt *const        *k_pre_stmts;
    int                           n_k_pre;
    const kfe_expr               *call;
    const kfe_stmt *const        *pre_stmts;
    int                           n_pre;
    const uj_plan                *pl;
    const struct rvk_kernel_record *rec;
    int                           i_sym;
    int                           out_sym;
    uj_row_map_t                  row_map;
    const kfe_expr               *epilogue_expr;
    int                           epilogue_acc_sym;
    int                           epilogue_acc_is_int;
    const kfe_expr               *b_lim_expr;
} rv_qdot_emit_ctx;

/* ---- Driver configuration & structured pass trace ------------------------ */
const rv_target_desc *rv_cur_target(void);
int                   rv_strict_fp32(void);
int                   rv_trace_enabled(void);

/* Structured per-kernel pass trace buffer (printed once per kernel in rv_driver.c) */
typedef struct rv_trace_buf {
    char   rejects[512];
    size_t len;
} rv_trace_buf;

void rv_trace_reject(rv_trace_buf *tb, const char *pass, const char *fmt, ...);
void rv_trace_commit(const char *kname, const rv_trace_buf *tb, const char *matched_fmt, ...);

#define RV_REJECT(tb, pass, ...) do { \
    if (rv_trace_enabled()) rv_trace_reject((tb), (pass), __VA_ARGS__); \
} while (0)

/* ---- Base emitter (rv_emit_base.c) --------------------------------------- */
void     sb_fail(sbuf *s, const char *fmt, ...);
void     sb_printf(sbuf *s, const char *fmt, ...);
void     sb_indent(sbuf *s, int ind);
void     rv_sb_printf(sbuf *s, const char *fmt, ...);
void     rv_sb_indent(sbuf *s, int ind);

uint16_t rv_param_size(const kfe_type *t);
uint16_t rv_align_up(uint16_t off, uint16_t al);
uint16_t rv_param_kind(const kfe_type *pt);
int      rv_init_kernel_record(const kfe_function *fn, struct rvk_kernel_record *rec,
                               uint32_t shared_size, uint32_t flags,
                               char *why, size_t whysz);
void     rv_emit_entry_open(sbuf *out, const char *name, int restrict_abi);
int      rv_emit_param_unpack(rvctx *c, const kfe_function *fn,
                              const struct rvk_kernel_record *rec,
                              const char *prefix, int restrict_ptrs, int ind,
                              char *why, size_t whysz);

void     rv_emit_prologue(sbuf *out);
int      rv_emit_structs(kfe_program *prog, sbuf *out);
int      rv_emit_globals(kfe_program *prog, sbuf *out);
void     rv_emit_device_helpers(kfe_program *prog, sbuf *out);

int      rv_emit_type_c(rvctx *c, const kfe_type *t, char *out, size_t n);
void     rv_emit_float_lit(sbuf *out, double d, int is_double);
char     rv_swiz_field(char ch);
void     rv_emit_expr(rvctx *c, const kfe_expr *e);
void     rv_emit_stmt(rvctx *c, const kfe_stmt *st, int ind);
void     rv_emit_stmt_list(rvctx *c, kfe_stmt *const *stmts, int start, int n, int ind);
void     rv_emit_expr_env(rvctx *c, const rv_emit_env *env, const kfe_expr *e);
void     rv_emit_stmt_env(rvctx *c, const rv_emit_env *env, const kfe_stmt *st, int ind);

int      rv_is_decl_block(const kfe_stmt *st);
int      rv_is_bare_return(const kfe_stmt *st);
int      rv_expr_has_user_call(const kfe_expr *e);
int      rv_stmt_has_user_call(const kfe_stmt *st);
int      rv_stmt_has_for_loop(const kfe_stmt *st);
const sm_hoist_ent *rv_sm_find_hoist(const sm_state *sm, int cid, const kfe_expr *e);
const char *rv_op_str(kfe_op op);

/* ---- Layer-1 AST-independent services for Layer-3 targets (rv_pass_qdot.c) ---- */
int  rv_qdot_emit_strip_extractor(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd,
                                  const char *helper_name,
                                  const rv_qdot_tile_layout *layout);
void rv_qdot_emit_b_lim(rv_qdot_emit_ctx *e);
void rv_qdot_emit_key_spans(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd, int ind);
void rv_qdot_emit_x_probe(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd,
                          uint32_t group_elems, int ind);
void rv_qdot_emit_x_scale(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd);
void rv_qdot_emit_epilogue_rhs(rv_qdot_emit_ctx *e);
void rv_qdot_emit_epilogue_alias_guards(rv_qdot_emit_ctx *e, int ind);
void rv_qdot_emit_scalar_tag_mix(rv_qdot_emit_ctx *e, int ind);

/* Warp butterfly reduction match (shared between rv_pass_sm.c & rv_pass_spmd.c) */
typedef struct {
    int             matched;
    int             v_sym;
    int             is_xor;
    int             op_kind;     /* 0 = sum, 1 = max, 2 = ternary cond?max:sum */
    const kfe_expr *cond_expr;   /* for op_kind == 2 */
    const kfe_expr *lw_expr;     /* NULL = full warp (32); non-NULL = sub-warp width lw */
    int             is_arr_loop; /* 1 = for (g = 0; g < g_lim; g++) arr[g] += shfl(arr[g], o) */
    int             g_sym;
    const kfe_expr *g_lim;
} warp_red_match;

warp_red_match rv_match_warp_reduce_for(const sm_scope *sc, const kfe_stmt *st);

/* ---- Pass entry points --------------------------------------------------- */
int  rv_sm_collect_stmt(kfe_program *prog, sm_state *sm, int cid,
                        const kfe_stmt *st, int in_cond_branch,
                        char *why, size_t whysz);
int  rv_emit_kernel_sm(kfe_program *prog, kfe_function *fn, const scan_res *sr,
                       sbuf *out, struct rvk_kernel_record *rec,
                       char *why, size_t whysz, rv_trace_buf *tb);
int  rv_emit_kernel_spmd(kfe_program *prog, kfe_function *fn, const scan_res *sr,
                         sm_state *sm, sbuf *out, struct rvk_kernel_record *rec,
                         char *why, size_t whysz, rv_trace_buf *tb);
int  rv_try_emit_m0_rowchunk(rvctx *c, kfe_function *fn, const rv_fn_facts *facts,
                             const scan_res *sr, rv_trace_buf *tb);
int  rv_try_emit_grid_unroll_jam(kfe_program *prog, kfe_function *fn,
                                 const rv_fn_facts *facts, const scan_res *sr,
                                 sbuf *out, struct rvk_kernel_record *rec,
                                 rv_trace_buf *tb);
int  rv_try_emit_warp_row_dot(kfe_program *prog, kfe_function *fn,
                              const rv_fn_facts *facts, const scan_res *sr,
                              sbuf *out, struct rvk_kernel_record *rec,
                              rv_trace_buf *tb);
int  rv_try_emit_block_argmax_red(kfe_program *prog, kfe_function *fn,
                                  const rv_fn_facts *facts, const scan_res *sr,
                                  sbuf *out, struct rvk_kernel_record *rec,
                                  rv_trace_buf *tb);

#endif /* KUDACC_RV_C_INTERNAL_H */
