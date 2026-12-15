/*
 * rv_pass_red.c - Single-block associative split-reduction pass
 *                 (argmax / argmin / extrema, RVK_FLAG_SPLIT_RED).
 *
 * SPDX-License-Identifier: MIT
 */
#include "rv_c_internal.h"
#include "../kfe/kfe_builtins.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Generic Single-Block First-Max Argmax Split-Reduction (RVK_FLAG_SPLIT_RED) ---- *
 * Matches single-block shared-memory argmax reductions (e.g. argmax_f32.cu):
 *   __shared__ float sv[...]; __shared__ int si[...];
 *   int tid = threadIdx.x; float bv = -FLT_MAX; int bi = INT_MAX;
 *   [float4 block-stride scan] + scalar block-stride scan over x[0..n)
 *   sv[tid] = bv; si[tid] = bi; __syncthreads();
 *   for (int s = blockDim.x >> 1; s; s >>= 1) { if (tid < s) first-max(sv,si); __syncthreads(); }
 *   if (tid == 0) *out = ...;
 * Emits RVV f32m4 vmfgt+vmerge+vfredmax+vredmin_m (bit-exact lowest-index tie-breaking
 * and NaN rejection) with 2-phase multi-core split-reduction across all A100 cores! */
static int am_is_extrema_cond(const kfe_expr *e, int *is_min_out,
                              const kfe_expr **v_out, const kfe_expr **bv_out,
                              const kfe_expr **idx_out, const kfe_expr **bi_out)
{
    /* Match: (v > bv) || ((v == bv) && (idx < bi))  [argmax]
     *    or: (v < bv) || ((v == bv) && (idx < bi))  [argmin]
     *    or: simple (v > bv) / (v < bv)             [plain argmax/argmin] */
    if (!e || e->kind != E_BINOP) return 0;
    if (e->op == OP_GT || e->op == OP_LT) {
        *is_min_out = (e->op == OP_LT);
        *v_out = e->a; *bv_out = e->b; *idx_out = NULL; *bi_out = NULL;
        return 1;
    }
    if (e->op != OP_LOR) return 0;
    const kfe_expr *cmp = e->a, *tie = e->b;
    if (!cmp || cmp->kind != E_BINOP || (cmp->op != OP_GT && cmp->op != OP_LT)) return 0;
    if (!tie || tie->kind != E_BINOP || tie->op != OP_LAND) return 0;
    const kfe_expr *eq = tie->a, *lt = tie->b;
    if (!eq || eq->kind != E_BINOP || eq->op != OP_EQ) return 0;
    if (!lt || lt->kind != E_BINOP || lt->op != OP_LT) return 0;
    if (!rv_expr_same_simple(cmp->a, eq->a) || !rv_expr_same_simple(cmp->b, eq->b)) return 0;
    *is_min_out = (cmp->op == OP_LT);
    *v_out = cmp->a; *bv_out = cmp->b; *idx_out = lt->a; *bi_out = lt->b;
    return 1;
}

static int am_is_tid_expr(const kfe_expr *e, int tid_sym)
{
    if (!e) return 0;
    if (tid_sym >= 0 && rv_is_var_sym(e, tid_sym)) return 1;
    return rv_is_cvar_x(e, KFE_CVAR_THREAD_IDX);
}

static int am_is_lane_expr(const kfe_expr *e, int v_sym, int lane)
{
    static const char lch[4] = { 'x', 'y', 'z', 'w' };
    if (!e || lane < 0 || lane > 3) return 0;
    if (e->kind == E_SWIZZLE && e->nswiz == 1 && rv_is_var_sym(e->a, v_sym))
        return rv_swiz_field(e->swizzle[0]) == lch[lane];
    if (e->kind == E_FIELD && rv_is_var_sym(e->a, v_sym) && e->name)
        return e->name[0] == lch[lane] && e->name[1] == '\0';
    return 0;
}

static int am_is_base_plus_k(const kfe_expr *e, int base_sym, int k)
{
    if (!e) return 0;
    if (k == 0) return rv_is_var_sym(e, base_sym);
    if (e->kind == E_BINOP && e->op == OP_ADD) {
        if (rv_is_var_sym(e->a, base_sym) && e->b && e->b->kind == E_CONST_INT && e->b->li == k) return 1;
        if (rv_is_var_sym(e->b, base_sym) && e->a && e->a->kind == E_CONST_INT && e->a->li == k) return 1;
    }
    return 0;
}

static int am_is_mul4_of(const kfe_expr *e, const kfe_expr *x)
{
    if (!e || !x) return 0;
    if (e->kind == E_BINOP && e->op == OP_SHL &&
        rv_expr_same_simple(e->a, x) && e->b && e->b->kind == E_CONST_INT && e->b->li == 2)
        return 1;
    if (e->kind == E_BINOP && e->op == OP_MUL) {
        if (rv_expr_same_simple(e->a, x) && e->b && e->b->kind == E_CONST_INT && e->b->li == 4) return 1;
        if (rv_expr_same_simple(e->b, x) && e->a && e->a->kind == E_CONST_INT && e->a->li == 4) return 1;
    }
    return 0;
}

static int am_is_div4_of(const kfe_expr *e, const kfe_expr *x)
{
    if (!e || !x) return 0;
    if (e->kind == E_BINOP && e->op == OP_SHR &&
        rv_expr_same_simple(e->a, x) && e->b && e->b->kind == E_CONST_INT && e->b->li == 2)
        return 1;
    if (e->kind == E_BINOP && e->op == OP_DIV &&
        rv_expr_same_simple(e->a, x) && e->b && e->b->kind == E_CONST_INT && e->b->li == 4)
        return 1;
    return 0;
}

/* Strictly verify a preceding float4 vectorized scan loop over x4[0..n4) updating (bv, bi). */
static int am_match_f4_scan_for(const kfe_stmt *st, int tid_sym, int bv_sym, int bi_sym,
                                int f4_ptr_sym, const uint8_t *u_allowed,
                                const kfe_expr **n4_lim_out, int *is_min_out)
{
    const kfe_stmt *sb;
    int i_sym, v_sym, base_sym, lane, is_min = -1;
    if (f4_ptr_sym < 0 || !st || st->kind != S_FOR || !st->sinit || st->sinit->kind != S_DECL ||
        st->sinit->is_array || !am_is_tid_expr(st->sinit->init, tid_sym))
        return 0;
    i_sym = st->sinit->sym;
    if (!st->scond || st->scond->kind != E_BINOP || st->scond->op != OP_LT ||
        !rv_is_var_sym(st->scond->a, i_sym) || !st->scond->b ||
        !rv_expr_only_syms(st->scond->b, u_allowed))
        return 0;
    if (!st->sinc || st->sinc->kind != E_ASSIGN || st->sinc->op != OP_ADD_ASG ||
        !rv_is_var_sym(st->sinc->a, i_sym) || !rv_is_cvar_x(st->sinc->b, KFE_CVAR_BLOCK_DIM))
        return 0;
    sb = st->sbody;
    if (!sb || sb->kind != S_BLOCK || sb->nbody != 6) return 0;
    /* stmt 0: f4 v = x4[i]; */
    const kfe_stmt *s0 = sb->body[0];
    if (!s0 || s0->kind != S_DECL || s0->is_array || !s0->init ||
        s0->init->kind != E_INDEX || !rv_is_var_sym(s0->init->a, f4_ptr_sym) ||
        !rv_is_var_sym(s0->init->b, i_sym))
        return 0;
    v_sym = s0->sym;
    /* stmt 1: int base = i * 4; (or i << 2) */
    const kfe_stmt *s1 = sb->body[1];
    if (!s1 || s1->kind != S_DECL || s1->is_array || !s1->init ||
        !am_is_mul4_of(s1->init, st->scond->a))
        return 0;
    base_sym = s1->sym;
    /* stmts 2..5: lane extrema updates for lanes 0..3 */
    for (lane = 0; lane < 4; lane++) {
        const kfe_stmt *ci = sb->body[2 + lane];
        const kfe_expr *ve, *bve, *ie, *bie;
        int im = 0;
        if (!ci || ci->kind != S_IF || ci->elseb ||
            !am_is_extrema_cond(ci->cond, &im, &ve, &bve, &ie, &bie))
            return 0;
        if (is_min < 0) is_min = im;
        else if (im != is_min) return 0;
        if (!am_is_lane_expr(ve, v_sym, lane) || !rv_is_var_sym(bve, bv_sym)) return 0;
        if (ie && (!am_is_base_plus_k(ie, base_sym, lane) || !rv_is_var_sym(bie, bi_sym))) return 0;
        const kfe_stmt *th = ci->thenb;
        if (!th || th->kind != S_BLOCK || th->nbody != 2) return 0;
        if (th->body[0]->kind != S_EXPR || !th->body[0]->expr || th->body[0]->expr->kind != E_ASSIGN ||
            th->body[0]->expr->op != OP_ASSIGN || !rv_is_var_sym(th->body[0]->expr->a, bv_sym) ||
            !am_is_lane_expr(th->body[0]->expr->b, v_sym, lane))
            return 0;
        if (th->body[1]->kind != S_EXPR || !th->body[1]->expr || th->body[1]->expr->kind != E_ASSIGN ||
            th->body[1]->expr->op != OP_ASSIGN || !rv_is_var_sym(th->body[1]->expr->a, bi_sym) ||
            !am_is_base_plus_k(th->body[1]->expr->b, base_sym, lane))
            return 0;
    }
    *n4_lim_out = st->scond->b;
    *is_min_out = is_min;
    return 1;
}

static int am_is_sh_elem0(const kfe_expr *e, int sh_sym)
{
    return e && e->kind == E_INDEX && rv_is_var_sym(e->a, sh_sym) &&
           e->b && e->b->kind == E_CONST_INT && e->b->li == 0;
}

static int am_out_rhs_valid(const kfe_expr *e, int si_sym, int sv_sym,
                            const uint8_t *u_allowed, int *uses_sh)
{
    if (!e) return 0;
    if (am_is_sh_elem0(e, si_sym) || am_is_sh_elem0(e, sv_sym)) { *uses_sh = 1; return 1; }
    switch (e->kind) {
    case E_CONST_INT: case E_CONST_FLOAT: return 1;
    case E_VAR:
        return !e->is_global && e->cuda_builtin == KFE_CVAR_NONE &&
               e->sym >= 0 && e->sym < KFE_MAX_SYMS && u_allowed[e->sym];
    case E_UNOP:
        if (e->op != OP_NEG && e->op != OP_LNOT && e->op != OP_BNOT) return 0;
        return am_out_rhs_valid(e->a, si_sym, sv_sym, u_allowed, uses_sh);
    case E_CAST:
        return am_out_rhs_valid(e->a, si_sym, sv_sym, u_allowed, uses_sh);
    case E_BINOP:
        return am_out_rhs_valid(e->a, si_sym, sv_sym, u_allowed, uses_sh) &&
               am_out_rhs_valid(e->b, si_sym, sv_sym, u_allowed, uses_sh);
    case E_TERNARY:
        return am_out_rhs_valid(e->a, si_sym, sv_sym, u_allowed, uses_sh) &&
               am_out_rhs_valid(e->b, si_sym, sv_sym, u_allowed, uses_sh) &&
               am_out_rhs_valid(e->c, si_sym, sv_sym, u_allowed, uses_sh);
    default:
        return 0;
    }
}

static void am_emit_out_rhs(rvctx *c, const kfe_expr *e, int si_sym, int sv_sym)
{
    if (!e || c->out->failed) return;
    if (am_is_sh_elem0(e, si_sym)) { sb_printf(c->out, "_res_bi"); return; }
    if (am_is_sh_elem0(e, sv_sym)) { sb_printf(c->out, "_bv"); return; }
    switch (e->kind) {
    case E_BINOP:
        sb_printf(c->out, "("); am_emit_out_rhs(c, e->a, si_sym, sv_sym);
        sb_printf(c->out, " %s ", rv_op_str(e->op)); am_emit_out_rhs(c, e->b, si_sym, sv_sym);
        sb_printf(c->out, ")");
        return;
    case E_UNOP: {
        const char *uo = (e->op == OP_NEG) ? "-" : (e->op == OP_LNOT) ? "!" : "~";
        sb_printf(c->out, "(%s(", uo); am_emit_out_rhs(c, e->a, si_sym, sv_sym);
        sb_printf(c->out, "))");
        return;
    }
    case E_CAST: {
        char ty[80];
        if (rv_emit_type_c(c, &e->type, ty, sizeof(ty)) != 0) return;
        sb_printf(c->out, "((%s)(", ty); am_emit_out_rhs(c, e->a, si_sym, sv_sym); sb_printf(c->out, "))");
        return;
    }
    case E_TERNARY:
        sb_printf(c->out, "(("); am_emit_out_rhs(c, e->a, si_sym, sv_sym);
        sb_printf(c->out, ") ? ("); am_emit_out_rhs(c, e->b, si_sym, sv_sym);
        sb_printf(c->out, ") : ("); am_emit_out_rhs(c, e->c, si_sym, sv_sym);
        sb_printf(c->out, "))");
        return;
    default:
        rv_emit_expr(c, e);
        return;
    }
}

static int am_match_scalar_scan_for(const kfe_stmt *st, int tid_sym, int bv_sym, int bi_sym,
                                    int *x_sym, const kfe_expr **n_lim, int *is_min_out,
                                    const kfe_expr **base_expr_out)
{
    const kfe_stmt *sb, *th, *ci = NULL;
    const kfe_expr *ve, *bve, *ie, *bie;
    int i_sym, is_min = 0, v_sym = -1, xs = -1;
    if (!st || st->kind != S_FOR || !st->sinit || st->sinit->kind != S_DECL ||
        st->sinit->is_array || !st->sinit->init)
        return 0;
    i_sym = st->sinit->sym;
    *base_expr_out = NULL;
    if (am_is_tid_expr(st->sinit->init, tid_sym)) {
        *base_expr_out = NULL;
    } else if (st->sinit->init->kind == E_BINOP && st->sinit->init->op == OP_ADD) {
        if (am_is_tid_expr(st->sinit->init->b, tid_sym))
            *base_expr_out = st->sinit->init->a;
        else if (am_is_tid_expr(st->sinit->init->a, tid_sym))
            *base_expr_out = st->sinit->init->b;
        else
            return 0;
    } else {
        return 0;
    }
    if (!st->scond || st->scond->kind != E_BINOP || st->scond->op != OP_LT ||
        !rv_is_var_sym(st->scond->a, i_sym) || !st->scond->b)
        return 0;
    if (!st->sinc || st->sinc->kind != E_ASSIGN || st->sinc->op != OP_ADD_ASG ||
        !rv_is_var_sym(st->sinc->a, i_sym) || !rv_is_cvar_x(st->sinc->b, KFE_CVAR_BLOCK_DIM))
        return 0;
    sb = st->sbody;
    /* Support BOTH:
     *  (A) 2-stmt: float v = x[i]; if (v >/< bv ...) { bv = v; bi = i; }
     *  (B) 1-stmt: if (x[i] >/< bv ...) { bv = x[i]; bi = i; } */
    if (sb && sb->kind == S_BLOCK && sb->nbody == 2) {
        const kfe_stmt *vd = sb->body[0];
        ci = sb->body[1];
        if (vd->kind != S_DECL || vd->type.base != KFE_FLOAT || vd->type.vec != 1 || !vd->init ||
            vd->init->kind != E_INDEX || !vd->init->a || vd->init->a->kind != E_VAR ||
            vd->init->a->is_global || vd->init->a->cuda_builtin != KFE_CVAR_NONE ||
            !rv_is_var_sym(vd->init->b, i_sym))
            return 0;
        v_sym = vd->sym;
        xs = vd->init->a->sym;
    } else {
        ci = sb;
        while (ci && ci->kind == S_BLOCK && ci->nbody == 1) ci = ci->body[0];
    }
    if (!ci || ci->kind != S_IF || ci->elseb ||
        !am_is_extrema_cond(ci->cond, &is_min, &ve, &bve, &ie, &bie))
        return 0;
    if (v_sym >= 0) {
        if (!rv_is_var_sym(ve, v_sym)) return 0;
    } else {
        if (!ve || ve->kind != E_INDEX || !ve->a || ve->a->kind != E_VAR ||
            ve->a->is_global || ve->a->cuda_builtin != KFE_CVAR_NONE ||
            !rv_is_var_sym(ve->b, i_sym))
            return 0;
        xs = ve->a->sym;
    }
    if (!rv_is_var_sym(bve, bv_sym)) return 0;
    if (ie && (!rv_is_var_sym(ie, i_sym) || !rv_is_var_sym(bie, bi_sym))) return 0;
    th = ci->thenb;
    if (!th || th->kind != S_BLOCK || th->nbody != 2) return 0;
    if (th->body[0]->kind != S_EXPR || !th->body[0]->expr || th->body[0]->expr->kind != E_ASSIGN ||
        th->body[0]->expr->op != OP_ASSIGN || !rv_is_var_sym(th->body[0]->expr->a, bv_sym))
        return 0;
    if (v_sym >= 0) {
        if (!rv_is_var_sym(th->body[0]->expr->b, v_sym)) return 0;
    } else {
        if (!rv_expr_same_simple(th->body[0]->expr->b, ve)) return 0;
    }
    if (th->body[1]->kind != S_EXPR || !th->body[1]->expr || th->body[1]->expr->kind != E_ASSIGN ||
        th->body[1]->expr->op != OP_ASSIGN || !rv_is_var_sym(th->body[1]->expr->a, bi_sym) ||
        !rv_is_var_sym(th->body[1]->expr->b, i_sym))
        return 0;
    *x_sym = xs;
    *n_lim = st->scond->b;
    *is_min_out = is_min;
    return 1;
}

int rv_try_emit_block_argmax_red(kfe_program *prog, kfe_function *fn,
                                 const rv_fn_facts *facts, const scan_res *sr,
                                 sbuf *out, struct rvk_kernel_record *rec,
                                 rv_trace_buf *tb)
{
    const kfe_stmt *b = fn->body;
    const kfe_stmt *pre_u[16];
    int n_pre_u = 0;
    uint8_t u_allowed[KFE_MAX_SYMS];
    int sv_sym = -1, si_sym = -1, tid_sym = -1, bv_sym = -1, bi_sym = -1;
    int x_sym = -1, is_min = 0, bv_is_min = -1, bi_init_val = 0x7fffffff, has_bv_init = 0;
    double bv_init_val = 0.0;
    int f4_ptr_sym = -1, f4_src_sym = -1, f4_is_min = -1, saw_f4_scan = 0;
    const kfe_expr *f4_n4_expr = NULL, *base_expr = NULL;
    const kfe_expr *n_lim = NULL, *out_lhs = NULL, *out_rhs = NULL;
    int saw_scan = 0, saw_sh_store = 0, saw_tree = 0, saw_out = 0;
    int i;

    if (!sr->has_barrier || !sr->has_shared || sr->has_shuffle || sr->has_atomic) return 0;
    if (!b || b->kind != S_BLOCK || b->nbody < 8 || rv_is_cvar_yz_stmt(b)) return 0;
    if (fn->nparams < 2) return 0;

    memset(u_allowed, 0, sizeof(u_allowed));
    for (i = 0; i < fn->nparams && i < KFE_MAX_SYMS; i++) u_allowed[i] = 1;

    /* Scan top-level statements for general single-block argmax/argmin reduction */
    for (i = 0; i < b->nbody; i++) {
        const kfe_stmt *s = b->body[i];
        if ((s->kind == S_EXPR && !s->expr) || (s->kind == S_BLOCK && s->nbody == 0)) continue;
        if (s->kind == S_DECL) {
            if (s->type.as == KFE_AS_LOCAL && s->is_array) {
                if (s->type.base == KFE_FLOAT && sv_sym < 0) sv_sym = s->sym;
                else if (s->type.base == KFE_INT && si_sym < 0) si_sym = s->sym;
                else return 0;
            } else if (tid_sym < 0 && !s->is_array && s->init &&
                       ((facts && s->sym >= 0 && s->sym < KFE_MAX_SYMS &&
                         facts->tid_role[s->sym] == RV_TID_TX && !facts->is_mutated[s->sym]) ||
                        rv_is_cvar_x(s->init, KFE_CVAR_THREAD_IDX))) {
                if (facts && s->sym >= 0 && s->sym < KFE_MAX_SYMS && facts->is_mutated[s->sym])
                    return 0;
                tid_sym = s->sym;
            } else if (bv_sym < 0 && !s->is_array && !s->type.pointer &&
                       s->type.base == KFE_FLOAT && s->init &&
                       ((s->init->kind == E_UNOP && s->init->op == OP_NEG &&
                         s->init->a && s->init->a->kind == E_CONST_FLOAT && s->init->a->ld > 1e30) ||
                        (s->init->kind == E_CONST_FLOAT && (s->init->ld < -1e30 || s->init->ld > 1e30)))) {
                bv_sym = s->sym;
                bv_is_min = (s->init->kind == E_CONST_FLOAT && s->init->ld > 1e30) ? 1 : 0;
                bv_init_val = (s->init->kind == E_UNOP && s->init->op == OP_NEG)
                              ? -s->init->a->ld : s->init->ld;
                has_bv_init = 1;
            } else if (bi_sym < 0 && !s->is_array && !s->type.pointer &&
                       s->type.base == KFE_INT && s->init &&
                       ((s->init->kind == E_CONST_INT && (s->init->li == 0x7fffffff || s->init->li == 0)) ||
                        (s->init->kind == E_UNOP && s->init->op == OP_NEG &&
                         s->init->a && s->init->a->kind == E_CONST_INT && s->init->a->li == 1))) {
                bi_sym = s->sym;
                bi_init_val = (s->init->kind == E_CONST_INT) ? (int)s->init->li : -1;
            } else if (!s->is_array && s->init && rv_expr_only_syms(s->init, u_allowed)) {
                if (s->type.pointer && s->type.vec != 1) {
                    /* Uniform float4 / struct4 pointer alias cast: const f4 *x4 = (const f4 *)x; */
                    const kfe_expr *in = s->init;
                    if (in->kind == E_CAST) in = in->a;
                    if (f4_ptr_sym < 0 && in && in->kind == E_VAR && !in->is_global &&
                        in->cuda_builtin == KFE_CVAR_NONE && in->sym >= 0 && in->sym < KFE_MAX_SYMS &&
                        u_allowed[in->sym] && fn->syms[in->sym].type.pointer &&
                        fn->syms[in->sym].type.base == KFE_FLOAT) {
                        f4_ptr_sym = s->sym;
                        f4_src_sym = in->sym;
                    } else {
                        return 0;
                    }
                } else if (n_pre_u < 16 &&
                           (!facts || s->sym < 0 || s->sym >= KFE_MAX_SYMS || !facts->is_mutated[s->sym])) {
                    pre_u[n_pre_u++] = s;
                    if (s->sym >= 0 && s->sym < KFE_MAX_SYMS) u_allowed[s->sym] = 1;
                } else {
                    return 0;
                }
            } else {
                /* Never silently drop non-uniform or unrecognized declarations */
                return 0;
            }
        } else if (s->kind == S_FOR) {
            if (!saw_scan && bv_sym >= 0 && bi_sym >= 0) {
                int xs = -1, im = 0;
                const kfe_expr *nl = NULL, *be = NULL;
                if (am_match_scalar_scan_for(s, tid_sym, bv_sym, bi_sym, &xs, &nl, &im, &be)) {
                    x_sym = xs; n_lim = nl; is_min = im; base_expr = be; saw_scan = 1;
                    continue;
                }
                /* Strictly verify any preceding float4 vectorized scan loop */
                if (!saw_f4_scan &&
                    am_match_f4_scan_for(s, tid_sym, bv_sym, bi_sym, f4_ptr_sym, u_allowed,
                                         &f4_n4_expr, &f4_is_min)) {
                    saw_f4_scan = 1;
                    continue;
                }
                return 0;
            } else if (saw_sh_store && !saw_tree &&
                       s->sinit && s->sinit->kind == S_DECL &&
                       s->sinit->init && s->sinit->init->kind == E_BINOP &&
                       (s->sinit->init->op == OP_SHR || s->sinit->init->op == OP_DIV) &&
                       rv_is_cvar_x(s->sinit->init->a, KFE_CVAR_BLOCK_DIM) &&
                       s->sinc && s->sinc->kind == E_ASSIGN &&
                       (s->sinc->op == OP_SHR_ASG || s->sinc->op == OP_DIV_ASG)) {
                /* Verify tree reduction updates sv/si with matching extrema op and __syncthreads() */
                if (!s->sbody || s->sbody->kind != S_BLOCK || s->sbody->nbody != 2) return 0;
                const kfe_stmt *rif = s->sbody->body[0], *rbar = s->sbody->body[1];
                if (rif->kind != S_IF || rif->elseb || !rif->thenb || rif->thenb->kind != S_BLOCK)
                    return 0;
                if (rbar->kind != S_EXPR || !rbar->expr || rbar->expr->kind != E_CALL ||
                    !rbar->expr->is_builtin || rbar->expr->builtin_id != BI_BARRIER)
                    return 0;
                int has_fm = 0, j;
                for (j = 0; j < rif->thenb->nbody; j++) {
                    const kfe_stmt *rs = rif->thenb->body[j];
                    const kfe_expr *ve, *bve, *ie, *bie;
                    int tim = 0;
                    if (rs->kind == S_IF && am_is_extrema_cond(rs->cond, &tim, &ve, &bve, &ie, &bie) &&
                        tim == is_min)
                        has_fm = 1;
                }
                if (!has_fm) return 0;
                saw_tree = 1;
            } else {
                return 0;
            }
        } else if (s->kind == S_EXPR && s->expr) {
            if (s->expr->kind == E_ASSIGN && s->expr->op == OP_ASSIGN &&
                s->expr->a && s->expr->a->kind == E_INDEX && s->expr->a->a &&
                s->expr->a->a->kind == E_VAR &&
                (s->expr->a->a->sym == sv_sym || s->expr->a->a->sym == si_sym) &&
                am_is_tid_expr(s->expr->a->b, tid_sym)) {
                saw_sh_store++;
            } else if (s->expr->kind == E_CALL && s->expr->is_builtin &&
                       s->expr->builtin_id == BI_BARRIER) {
                continue;
            } else {
                return 0;
            }
        } else if (s->kind == S_IF && saw_tree && !saw_out && !s->elseb &&
                   s->cond && s->cond->kind == E_BINOP && s->cond->op == OP_EQ &&
                   ((am_is_tid_expr(s->cond->a, tid_sym) && s->cond->b &&
                     s->cond->b->kind == E_CONST_INT && s->cond->b->li == 0) ||
                    (am_is_tid_expr(s->cond->b, tid_sym) && s->cond->a &&
                     s->cond->a->kind == E_CONST_INT && s->cond->a->li == 0))) {
            const kfe_stmt *os = s->thenb;
            while (os && os->kind == S_BLOCK && os->nbody == 1) os = os->body[0];
            if (!os || os->kind != S_EXPR || !os->expr || os->expr->kind != E_ASSIGN ||
                os->expr->op != OP_ASSIGN || !os->expr->a || !os->expr->b)
                return 0;
            /* Support BOTH *out = RHS AND out[idx] = RHS (any uniform int* lvalue, verified RHS) */
            const kfe_expr *lhs = os->expr->a;
            int lhs_ok = 0;
            if (lhs->kind == E_UNOP && lhs->op == OP_DEREF && lhs->a &&
                rv_expr_only_syms(lhs->a, u_allowed) &&
                lhs->a->type.pointer && lhs->a->type.base == KFE_INT) {
                lhs_ok = 1;
            } else if (lhs->kind == E_INDEX && lhs->a && lhs->b &&
                       rv_expr_only_syms(lhs->a, u_allowed) && rv_expr_only_syms(lhs->b, u_allowed) &&
                       lhs->a->type.pointer && lhs->a->type.base == KFE_INT) {
                lhs_ok = 1;
            }
            int uses_sh = 0;
            if (!lhs_ok || !am_out_rhs_valid(os->expr->b, si_sym, sv_sym, u_allowed, &uses_sh) || !uses_sh)
                return 0;
            out_lhs = lhs;
            out_rhs = os->expr->b;
            saw_out = 1;
        } else {
            return 0;
        }
    }
    if (sv_sym < 0 || si_sym < 0 || !saw_scan || saw_sh_store < 2 || !saw_tree || !saw_out)
        return 0;
    if (bv_is_min >= 0 && bv_is_min != is_min)
        return 0;
    if (x_sym < 0 || x_sym >= KFE_MAX_SYMS || !u_allowed[x_sym] || !out_lhs || !out_rhs)
        return 0;
    if (!fn->syms[x_sym].type.pointer || fn->syms[x_sym].type.base != KFE_FLOAT)
        return 0;
    if (!rv_expr_only_syms(n_lim, u_allowed))
        return 0;

    /* Validate start offset (S2):
     *   - With preceding float4 scan: prove [0, 4*n4) ++ [base_expr, n) partitions [0, n) exactly.
     *   - Without float4 scan: if base_expr is given, preserve exact [base_expr, n) range! */
    const kfe_expr *scan_start_expr = NULL;
    if (saw_f4_scan) {
        if (f4_src_sym != x_sym || f4_is_min != is_min || !base_expr || !f4_n4_expr)
            return 0;
        if (!am_is_mul4_of(base_expr, f4_n4_expr))
            return 0;
        const kfe_expr *n4_def = f4_n4_expr;
        if (n4_def->kind == E_VAR && !n4_def->is_global && n4_def->cuda_builtin == KFE_CVAR_NONE) {
            for (i = 0; i < n_pre_u; i++) {
                if (pre_u[i]->sym == n4_def->sym && pre_u[i]->init) {
                    n4_def = pre_u[i]->init;
                    break;
                }
            }
        }
        if (!am_is_div4_of(n4_def, n_lim))
            return 0;
        scan_start_expr = NULL; /* proven contiguous [0, n) */
    } else if (base_expr) {
        if (!rv_expr_only_syms(base_expr, u_allowed))
            return 0;
        scan_start_expr = base_expr; /* scan exact [base_expr, n) */
    }

    /* Emit parameterized RVV argmax/argmin with 2-phase multi-core split-reduction! */
    if (rv_init_kernel_record(fn, rec, 0, RVK_FLAG_SPLIT_RED, NULL, 0) != 0)
        return 0;

    sbuf kbuf;
    rvctx c;
    memset(&kbuf, 0, sizeof(kbuf));
    memset(&c, 0, sizeof(c));
    c.prog = prog; c.fn = fn; c.out = &kbuf; c.in_kernel = 1;

    rv_emit_entry_open(&kbuf, fn->name, 1);
    sb_printf(&kbuf,
        "    (void)_pb; (void)_dim; (void)_bx; (void)_by; (void)_bz; (void)_smem; (void)_rt;\n");

    if (rv_emit_param_unpack(&c, fn, rec, "s", 1, 0, NULL, 0) != 0) {
        free(kbuf.buf); return 0;
    }

    for (i = 0; i < n_pre_u; i++)
        rv_emit_stmt(&c, pre_u[i], 1);

    const rv_target_desc *tgt = rv_cur_target();
    const char *lm = tgt->argmax_lmul ? tgt->argmax_lmul : "m2";
    if (strcmp(lm, "m1") != 0 && strcmp(lm, "m2") != 0 &&
        strcmp(lm, "m4") != 0 && strcmp(lm, "m8") != 0)
        lm = "m2";
    uint32_t cl = tgt->cacheline_bytes ? tgt->cacheline_bytes : 64u;
    double bv_fallback = has_bv_init ? bv_init_val : (is_min ? INFINITY : -INFINITY);

    sb_printf(&kbuf, "    int32_t _n = (int32_t)("); rv_emit_expr(&c, n_lim); sb_printf(&kbuf, ");\n");
    if (scan_start_expr) {
        sb_printf(&kbuf, "    int32_t _base = (int32_t)("); rv_emit_expr(&c, scan_start_expr); sb_printf(&kbuf, ");\n");
    } else {
        sb_printf(&kbuf, "    int32_t _base = 0;\n");
    }
    sb_printf(&kbuf,
        "    if (_dim->grid[2] == 0x80000002u) {\n"
        "        float _bv; int32_t _res_bi;\n"
        "        kfe_am_merge_phase2(_smem, _dim->grid[0], %uu, %d, ",
        cl, is_min);
    rv_emit_float_lit(&kbuf, bv_fallback, 0);
    sb_printf(&kbuf,
        ", %d, &_bv, &_res_bi);\n"
        "        (void)_res_bi; (void)_bv;\n"
        "        ",
        bi_init_val);
    rv_emit_expr(&c, out_lhs);
    sb_printf(&kbuf, " = ");
    am_emit_out_rhs(&c, out_rhs, si_sym, sv_sym);
    sb_printf(&kbuf,
        ";\n"
        "        return;\n"
        "    }\n"
        "    int32_t _len = (_n > _base) ? (_n - _base) : 0;\n"
        "    int32_t _s0 = _base, _s1 = _base + _len;\n"
        "    if (_dim->grid[2] == 0x80000001u) {\n"
        "        uint32_t _gx = _dim->grid[0];\n"
        "        _s0 = (_len > 0 && _gx > 0u) ? (_base + (int32_t)(((uint64_t)(uint32_t)_len * _bx) / _gx)) : _base;\n"
        "        _s1 = (_len > 0 && _gx > 0u) ? (_base + (int32_t)(((uint64_t)(uint32_t)_len * (_bx + 1u)) / _gx)) : _base;\n"
        "    }\n"
        "    float _bv; int32_t _bi;\n"
        "    kfe_rvv_extrema_scan_%s(s%d, _s0, _s1, %d, &_bv, &_bi);\n"
        "    if (_dim->grid[2] == 0x80000001u) {\n"
        "        kfe_am_slot_t *_sl = (kfe_am_slot_t *)((uint8_t *)_smem + (size_t)_bx * %uu);\n"
        "        _sl->v = _bv; _sl->i = _bi;\n"
        "    } else {\n"
        "        int32_t _res_bi = (_bi == 0x7fffffff) ? (%d) : _bi;\n"
        "        if (_bi == 0x7fffffff) _bv = ",
        lm, x_sym, is_min, cl, bi_init_val);
    rv_emit_float_lit(&kbuf, bv_fallback, 0);
    sb_printf(&kbuf, ";\n        (void)_res_bi; (void)_bv;\n        ");
    rv_emit_expr(&c, out_lhs);
    sb_printf(&kbuf, " = ");
    am_emit_out_rhs(&c, out_rhs, si_sym, sv_sym);
    sb_printf(&kbuf,
        ";\n"
        "    }\n"
        "}\n\n");

    if (kbuf.failed) { free(kbuf.buf); RV_REJECT(tb, "block_argmax_red", "codegen error"); return 0; }
    sb_printf(out, "%s", kbuf.buf);
    free(kbuf.buf);
    rv_trace_commit(fn->name, tb, "block_argmax_red (%s, lmul=%s, split_red)", is_min ? "argmin" : "argmax", lm);
    return 1;
}
