/*
 * rv_pass_spmd.c - Whole-block SPMD wave-split + Compact SoA (M3),
 *                  AST float4 stride-loop linearizer (M4), and M0 row-chunk pass.
 *
 * SPDX-License-Identifier: MIT
 */
#include "rv_c_internal.h"
#include "../kfe/kfe_builtins.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- M3: Whole-Block SPMD Wave-Split + SoA + Stride-Loop Interchange ---- */

static int is_cvar_field(const kfe_expr *e, int cvar, char fld)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return is_cvar_field(e->a, cvar, fld);
    if (e->kind != E_SWIZZLE || e->nswiz != 1) return 0;
    if (!e->a || e->a->kind != E_VAR || e->a->cuda_builtin != cvar) return 0;
    return rv_swiz_field(e->swizzle[0]) == fld;
}

static int is_tid_expr(const sm_scope *sc, const kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return is_tid_expr(sc, e->a);
    if (rv_is_cvar_x(e, KFE_CVAR_THREAD_IDX)) return 1;
    if (e->kind == E_VAR && !e->is_global && e->cuda_builtin == KFE_CVAR_NONE &&
        e->sym >= 0 && e->sym < KFE_MAX_SYMS && sc->sym_is_tid[e->sym])
        return 1;
    return 0;
}

static int is_gdimx_bdimx_mul(const kfe_expr *e)
{
    if (!e || e->kind != E_BINOP || e->op != OP_MUL) return 0;
    return (rv_is_cvar_x(e->a, KFE_CVAR_GRID_DIM) && rv_is_cvar_x(e->b, KFE_CVAR_BLOCK_DIM)) ||
           (rv_is_cvar_x(e->b, KFE_CVAR_GRID_DIM) && rv_is_cvar_x(e->a, KFE_CVAR_BLOCK_DIM));
}

static int is_gid_expr(const sm_scope *sc, const kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return is_gid_expr(sc, e->a);
    if (e->kind == E_VAR && !e->is_global && e->cuda_builtin == KFE_CVAR_NONE &&
        e->sym >= 0 && e->sym < KFE_MAX_SYMS && sc->sym_is_gid[e->sym])
        return 1;
    if (e->kind == E_BINOP && e->op == OP_ADD) {
        if (rv_is_bx_bdimx_mul(e->a) && is_tid_expr(sc, e->b)) return 1;
        if (rv_is_bx_bdimx_mul(e->b) && is_tid_expr(sc, e->a)) return 1;
    }
    return 0;
}

static int is_gstride_expr(const sm_scope *sc, const kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return is_gstride_expr(sc, e->a);
    if (is_gdimx_bdimx_mul(e)) return 1;
    if (e->kind == E_VAR && !e->is_global && e->cuda_builtin == KFE_CVAR_NONE &&
        e->sym >= 0 && e->sym < KFE_MAX_SYMS && sc->sym_is_gstride[e->sym])
        return 1;
    return 0;
}

static int is_lane_init_expr(const sm_scope *sc, const kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return is_lane_init_expr(sc, e->a);
    if (e->kind == E_BINOP && e->op == OP_BAND &&
        is_tid_expr(sc, e->a) && e->b && e->b->kind == E_CONST_INT && e->b->li == 31)
        return 1;
    if (e->kind == E_BINOP && e->op == OP_MOD &&
        is_tid_expr(sc, e->a) && e->b && e->b->kind == E_CONST_INT && e->b->li == 32)
        return 1;
    return 0;
}

static int is_glane_init_expr(const sm_scope *sc, const kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return is_glane_init_expr(sc, e->a);
    if (e->kind == E_BINOP && e->op == OP_BAND &&
        is_gid_expr(sc, e->a) && e->b && e->b->kind == E_CONST_INT && e->b->li == 31)
        return 1;
    if (e->kind == E_BINOP && e->op == OP_MOD &&
        is_gid_expr(sc, e->a) && e->b && e->b->kind == E_CONST_INT && e->b->li == 32)
        return 1;
    return 0;
}

static int is_gwarp_init_expr(const sm_scope *sc, const kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return is_gwarp_init_expr(sc, e->a);
    if (e->kind == E_BINOP && e->op == OP_SHR &&
        is_gid_expr(sc, e->a) && e->b && e->b->kind == E_CONST_INT && e->b->li == 5)
        return 1;
    if (e->kind == E_BINOP && e->op == OP_DIV &&
        is_gid_expr(sc, e->a) && e->b && e->b->kind == E_CONST_INT && e->b->li == 32)
        return 1;
    return 0;
}

static int is_lane_eq_zero(const sm_scope *sc, const kfe_expr *e)
{
    if (!e || e->kind != E_BINOP || e->op != OP_EQ) return 0;
    if (e->b && e->b->kind == E_CONST_INT && e->b->li == 0) {
        if (e->a && e->a->kind == E_VAR && !e->a->is_global &&
            e->a->cuda_builtin == KFE_CVAR_NONE &&
            e->a->sym >= 0 && e->a->sym < KFE_MAX_SYMS &&
            (sc->sym_is_lane[e->a->sym] || sc->sym_is_glane[e->a->sym]))
            return 1;
        if (is_lane_init_expr(sc, e->a) || is_glane_init_expr(sc, e->a)) return 1;
    }
    return 0;
}

static int is_wid_init_expr(const sm_scope *sc, const kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return is_wid_init_expr(sc, e->a);
    if (e->kind == E_BINOP && e->op == OP_SHR &&
        is_tid_expr(sc, e->a) && e->b && e->b->kind == E_CONST_INT && e->b->li == 5)
        return 1;
    if (e->kind == E_BINOP && e->op == OP_DIV &&
        is_tid_expr(sc, e->a) && e->b && e->b->kind == E_CONST_INT && e->b->li == 32)
        return 1;
    return 0;
}

static int is_wid_eq_zero(const sm_scope *sc, const kfe_expr *e)
{
    if (!e || e->kind != E_BINOP || e->op != OP_EQ) return 0;
    if (e->b && e->b->kind == E_CONST_INT && e->b->li == 0) {
        if (e->a && e->a->kind == E_VAR && !e->a->is_global &&
            e->a->cuda_builtin == KFE_CVAR_NONE &&
            e->a->sym >= 0 && e->a->sym < KFE_MAX_SYMS && sc->sym_is_wid[e->a->sym])
            return 1;
        if (is_wid_init_expr(sc, e->a)) return 1;
    }
    return 0;
}

static int spmd_expr_is_varying(const sm_state *sm, int cid, const kfe_expr *e)
{
    const sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!e) return 0;
    switch (e->kind) {
    case E_CONST_INT:
    case E_CONST_FLOAT:
        return 0;
    case E_VAR:
        if (e->cuda_builtin == KFE_CVAR_THREAD_IDX) return 1;
        if (e->cuda_builtin != KFE_CVAR_NONE) return 0;
        if (e->is_global) return 0;
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            if (sc->sym_is_shared[e->sym]) return 0;
            return sc->sym_varying[e->sym];
        }
        return 1;
    case E_CALL: {
        const sm_hoist_ent *he = rv_sm_find_hoist(sm, cid, e);
        if (he) {
            if (he->is_call) return sm->scopes[he->target_id].ret_varying;
            return 1;
        }
        if (e->is_builtin && (rv_is_warp_collective_builtin(e->builtin_id) ||
                              e->builtin_id == BI_ACTIVEMASK ||
                              rv_is_atomic_builtin(e->builtin_id)))
            return 1;
        for (i = 0; i < e->nargs; i++)
            if (spmd_expr_is_varying(sm, cid, e->args[i])) return 1;
        return 0;
    }
    default:
        if (spmd_expr_is_varying(sm, cid, e->a)) return 1;
        if (spmd_expr_is_varying(sm, cid, e->b)) return 1;
        if (spmd_expr_is_varying(sm, cid, e->c)) return 1;
        for (i = 0; i < e->nargs; i++)
            if (spmd_expr_is_varying(sm, cid, e->args[i])) return 1;
        for (i = 0; i < e->ninit; i++)
            if (spmd_expr_is_varying(sm, cid, e->init[i])) return 1;
        return 0;
    }
}

static void spmd_mark_expr_assigns(sm_state *sm, int cid, const kfe_expr *e, int in_vctrl)
{
    sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!e) return;
    if (e->kind == E_UNOP && e->op == OP_ADDR && e->a && e->a->kind == E_VAR &&
        !e->a->is_global && e->a->cuda_builtin == KFE_CVAR_NONE &&
        e->a->sym >= 0 && e->a->sym < KFE_MAX_SYMS && !sc->sym_is_shared[e->a->sym]) {
        sc->sym_varying[e->a->sym] = 1;
    }
    if ((e->kind == E_ASSIGN || e->kind == E_POSTOP ||
         (e->kind == E_UNOP && (e->op == OP_PRE_INC || e->op == OP_PRE_DEC))) &&
        e->a && e->a->kind == E_VAR && !e->a->is_global &&
        e->a->cuda_builtin == KFE_CVAR_NONE &&
        e->a->sym >= 0 && e->a->sym < KFE_MAX_SYMS && !sc->sym_is_shared[e->a->sym]) {
        if (in_vctrl || spmd_expr_is_varying(sm, cid, e->b))
            sc->sym_varying[e->a->sym] = 1;
    }
    spmd_mark_expr_assigns(sm, cid, e->a, in_vctrl);
    spmd_mark_expr_assigns(sm, cid, e->b, in_vctrl);
    spmd_mark_expr_assigns(sm, cid, e->c, in_vctrl);
    for (i = 0; i < e->nargs; i++) spmd_mark_expr_assigns(sm, cid, e->args[i], in_vctrl);
    for (i = 0; i < e->ninit; i++) spmd_mark_expr_assigns(sm, cid, e->init[i], in_vctrl);
}

static void spmd_mark_stmt_varying(sm_state *sm, int cid, const kfe_stmt *st, int in_vctrl)
{
    sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!st) return;
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            spmd_mark_stmt_varying(sm, cid, st->body[i], in_vctrl);
        break;
    case S_DECL:
        if (st->sym >= 0 && st->sym < KFE_MAX_SYMS && !sc->sym_is_shared[st->sym]) {
            if (st->is_array) {
                sc->sym_varying[st->sym] = 1;
            } else {
                if (st->init) {
                    spmd_mark_expr_assigns(sm, cid, st->init, in_vctrl);
                    if (is_tid_expr(sc, st->init))        sc->sym_is_tid[st->sym] = 1;
                    if (is_cvar_field(st->init, KFE_CVAR_THREAD_IDX, 'y')) sc->sym_is_ty[st->sym] = 1;
                    if (is_cvar_field(st->init, KFE_CVAR_THREAD_IDX, 'z')) sc->sym_is_tz[st->sym] = 1;
                    if (is_lane_init_expr(sc, st->init))  sc->sym_is_lane[st->sym] = 1;
                    if (is_glane_init_expr(sc, st->init)) sc->sym_is_glane[st->sym] = 1;
                    if (is_wid_init_expr(sc, st->init))   sc->sym_is_wid[st->sym] = 1;
                    if (is_gwarp_init_expr(sc, st->init)) sc->sym_is_gwarp[st->sym] = 1;
                    if (is_gid_expr(sc, st->init))        sc->sym_is_gid[st->sym] = 1;
                    if (is_gstride_expr(sc, st->init))    sc->sym_is_gstride[st->sym] = 1;
                    if (st->init->kind == E_BINOP && st->init->op == OP_DIV &&
                        is_tid_expr(sc, st->init->a) && st->init->b &&
                        !spmd_expr_is_varying(sm, cid, st->init->b))
                        sc->sym_div_d[st->sym] = st->init->b;
                    if (st->init->kind == E_BINOP && st->init->op == OP_MOD &&
                        is_tid_expr(sc, st->init->a) && st->init->b &&
                        !spmd_expr_is_varying(sm, cid, st->init->b))
                        sc->sym_mod_d[st->sym] = st->init->b;
                }
                if (in_vctrl || (st->init && spmd_expr_is_varying(sm, cid, st->init)))
                    sc->sym_varying[st->sym] = 1;
            }
        }
        break;
    case S_EXPR:
        spmd_mark_expr_assigns(sm, cid, st->expr, in_vctrl);
        break;
    case S_IF: {
        int vc = in_vctrl || spmd_expr_is_varying(sm, cid, st->cond);
        spmd_mark_expr_assigns(sm, cid, st->cond, in_vctrl);
        spmd_mark_stmt_varying(sm, cid, st->thenb, vc);
        spmd_mark_stmt_varying(sm, cid, st->elseb, vc);
        break;
    }
    case S_WHILE:
    case S_DOWHILE: {
        int vc = in_vctrl || spmd_expr_is_varying(sm, cid, st->cond);
        spmd_mark_expr_assigns(sm, cid, st->cond, vc);
        spmd_mark_stmt_varying(sm, cid, st->thenb, vc);
        break;
    }
    case S_FOR: {
        spmd_mark_stmt_varying(sm, cid, st->sinit, in_vctrl);
        int vc = in_vctrl || spmd_expr_is_varying(sm, cid, st->scond) ||
                 spmd_expr_is_varying(sm, cid, st->sinc);
        spmd_mark_expr_assigns(sm, cid, st->scond, vc);
        spmd_mark_expr_assigns(sm, cid, st->sinc, vc);
        spmd_mark_stmt_varying(sm, cid, st->sbody, vc);
        break;
    }
    case S_RETURN:
        if (st->expr) {
            spmd_mark_expr_assigns(sm, cid, st->expr, in_vctrl);
            if (in_vctrl || spmd_expr_is_varying(sm, cid, st->expr))
                sc->ret_varying = 1;
        }
        break;
    case S_SWITCH: {
        int vc = in_vctrl || spmd_expr_is_varying(sm, cid, st->cond);
        spmd_mark_stmt_varying(sm, cid, st->thenb, vc);
        break;
    }
    default:
        break;
    }
}

static void spmd_analyze_all(sm_state *sm)
{
    int iter, cid, p;
    for (iter = 0; iter < 6; iter++) {
        for (cid = 0; cid < sm->nscopes; cid++) {
            sm_scope *sc = &sm->scopes[cid];
            if (cid > 0 && sc->call_expr) {
                for (p = 0; p < sc->fn->nparams && p < sc->call_expr->nargs; p++) {
                    if (spmd_expr_is_varying(sm, sc->parent_cid, sc->call_expr->args[p]))
                        sc->sym_varying[p] = 1;
                }
            }
            spmd_mark_stmt_varying(sm, cid, sc->fn->body, 0);
        }
    }
}

static int stmt_ends_with_return(const kfe_stmt *st)
{
    if (!st) return 0;
    if (st->kind == S_RETURN) return 1;
    if (st->kind == S_BLOCK && st->nbody > 0)
        return stmt_ends_with_return(st->body[st->nbody - 1]);
    return 0;
}

static int stmt_has_block_barrier(kfe_program *prog, const kfe_stmt *st)
{
    int i;
    if (!st) return 0;
    if (st->kind == S_EXPR && st->expr && st->expr->kind == E_CALL) {
        if (st->expr->is_builtin && st->expr->builtin_id == BI_BARRIER)
            return 1;
        if (!st->expr->is_builtin && st->expr->callee &&
            stmt_has_block_barrier(prog, st->expr->callee->body))
            return 1;
    }
    if (stmt_has_block_barrier(prog, st->thenb) ||
        stmt_has_block_barrier(prog, st->elseb) ||
        stmt_has_block_barrier(prog, st->sbody)) return 1;
    for (i = 0; i < st->nbody; i++)
        if (stmt_has_block_barrier(prog, st->body[i])) return 1;
    return 0;
}

static int expr_has_bare_shfl(const kfe_expr *e)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_CALL && e->is_builtin && rv_is_warp_collective_builtin(e->builtin_id))
        return 1;
    if (expr_has_bare_shfl(e->a) || expr_has_bare_shfl(e->b) || expr_has_bare_shfl(e->c))
        return 1;
    for (i = 0; i < e->nargs; i++) if (expr_has_bare_shfl(e->args[i])) return 1;
    for (i = 0; i < e->ninit; i++) if (expr_has_bare_shfl(e->init[i])) return 1;
    return 0;
}

static int expr_count_hoisted_calls(const sm_state *sm, int cid, const kfe_expr *e)
{
    int i, n = 0;
    if (!e) return 0;
    if (e->kind == E_CALL) {
        const sm_hoist_ent *he = rv_sm_find_hoist(sm, cid, e);
        if (he && he->is_call) n++;
    }
    n += expr_count_hoisted_calls(sm, cid, e->a);
    n += expr_count_hoisted_calls(sm, cid, e->b);
    n += expr_count_hoisted_calls(sm, cid, e->c);
    for (i = 0; i < e->nargs; i++) n += expr_count_hoisted_calls(sm, cid, e->args[i]);
    for (i = 0; i < e->ninit; i++) n += expr_count_hoisted_calls(sm, cid, e->init[i]);
    return n;
}

static int expr_contains_ptr(const kfe_expr *root, const kfe_expr *needle)
{
    int i;
    if (!root) return 0;
    if (root == needle) return 1;
    if (expr_contains_ptr(root->a, needle) || expr_contains_ptr(root->b, needle) ||
        expr_contains_ptr(root->c, needle)) return 1;
    for (i = 0; i < root->nargs; i++)
        if (expr_contains_ptr(root->args[i], needle)) return 1;
    for (i = 0; i < root->ninit; i++)
        if (expr_contains_ptr(root->init[i], needle)) return 1;
    return 0;
}

static int spmd_stmt_ok(kfe_program *prog, const sm_state *sm, int cid,
                        const kfe_stmt *st, int in_vctrl, int allow_w0_yield);

/* Helper: check if two expressions are structurally identical uniform exprs (e.g. both `hd`) */
static int expr_is_warp_uniform(const sm_state *sm, int cid, const kfe_expr *e,
                                const uint8_t *wlocal)
{
    const sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!e) return 1;
    switch (e->kind) {
    case E_CONST_INT: case E_CONST_FLOAT: return 1;
    case E_VAR:
        if (e->cuda_builtin == KFE_CVAR_THREAD_IDX) return 0;
        if (e->cuda_builtin != KFE_CVAR_NONE || e->is_global) return 1;
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            if (sc->sym_is_shared[e->sym]) return 1;
            if (!sc->sym_varying[e->sym]) return 1;
            if (wlocal && wlocal[e->sym]) return 1;
        }
        return 0;
    case E_CALL:
        if (e->is_builtin && (rv_is_warp_collective_builtin(e->builtin_id) ||
                              e->builtin_id == BI_ACTIVEMASK ||
                              rv_is_atomic_builtin(e->builtin_id)))
            return 0;
        if (rv_sm_find_hoist(sm, cid, e)) return 0;
        for (i = 0; i < e->nargs; i++)
            if (!expr_is_warp_uniform(sm, cid, e->args[i], wlocal)) return 0;
        return 1;
    default:
        if (!expr_is_warp_uniform(sm, cid, e->a, wlocal)) return 0;
        if (!expr_is_warp_uniform(sm, cid, e->b, wlocal)) return 0;
        if (!expr_is_warp_uniform(sm, cid, e->c, wlocal)) return 0;
        for (i = 0; i < e->nargs; i++)
            if (!expr_is_warp_uniform(sm, cid, e->args[i], wlocal)) return 0;
        for (i = 0; i < e->ninit; i++)
            if (!expr_is_warp_uniform(sm, cid, e->init[i], wlocal)) return 0;
        return 1;
    }
}

typedef struct {
    int             kind;   /* 0=none, 1=block wid, 2=grid gwarp, 3=general warp-uniform init */
    int             p_sym;
    const kfe_expr *init_expr;
    const kfe_expr *limit;
    const kfe_expr *step;
} warp_stride_match;

static int expr_is_warp_init(const sm_state *sm, int cid, const kfe_expr *e, int *has_wid)
{
    const sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!e) return 1;
    switch (e->kind) {
    case E_CONST_INT: case E_CONST_FLOAT: return 1;
    case E_VAR:
        if (e->cuda_builtin == KFE_CVAR_THREAD_IDX) return 0;
        if (e->cuda_builtin != KFE_CVAR_NONE || e->is_global) return 1;
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            if (sc->sym_is_wid[e->sym] || sc->sym_is_gwarp[e->sym]) {
                *has_wid = 1;
                return 1;
            }
            if (!sc->sym_varying[e->sym] && !sc->sym_is_shared[e->sym])
                return 1;
        }
        return 0;
    case E_CALL:
        return 0;
    default:
        if (!expr_is_warp_init(sm, cid, e->a, has_wid)) return 0;
        if (!expr_is_warp_init(sm, cid, e->b, has_wid)) return 0;
        if (!expr_is_warp_init(sm, cid, e->c, has_wid)) return 0;
        for (i = 0; i < e->nargs; i++)
            if (!expr_is_warp_init(sm, cid, e->args[i], has_wid)) return 0;
        return 1;
    }
}

static warp_stride_match match_warp_stride_for(kfe_program *prog, const sm_state *sm,
                                               int cid, const kfe_stmt *st)
{
    const sm_scope *sc = &sm->scopes[cid];
    warp_stride_match m;
    memset(&m, 0, sizeof(m));
    if (sm->uses_yz || !st || st->kind != S_FOR ||
        !st->sinit || !st->scond || !st->sinc || !st->sbody)
        return m;
    if (st->sinit->kind != S_DECL || st->sinit->is_array || !st->sinit->init)
        return m;
    int ps = st->sinit->sym;
    int k = 0;
    const kfe_expr *in = st->sinit->init;
    if (in->kind == E_CAST) in = in->a;
    if (in && in->kind == E_VAR && !in->is_global && in->cuda_builtin == KFE_CVAR_NONE &&
        in->sym >= 0 && in->sym < KFE_MAX_SYMS) {
        if (sc->sym_is_wid[in->sym]) k = 1;
        else if (sc->sym_is_gwarp[in->sym]) k = 2;
    } else if (is_wid_init_expr(sc, in)) k = 1;
    else if (is_gwarp_init_expr(sc, in)) k = 2;
    else {
        int hw = 0;
        if (expr_is_warp_init(sm, cid, st->sinit->init, &hw) && hw)
            k = 3;
    }
    if (!k) return m;

    if (st->scond->kind != E_BINOP || st->scond->op != OP_LT ||
        !rv_is_var_sym(st->scond->a, ps) || !st->scond->b ||
        spmd_expr_is_varying(sm, cid, st->scond->b))
        return m;
    if (st->sinc->kind != E_ASSIGN || st->sinc->op != OP_ADD_ASG ||
        !rv_is_var_sym(st->sinc->a, ps) || !st->sinc->b ||
        spmd_expr_is_varying(sm, cid, st->sinc->b))
        return m;
    if (stmt_has_block_barrier(prog, st->sbody) ||
        rv_stmt_contains_return(st->sbody) ||
        rv_stmt_modifies_sym_or_exits(st->sbody, ps))
        return m;

    m.kind = k; m.p_sym = ps; m.init_expr = st->sinit->init;
    m.limit = st->scond->b; m.step = st->sinc->b;
    return m;
}

/* Find start index of a yield-free M0 fallback tail in top-level kernel or void callee body
 * (e.g. attention_decode / gqa_body scalar fallback after `if (fast_path) { ... return; }`). */
static int spmd_m0_tail_idx(kfe_program *prog, const sm_state *sm, int cid,
                            const kfe_stmt *st, int in_vctrl)
{
    const sm_scope *sc = &sm->scopes[cid];
    int i, last_yield = -1, need_m0 = 0;
    if (in_vctrl || !st || st->kind != S_BLOCK || st != sc->fn->body)
        return -1;
    if (cid != 0 && (sc->fn->ret.base != KFE_VOID || sc->fn->ret.pointer))
        return -1;
    for (i = 0; i < st->nbody; i++) {
        if (rv_stmt_has_yield(prog, st->body[i]))
            last_yield = i;
    }
    if (last_yield < 0 || last_yield + 1 >= st->nbody)
        return -1;
    for (i = last_yield + 1; i < st->nbody; i++) {
        const kfe_stmt *s = st->body[i];
        if (s && s->kind == S_DECL && s->type.as == KFE_AS_LOCAL)
            return -1;
        if (rv_stmt_contains_return(s) && !spmd_stmt_ok(prog, sm, cid, s, 0, 0))
            need_m0 = 1;
    }
    return need_m0 ? (last_yield + 1) : -1;
}

static int spmd_stmt_ok(kfe_program *prog, const sm_state *sm, int cid,
                        const kfe_stmt *st, int in_vctrl, int allow_w0_yield)
{
    const sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!st) return 1;
    switch (st->kind) {
    case S_BLOCK: {
        int tidx = spmd_m0_tail_idx(prog, sm, cid, st, in_vctrl);
        int lim = (tidx >= 0) ? tidx : st->nbody;
        for (i = 0; i < lim; i++) {
            const kfe_stmt *s = st->body[i];
            if (!spmd_stmt_ok(prog, sm, cid, s, in_vctrl, allow_w0_yield))
                return 0;
        }
        return 1;
    }
    case S_DECL:
        if (expr_has_bare_shfl(st->init) && (sm->uses_yz || (in_vctrl && !allow_w0_yield)))
            return 0;
        if (st->init && expr_count_hoisted_calls(sm, cid, st->init) > 0) {
            if (in_vctrl && !allow_w0_yield) return 0;
            for (i = 0; i < sm->nhoist; i++) {
                if (sm->hoist[i].cid == cid && sm->hoist[i].is_call &&
                    expr_contains_ptr(st->init, sm->hoist[i].expr)) {
                    const kfe_stmt *cb = sm->scopes[sm->hoist[i].target_id].fn->body;
                    if (in_vctrl && stmt_has_block_barrier(prog, cb)) return 0;
                    if (!spmd_stmt_ok(prog, sm, sm->hoist[i].target_id, cb,
                                      0, allow_w0_yield))
                        return 0;
                }
            }
        }
        return 1;
    case S_EXPR:
        if (!st->expr) return 1;
        if (st->expr->kind == E_CALL && st->expr->is_builtin &&
            (st->expr->builtin_id == BI_BARRIER || st->expr->builtin_id == BI_SYNCWARP))
            return !in_vctrl;
        if (expr_has_bare_shfl(st->expr) && (sm->uses_yz || (in_vctrl && !allow_w0_yield)))
            return 0;
        if (expr_count_hoisted_calls(sm, cid, st->expr) > 0) {
            if (in_vctrl && !allow_w0_yield) return 0;
            for (i = 0; i < sm->nhoist; i++) {
                if (sm->hoist[i].cid == cid && sm->hoist[i].is_call &&
                    expr_contains_ptr(st->expr, sm->hoist[i].expr)) {
                    const kfe_stmt *cb = sm->scopes[sm->hoist[i].target_id].fn->body;
                    if (in_vctrl && stmt_has_block_barrier(prog, cb)) return 0;
                    if (!spmd_stmt_ok(prog, sm, sm->hoist[i].target_id, cb,
                                      0, allow_w0_yield))
                        return 0;
                }
            }
        }
        return 1;
    case S_IF:
        if (expr_has_bare_shfl(st->cond) || expr_count_hoisted_calls(sm, cid, st->cond) > 0)
            return 0;
        if (!rv_stmt_has_yield(prog, st)) {
            /* Uniform early-exit branch (e.g. if (gridDim.x != rows) { ... return; }) */
            if (cid == 0 && !in_vctrl && !spmd_expr_is_varying(sm, cid, st->cond) &&
                !st->elseb && stmt_ends_with_return(st->thenb))
                return 1;
            /* Uniform return inside callee or kernel (e.g. if (pr > MAX) return;) */
            if (!in_vctrl && !spmd_expr_is_varying(sm, cid, st->cond) &&
                rv_stmt_contains_return(st)) {
                return spmd_stmt_ok(prog, sm, cid, st->thenb, 0, allow_w0_yield) &&
                       spmd_stmt_ok(prog, sm, cid, st->elseb, 0, allow_w0_yield);
            }
            /* Disallow mid-kernel returns outside uniform early exits */
            if (rv_stmt_contains_return(st)) return 0;
            return 1;
        }
        if (!spmd_expr_is_varying(sm, cid, st->cond)) {
            return spmd_stmt_ok(prog, sm, cid, st->thenb, in_vctrl, allow_w0_yield) &&
                   spmd_stmt_ok(prog, sm, cid, st->elseb, in_vctrl, allow_w0_yield);
        }
        if (!sm->uses_yz && !st->elseb && is_wid_eq_zero(sc, st->cond) && !stmt_has_block_barrier(prog, st->thenb)) {
            return spmd_stmt_ok(prog, sm, cid, st->thenb, 1, 1);
        }
        return 0;
    case S_FOR:
        if (rv_match_warp_reduce_for(sc, st).matched)
            return (!in_vctrl || allow_w0_yield);
        if (expr_has_bare_shfl(st->scond) || expr_has_bare_shfl(st->sinc))
            return 0;
        if (rv_stmt_contains_return(st)) return 0;
        if (rv_stmt_has_yield(prog, st->sbody)) {
            /* Allow warp-stride loop (e.g. gemv / attention_decode_gqa Q.K scores) */
            if (!in_vctrl && match_warp_stride_for(prog, sm, cid, st).kind != 0)
                return spmd_stmt_ok(prog, sm, cid, st->sbody, 0, 1);
            /* Allow uniform barrier/shuffle loop (e.g. tree reduction in argmax_f32,
             * tiled shared-memory k-loop, or uniform g-loop around __shfl_xor_sync):
             * init/cond/inc must all be uniform. */
            if (in_vctrl && (!allow_w0_yield || stmt_has_block_barrier(prog, st->sbody)))
                return 0;
            if (st->sinit && (st->sinit->kind != S_DECL ||
                spmd_expr_is_varying(sm, cid, st->sinit->init)))
                return 0;
            if (spmd_expr_is_varying(sm, cid, st->scond) ||
                spmd_expr_is_varying(sm, cid, st->sinc))
                return 0;
            return spmd_stmt_ok(prog, sm, cid, st->sbody, in_vctrl, allow_w0_yield);
        }
        return 1;
    case S_WHILE:
    case S_DOWHILE:
        if (rv_stmt_has_yield(prog, st) || rv_stmt_contains_return(st)) return 0;
        return 1;
    case S_SWITCH:
        if (rv_stmt_contains_return(st)) return 0;
        if (!rv_stmt_has_yield(prog, st)) return 1;
        if (spmd_expr_is_varying(sm, cid, st->cond)) return 0;
        return spmd_stmt_ok(prog, sm, cid, st->thenb, in_vctrl, allow_w0_yield);
    case S_CASE:
    case S_DEFAULT:
    case S_BREAK:
        return 1;
    case S_RETURN:
        return !in_vctrl;
    default:
        return 1;
    }
}

/* Match block-stride (`for (j = tid; j < lim; j += blockDim.x)`) or
 * grid-stride (`for (j = bx*bdimx+tid; j < lim; j += gdimx*bdimx)`) loop. */
typedef struct {
    int             kind;   /* 0 = none, 1 = block-stride, 2 = grid-stride */
    int             j_sym;
    const kfe_expr *limit;
} stride_for_match;

static stride_for_match match_stride_for(const sm_state *sm, int cid, const kfe_stmt *st)
{
    const sm_scope *sc = &sm->scopes[cid];
    stride_for_match m;
    memset(&m, 0, sizeof(m));
    if (sm->uses_yz) return m;
    if (!st || st->kind != S_FOR || !st->sinit || !st->scond || !st->sinc || !st->sbody)
        return m;
    if (st->sinit->kind != S_DECL || st->sinit->is_array || !st->sinit->init)
        return m;
    int js = st->sinit->sym;
    int k = 0;
    if (is_tid_expr(sc, st->sinit->init)) k = 1;
    else if (is_gid_expr(sc, st->sinit->init)) k = 2;
    else return m;

    if (st->scond->kind != E_BINOP || st->scond->op != OP_LT ||
        !rv_is_var_sym(st->scond->a, js) || !st->scond->b)
        return m;
    if (spmd_expr_is_varying(sm, cid, st->scond->b))
        return m;

    if (st->sinc->kind != E_ASSIGN || st->sinc->op != OP_ADD_ASG ||
        !rv_is_var_sym(st->sinc->a, js) || !st->sinc->b)
        return m;
    if (k == 1 && !rv_is_cvar_x(st->sinc->b, KFE_CVAR_BLOCK_DIM)) return m;
    if (k == 2 && !is_gstride_expr(sc, st->sinc->b)) return m;

    if (rv_stmt_modifies_sym_or_exits(st->sbody, js)) return m;
    m.kind = k; m.j_sym = js; m.limit = st->scond->b;
    return m;
}

/* Mark variables declared only inside yield-free interchanged loops / uniform early exits
 * so they don't waste SoA [1024] storage. */
static void spmd_mark_loop_locals_body(sm_scope *sc, const kfe_stmt *st)
{
    int i;
    if (!st) return;
    if (st->kind == S_DECL && st->sym >= 0 && st->sym < KFE_MAX_SYMS && !sc->sym_is_shared[st->sym])
        sc->sym_loop_local[st->sym] = 1;
    spmd_mark_loop_locals_body(sc, st->thenb);
    spmd_mark_loop_locals_body(sc, st->elseb);
    spmd_mark_loop_locals_body(sc, st->sinit);
    spmd_mark_loop_locals_body(sc, st->sbody);
    for (i = 0; i < st->nbody; i++)
        spmd_mark_loop_locals_body(sc, st->body[i]);
}

static void spmd_scan_loop_locals(kfe_program *prog, sm_state *sm, int cid, const kfe_stmt *st)
{
    sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!st) return;
    switch (st->kind) {
    case S_BLOCK: {
        int tidx = spmd_m0_tail_idx(prog, sm, cid, st, 0);
        int lim = (tidx >= 0) ? tidx : st->nbody;
        for (i = 0; i < lim; i++) spmd_scan_loop_locals(prog, sm, cid, st->body[i]);
        if (tidx >= 0) {
            for (i = tidx; i < st->nbody; i++)
                spmd_mark_loop_locals_body(sc, st->body[i]);
        }
        break;
    }
    case S_IF:
        if (cid == 0 && !rv_stmt_has_yield(prog, st) && !spmd_expr_is_varying(sm, cid, st->cond) &&
            !st->elseb && stmt_ends_with_return(st->thenb)) {
            spmd_mark_loop_locals_body(sc, st->thenb);
            return;
        }
        spmd_scan_loop_locals(prog, sm, cid, st->thenb);
        spmd_scan_loop_locals(prog, sm, cid, st->elseb);
        break;
    case S_FOR:
        if (!rv_stmt_has_yield(prog, st->sbody) && match_stride_for(sm, cid, st).kind != 0) {
            spmd_mark_loop_locals_body(sc, st->sinit);
            spmd_mark_loop_locals_body(sc, st->sbody);
            return;
        }
        break;
    default:
        break;
    }
}

/* Emit a yield-free statement inside an active `_t` loop using local C registers
 * for any newly declared variables (l_s<sym>). */
static void emit_spmd_inner_stmt(rvctx *c, const kfe_stmt *st, int ind)
{
    int i;
    if (!st || c->out->failed) return;
    switch (st->kind) {
    case S_BLOCK:
        if (rv_is_decl_block(st)) {
            for (i = 0; i < st->nbody; i++)
                emit_spmd_inner_stmt(c, st->body[i], ind);
        } else {
            sb_indent(c->out, ind); sb_printf(c->out, "{\n");
            for (i = 0; i < st->nbody; i++)
                emit_spmd_inner_stmt(c, st->body[i], ind + 1);
            sb_indent(c->out, ind); sb_printf(c->out, "}\n");
        }
        break;
    case S_DECL: {
        char ty[80];
        const sm_scope *sc = &c->sm->scopes[c->sm->cur_cid];
        if (st->sym >= 0 && st->sym < KFE_MAX_SYMS && sc->sym_is_shared[st->sym])
            break;
        if (st->sym >= 0 && st->sym < KFE_MAX_SYMS && c->spmd_local) {
            c->spmd_local[st->sym] = 1;
            if (rv_emit_type_c(c, &st->type, ty, sizeof(ty)) != 0) return;
            sb_indent(c->out, ind);
            if (st->is_array) {
                sb_printf(c->out, "%s l_s%d[%d]", ty, st->sym, st->array_len);
                if (st->init && st->init->kind == E_COMPOUND) {
                    sb_printf(c->out, " = {");
                    for (i = 0; i < st->init->ninit; i++) {
                        if (i > 0) sb_printf(c->out, ", ");
                        rv_emit_expr(c, st->init->init[i]);
                    }
                    if (st->init->ninit == 0) sb_printf(c->out, "0");
                    sb_printf(c->out, "}");
                }
                sb_printf(c->out, ";\n");
            } else {
                sb_printf(c->out, "%s l_s%d", ty, st->sym);
                if (st->init) {
                    sb_printf(c->out, " = ");
                    if (st->init->kind == E_COMPOUND &&
                        (st->type.base == KFE_STRUCT || st->type.vec > 1)) {
                        sb_printf(c->out, "{");
                        for (i = 0; i < st->init->ninit; i++) {
                            if (i > 0) sb_printf(c->out, ", ");
                            rv_emit_expr(c, st->init->init[i]);
                        }
                        if (st->init->ninit == 0) sb_printf(c->out, "0");
                        sb_printf(c->out, "}");
                    } else {
                        rv_emit_expr(c, st->init);
                    }
                }
                sb_printf(c->out, ";\n");
            }
        } else {
            /* Outer wave-level decl: assign into _soa / u_ */
            const sm_scope *sc = &c->sm->scopes[c->sm->cur_cid];
            if (st->init && st->sym >= 0 && st->sym < KFE_MAX_SYMS && !sc->sym_is_shared[st->sym]) {
                sb_indent(c->out, ind);
                if (!sc->sym_varying[st->sym])
                    sb_printf(c->out, "u_c%d_s%d = ", c->sm->cur_cid, st->sym);
                else
                    sb_printf(c->out, "_soa_c%d_s%d[_t] = ", c->sm->cur_cid, st->sym);
                rv_emit_expr(c, st->init);
                sb_printf(c->out, ";\n");
            }
        }
        break;
    }
    case S_EXPR:
        if (!st->expr) break;
        sb_indent(c->out, ind);
        rv_emit_expr(c, st->expr);
        sb_printf(c->out, ";\n");
        break;
    case S_IF:
        sb_indent(c->out, ind);
        sb_printf(c->out, "if ("); rv_emit_expr(c, st->cond); sb_printf(c->out, ") {\n");
        emit_spmd_inner_stmt(c, st->thenb, ind + 1);
        sb_indent(c->out, ind); sb_printf(c->out, "}\n");
        if (st->elseb) {
            sb_indent(c->out, ind); sb_printf(c->out, "else {\n");
            emit_spmd_inner_stmt(c, st->elseb, ind + 1);
            sb_indent(c->out, ind); sb_printf(c->out, "}\n");
        }
        break;
    case S_FOR:
        sb_indent(c->out, ind); sb_printf(c->out, "{\n");
        if (st->sinit) emit_spmd_inner_stmt(c, st->sinit, ind + 1);
        sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(enable)\n#endif\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "for (; ");
        if (st->scond) rv_emit_expr(c, st->scond);
        sb_printf(c->out, "; ");
        if (st->sinc) rv_emit_expr(c, st->sinc);
        sb_printf(c->out, ") {\n");
        emit_spmd_inner_stmt(c, st->sbody, ind + 2);
        sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
        sb_indent(c->out, ind); sb_printf(c->out, "}\n");
        break;
    case S_WHILE:
        sb_indent(c->out, ind);
        sb_printf(c->out, "while ("); rv_emit_expr(c, st->cond); sb_printf(c->out, ") {\n");
        emit_spmd_inner_stmt(c, st->thenb, ind + 1);
        sb_indent(c->out, ind); sb_printf(c->out, "}\n");
        break;
    case S_DOWHILE:
        sb_indent(c->out, ind); sb_printf(c->out, "do {\n");
        emit_spmd_inner_stmt(c, st->thenb, ind + 1);
        sb_indent(c->out, ind);
        sb_printf(c->out, "} while ("); rv_emit_expr(c, st->cond); sb_printf(c->out, ");\n");
        break;
    case S_RETURN:
        if (c->spmd_m0_ret) {
            c->used_ret_lbl = 1;
            sb_indent(c->out, ind);
            sb_printf(c->out, "goto _kfe_spmd_next;\n");
        }
        break;
    case S_BREAK:
        sb_indent(c->out, ind); sb_printf(c->out, "break;\n");
        break;
    case S_CONTINUE:
        sb_indent(c->out, ind); sb_printf(c->out, "continue;\n");
        break;
    default:
        break;
    }
}

/* ---- M4: AST float4 Stride-Loop Linearizer (eliminates RVV vlseg4/vsseg4) ----
 * Turns symmetric componentwise float4 loops (vec_add, vec_mul, rmsnorm,
 * layernorm, add_rmsnorm, etc.) into contiguous unit-stride float loops ->
 * pure vle32.v / vfmacc.vv / vse32.v (critical for SpacemiT A100 VLEN=1024!). */

static int f4_is_float4_type(const kfe_type *t)
{
    return t && t->base == KFE_FLOAT && t->vec == 4 && t->pointer == 0;
}

static int f4_is_float4_ptr(const kfe_type *t)
{
    return t && t->base == KFE_FLOAT && t->vec == 4 && t->pointer == 1;
}

static int f4_expr_symm_lane(const kfe_expr *e0, const kfe_expr *e1,
                             char want_lane, const uint8_t *f4_syms)
{
    int i;
    if (!e0 || !e1) return e0 == e1;
    if (e0->kind != e1->kind) return 0;
    switch (e0->kind) {
    case E_CONST_INT:   return e0->li == e1->li;
    case E_CONST_FLOAT: return e0->ld == e1->ld;
    case E_VAR:
        return e0->is_global == e1->is_global && e0->gindex == e1->gindex &&
               e0->cuda_builtin == e1->cuda_builtin && e0->sym == e1->sym &&
               !(e0->sym >= 0 && e0->sym < KFE_MAX_SYMS && f4_syms[e0->sym]);
    case E_SWIZZLE:
        if (e0->nswiz != 1 || e1->nswiz != 1) return 0;
        if (e0->a && e0->a->kind == E_VAR && !e0->a->is_global &&
            e0->a->cuda_builtin == KFE_CVAR_NONE &&
            e0->a->sym >= 0 && e0->a->sym < KFE_MAX_SYMS && f4_syms[e0->a->sym]) {
            if (!e1->a || e1->a->kind != E_VAR || e1->a->sym != e0->a->sym) return 0;
            return rv_swiz_field(e0->swizzle[0]) == 'x' && rv_swiz_field(e1->swizzle[0]) == want_lane;
        }
        return rv_swiz_field(e0->swizzle[0]) == rv_swiz_field(e1->swizzle[0]) &&
               f4_expr_symm_lane(e0->a, e1->a, want_lane, f4_syms);
    case E_BINOP:
        return e0->op == e1->op &&
               f4_expr_symm_lane(e0->a, e1->a, want_lane, f4_syms) &&
               f4_expr_symm_lane(e0->b, e1->b, want_lane, f4_syms);
    case E_UNOP:
        return e0->op == e1->op &&
               f4_expr_symm_lane(e0->a, e1->a, want_lane, f4_syms);
    case E_CAST:
        return e0->type.base == e1->type.base && e0->type.vec == e1->type.vec &&
               f4_expr_symm_lane(e0->a, e1->a, want_lane, f4_syms);
    case E_TERNARY:
        return f4_expr_symm_lane(e0->a, e1->a, want_lane, f4_syms) &&
               f4_expr_symm_lane(e0->b, e1->b, want_lane, f4_syms) &&
               f4_expr_symm_lane(e0->c, e1->c, want_lane, f4_syms);
    case E_CALL:
        if (e0->is_builtin != e1->is_builtin || e0->builtin_id != e1->builtin_id ||
            e0->callee != e1->callee || e0->nargs != e1->nargs) return 0;
        for (i = 0; i < e0->nargs; i++)
            if (!f4_expr_symm_lane(e0->args[i], e1->args[i], want_lane, f4_syms)) return 0;
        return 1;
    default:
        return 0;
    }
}

static const char *f4_builtin_c_name(int bi, int nargs)
{
    if (nargs == 1) {
        switch (bi) {
        case BI_SQRT:  return "kfe_sqrtf";
        case BI_RSQRT: return "kfe_rsqrtf";
        case BI_FABS:  return "__builtin_fabsf";
        case BI_EXP:   return rv_strict_fp32() ? "_rt->expf_fn"  : "kfe_fast_expf";
        case BI_EXP2:  return rv_strict_fp32() ? "_rt->exp2f_fn" : "kfe_fast_exp2f";
        case BI_LOG:   return rv_strict_fp32() ? "_rt->logf_fn"  : "kfe_fast_logf";
        case BI_LOG2:  return rv_strict_fp32() ? "_rt->log2f_fn" : "kfe_fast_log2f";
        case BI_SIN:   return rv_strict_fp32() ? "_rt->sinf_fn"  : "kfe_fast_sinf";
        case BI_COS:   return rv_strict_fp32() ? "_rt->cosf_fn"  : "kfe_fast_cosf";
        case BI_TANH:  return rv_strict_fp32() ? "_rt->tanhf_fn" : "kfe_fast_tanhf";
        case BI_FLOOR: return "_rt->floorf_fn";
        case BI_CEIL:  return "_rt->ceilf_fn";
        case BI_ROUND: return "_rt->roundf_fn";
        case BI_TRUNC: return "_rt->truncf_fn";
        default: return NULL;
        }
    }
    if (nargs == 2) {
        switch (bi) {
        case BI_FMAX:     return "kfe_fmaxf";
        case BI_FMIN:     return "kfe_fminf";
        case BI_POW:      return rv_strict_fp32() ? "_rt->powf_fn" : "kfe_fast_powf";
        case BI_COPYSIGN: return "__builtin_copysignf";
        default: return NULL;
        }
    }
    return NULL;
}

static int f4_expr_valid_x(const kfe_expr *e, const uint8_t *f4_syms,
                           const sm_state *sm, int cid)
{
    int i;
    if (!e) return 1;
    switch (e->kind) {
    case E_CONST_INT: case E_CONST_FLOAT: return 1;
    case E_VAR:
        if (e->cuda_builtin == KFE_CVAR_THREAD_IDX) return 0;
        if (e->cuda_builtin != KFE_CVAR_NONE || e->is_global) return 1;
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            if (f4_syms[e->sym]) return 0; /* must be swizzled with .x */
            return !sm->scopes[cid].sym_varying[e->sym];
        }
        return 0;
    case E_SWIZZLE:
        if (e->nswiz == 1 && e->a && e->a->kind == E_VAR && !e->a->is_global &&
            e->a->cuda_builtin == KFE_CVAR_NONE &&
            e->a->sym >= 0 && e->a->sym < KFE_MAX_SYMS && f4_syms[e->a->sym])
            return rv_swiz_field(e->swizzle[0]) == 'x';
        return f4_expr_valid_x(e->a, f4_syms, sm, cid);
    case E_BINOP:
        return f4_expr_valid_x(e->a, f4_syms, sm, cid) &&
               f4_expr_valid_x(e->b, f4_syms, sm, cid);
    case E_UNOP:
        if (e->op != OP_NEG && e->op != OP_LNOT) return 0;
        return f4_expr_valid_x(e->a, f4_syms, sm, cid);
    case E_CAST:
        return f4_expr_valid_x(e->a, f4_syms, sm, cid);
    case E_TERNARY:
        return f4_expr_valid_x(e->a, f4_syms, sm, cid) &&
               f4_expr_valid_x(e->b, f4_syms, sm, cid) &&
               f4_expr_valid_x(e->c, f4_syms, sm, cid);
    case E_CALL:
        if (!e->is_builtin || !f4_builtin_c_name(e->builtin_id, e->nargs)) return 0;
        for (i = 0; i < e->nargs; i++)
            if (!f4_expr_valid_x(e->args[i], f4_syms, sm, cid)) return 0;
        return 1;
    default:
        return 0;
    }
}

/* Split `(((a + b) + c) + d)` or `((a + b) + (c + d))` into 4 additive terms */
static void emit_f4_scalar_expr(rvctx *c, const kfe_expr *e, const uint8_t *f4_syms)
{
    int i;
    if (!e || c->out->failed) return;
    if (e->kind == E_SWIZZLE && e->nswiz == 1 && e->a && e->a->kind == E_VAR &&
        !e->a->is_global && e->a->cuda_builtin == KFE_CVAR_NONE &&
        e->a->sym >= 0 && e->a->sym < KFE_MAX_SYMS && f4_syms[e->a->sym]) {
        sb_printf(c->out, "l_s%d", e->a->sym);
        return;
    }
    switch (e->kind) {
    case E_BINOP:
        sb_printf(c->out, "("); emit_f4_scalar_expr(c, e->a, f4_syms);
        sb_printf(c->out, " %s ", rv_op_str(e->op)); emit_f4_scalar_expr(c, e->b, f4_syms);
        sb_printf(c->out, ")");
        return;
    case E_UNOP:
        if (e->op == OP_NEG) { sb_printf(c->out, "(-("); emit_f4_scalar_expr(c, e->a, f4_syms); sb_printf(c->out, "))"); return; }
        if (e->op == OP_LNOT) { sb_printf(c->out, "(!("); emit_f4_scalar_expr(c, e->a, f4_syms); sb_printf(c->out, "))"); return; }
        break;
    case E_CAST: {
        char ty[80];
        if (rv_emit_type_c(c, &e->type, ty, sizeof(ty)) != 0) return;
        sb_printf(c->out, "((%s)(", ty); emit_f4_scalar_expr(c, e->a, f4_syms); sb_printf(c->out, "))");
        return;
    }
    case E_TERNARY:
        sb_printf(c->out, "(("); emit_f4_scalar_expr(c, e->a, f4_syms);
        sb_printf(c->out, ") ? ("); emit_f4_scalar_expr(c, e->b, f4_syms);
        sb_printf(c->out, ") : ("); emit_f4_scalar_expr(c, e->c, f4_syms);
        sb_printf(c->out, "))");
        return;
    case E_CALL: {
        const char *cname = e->is_builtin ? f4_builtin_c_name(e->builtin_id, e->nargs) : NULL;
        if (cname) {
            sb_printf(c->out, "%s(", cname);
            for (i = 0; i < e->nargs; i++) {
                if (i > 0) sb_printf(c->out, ", ");
                sb_printf(c->out, "(float)(");
                emit_f4_scalar_expr(c, e->args[i], f4_syms);
                sb_printf(c->out, ")");
            }
            sb_printf(c->out, ")");
            return;
        }
        break;
    }
    default:
        break;
    }
    rv_emit_expr(c, e);
}

static int f4_stmt_contains_ptr(const kfe_stmt *st, const kfe_stmt *target)
{
    int i;
    if (!st) return 0;
    if (st == target) return 1;
    if (f4_stmt_contains_ptr(st->thenb, target) || f4_stmt_contains_ptr(st->elseb, target) ||
        f4_stmt_contains_ptr(st->sinit, target) || f4_stmt_contains_ptr(st->sbody, target))
        return 1;
    for (i = 0; i < st->nbody; i++)
        if (f4_stmt_contains_ptr(st->body[i], target)) return 1;
    return 0;
}

static int f4_count_sym_in_expr(const kfe_expr *e, int sym)
{
    int i, n = 0;
    if (!e) return 0;
    if (rv_is_var_sym(e, sym)) n++;
    n += f4_count_sym_in_expr(e->a, sym) + f4_count_sym_in_expr(e->b, sym) + f4_count_sym_in_expr(e->c, sym);
    for (i = 0; i < e->nargs; i++) n += f4_count_sym_in_expr(e->args[i], sym);
    for (i = 0; i < e->ninit; i++) n += f4_count_sym_in_expr(e->init[i], sym);
    return n;
}

static int f4_count_sym_in_stmt(const kfe_stmt *st, int sym)
{
    int i, n = 0;
    if (!st) return 0;
    n += f4_count_sym_in_expr(st->expr, sym) + f4_count_sym_in_expr(st->init, sym) +
         f4_count_sym_in_expr(st->cond, sym) + f4_count_sym_in_expr(st->scond, sym) +
         f4_count_sym_in_expr(st->sinc, sym);
    n += f4_count_sym_in_stmt(st->thenb, sym) + f4_count_sym_in_stmt(st->elseb, sym) +
         f4_count_sym_in_stmt(st->sinit, sym) + f4_count_sym_in_stmt(st->sbody, sym);
    for (i = 0; i < st->nbody; i++) n += f4_count_sym_in_stmt(st->body[i], sym);
    return n;
}

static int f4_expr_has_non_sum_red(const kfe_expr *e)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_CALL && e->is_builtin &&
        (e->builtin_id == BI_FMAX || e->builtin_id == BI_FMIN ||
         e->builtin_id == BI_MAX || e->builtin_id == BI_MIN))
        return 1;
    if (e->kind == E_BINOP && (e->op == OP_GT || e->op == OP_LT || e->op == OP_GE || e->op == OP_LE) &&
        ((e->a && e->a->type.base == KFE_FLOAT) || (e->b && e->b->type.base == KFE_FLOAT)))
        return 1;
    if (f4_expr_has_non_sum_red(e->a) || f4_expr_has_non_sum_red(e->b) || f4_expr_has_non_sum_red(e->c))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (f4_expr_has_non_sum_red(e->args[i])) return 1;
    return 0;
}

static void f4_scan_block_sum_body(const sm_scope *sc, const kfe_stmt *st, int val_sym,
                                   int *n_wsum, int *has_non_sum, int *has_bar,
                                   int *has_red_store, int *has_cross_sum, int red_sym_hint)
{
    int i;
    if (!st) return;
    if (f4_expr_has_non_sum_red(st->expr) || f4_expr_has_non_sum_red(st->init) ||
        f4_expr_has_non_sum_red(st->cond) || f4_expr_has_non_sum_red(st->scond))
        *has_non_sum = 1;
    if (st->kind == S_EXPR && st->expr) {
        if (st->expr->kind == E_CALL && st->expr->is_builtin && st->expr->builtin_id == BI_BARRIER)
            *has_bar = 1;
        if (st->expr->kind == E_ASSIGN && st->expr->op == OP_ASSIGN &&
            st->expr->a && st->expr->a->kind == E_INDEX && st->expr->a->a &&
            st->expr->a->a->kind == E_VAR && rv_is_var_sym(st->expr->b, val_sym)) {
            int rs = st->expr->a->a->sym;
            if (rs >= 0 && rs < KFE_MAX_SYMS && (rs == red_sym_hint || sc->sym_is_shared[rs]))
                *has_red_store = 1;
        }
        if (st->expr->kind == E_ASSIGN && st->expr->op == OP_ADD_ASG &&
            st->expr->b && st->expr->b->kind == E_INDEX && st->expr->b->a &&
            st->expr->b->a->kind == E_VAR) {
            int rs = st->expr->b->a->sym;
            if (rs >= 0 && rs < KFE_MAX_SYMS && (rs == red_sym_hint || sc->sym_is_shared[rs]))
                *has_cross_sum = 1;
        }
    }
    if (st->kind == S_FOR) {
        warp_red_match wm = rv_match_warp_reduce_for(sc, st);
        if (wm.matched) {
            if (wm.op_kind != 0) *has_non_sum = 1;
            else if (wm.v_sym == val_sym) (*n_wsum)++;
        }
    }
    f4_scan_block_sum_body(sc, st->thenb, val_sym, n_wsum, has_non_sum, has_bar, has_red_store, has_cross_sum, red_sym_hint);
    f4_scan_block_sum_body(sc, st->elseb, val_sym, n_wsum, has_non_sum, has_bar, has_red_store, has_cross_sum, red_sym_hint);
    f4_scan_block_sum_body(sc, st->sinit, val_sym, n_wsum, has_non_sum, has_bar, has_red_store, has_cross_sum, red_sym_hint);
    f4_scan_block_sum_body(sc, st->sbody, val_sym, n_wsum, has_non_sum, has_bar, has_red_store, has_cross_sum, red_sym_hint);
    for (i = 0; i < st->nbody; i++)
        f4_scan_block_sum_body(sc, st->body[i], val_sym, n_wsum, has_non_sum, has_bar, has_red_store, has_cross_sum, red_sym_hint);
}

static int f4_callee_is_block_sum(const sm_scope *csc)
{
    int n_wsum = 0, has_non_sum = 0, has_bar = 0, has_red_store = 0, has_cross_sum = 0;
    int red_hint = (csc->fn->nparams >= 2 && csc->fn->syms[1].type.pointer) ? 1 : -1;
    if (!csc || !csc->fn || !csc->fn->body || csc->ret_varying) return 0;
    if (csc->fn->nparams < 1 || csc->fn->syms[0].type.base != KFE_FLOAT ||
        csc->fn->syms[0].type.pointer || csc->fn->syms[0].type.vec != 1)
        return 0;
    f4_scan_block_sum_body(csc, csc->fn->body, 0, &n_wsum, &has_non_sum,
                           &has_bar, &has_red_store, &has_cross_sum, red_hint);
    if (has_non_sum || !has_bar || !has_red_store) return 0;
    /* Must warp-reduce arg0 with ADD AND reduce across warps (2nd warp sum or shared sum loop) */
    return (n_wsum >= 2) || (n_wsum >= 1 && has_cross_sum);
}

/* Strictly verify that `acc_sym` is ONLY consumed by a genuine block-wide SUM reduction
 * after `loop_st` (either a verified block-sum helper like rms_block_sum/ln_block_sum,
 * or an inline warp-sum -> shared red[wid] -> barrier -> cross-warp sum with no other reads). */
static int f4_sym_is_block_summed(const sm_state *sm, int cid, const kfe_stmt *root,
                                  const kfe_stmt *loop_st, int acc_sym)
{
    int i, owner_idx = -1, total_after = 0;
    if (!root || root->kind != S_BLOCK || !loop_st) return 0;
    for (i = 0; i < root->nbody; i++) {
        if (f4_stmt_contains_ptr(root->body[i], loop_st)) { owner_idx = i; break; }
    }
    if (owner_idx < 0) return 0;
    /* Reject if acc_sym is read anywhere inside the same owner block after loop_st */
    if (root->body[owner_idx] != loop_st) {
        const kfe_stmt *ow = root->body[owner_idx];
        const kfe_stmt *br = NULL;
        if (ow->kind == S_IF) {
            if (f4_stmt_contains_ptr(ow->thenb, loop_st)) br = ow->thenb;
            else if (f4_stmt_contains_ptr(ow->elseb, loop_st)) br = ow->elseb;
        }
        if (br && br->kind == S_BLOCK) {
            int seen = 0;
            for (i = 0; i < br->nbody; i++) {
                if (seen && f4_count_sym_in_stmt(br->body[i], acc_sym) > 0) return 0;
                if (f4_stmt_contains_ptr(br->body[i], loop_st)) seen = 1;
            }
        }
    }
    for (i = owner_idx + 1; i < root->nbody; i++)
        total_after += f4_count_sym_in_stmt(root->body[i], acc_sym);
    if (total_after == 0) return 0;

    /* Case A: Sole consumer after loop is a verified block-sum callee (e.g. rms_block_sum(ss, red)) */
    if (total_after == 1) {
        for (i = 0; i < sm->nhoist; i++) {
            if (sm->hoist[i].cid == cid && sm->hoist[i].is_call && sm->hoist[i].expr) {
                const kfe_expr *ce = sm->hoist[i].expr;
                if (ce->nargs >= 1 && rv_is_var_sym(ce->args[0], acc_sym)) {
                    const sm_scope *csc = &sm->scopes[sm->hoist[i].target_id];
                    if (f4_callee_is_block_sum(csc)) return 1;
                }
            }
        }
    }

    /* Case B: Inline block-wide sum in root[owner_idx+1..]:
     *   warp sum (op_kind==0) -> shared red[wid] = acc_sym -> __syncthreads() -> cross-warp sum
     *   with ZERO other uses of acc_sym anywhere else! */
    {
        const sm_scope *sc = &sm->scopes[cid];
        int w_idx = -1, st_idx = -1, red_sym = -1;
        int has_bar = 0, has_cross = 0;
        for (i = owner_idx + 1; i < root->nbody; i++) {
            const kfe_stmt *s = root->body[i];
            if (w_idx < 0) {
                if (s && s->kind == S_FOR) {
                    warp_red_match wm = rv_match_warp_reduce_for(sc, s);
                    if (wm.matched && wm.v_sym == acc_sym && wm.op_kind == 0) {
                        w_idx = i;
                        continue;
                    }
                }
                if (f4_count_sym_in_stmt(s, acc_sym) > 0) return 0;
            } else if (st_idx < 0) {
                /* Expect store of acc_sym into a shared array (e.g., if (lane == 0) red[wid] = acc_sym;) */
                const kfe_stmt *as = s;
                if (as && as->kind == S_IF && !as->elseb) {
                    as = as->thenb;
                    while (as && as->kind == S_BLOCK && as->nbody == 1) as = as->body[0];
                }
                if (as && as->kind == S_EXPR && as->expr && as->expr->kind == E_ASSIGN &&
                    as->expr->op == OP_ASSIGN && as->expr->a && as->expr->a->kind == E_INDEX &&
                    as->expr->a->a && as->expr->a->a->kind == E_VAR &&
                    as->expr->a->a->sym >= 0 && as->expr->a->a->sym < KFE_MAX_SYMS &&
                    sc->sym_is_shared[as->expr->a->a->sym] &&
                    rv_is_var_sym(as->expr->b, acc_sym) &&
                    f4_count_sym_in_stmt(s, acc_sym) == 1) {
                    red_sym = as->expr->a->a->sym;
                    st_idx = i;
                    continue;
                }
                if (f4_count_sym_in_stmt(s, acc_sym) > 0) return 0;
            } else {
                /* After red[wid] = acc_sym, acc_sym must NOT be read again (prevents per-warp use!) */
                if (f4_count_sym_in_stmt(s, acc_sym) > 0) return 0;
                if (s && s->kind == S_EXPR && s->expr && s->expr->kind == E_CALL &&
                    s->expr->is_builtin && s->expr->builtin_id == BI_BARRIER)
                    has_bar = 1;
                if (has_bar && red_sym >= 0) {
                    int n_ws = 0, ns = 0, hb = 0, hrs = 0, hcs = 0;
                    f4_scan_block_sum_body(sc, s, acc_sym, &n_ws, &ns, &hb, &hrs, &hcs, red_sym);
                    if (hcs && !ns) has_cross = 1;
                    /* Also allow warp-0 second warp_reduce reading red_sym */
                    if (s && s->kind == S_IF && f4_count_sym_in_stmt(s, red_sym) > 0 && !ns) {
                        int n_ws2 = 0, ns2 = 0, hb2 = 0, hrs2 = 0, hcs2 = 0;
                        /* Check if inside if(wid==0) there is an OP_ADD_ASG warp reduce */
                        if (s->thenb && s->thenb->kind == S_BLOCK) {
                            int j;
                            for (j = 0; j < s->thenb->nbody; j++) {
                                if (s->thenb->body[j] && s->thenb->body[j]->kind == S_FOR) {
                                    warp_red_match wm2 = rv_match_warp_reduce_for(sc, s->thenb->body[j]);
                                    if (wm2.matched && wm2.op_kind == 0) has_cross = 1;
                                }
                            }
                        }
                        (void)n_ws2; (void)ns2; (void)hb2; (void)hrs2; (void)hcs2;
                    }
                }
            }
        }
        if (w_idx >= 0 && st_idx >= 0 && has_bar && has_cross) return 1;
    }
    return 0;
}

typedef struct {
    int             op;      /* 0=load_decl, 1=make_decl, 2=store_make, 3=store_var, 4=sum_acc */
    int             dst_sym; /* local float4 sym (0,1,3) or acc sym (4) */
    int             ptr_sym; /* uniform float4* sym (0,2,3) */
    const kfe_expr *x_expr;  /* scalar lane-0 expr (1,2,4) */
} f4_op;

static int f4_collect_ops(const sm_state *sm, int cid, const kfe_stmt *loop_st, const kfe_stmt *body,
                          int j_sym, int allow_red, uint8_t *f4_syms, f4_op *ops, int *nops, int maxops,
                          int *red_syms, int *nred)
{
    const sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!body) return 1;
    if (body->kind == S_BLOCK) {
        for (i = 0; i < body->nbody; i++)
            if (!f4_collect_ops(sm, cid, loop_st, body->body[i], j_sym, allow_red,
                                f4_syms, ops, nops, maxops, red_syms, nred))
                return 0;
        return 1;
    }
    if (*nops >= maxops) return 0;
    if (body->kind == S_DECL && !body->is_array && body->init &&
        f4_is_float4_type(&body->type) && body->sym >= 0 && body->sym < KFE_MAX_SYMS) {
        const kfe_expr *in = body->init;
        /* Case 0: float4 u = ptr4[j]; */
        if (in->kind == E_INDEX && in->a && in->a->kind == E_VAR &&
            !in->a->is_global && in->a->cuda_builtin == KFE_CVAR_NONE &&
            in->a->sym >= 0 && in->a->sym < KFE_MAX_SYMS &&
            !sc->sym_varying[in->a->sym] &&
            f4_is_float4_ptr(&sc->fn->syms[in->a->sym].type) &&
            rv_is_var_sym(in->b, j_sym)) {
            f4_syms[body->sym] = 1;
            ops[*nops].op = 0; ops[*nops].dst_sym = body->sym; ops[*nops].ptr_sym = in->a->sym;
            (*nops)++;
            return 1;
        }
        /* Case 1: float4 w = make_float4(ex, ey, ez, ew); */
        if (in->kind == E_CALL && in->is_builtin && in->builtin_id == BI_MAKE_VEC &&
            in->nargs == 4 &&
            f4_expr_valid_x(in->args[0], f4_syms, sm, cid) &&
            f4_expr_symm_lane(in->args[0], in->args[1], 'y', f4_syms) &&
            f4_expr_symm_lane(in->args[0], in->args[2], 'z', f4_syms) &&
            f4_expr_symm_lane(in->args[0], in->args[3], 'w', f4_syms)) {
            f4_syms[body->sym] = 1;
            ops[*nops].op = 1; ops[*nops].dst_sym = body->sym; ops[*nops].x_expr = in->args[0];
            (*nops)++;
            return 1;
        }
        return 0;
    }
    if (body->kind == S_EXPR && body->expr && body->expr->kind == E_ASSIGN) {
        const kfe_expr *lhs = body->expr->a;
        const kfe_expr *rhs = body->expr->b;
        /* Case 2 & 3: dst4[j] = make_float4(...) OR dst4[j] = w; */
        if (body->expr->op == OP_ASSIGN && lhs && lhs->kind == E_INDEX &&
            lhs->a && lhs->a->kind == E_VAR && !lhs->a->is_global &&
            lhs->a->cuda_builtin == KFE_CVAR_NONE &&
            lhs->a->sym >= 0 && lhs->a->sym < KFE_MAX_SYMS &&
            !sc->sym_varying[lhs->a->sym] &&
            f4_is_float4_ptr(&sc->fn->syms[lhs->a->sym].type) &&
            rv_is_var_sym(lhs->b, j_sym)) {
            if (rhs && rhs->kind == E_VAR && !rhs->is_global &&
                rhs->cuda_builtin == KFE_CVAR_NONE &&
                rhs->sym >= 0 && rhs->sym < KFE_MAX_SYMS && f4_syms[rhs->sym]) {
                ops[*nops].op = 3; ops[*nops].ptr_sym = lhs->a->sym; ops[*nops].dst_sym = rhs->sym;
                (*nops)++;
                return 1;
            }
            if (rhs && rhs->kind == E_CALL && rhs->is_builtin && rhs->builtin_id == BI_MAKE_VEC &&
                rhs->nargs == 4 &&
                f4_expr_valid_x(rhs->args[0], f4_syms, sm, cid) &&
                f4_expr_symm_lane(rhs->args[0], rhs->args[1], 'y', f4_syms) &&
                f4_expr_symm_lane(rhs->args[0], rhs->args[2], 'z', f4_syms) &&
                f4_expr_symm_lane(rhs->args[0], rhs->args[3], 'w', f4_syms)) {
                ops[*nops].op = 2; ops[*nops].ptr_sym = lhs->a->sym; ops[*nops].x_expr = rhs->args[0];
                (*nops)++;
                return 1;
            }
            return 0;
        }
        /* Case 4: acc += ex + ey + ez + ew; */
        if (allow_red && body->expr->op == OP_ADD_ASG && lhs && lhs->kind == E_VAR &&
            !lhs->is_global && lhs->cuda_builtin == KFE_CVAR_NONE &&
            lhs->sym >= 0 && lhs->sym < KFE_MAX_SYMS &&
            sc->sym_varying[lhs->sym] && !sc->sym_is_shared[lhs->sym] &&
            sc->fn->syms[lhs->sym].type.base == KFE_FLOAT &&
            sc->fn->syms[lhs->sym].type.vec == 1 && !sc->fn->syms[lhs->sym].type.pointer &&
            f4_sym_is_block_summed(sm, cid, sc->fn->body, loop_st, lhs->sym)) {
            const kfe_expr *parts[4];
            if (rv_f4_split_4sum(rhs, parts) &&
                f4_expr_valid_x(parts[0], f4_syms, sm, cid) &&
                f4_expr_symm_lane(parts[0], parts[1], 'y', f4_syms) &&
                f4_expr_symm_lane(parts[0], parts[2], 'z', f4_syms) &&
                f4_expr_symm_lane(parts[0], parts[3], 'w', f4_syms)) {
                int ridx = -1, k;
                for (k = 0; k < *nred; k++) if (red_syms[k] == lhs->sym) { ridx = k; break; }
                if (ridx < 0) {
                    if (*nred >= 4) return 0;
                    ridx = (*nred)++;
                    red_syms[ridx] = lhs->sym;
                }
                ops[*nops].op = 4; ops[*nops].dst_sym = ridx; ops[*nops].x_expr = parts[0];
                (*nops)++;
                return 1;
            }
        }
    }
    return 0;
}

static void spmd_close_wave(rvctx *c, int ind, int *wave_open);

static int try_emit_f4_linear_stride(rvctx *c, const kfe_stmt *st,
                                     const stride_for_match *smf, int ind, int *wave_open)
{
    uint8_t f4_syms[KFE_MAX_SYMS];
    f4_op ops[32];
    int red_syms[4];
    int nops = 0, nred = 0, i;
    int cid = c->sm->cur_cid;

    memset(f4_syms, 0, sizeof(f4_syms));
    if (!f4_collect_ops(c->sm, cid, st, st->sbody, smf->j_sym, smf->kind == 1,
                        f4_syms, ops, &nops, 32, red_syms, &nred) || nops == 0)
        return 0;

    spmd_close_wave(c, ind, wave_open);
    sb_indent(c->out, ind); sb_printf(c->out, "{\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "int32_t _lim4 = ((int32_t)(");
    rv_emit_expr(c, smf->limit);
    sb_printf(c->out, ")) << 2;\n");

    for (i = 0; i < nred; i++) {
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "float _f4_acc%d = 0.0f;\n", i);
    }

    if (smf->kind == 1) {
        /* Block-stride covers [0 .. _lim4) contiguously in ONE unit-stride RVV loop! */
        sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "for (int32_t _ki = 0; _ki < _lim4; _ki++) {\n");
    } else if (c->spmd_contig_grid) {
        /* Contiguous [i0, i1) block partition across grid[0] -> 1 call/core, linear RVV! */
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "int32_t _n4 = _lim4 >> 2;\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "uint32_t _gx = _dim->grid[0];\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "int32_t _i0 = (_n4 > 0 && _gx > 0u) ? ((int32_t)(((uint64_t)(uint32_t)_n4 * _bx) / _gx) << 2) : 0;\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "int32_t _i1 = (_n4 > 0 && _gx > 0u) ? ((int32_t)(((uint64_t)(uint32_t)_n4 * (_bx + 1u)) / _gx) << 2) : 0;\n");
        sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "for (int32_t _ki = _i0; _ki < _i1; _ki++) {\n");
    } else {
        /* Grid-stride covers [_bx*_nt*4 .. _lim4) in chunks of (_nt*4) contiguously! */
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "int32_t _nt4 = (int32_t)(_nt << 2);\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "int32_t _gstr4 = (int32_t)(_dim->grid[0] * _nt) << 2;\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "for (int32_t _cb4 = (int32_t)(_bx * _nt) << 2; _cb4 < _lim4; _cb4 += _gstr4) {\n");
        sb_indent(c->out, ind + 2);
        sb_printf(c->out, "int32_t _kend = (_cb4 + _nt4 < _lim4) ? (_cb4 + _nt4) : _lim4;\n");
        sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
        sb_indent(c->out, ind + 2);
        sb_printf(c->out, "for (int32_t _ki = _cb4; _ki < _kend; _ki++) {\n");
    }

    {
        int bi = (smf->kind == 1 || c->spmd_contig_grid) ? (ind + 2) : (ind + 3);
        for (i = 0; i < nops; i++) {
            sb_indent(c->out, bi);
            switch (ops[i].op) {
            case 0:
                sb_printf(c->out, "float l_s%d = ((const float *)u_c%d_s%d)[_ki];\n",
                          ops[i].dst_sym, cid, ops[i].ptr_sym);
                break;
            case 1:
                sb_printf(c->out, "float l_s%d = ", ops[i].dst_sym);
                emit_f4_scalar_expr(c, ops[i].x_expr, f4_syms);
                sb_printf(c->out, ";\n");
                break;
            case 2:
                sb_printf(c->out, "((float *)u_c%d_s%d)[_ki] = ", cid, ops[i].ptr_sym);
                emit_f4_scalar_expr(c, ops[i].x_expr, f4_syms);
                sb_printf(c->out, ";\n");
                break;
            case 3:
                sb_printf(c->out, "((float *)u_c%d_s%d)[_ki] = l_s%d;\n",
                          cid, ops[i].ptr_sym, ops[i].dst_sym);
                break;
            case 4:
                sb_printf(c->out, "_f4_acc%d += ", ops[i].dst_sym);
                emit_f4_scalar_expr(c, ops[i].x_expr, f4_syms);
                sb_printf(c->out, ";\n");
                break;
            }
        }
    }

    if (smf->kind == 1 || c->spmd_contig_grid) {
        sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
    } else {
        sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
        sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
    }

    for (i = 0; i < nred; i++) {
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "_soa_c%d_s%d[0] += _f4_acc%d;\n", cid, red_syms[i], i);
    }
    sb_indent(c->out, ind); sb_printf(c->out, "}\n");
    return 1;
}

static void emit_spmd_stmt(rvctx *c, const kfe_stmt *st, int ind, int *wave_open);

static void spmd_close_wave(rvctx *c, int ind, int *wave_open)
{
    if (*wave_open) {
        sb_indent(c->out, ind);
        if (c->spmd_uses_yz && !c->spmd_wave_w0 && !c->spmd_in_warp)
            sb_printf(c->out, "} } }\n");
        else
            sb_printf(c->out, "}\n");
        *wave_open = 0;
        c->spmd_wave_open = 0;
    }
}

static void spmd_open_wave(rvctx *c, int ind, int *wave_open)
{
    if (!*wave_open) {
        const char *vprag = c->spmd_has_atomic
            ? "#if defined(__clang__)\n#pragma clang loop vectorize(enable)\n#endif\n"
            : "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n";
        if (c->spmd_in_warp) {
            sb_printf(c->out, "%s", vprag);
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (uint32_t _t = _t0; _t < _t0 + _wl; _t++) {\n");
        } else if (c->spmd_uses_yz && !c->spmd_wave_w0) {
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (uint32_t _tz = 0u; _tz < _bdimz; _tz++) {\n");
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (uint32_t _ty = 0u; _ty < _bdimy; _ty++) {\n");
            sb_printf(c->out, "%s", vprag);
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (uint32_t _tx = 0u; _tx < _bdimx; _tx++) {\n");
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "uint32_t _t = (_tz * _bdimy + _ty) * _bdimx + _tx; (void)_t;\n");
        } else {
            sb_printf(c->out, "%s", vprag);
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (uint32_t _t = 0u; _t < %s; _t++) {\n",
                      c->spmd_wave_w0 ? "_w0_len" : "_nt");
        }
        *wave_open = 1;
        c->spmd_wave_open = 1;
    }
}

static void spmd_hoist_calls_in_expr(rvctx *c, const kfe_expr *e, int ind, int *wave_open)
{
    int i;
    if (!e || c->out->failed) return;
    spmd_hoist_calls_in_expr(c, e->a, ind, wave_open);
    spmd_hoist_calls_in_expr(c, e->b, ind, wave_open);
    spmd_hoist_calls_in_expr(c, e->c, ind, wave_open);
    for (i = 0; i < e->ninit; i++) spmd_hoist_calls_in_expr(c, e->init[i], ind, wave_open);
    if (e->kind == E_CALL) {
        const sm_hoist_ent *he;
        for (i = 0; i < e->nargs; i++)
            spmd_hoist_calls_in_expr(c, e->args[i], ind, wave_open);
        he = rv_sm_find_hoist(c->sm, c->sm->cur_cid, e);
        if (he && !he->is_call) {
            /* Inline M3 SPMD warp-collective lowering using stack-local 32-lane buffer */
            int tmp_id = he->target_id;
            int has_width = (e->nargs >= 4);
            char vty[80];
            spmd_close_wave(c, ind, wave_open);
            sb_indent(c->out, ind); sb_printf(c->out, "{\n");
            if (c->spmd_in_warp) {
                sb_indent(c->out, ind + 1); sb_printf(c->out, "{\n");
            } else if (c->spmd_wave_w0) {
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "{ uint32_t _t0 = 0u, _wl = _w0_len;\n");
            } else {
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "for (uint32_t _w = 0u; _w < _nwarps; _w++) {\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "uint32_t _t0 = _w << 5, _wl = (_t0 + 32u <= _nt) ? 32u : (_nt - _t0);\n");
            }
            if (rv_is_warp_vote_builtin(e->builtin_id)) {
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "uint32_t _wm = (_wl == 32u) ? 0xffffffffu : ((1u << _wl) - 1u);\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "uint32_t _wb[32], _wa[32];\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "for (uint32_t _l = 0u; _l < _wl; _l++) { uint32_t _t = _t0 + _l; (void)_t; _wb[_l] = (");
                rv_emit_expr(c, e->args[1]);
                sb_printf(c->out, ") ? 1u : 0u; _wa[_l] = (uint32_t)(");
                rv_emit_expr(c, e->args[0]);
                sb_printf(c->out, ") & _wm; }\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "for (uint32_t _l = 0u; _l < _wl; _l++) {\n");
                sb_indent(c->out, ind + 3);
                sb_printf(c->out, "uint32_t _em = _wa[_l], _bal = 0u;\n");
                sb_indent(c->out, ind + 3);
                sb_printf(c->out, "for (uint32_t _bm = _em; _bm; ) { uint32_t _bl = (uint32_t)__builtin_ctz(_bm); _bm &= _bm - 1u; if (_wb[_bl]) _bal |= (1u << _bl); }\n");
                sb_indent(c->out, ind + 3);
                if (e->builtin_id == BI_BALLOT_SYNC)
                    sb_printf(c->out, "_soa_t%d[_t0 + _l] = _bal;\n", tmp_id);
                else if (e->builtin_id == BI_ANY_SYNC)
                    sb_printf(c->out, "_soa_t%d[_t0 + _l] = (_bal != 0u) ? 1 : 0;\n", tmp_id);
                else
                    sb_printf(c->out, "_soa_t%d[_t0 + _l] = (_bal == _em) ? 1 : 0;\n", tmp_id);
                sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
            } else {
                if (rv_emit_type_c(c, &e->type, vty, sizeof(vty)) != 0) return;
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "uint32_t _wb[32], _wa[32], _ww[32];\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "for (uint32_t _l = 0u; _l < _wl; _l++) {\n");
                sb_indent(c->out, ind + 3);
                sb_printf(c->out, "uint32_t _t = _t0 + _l; (void)_t; %s _sv = (%s)(", vty, vty);
                rv_emit_expr(c, e->args[1]);
                sb_printf(c->out, "); uint32_t _sb = 0u; __builtin_memcpy(&_sb, &_sv, sizeof(_sv) < 4u ? sizeof(_sv) : 4u); _wb[_l] = _sb;\n");
                sb_indent(c->out, ind + 3);
                sb_printf(c->out, "_wa[_l] = (uint32_t)("); rv_emit_expr(c, e->args[2]); sb_printf(c->out, "); ");
                if (has_width) {
                    sb_printf(c->out, "_ww[_l] = (uint32_t)("); rv_emit_expr(c, e->args[3]); sb_printf(c->out, ");\n");
                } else {
                    sb_printf(c->out, "_ww[_l] = 32u;\n");
                }
                sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "for (uint32_t _l = 0u; _l < _wl; _l++) {\n");
                sb_indent(c->out, ind + 3);
                sb_printf(c->out, "uint32_t _sw = _ww[_l] ? _ww[_l] : 32u, _a = _wa[_l], _sub = _l & (_sw - 1u), _sbase = _l & ~(_sw - 1u);\n");
                sb_indent(c->out, ind + 3);
                if (e->builtin_id == BI_SHFL_DOWN)
                    sb_printf(c->out, "uint32_t _src = (_sub + _a < _sw) ? (_l + _a) : _l;\n");
                else if (e->builtin_id == BI_SHFL_UP)
                    sb_printf(c->out, "uint32_t _src = (_sub >= _a) ? (_l - _a) : _l;\n");
                else if (e->builtin_id == BI_SHFL_XOR)
                    sb_printf(c->out, "uint32_t _src = _sbase | (_sub ^ (_a & (_sw - 1u)));\n");
                else
                    sb_printf(c->out, "uint32_t _src = _sbase | (_a & (_sw - 1u));\n");
                sb_indent(c->out, ind + 3);
                sb_printf(c->out, "uint32_t _rb = (_src < _wl) ? _wb[_src] : _wb[_l]; __builtin_memcpy(&_soa_t%d[_t0 + _l], &_rb, sizeof(_soa_t%d[0]) < 4u ? sizeof(_soa_t%d[0]) : 4u);\n",
                          tmp_id, tmp_id, tmp_id);
                sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
            }
            sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
            sb_indent(c->out, ind); sb_printf(c->out, "}\n");
        } else if (he && he->is_call) {
            int saved_cid = c->sm->cur_cid;
            int child_cid = he->target_id;
            const sm_scope *csc = &c->sm->scopes[child_cid];
            kfe_function *callee = csc->fn;
            int child_wave = 0;
            spmd_close_wave(c, ind, wave_open);
            /* Bind arguments */
            for (i = 0; i < callee->nparams && i < e->nargs; i++) {
                if (!csc->sym_varying[i]) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "u_c%d_s%d = ", child_cid, i);
                    rv_emit_expr(c, e->args[i]);
                    sb_printf(c->out, ";\n");
                }
            }
            {
                int any_v = 0;
                for (i = 0; i < callee->nparams && i < e->nargs; i++)
                    if (csc->sym_varying[i]) any_v = 1;
                if (any_v) {
                    sb_indent(c->out, ind);
                    if (c->spmd_in_warp)
                        sb_printf(c->out, "for (uint32_t _t = _t0; _t < _t0 + _wl; _t++) {\n");
                    else
                        sb_printf(c->out, "for (uint32_t _t = 0u; _t < %s; _t++) {\n",
                                  c->spmd_wave_w0 ? "_w0_len" : "_nt");
                    for (i = 0; i < callee->nparams && i < e->nargs; i++) {
                        if (csc->sym_varying[i]) {
                            sb_indent(c->out, ind + 1);
                            sb_printf(c->out, "_soa_c%d_s%d[_t] = ", child_cid, i);
                            rv_emit_expr(c, e->args[i]);
                            sb_printf(c->out, ";\n");
                        }
                    }
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "}\n");
                }
            }
            c->sm->cur_cid = child_cid;
            emit_spmd_stmt(c, callee->body, ind, &child_wave);
            spmd_close_wave(c, ind, &child_wave);
            if (c->sm->scopes[child_cid].used_ret_lbl) {
                sb_indent(c->out, ind);
                sb_printf(c->out, "_kfe_spmd_ret_%d:;\n", child_cid);
            }
            c->sm->cur_cid = saved_cid;
        }
    }
}

static void emit_spmd_stmt(rvctx *c, const kfe_stmt *st, int ind, int *wave_open)
{
    const sm_scope *sc = &c->sm->scopes[c->sm->cur_cid];
    int i;
    if (!st || c->out->failed) return;
    switch (st->kind) {
    case S_BLOCK: {
        int tidx = spmd_m0_tail_idx(c->prog, c->sm, c->sm->cur_cid, st, c->spmd_wave_w0);
        int lim = (tidx >= 0) ? tidx : st->nbody;
        for (i = 0; i < lim; i++)
            emit_spmd_stmt(c, st->body[i], ind, wave_open);
        if (tidx >= 0) {
            uint8_t local_map[KFE_MAX_SYMS];
            memset(local_map, 0, sizeof(local_map));
            spmd_close_wave(c, ind, wave_open);
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (uint32_t _t = 0u; _t < _nt; _t++) {\n");
            c->spmd_local = local_map;
            c->spmd_m0_ret = 1;
            c->used_ret_lbl = 0;
            for (i = tidx; i < st->nbody; i++)
                emit_spmd_inner_stmt(c, st->body[i], ind + 1);
            if (c->used_ret_lbl) {
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "_kfe_spmd_next:;\n");
            }
            c->spmd_local = NULL;
            c->spmd_m0_ret = 0;
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
        }
        break;
    }
    case S_DECL:
        if (st->sym < 0 || st->sym >= KFE_MAX_SYMS || sc->sym_is_shared[st->sym] || sc->sym_virtual[st->sym])
            break;
        if (!st->init) {
            if (sc->sym_wave_local[st->sym]) {
                char ty[80];
                if (rv_emit_type_c(c, &st->type, ty, sizeof(ty)) != 0) break;
                spmd_open_wave(c, ind, wave_open);
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "%s l_s%d;\n", ty, st->sym);
            }
            break;
        }
        if (expr_count_hoisted_calls(c->sm, c->sm->cur_cid, st->init) > 0 || expr_has_bare_shfl(st->init))
            spmd_hoist_calls_in_expr(c, st->init, ind, wave_open);
        if (c->spmd_in_warp && c->spmd_local && !st->is_array && st->type.pointer &&
            expr_is_warp_uniform(c->sm, c->sm->cur_cid, st->init, c->spmd_local)) {
            char ty[80];
            spmd_close_wave(c, ind, wave_open);
            if (rv_emit_type_c(c, &st->type, ty, sizeof(ty)) != 0) break;
            c->spmd_local[st->sym] = 1;
            sb_indent(c->out, ind);
            sb_printf(c->out, "%s l_s%d = ", ty, st->sym);
            rv_emit_expr(c, st->init);
            sb_printf(c->out, ";\n");
            break;
        }
        if (!sc->sym_varying[st->sym]) {
            spmd_close_wave(c, ind, wave_open);
            sb_indent(c->out, ind);
            sb_printf(c->out, "u_c%d_s%d = ", c->sm->cur_cid, st->sym);
            rv_emit_expr(c, st->init);
            sb_printf(c->out, ";\n");
        } else if (sc->sym_wave_local[st->sym]) {
            char ty[80];
            if (rv_emit_type_c(c, &st->type, ty, sizeof(ty)) != 0) break;
            spmd_open_wave(c, ind, wave_open);
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "%s l_s%d = ", ty, st->sym);
            rv_emit_expr(c, st->init);
            sb_printf(c->out, ";\n");
        } else {
            spmd_open_wave(c, ind, wave_open);
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "_soa_c%d_s%d[_t] = ", c->sm->cur_cid, st->sym);
            rv_emit_expr(c, st->init);
            sb_printf(c->out, ";\n");
        }
        break;
    case S_EXPR:
        if (!st->expr) break;
        if (st->expr->kind == E_CALL && st->expr->is_builtin &&
            (st->expr->builtin_id == BI_BARRIER || st->expr->builtin_id == BI_SYNCWARP)) {
            spmd_close_wave(c, ind, wave_open);
            break;
        }
        if (expr_count_hoisted_calls(c->sm, c->sm->cur_cid, st->expr) > 0 || expr_has_bare_shfl(st->expr))
            spmd_hoist_calls_in_expr(c, st->expr, ind, wave_open);
        if (st->expr->kind == E_CALL && rv_sm_find_hoist(c->sm, c->sm->cur_cid, st->expr))
            break;
        if (st->expr->kind == E_ASSIGN && st->expr->a && st->expr->a->kind == E_VAR &&
            !st->expr->a->is_global && st->expr->a->cuda_builtin == KFE_CVAR_NONE &&
            st->expr->a->sym >= 0 && st->expr->a->sym < KFE_MAX_SYMS &&
            !sc->sym_is_shared[st->expr->a->sym] && !sc->sym_varying[st->expr->a->sym]) {
            spmd_close_wave(c, ind, wave_open);
            sb_indent(c->out, ind);
            rv_emit_expr(c, st->expr);
            sb_printf(c->out, ";\n");
        } else {
            spmd_open_wave(c, ind, wave_open);
            sb_indent(c->out, ind + 1);
            rv_emit_expr(c, st->expr);
            sb_printf(c->out, ";\n");
        }
        break;
    case S_IF:
        /* Case A: Uniform early-exit (e.g. if (gridDim.x != rows) { ... return; }) */
        if (c->sm->cur_cid == 0 && !rv_stmt_has_yield(c->prog, st) &&
            !spmd_expr_is_varying(c->sm, 0, st->cond) && !st->elseb &&
            stmt_ends_with_return(st->thenb)) {
            uint8_t local_map[KFE_MAX_SYMS];
            memset(local_map, 0, sizeof(local_map));
            spmd_close_wave(c, ind, wave_open);
            sb_indent(c->out, ind);
            sb_printf(c->out, "if ("); rv_emit_expr(c, st->cond); sb_printf(c->out, ") {\n");
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "for (uint32_t _t = 0u; _t < _nt; _t++) {\n");
            c->spmd_local = local_map;
            c->spmd_m0_ret = 1;
            c->used_ret_lbl = 0;
            emit_spmd_inner_stmt(c, st->thenb, ind + 2);
            if (c->used_ret_lbl) {
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "_kfe_spmd_next:;\n");
            }
            c->spmd_local = NULL;
            c->spmd_m0_ret = 0;
            sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
            sb_indent(c->out, ind + 1); sb_printf(c->out, "return;\n");
            sb_indent(c->out, ind); sb_printf(c->out, "}\n");
            break;
        }
        /* Case B: Uniform branch (e.g. if (vec) { ... } else { ... }) */
        if (!spmd_expr_is_varying(c->sm, c->sm->cur_cid, st->cond)) {
            int tw = 0, ew = 0;
            spmd_close_wave(c, ind, wave_open);
            sb_indent(c->out, ind);
            sb_printf(c->out, "if ("); rv_emit_expr(c, st->cond); sb_printf(c->out, ") {\n");
            emit_spmd_stmt(c, st->thenb, ind + 1, &tw);
            spmd_close_wave(c, ind + 1, &tw);
            sb_indent(c->out, ind); sb_printf(c->out, "}\n");
            if (st->elseb) {
                sb_indent(c->out, ind); sb_printf(c->out, "else {\n");
                emit_spmd_stmt(c, st->elseb, ind + 1, &ew);
                spmd_close_wave(c, ind + 1, &ew);
                sb_indent(c->out, ind); sb_printf(c->out, "}\n");
            }
            break;
        }
        /* Case C: Warp-0-only yield guard (if (wid == 0) { ... warp_reduce ... }) */
        if (rv_stmt_has_yield(c->prog, st) && !st->elseb && is_wid_eq_zero(sc, st->cond)) {
            int w0_wave = 0;
            spmd_close_wave(c, ind, wave_open);
            c->spmd_wave_w0 = 1;
            emit_spmd_stmt(c, st->thenb, ind, &w0_wave);
            spmd_close_wave(c, ind, &w0_wave);
            c->spmd_wave_w0 = 0;
            break;
        }
        /* Case C2: Lane-0-only yield-free guard (`if (lane == 0) red[wid] = v;`) ->
         * execute ONLY on lane 0 of each warp (_t += 32, or _t = 0 in w0, or _t = _t0 in warp)! */
        if (!c->spmd_uses_yz && !rv_stmt_has_yield(c->prog, st) && !st->elseb &&
            is_lane_eq_zero(sc, st->cond)) {
            spmd_close_wave(c, ind, wave_open);
            if (c->spmd_in_warp) {
                sb_indent(c->out, ind);
                sb_printf(c->out, "{ uint32_t _t = _t0; (void)_t;\n");
                emit_spmd_inner_stmt(c, st->thenb, ind + 1);
                sb_indent(c->out, ind);
                sb_printf(c->out, "}\n");
            } else if (c->spmd_wave_w0) {
                sb_indent(c->out, ind);
                sb_printf(c->out, "{ uint32_t _t = 0u; (void)_t;\n");
                emit_spmd_inner_stmt(c, st->thenb, ind + 1);
                sb_indent(c->out, ind);
                sb_printf(c->out, "}\n");
            } else {
                sb_indent(c->out, ind);
                sb_printf(c->out, "for (uint32_t _t = 0u; _t < _nt; _t += 32u) {\n");
                emit_spmd_inner_stmt(c, st->thenb, ind + 1);
                sb_indent(c->out, ind);
                sb_printf(c->out, "}\n");
            }
            break;
        }
        /* Case D: Yield-free varying if -> emit inside active _t wave */
        spmd_open_wave(c, ind, wave_open);
        emit_spmd_inner_stmt(c, st, ind + 1);
        break;
    case S_FOR: {
        warp_red_match wm = rv_match_warp_reduce_for(sc, st);
        if (wm.matched) {
            int cid = c->sm->cur_cid;
            spmd_close_wave(c, ind, wave_open);
            sb_indent(c->out, ind);
            sb_printf(c->out, "{\n");
            if (wm.is_arr_loop || wm.lw_expr) {
                /* Sub-warp / SoA-array RVV reduction (e.g. GQA3 s[g] butterfly reduce) */
                if (!c->spmd_in_warp && !c->spmd_wave_w0) {
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (uint32_t _w = 0u; _w < _nwarps; _w++) {\n");
                    sb_indent(c->out, ind + 2);
                    sb_printf(c->out, "uint32_t _t0 = _w << 5, _wl = (_t0 + 32u <= _nt) ? 32u : (_nt - _t0);\n");
                } else if (c->spmd_wave_w0) {
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "{ uint32_t _t0 = 0u, _wl = _w0_len;\n");
                } else {
                    sb_indent(c->out, ind + 1); sb_printf(c->out, "{\n");
                }
                sb_indent(c->out, ind + 2);
                if (wm.lw_expr) {
                    sb_printf(c->out, "uint32_t _rlw = (uint32_t)("); rv_emit_expr(c, wm.lw_expr);
                    sb_printf(c->out, "); if (_rlw == 0u || _rlw > _wl) _rlw = _wl;\n");
                } else {
                    sb_printf(c->out, "uint32_t _rlw = _wl;\n");
                }
                if (wm.is_arr_loop) {
                    sb_indent(c->out, ind + 2);
                    sb_printf(c->out, "for (int32_t _rg = 0; _rg < (int32_t)(");
                    rv_emit_expr(c, wm.g_lim);
                    sb_printf(c->out, "); _rg++) {\n");
                    sb_indent(c->out, ind + 3);
                    sb_printf(c->out, "for (uint32_t _seg = 0u; _seg < _wl; _seg += _rlw) {\n");
                    sb_indent(c->out, ind + 4);
                    sb_printf(c->out, "uint32_t _sl = (_seg + _rlw <= _wl) ? _rlw : (_wl - _seg);\n");
                    sb_indent(c->out, ind + 4);
                    sb_printf(c->out, "float _rr = kfe_rvv_warp_sum_f32((const uint32_t *)(_soa_c%d_s%d[_rg] + _t0 + _seg), _sl);\n",
                              cid, wm.v_sym);
                    sb_indent(c->out, ind + 4);
                    if (wm.is_xor)
                        sb_printf(c->out, "for (uint32_t _k = 0u; _k < _sl; _k++) _soa_c%d_s%d[_rg][_t0 + _seg + _k] = _rr;\n", cid, wm.v_sym);
                    else
                        sb_printf(c->out, "_soa_c%d_s%d[_rg][_t0 + _seg] = _rr;\n", cid, wm.v_sym);
                    sb_indent(c->out, ind + 3); sb_printf(c->out, "}\n");
                    sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
                } else {
                    sb_indent(c->out, ind + 2);
                    sb_printf(c->out, "for (uint32_t _seg = 0u; _seg < _wl; _seg += _rlw) {\n");
                    sb_indent(c->out, ind + 3);
                    sb_printf(c->out, "uint32_t _sl = (_seg + _rlw <= _wl) ? _rlw : (_wl - _seg);\n");
                    sb_indent(c->out, ind + 3);
                    if (wm.op_kind == 0)
                        sb_printf(c->out, "float _rr = kfe_rvv_warp_sum_f32((const uint32_t *)(_soa_c%d_s%d + _t0 + _seg), _sl);\n", cid, wm.v_sym);
                    else
                        sb_printf(c->out, "float _rr = kfe_rvv_warp_max_f32((const uint32_t *)(_soa_c%d_s%d + _t0 + _seg), _sl);\n", cid, wm.v_sym);
                    sb_indent(c->out, ind + 3);
                    if (wm.is_xor)
                        sb_printf(c->out, "for (uint32_t _k = 0u; _k < _sl; _k++) _soa_c%d_s%d[_t0 + _seg + _k] = _rr;\n", cid, wm.v_sym);
                    else
                        sb_printf(c->out, "_soa_c%d_s%d[_t0 + _seg] = _rr;\n", cid, wm.v_sym);
                    sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
                }
                sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
            } else if (c->spmd_in_warp) {
                sb_indent(c->out, ind + 1);
                if (wm.op_kind == 0)
                    sb_printf(c->out, "float _rr = kfe_rvv_warp_sum_f32((const uint32_t *)(_soa_c%d_s%d + _t0), _wl);\n", cid, wm.v_sym);
                else if (wm.op_kind == 1)
                    sb_printf(c->out, "float _rr = kfe_rvv_warp_max_f32((const uint32_t *)(_soa_c%d_s%d + _t0), _wl);\n", cid, wm.v_sym);
                else {
                    sb_printf(c->out, "float _rr = ("); rv_emit_expr(c, wm.cond_expr);
                    sb_printf(c->out, ") ? kfe_rvv_warp_max_f32((const uint32_t *)(_soa_c%d_s%d + _t0), _wl) : kfe_rvv_warp_sum_f32((const uint32_t *)(_soa_c%d_s%d + _t0), _wl);\n",
                              cid, wm.v_sym, cid, wm.v_sym);
                }
                if (wm.is_xor) {
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (uint32_t _k = 0u; _k < _wl; _k++) _soa_c%d_s%d[_t0 + _k] = _rr;\n", cid, wm.v_sym);
                } else {
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "_soa_c%d_s%d[_t0] = _rr;\n", cid, wm.v_sym);
                }
            } else if (c->spmd_wave_w0) {
                sb_indent(c->out, ind + 1);
                if (wm.op_kind == 0)
                    sb_printf(c->out, "float _rr = kfe_rvv_warp_sum_f32((const uint32_t *)_soa_c%d_s%d, _w0_len);\n", cid, wm.v_sym);
                else if (wm.op_kind == 1)
                    sb_printf(c->out, "float _rr = kfe_rvv_warp_max_f32((const uint32_t *)_soa_c%d_s%d, _w0_len);\n", cid, wm.v_sym);
                else {
                    sb_printf(c->out, "float _rr = ("); rv_emit_expr(c, wm.cond_expr);
                    sb_printf(c->out, ") ? kfe_rvv_warp_max_f32((const uint32_t *)_soa_c%d_s%d, _w0_len) : kfe_rvv_warp_sum_f32((const uint32_t *)_soa_c%d_s%d, _w0_len);\n",
                              cid, wm.v_sym, cid, wm.v_sym);
                }
                if (wm.is_xor) {
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (uint32_t _t = 0u; _t < _w0_len; _t++) _soa_c%d_s%d[_t] = _rr;\n", cid, wm.v_sym);
                } else {
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "_soa_c%d_s%d[0] = _rr;\n", cid, wm.v_sym);
                }
            } else {
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "for (uint32_t _w = 0u; _w < _nwarps; _w++) {\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "uint32_t _t0 = _w << 5;\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "uint32_t _wl = (_t0 + 32u <= _nt) ? 32u : (_nt - _t0);\n");
                sb_indent(c->out, ind + 2);
                if (wm.op_kind == 0)
                    sb_printf(c->out, "float _rr = kfe_rvv_warp_sum_f32((const uint32_t *)(_soa_c%d_s%d + _t0), _wl);\n", cid, wm.v_sym);
                else if (wm.op_kind == 1)
                    sb_printf(c->out, "float _rr = kfe_rvv_warp_max_f32((const uint32_t *)(_soa_c%d_s%d + _t0), _wl);\n", cid, wm.v_sym);
                else {
                    sb_printf(c->out, "float _rr = ("); rv_emit_expr(c, wm.cond_expr);
                    sb_printf(c->out, ") ? kfe_rvv_warp_max_f32((const uint32_t *)(_soa_c%d_s%d + _t0), _wl) : kfe_rvv_warp_sum_f32((const uint32_t *)(_soa_c%d_s%d + _t0), _wl);\n",
                              cid, wm.v_sym, cid, wm.v_sym);
                }
                if (wm.is_xor) {
                    sb_indent(c->out, ind + 2);
                    sb_printf(c->out, "for (uint32_t _k = 0u; _k < _wl; _k++) _soa_c%d_s%d[_t0 + _k] = _rr;\n", cid, wm.v_sym);
                } else {
                    sb_indent(c->out, ind + 2);
                    sb_printf(c->out, "_soa_c%d_s%d[_t0] = _rr;\n", cid, wm.v_sym);
                }
                sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
            }
            sb_indent(c->out, ind); sb_printf(c->out, "}\n");
            break;
        }
        /* Warp-stride loop (e.g. gemv rows / attention_decode_gqa Q.K scores):
         * lift out of Duff's Device into per-warp SPMD + unit-stride RVV dot! */
        if (!c->spmd_wave_w0 && !c->spmd_in_warp && rv_stmt_has_yield(c->prog, st->sbody)) {
            warp_stride_match wsm = match_warp_stride_for(c->prog, c->sm, c->sm->cur_cid, st);
            if (wsm.kind != 0) {
                uint8_t wlocal[KFE_MAX_SYMS];
                int ww = 0;
                memset(wlocal, 0, sizeof(wlocal));
                wlocal[wsm.p_sym] = 1;
                spmd_close_wave(c, ind, wave_open);
                sb_indent(c->out, ind);
                sb_printf(c->out, "for (uint32_t _w = 0u; _w < _nwarps; _w++) {\n");
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "uint32_t _t0 = _w << 5;\n");
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "uint32_t _wl = (_t0 + 32u <= _nt) ? 32u : (_nt - _t0);\n");
                sb_indent(c->out, ind + 1);
                if (wsm.kind == 1)
                    sb_printf(c->out, "for (int32_t l_s%d = (int32_t)_w; l_s%d < (int32_t)(", wsm.p_sym, wsm.p_sym);
                else if (wsm.kind == 2)
                    sb_printf(c->out, "for (int32_t l_s%d = (int32_t)(((_bx * _bdimx) >> 5) + _w); l_s%d < (int32_t)(", wsm.p_sym, wsm.p_sym);
                else {
                    sb_printf(c->out, "int32_t _winit_%d; { uint32_t _t = _t0; (void)_t; _winit_%d = (int32_t)(", wsm.p_sym, wsm.p_sym);
                    rv_emit_expr(c, wsm.init_expr);
                    sb_printf(c->out, "); }\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (int32_t l_s%d = _winit_%d; l_s%d < (int32_t)(", wsm.p_sym, wsm.p_sym, wsm.p_sym);
                }
                rv_emit_expr(c, wsm.limit);
                sb_printf(c->out, "); l_s%d += (int32_t)(", wsm.p_sym);
                rv_emit_expr(c, wsm.step);
                sb_printf(c->out, ")) {\n");
                c->spmd_in_warp = 1;
                c->spmd_local = wlocal;
                emit_spmd_stmt(c, st->sbody, ind + 2, &ww);
                spmd_close_wave(c, ind + 2, &ww);
                c->spmd_in_warp = 0;
                c->spmd_local = NULL;
                sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
                sb_indent(c->out, ind); sb_printf(c->out, "}\n");
                break;
            }
        }
        /* Lane-stride dot-product loop inside a warp-stride loop:
         * `for (j = lane; j < lim; j += 32)` -> ONE contiguous unit-stride RVV loop! */
        if (c->spmd_in_warp && !rv_stmt_has_yield(c->prog, st->sbody) &&
            st->sinit && st->sinit->kind == S_DECL && !st->sinit->is_array && st->sinit->init &&
            st->scond && st->scond->kind == E_BINOP && st->scond->op == OP_LT &&
            rv_is_var_sym(st->scond->a, st->sinit->sym) && st->scond->b &&
            expr_is_warp_uniform(c->sm, c->sm->cur_cid, st->scond->b, c->spmd_local) &&
            st->sinc && st->sinc->kind == E_ASSIGN && st->sinc->op == OP_ADD_ASG &&
            rv_is_var_sym(st->sinc->a, st->sinit->sym) &&
            st->sinc->b && st->sinc->b->kind == E_CONST_INT && st->sinc->b->li == 32) {
            const kfe_expr *in = st->sinit->init;
            if (in->kind == E_CAST) in = in->a;
            int is_lane_v = (in && in->kind == E_VAR && !in->is_global &&
                             in->cuda_builtin == KFE_CVAR_NONE &&
                             in->sym >= 0 && in->sym < KFE_MAX_SYMS &&
                             (sc->sym_is_lane[in->sym] || sc->sym_is_glane[in->sym])) ||
                            is_lane_init_expr(sc, in) || is_glane_init_expr(sc, in);
            if (is_lane_v) {
                int j_sym = st->sinit->sym;
                int cid = c->sm->cur_cid;
                const kfe_stmt *b = st->sbody;
                /* Pattern 1: scalar `acc += p[j] * q[j];` */
                const kfe_stmt *b1 = b;
                while (b1 && b1->kind == S_BLOCK && b1->nbody == 1) b1 = b1->body[0];
                if (b1 && b1->kind == S_EXPR && b1->expr &&
                    b1->expr->kind == E_ASSIGN && b1->expr->op == OP_ADD_ASG &&
                    b1->expr->a && b1->expr->a->kind == E_VAR &&
                    !b1->expr->a->is_global && b1->expr->a->cuda_builtin == KFE_CVAR_NONE &&
                    b1->expr->a->sym >= 0 && b1->expr->a->sym < KFE_MAX_SYMS &&
                    sc->sym_varying[b1->expr->a->sym] && !sc->sym_is_shared[b1->expr->a->sym] &&
                    b1->expr->b && b1->expr->b->kind == E_BINOP && b1->expr->b->op == OP_MUL &&
                    b1->expr->b->a && b1->expr->b->a->kind == E_INDEX &&
                    rv_is_var_sym(b1->expr->b->a->b, j_sym) &&
                    expr_is_warp_uniform(c->sm, cid, b1->expr->b->a->a, c->spmd_local) &&
                    b1->expr->b->b && b1->expr->b->b->kind == E_INDEX &&
                    rv_is_var_sym(b1->expr->b->b->b, j_sym) &&
                    expr_is_warp_uniform(c->sm, cid, b1->expr->b->b->a, c->spmd_local)) {
                    int acc_sym = b1->expr->a->sym;
                    spmd_close_wave(c, ind, wave_open);
                    sb_indent(c->out, ind); sb_printf(c->out, "if (_wl == 32u) {\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "int32_t _wlim = (int32_t)("); rv_emit_expr(c, st->scond->b); sb_printf(c->out, ");\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "float _wacc = 0.0f;\n");
                    sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (int32_t _ki = 0; _ki < _wlim; _ki++) _wacc += (");
                    rv_emit_expr(c, b1->expr->b->a->a); sb_printf(c->out, ")[_ki] * (");
                    rv_emit_expr(c, b1->expr->b->b->a); sb_printf(c->out, ")[_ki];\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "_soa_c%d_s%d[_t0] += _wacc;\n", cid, acc_sym);
                    sb_indent(c->out, ind); sb_printf(c->out, "} else {\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (uint32_t _t = _t0; _t < _t0 + _wl; _t++) {\n");
                    emit_spmd_inner_stmt(c, st, ind + 2);
                    sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
                    sb_indent(c->out, ind); sb_printf(c->out, "}\n");
                    break;
                }
                /* Pattern 2: float4 dot `float4 a = p4[j], b = q4[j]; acc += a.x*b.x + ...;` */
                const kfe_stmt *flat[8]; int nf = 0;
                if (b && b->kind == S_BLOCK) {
                    int bi;
                    for (bi = 0; bi < b->nbody && nf < 8; bi++) {
                        const kfe_stmt *bs = b->body[bi];
                        if (bs && bs->kind == S_BLOCK && rv_is_decl_block(bs)) {
                            int bj;
                            for (bj = 0; bj < bs->nbody && nf < 8; bj++) flat[nf++] = bs->body[bj];
                        } else if (bs) {
                            flat[nf++] = bs;
                        }
                    }
                }
                if (nf == 3 &&
                    flat[0]->kind == S_DECL && f4_is_float4_type(&flat[0]->type) && flat[0]->init &&
                    flat[0]->init->kind == E_INDEX && rv_is_var_sym(flat[0]->init->b, j_sym) &&
                    expr_is_warp_uniform(c->sm, cid, flat[0]->init->a, c->spmd_local) &&
                    flat[1]->kind == S_DECL && f4_is_float4_type(&flat[1]->type) && flat[1]->init &&
                    flat[1]->init->kind == E_INDEX && rv_is_var_sym(flat[1]->init->b, j_sym) &&
                    expr_is_warp_uniform(c->sm, cid, flat[1]->init->a, c->spmd_local) &&
                    flat[2]->kind == S_EXPR && flat[2]->expr &&
                    flat[2]->expr->kind == E_ASSIGN && flat[2]->expr->op == OP_ADD_ASG &&
                    flat[2]->expr->a && flat[2]->expr->a->kind == E_VAR &&
                    !flat[2]->expr->a->is_global && flat[2]->expr->a->cuda_builtin == KFE_CVAR_NONE &&
                    flat[2]->expr->a->sym >= 0 && flat[2]->expr->a->sym < KFE_MAX_SYMS &&
                    sc->sym_varying[flat[2]->expr->a->sym]) {
                    const kfe_expr *parts[4];
                    uint8_t f4s[KFE_MAX_SYMS];
                    memset(f4s, 0, sizeof(f4s));
                    f4s[flat[0]->sym] = 1; f4s[flat[1]->sym] = 1;
                    if (rv_f4_split_4sum(flat[2]->expr->b, parts) &&
                        parts[0]->kind == E_BINOP && parts[0]->op == OP_MUL &&
                        f4_expr_symm_lane(parts[0], parts[1], 'y', f4s) &&
                        f4_expr_symm_lane(parts[0], parts[2], 'z', f4s) &&
                        f4_expr_symm_lane(parts[0], parts[3], 'w', f4s)) {
                        int acc_sym = flat[2]->expr->a->sym;
                        spmd_close_wave(c, ind, wave_open);
                        sb_indent(c->out, ind); sb_printf(c->out, "if (_wl == 32u) {\n");
                        sb_indent(c->out, ind + 1);
                        sb_printf(c->out, "int32_t _wlim4 = ((int32_t)("); rv_emit_expr(c, st->scond->b); sb_printf(c->out, ")) << 2;\n");
                        sb_indent(c->out, ind + 1);
                        sb_printf(c->out, "const float *_wp0 = (const float *)("); rv_emit_expr(c, flat[0]->init->a); sb_printf(c->out, ");\n");
                        sb_indent(c->out, ind + 1);
                        sb_printf(c->out, "const float *_wp1 = (const float *)("); rv_emit_expr(c, flat[1]->init->a); sb_printf(c->out, ");\n");
                        sb_indent(c->out, ind + 1);
                        sb_printf(c->out, "float _wacc = 0.0f;\n");
                        sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
                        sb_indent(c->out, ind + 1);
                        sb_printf(c->out, "for (int32_t _ki = 0; _ki < _wlim4; _ki++) _wacc += _wp0[_ki] * _wp1[_ki];\n");
                        sb_indent(c->out, ind + 1);
                        sb_printf(c->out, "_soa_c%d_s%d[_t0] += _wacc;\n", cid, acc_sym);
                        sb_indent(c->out, ind); sb_printf(c->out, "} else {\n");
                        sb_indent(c->out, ind + 1);
                        sb_printf(c->out, "for (uint32_t _t = _t0; _t < _t0 + _wl; _t++) {\n");
                        emit_spmd_inner_stmt(c, st, ind + 2);
                        sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
                        sb_indent(c->out, ind); sb_printf(c->out, "}\n");
                        break;
                    }
                }
            }
        }
        /* Uniform barrier/shuffle loop (e.g. argmax_f32 tree reduction, tiled shared k-loop,
         * or uniform g-loop around __shfl_xor_sync) */
        if (rv_stmt_has_yield(c->prog, st->sbody)) {
            int bw = 0;
            spmd_close_wave(c, ind, wave_open);
            if (st->sinit && st->sinit->kind == S_DECL && st->sinit->init) {
                sb_indent(c->out, ind);
                sb_printf(c->out, "u_c%d_s%d = ", c->sm->cur_cid, st->sinit->sym);
                rv_emit_expr(c, st->sinit->init);
                sb_printf(c->out, ";\n");
            }
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (; ");
            if (st->scond) rv_emit_expr(c, st->scond);
            sb_printf(c->out, "; ");
            if (st->sinc) rv_emit_expr(c, st->sinc);
            sb_printf(c->out, ") {\n");
            emit_spmd_stmt(c, st->sbody, ind + 1, &bw);
            spmd_close_wave(c, ind + 1, &bw);
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
            break;
        }
        /* Block-stride / Grid-stride loop interchange -> contiguous unit-stride RVV! */
        if (!c->spmd_wave_w0) {
            stride_for_match smf = match_stride_for(c->sm, c->sm->cur_cid, st);
            if (smf.kind != 0) {
                if (try_emit_f4_linear_stride(c, st, &smf, ind, wave_open))
                    break;
                uint8_t local_map[KFE_MAX_SYMS];
                memset(local_map, 0, sizeof(local_map));
                local_map[smf.j_sym] = 1;
                spmd_close_wave(c, ind, wave_open);
                sb_indent(c->out, ind); sb_printf(c->out, "{\n");
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "int32_t _lim_n = (int32_t)(");
                rv_emit_expr(c, smf.limit);
                sb_printf(c->out, ");\n");
                if (smf.kind == 1) {
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (int32_t _cb = 0; _cb < _lim_n; _cb += (int32_t)_nt) {\n");
                } else if (c->spmd_contig_grid) {
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "uint32_t _gx = _dim->grid[0];\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "int32_t _i0 = (_lim_n > 0 && _gx > 0u) ? (int32_t)(((uint64_t)(uint32_t)_lim_n * _bx) / _gx) : 0;\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "int32_t _i1 = (_lim_n > 0 && _gx > 0u) ? (int32_t)(((uint64_t)(uint32_t)_lim_n * (_bx + 1u)) / _gx) : 0;\n");
                    if (rv_stmt_has_user_call(st->sbody))
                        sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(disable)\n#endif\n");
                    else if (c->spmd_has_atomic)
                        sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(enable)\n#endif\n");
                    else
                        sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (int32_t l_s%d = _i0; l_s%d < _i1; l_s%d++) {\n", smf.j_sym, smf.j_sym, smf.j_sym);
                    c->spmd_local = local_map;
                    emit_spmd_inner_stmt(c, st->sbody, ind + 2);
                    c->spmd_local = NULL;
                    sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
                    sb_indent(c->out, ind); sb_printf(c->out, "}\n");
                    break;
                } else {
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "int32_t _gstr = (int32_t)(_dim->grid[0] * _nt);\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (int32_t _cb = (int32_t)(_bx * _nt); _cb < _lim_n; _cb += _gstr) {\n");
                }
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "uint32_t _wl = ((uint32_t)(_lim_n - _cb) < _nt) ? (uint32_t)(_lim_n - _cb) : _nt;\n");
                if (rv_stmt_has_user_call(st->sbody))
                    sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(disable)\n#endif\n");
                else if (c->spmd_has_atomic)
                    sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(enable)\n#endif\n");
                else
                    sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "for (uint32_t _t = 0u; _t < _wl; _t++) {\n");
                sb_indent(c->out, ind + 3);
                sb_printf(c->out, "int32_t l_s%d = _cb + (int32_t)_t;\n", smf.j_sym);
                c->spmd_local = local_map;
                emit_spmd_inner_stmt(c, st->sbody, ind + 3);
                c->spmd_local = NULL;
                sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
                sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
                sb_indent(c->out, ind); sb_printf(c->out, "}\n");
                break;
            }
        }
        /* Group-stride loop interchange (e.g. attention_decode / attention_decode_gqa V-accum):
         * `g = tid / D, d = tid % D; for (p = g; p < plen; p += groups) acc += sc[p] * V[p*S + d];`
         * -> outer `_g`, middle `p`, inner contiguous RVV `_d = 0..D-1`! */
        if (!c->spmd_uses_yz && !c->spmd_wave_w0 && !c->spmd_in_warp &&
            !rv_stmt_has_yield(c->prog, st->sbody) &&
            st->sinit && st->sinit->kind == S_DECL && !st->sinit->is_array &&
            st->sinit->init && st->sinit->init->kind == E_VAR &&
            !st->sinit->init->is_global && st->sinit->init->cuda_builtin == KFE_CVAR_NONE &&
            st->sinit->init->sym >= 0 && st->sinit->init->sym < KFE_MAX_SYMS &&
            sc->sym_div_d[st->sinit->init->sym] &&
            st->scond && st->scond->kind == E_BINOP && st->scond->op == OP_LT &&
            rv_is_var_sym(st->scond->a, st->sinit->sym) && st->scond->b &&
            !spmd_expr_is_varying(c->sm, c->sm->cur_cid, st->scond->b) &&
            st->sinc && st->sinc->kind == E_ASSIGN && st->sinc->op == OP_ADD_ASG &&
            rv_is_var_sym(st->sinc->a, st->sinit->sym) && st->sinc->b &&
            !spmd_expr_is_varying(c->sm, c->sm->cur_cid, st->sinc->b) &&
            !rv_stmt_modifies_sym_or_exits(st->sbody, st->sinit->sym)) {
            int g_sym = st->sinit->init->sym;
            int p_sym = st->sinit->sym;
            const kfe_expr *D_expr = sc->sym_div_d[g_sym];
            int d_sym = -1, si;
            for (si = 0; si < sc->fn->nsyms; si++) {
                if (sc->sym_mod_d[si] && rv_expr_same_simple(sc->sym_mod_d[si], D_expr) &&
                    !rv_stmt_modifies_sym(sc->fn->body, si)) {
                    d_sym = si; break;
                }
            }
            const kfe_stmt *b1 = st->sbody;
            while (b1 && b1->kind == S_BLOCK && b1->nbody == 1) b1 = b1->body[0];
            if (d_sym >= 0 && !rv_stmt_modifies_sym(sc->fn->body, g_sym) &&
                b1 && b1->kind == S_EXPR && b1->expr && b1->expr->kind == E_ASSIGN &&
                b1->expr->a && b1->expr->a->kind == E_VAR &&
                !b1->expr->a->is_global && b1->expr->a->cuda_builtin == KFE_CVAR_NONE &&
                !sc->sym_is_shared[b1->expr->a->sym]) {
                uint8_t local_map[KFE_MAX_SYMS];
                memset(local_map, 0, sizeof(local_map));
                local_map[p_sym] = 1;
                spmd_close_wave(c, ind, wave_open);
                sb_indent(c->out, ind); sb_printf(c->out, "{\n");
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "int32_t _gd = (int32_t)("); rv_emit_expr(c, D_expr); sb_printf(c->out, ");\n");
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "int32_t _ng = (_gd > 0) ? (int32_t)(_nt / (uint32_t)_gd) : 0;\n");
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "int32_t _glim = (int32_t)("); rv_emit_expr(c, st->scond->b); sb_printf(c->out, ");\n");
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "int32_t _gstep = (int32_t)("); rv_emit_expr(c, st->sinc->b); sb_printf(c->out, ");\n");
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "if (_gd > 0 && (uint32_t)(_ng * _gd) == _nt) {\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "for (int32_t _g = 0; _g < _ng; _g++) {\n");
                sb_indent(c->out, ind + 3);
                sb_printf(c->out, "int32_t _tbase = _g * _gd;\n");
                sb_indent(c->out, ind + 3);
                sb_printf(c->out, "for (int32_t l_s%d = _g; l_s%d < _glim; l_s%d += _gstep) {\n", p_sym, p_sym, p_sym);
                sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
                sb_indent(c->out, ind + 4);
                sb_printf(c->out, "for (int32_t _d = 0; _d < _gd; _d++) {\n");
                sb_indent(c->out, ind + 5);
                sb_printf(c->out, "uint32_t _t = (uint32_t)(_tbase + _d); (void)_t;\n");
                c->spmd_local = local_map;
                c->spmd_grp_g_sym = g_sym;
                c->spmd_grp_d_sym = d_sym;
                emit_spmd_inner_stmt(c, b1, ind + 5);
                c->spmd_local = NULL;
                c->spmd_grp_g_sym = -1;
                c->spmd_grp_d_sym = -1;
                sb_indent(c->out, ind + 4); sb_printf(c->out, "}\n");
                sb_indent(c->out, ind + 3); sb_printf(c->out, "}\n");
                sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
                sb_indent(c->out, ind + 1); sb_printf(c->out, "} else {\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "for (uint32_t _t = 0u; _t < _nt; _t++) {\n");
                emit_spmd_inner_stmt(c, st, ind + 3);
                sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
                sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
                sb_indent(c->out, ind); sb_printf(c->out, "}\n");
                break;
            }
        }
        /* Uniform yield-free for loop inside spmd_in_warp (e.g. `for (int g = 0; g < G; g++)`
         * where `g` was conservatively marked varying due to enclosing warp loop):
         * interchange `g` outside the `_t` wave so transposed SoA arrays vectorize unit-stride! */
        if (c->spmd_in_warp && !c->spmd_uses_yz && st->sinit && st->sinit->kind == S_DECL &&
            !st->sinit->is_array && st->sinit->init && !st->sinit->type.pointer &&
            expr_is_warp_uniform(c->sm, c->sm->cur_cid, st->sinit->init, c->spmd_local) &&
            !rv_stmt_modifies_sym_or_exits(st->sbody, st->sinit->sym)) {
            uint8_t glocal[KFE_MAX_SYMS];
            int gsym = st->sinit->sym;
            if (c->spmd_local) memcpy(glocal, c->spmd_local, sizeof(glocal));
            else memset(glocal, 0, sizeof(glocal));
            glocal[gsym] = 1;
            if (expr_is_warp_uniform(c->sm, c->sm->cur_cid, st->scond, glocal) &&
                expr_is_warp_uniform(c->sm, c->sm->cur_cid, st->sinc, glocal)) {
                char ty[80];
                if (rv_emit_type_c(c, &st->sinit->type, ty, sizeof(ty)) == 0) {
                    uint8_t *saved_local = c->spmd_local;
                    int gw = 0;
                    spmd_close_wave(c, ind, wave_open);
                    c->spmd_local = glocal;
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "for (%s l_s%d = ", ty, gsym);
                    rv_emit_expr(c, st->sinit->init);
                    sb_printf(c->out, "; ");
                    if (st->scond) rv_emit_expr(c, st->scond);
                    sb_printf(c->out, "; ");
                    if (st->sinc) rv_emit_expr(c, st->sinc);
                    sb_printf(c->out, ") {\n");
                    emit_spmd_stmt(c, st->sbody, ind + 1, &gw);
                    spmd_close_wave(c, ind + 1, &gw);
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "}\n");
                    c->spmd_local = saved_local;
                    break;
                }
            }
        }
        /* Uniform yield-free for loop:
         * (1) uniform body -> execute ONCE per block
         * (2) 2D/3D varying scalar-accum body -> interchange `k` outside `_tx`
         * (3) 1D uniform outer loop (e.g. `for (int g = 0; g < G; g++)`) -> interchange
         *     uniform `g` outside `_t` wave so transposed SoA arrays `_soa->cX[g][_t]`
         *     vectorize unit-stride across all lanes with wave-local registers! */
        if (!c->spmd_wave_w0 &&
            !spmd_expr_is_varying(c->sm, c->sm->cur_cid, st->scond) &&
            !spmd_expr_is_varying(c->sm, c->sm->cur_cid, st->sinc) &&
            (!st->sinit || st->sinit->kind != S_DECL ||
             !spmd_expr_is_varying(c->sm, c->sm->cur_cid, st->sinit->init))) {
            int body_v = 0;
            if (st->sbody) {
                const kfe_stmt *b = st->sbody;
                while (b && b->kind == S_BLOCK && b->nbody == 1) b = b->body[0];
                if (!c->spmd_in_warp && b && b->kind == S_EXPR && b->expr &&
                    !spmd_expr_is_varying(c->sm, c->sm->cur_cid, b->expr)) {
                    spmd_close_wave(c, ind, wave_open);
                    emit_spmd_inner_stmt(c, st, ind);
                    body_v = -1;
                } else if (!c->spmd_in_warp && c->spmd_uses_yz && st->sinit && st->sinit->kind == S_DECL &&
                           !st->sinit->is_array && st->sinit->init &&
                           b && b->kind == S_EXPR && b->expr && b->expr->kind == E_ASSIGN &&
                           b->expr->a && b->expr->a->kind == E_VAR &&
                           !b->expr->a->is_global && b->expr->a->cuda_builtin == KFE_CVAR_NONE &&
                           !sc->sym_is_shared[b->expr->a->sym] &&
                           !rv_stmt_modifies_sym_or_exits(st->sbody, st->sinit->sym)) {
                    int ksym = st->sinit->sym;
                    spmd_close_wave(c, ind, wave_open);
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "for (uint32_t _tz = 0u; _tz < _bdimz; _tz++) {\n");
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "for (uint32_t _ty = 0u; _ty < _bdimy; _ty++) {\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "u_c%d_s%d = ", c->sm->cur_cid, ksym);
                    rv_emit_expr(c, st->sinit->init);
                    sb_printf(c->out, ";\n");
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "for (; ");
                    if (st->scond) rv_emit_expr(c, st->scond);
                    sb_printf(c->out, "; ");
                    if (st->sinc) rv_emit_expr(c, st->sinc);
                    sb_printf(c->out, ") {\n");
                    sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
                    sb_indent(c->out, ind + 2);
                    sb_printf(c->out, "for (uint32_t _tx = 0u; _tx < _bdimx; _tx++) {\n");
                    sb_indent(c->out, ind + 3);
                    sb_printf(c->out, "uint32_t _t = (_tz * _bdimy + _ty) * _bdimx + _tx; (void)_t;\n");
                    emit_spmd_inner_stmt(c, b, ind + 3);
                    sb_indent(c->out, ind + 2); sb_printf(c->out, "}\n");
                    sb_indent(c->out, ind + 1); sb_printf(c->out, "}\n");
                    sb_indent(c->out, ind); sb_printf(c->out, "} }\n");
                    body_v = -1;
                } else if (!c->spmd_uses_yz && st->sinit && st->sinit->kind == S_DECL &&
                           !st->sinit->is_array && st->sinit->init &&
                           !sc->sym_varying[st->sinit->sym] &&
                           !rv_stmt_modifies_sym_or_exits(st->sbody, st->sinit->sym)) {
                    int bw = 0;
                    spmd_close_wave(c, ind, wave_open);
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "u_c%d_s%d = ", c->sm->cur_cid, st->sinit->sym);
                    rv_emit_expr(c, st->sinit->init);
                    sb_printf(c->out, ";\n");
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "for (; ");
                    if (st->scond) rv_emit_expr(c, st->scond);
                    sb_printf(c->out, "; ");
                    if (st->sinc) rv_emit_expr(c, st->sinc);
                    sb_printf(c->out, ") {\n");
                    emit_spmd_stmt(c, st->sbody, ind + 1, &bw);
                    spmd_close_wave(c, ind + 1, &bw);
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "}\n");
                    body_v = -1;
                }
            }
            if (body_v < 0) break;
        }
        spmd_open_wave(c, ind, wave_open);
        emit_spmd_inner_stmt(c, st, ind + 1);
        break;
    }
    case S_SWITCH: {
        int sw = 0;
        spmd_close_wave(c, ind, wave_open);
        sb_indent(c->out, ind);
        sb_printf(c->out, "switch (");
        rv_emit_expr(c, st->cond);
        sb_printf(c->out, ") {\n");
        emit_spmd_stmt(c, st->thenb, ind + 1, &sw);
        spmd_close_wave(c, ind + 1, &sw);
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
        break;
    }
    case S_CASE:
        spmd_close_wave(c, ind, wave_open);
        sb_indent(c->out, ind > 0 ? ind - 1 : 0);
        sb_printf(c->out, "case ");
        rv_emit_expr(c, st->expr);
        sb_printf(c->out, ":\n");
        break;
    case S_DEFAULT:
        spmd_close_wave(c, ind, wave_open);
        sb_indent(c->out, ind > 0 ? ind - 1 : 0);
        sb_printf(c->out, "default:\n");
        break;
    case S_BREAK:
        spmd_close_wave(c, ind, wave_open);
        sb_indent(c->out, ind);
        sb_printf(c->out, "break;\n");
        break;
    case S_RETURN:
        if (c->sm->cur_cid == 0) {
            spmd_close_wave(c, ind, wave_open);
            sb_indent(c->out, ind);
            sb_printf(c->out, "return;\n");
        } else {
            if (st->expr && (sc->fn->ret.base != KFE_VOID || sc->fn->ret.pointer)) {
                if (!sc->ret_varying) {
                    spmd_close_wave(c, ind, wave_open);
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "u_c%d_ret = ", c->sm->cur_cid);
                    rv_emit_expr(c, st->expr);
                    sb_printf(c->out, ";\n");
                } else {
                    spmd_open_wave(c, ind, wave_open);
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "_soa_c%d_ret[_t] = ", c->sm->cur_cid);
                    rv_emit_expr(c, st->expr);
                    sb_printf(c->out, ";\n");
                }
            }
            spmd_close_wave(c, ind, wave_open);
            c->sm->scopes[c->sm->cur_cid].used_ret_lbl = 1;
            sb_indent(c->out, ind);
            sb_printf(c->out, "goto _kfe_spmd_ret_%d;\n", c->sm->cur_cid);
        }
        break;
    default:
        spmd_open_wave(c, ind, wave_open);
        emit_spmd_inner_stmt(c, st, ind + 1);
        break;
    }
}

static int spmd_stmt_has_stride_for(const sm_state *sm, int cid, const kfe_stmt *st)
{
    int i;
    if (!st) return 0;
    if (st->kind == S_FOR && match_stride_for(sm, cid, st).kind != 0) return 1;
    if (spmd_stmt_has_stride_for(sm, cid, st->thenb) ||
        spmd_stmt_has_stride_for(sm, cid, st->elseb) ||
        spmd_stmt_has_stride_for(sm, cid, st->sbody)) return 1;
    for (i = 0; i < st->nbody; i++)
        if (spmd_stmt_has_stride_for(sm, cid, st->body[i])) return 1;
    return 0;
}

static void spmd_check_soa_arr_expr(const kfe_expr *e, uint8_t *bad, int in_index_base, int in_addr)
{
    int i;
    if (!e) return;
    if (e->kind == E_VAR && !e->is_global && e->cuda_builtin == KFE_CVAR_NONE &&
        e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
        if (!in_index_base || in_addr)
            bad[e->sym] = 1;
        return;
    }
    if (e->kind == E_UNOP && e->op == OP_ADDR) {
        spmd_check_soa_arr_expr(e->a, bad, 0, 1);
        return;
    }
    if (e->kind == E_INDEX) {
        spmd_check_soa_arr_expr(e->a, bad, 1, in_addr);
        spmd_check_soa_arr_expr(e->b, bad, 0, 0);
        return;
    }
    spmd_check_soa_arr_expr(e->a, bad, 0, 0);
    spmd_check_soa_arr_expr(e->b, bad, 0, 0);
    spmd_check_soa_arr_expr(e->c, bad, 0, 0);
    for (i = 0; i < e->nargs; i++) spmd_check_soa_arr_expr(e->args[i], bad, 0, 0);
    for (i = 0; i < e->ninit; i++) spmd_check_soa_arr_expr(e->init[i], bad, 0, 0);
}

static void spmd_check_soa_arr_stmt(const kfe_stmt *st, uint8_t *bad)
{
    int i;
    if (!st) return;
    spmd_check_soa_arr_expr(st->expr, bad, 0, 0);
    spmd_check_soa_arr_expr(st->init, bad, 0, 0);
    spmd_check_soa_arr_expr(st->cond, bad, 0, 0);
    spmd_check_soa_arr_expr(st->scond, bad, 0, 0);
    spmd_check_soa_arr_expr(st->sinc, bad, 0, 0);
    spmd_check_soa_arr_stmt(st->thenb, bad);
    spmd_check_soa_arr_stmt(st->elseb, bad);
    spmd_check_soa_arr_stmt(st->sinit, bad);
    spmd_check_soa_arr_stmt(st->sbody, bad);
    for (i = 0; i < st->nbody; i++) spmd_check_soa_arr_stmt(st->body[i], bad);
}

static void spmd_scan_soa_arrays(sm_scope *sc)
{
    uint8_t bad[KFE_MAX_SYMS];
    int s;
    memset(bad, 0, sizeof(bad));
    spmd_check_soa_arr_stmt(sc->fn->body, bad);
    for (s = 0; s < sc->fn->nsyms; s++) {
        if (!sc->sym_is_shared[s] && sc->sym_varying[s] && sc->sym_alen[s] > 0 && !bad[s])
            sc->sym_soa_arr[s] = 1;
    }
}

static int spmd_count_sym_expr(const kfe_expr *e, int sym, int *addr_taken)
{
    int i, n = 0;
    if (!e) return 0;
    if (e->kind == E_UNOP && e->op == OP_ADDR && rv_is_var_sym(e->a, sym))
        *addr_taken = 1;
    if (rv_is_var_sym(e, sym)) return 1;
    n += spmd_count_sym_expr(e->a, sym, addr_taken);
    n += spmd_count_sym_expr(e->b, sym, addr_taken);
    n += spmd_count_sym_expr(e->c, sym, addr_taken);
    for (i = 0; i < e->nargs; i++) n += spmd_count_sym_expr(e->args[i], sym, addr_taken);
    for (i = 0; i < e->ninit; i++) n += spmd_count_sym_expr(e->init[i], sym, addr_taken);
    return n;
}

static int spmd_count_sym_stmt(const kfe_stmt *st, int sym, int *addr_taken)
{
    int i, n = 0;
    if (!st) return 0;
    n += spmd_count_sym_expr(st->expr, sym, addr_taken);
    n += spmd_count_sym_expr(st->init, sym, addr_taken);
    n += spmd_count_sym_expr(st->cond, sym, addr_taken);
    n += spmd_count_sym_expr(st->scond, sym, addr_taken);
    n += spmd_count_sym_expr(st->sinc, sym, addr_taken);
    n += spmd_count_sym_stmt(st->thenb, sym, addr_taken);
    n += spmd_count_sym_stmt(st->elseb, sym, addr_taken);
    n += spmd_count_sym_stmt(st->sinit, sym, addr_taken);
    n += spmd_count_sym_stmt(st->sbody, sym, addr_taken);
    for (i = 0; i < st->nbody; i++) n += spmd_count_sym_stmt(st->body[i], sym, addr_taken);
    return n;
}

static int spmd_stmt_stays_in_wave(kfe_program *prog, const sm_state *sm, int cid, const kfe_stmt *st)
{
    const sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!st) return 1;
    switch (st->kind) {
    case S_BLOCK:
        if (!rv_is_decl_block(st)) return 0;
        for (i = 0; i < st->nbody; i++)
            if (!spmd_stmt_stays_in_wave(prog, sm, cid, st->body[i])) return 0;
        return 1;
    case S_DECL:
        if (st->sym < 0 || st->sym >= KFE_MAX_SYMS) return 0;
        if (sc->sym_is_shared[st->sym] || sc->sym_virtual[st->sym]) return 1;
        if (!sc->sym_varying[st->sym]) return 0;
        if (st->type.pointer) return 0;
        if (st->init && (expr_count_hoisted_calls(sm, cid, st->init) > 0 || expr_has_bare_shfl(st->init)))
            return 0;
        return 1;
    case S_EXPR:
        if (!st->expr) return 1;
        if (st->expr->kind == E_CALL && st->expr->is_builtin &&
            (st->expr->builtin_id == BI_BARRIER || st->expr->builtin_id == BI_SYNCWARP))
            return 0;
        if (expr_count_hoisted_calls(sm, cid, st->expr) > 0 || expr_has_bare_shfl(st->expr))
            return 0;
        if (st->expr->kind == E_ASSIGN && st->expr->a && st->expr->a->kind == E_VAR &&
            !st->expr->a->is_global && st->expr->a->cuda_builtin == KFE_CVAR_NONE &&
            st->expr->a->sym >= 0 && st->expr->a->sym < KFE_MAX_SYMS &&
            !sc->sym_is_shared[st->expr->a->sym] && !sc->sym_varying[st->expr->a->sym])
            return 0;
        return 1;
    case S_IF:
        if (rv_stmt_has_yield(prog, st) || rv_stmt_contains_return(st)) return 0;
        if (!spmd_expr_is_varying(sm, cid, st->cond)) return 0;
        if (!sm->uses_yz && !st->elseb && is_lane_eq_zero(sc, st->cond)) return 0;
        return 1;
    default:
        return 0;
    }
}

static void spmd_try_mark_wl(sm_scope *sc, const kfe_stmt *const *body, int r0, int r1, const kfe_stmt *decl)
{
    int s = decl->sym, k, total = 0, in_run = 0, addr = 0;
    if (s < sc->fn->nparams || s >= KFE_MAX_SYMS) return;
    if (sc->sym_is_shared[s] || !sc->sym_varying[s] || sc->sym_loop_local[s] || sc->sym_virtual[s]) return;
    if (sc->sym_alen[s] > 0 || sc->fn->syms[s].type.pointer) return;
    total = spmd_count_sym_stmt(sc->fn->body, s, &addr);
    if (addr) return;
    for (k = r0; k < r1; k++)
        in_run += spmd_count_sym_stmt(body[k], s, &addr);
    if (total == in_run && !addr)
        sc->sym_wave_local[s] = 1;
}

static int spmd_is_pure_vexpr(const sm_scope *sc, const kfe_expr *e, int *nodes)
{
    if (!e) return 1;
    if (++(*nodes) > 16) return 0;
    switch (e->kind) {
    case E_CONST_INT: return 1;
    case E_VAR:
        if (e->cuda_builtin != KFE_CVAR_NONE) return 1;
        if (e->is_global) return 0;
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            if (sc->sym_is_shared[e->sym]) return 0;
            if (sc->sym_virtual[e->sym]) return 1;
            if (!sc->sym_varying[e->sym] && !rv_stmt_modifies_sym(sc->fn->body, e->sym))
                return 1;
        }
        return 0;
    case E_BINOP:
    case E_UNOP:
        if (e->kind == E_UNOP && (e->op == OP_DEREF || e->op == OP_ADDR ||
                                  e->op == OP_PRE_INC || e->op == OP_PRE_DEC))
            return 0;
        return spmd_is_pure_vexpr(sc, e->a, nodes) && spmd_is_pure_vexpr(sc, e->b, nodes);
    case E_TERNARY:
        return spmd_is_pure_vexpr(sc, e->a, nodes) &&
               spmd_is_pure_vexpr(sc, e->b, nodes) &&
               spmd_is_pure_vexpr(sc, e->c, nodes);
    case E_CAST:
        return spmd_is_pure_vexpr(sc, e->a, nodes);
    case E_SWIZZLE:
        return e->nswiz == 1 && e->a && e->a->kind == E_VAR &&
               e->a->cuda_builtin != KFE_CVAR_NONE;
    default:
        return 0;
    }
}

static void spmd_try_vexpr_decl(sm_scope *sc, const kfe_stmt *d, int *changed)
{
    int s, nodes = 0;
    if (!d || d->kind != S_DECL || d->is_array || !d->init) return;
    s = d->sym;
    if (s < sc->fn->nparams || s >= KFE_MAX_SYMS) return;
    if (sc->sym_is_shared[s] || !sc->sym_varying[s] || sc->sym_loop_local[s] || sc->sym_virtual[s]) return;
    if (d->type.pointer || d->type.vec != 1 || (d->type.base != KFE_INT && d->type.base != KFE_UINT)) return;
    if (rv_stmt_modifies_sym(sc->fn->body, s)) return;
    if (spmd_is_pure_vexpr(sc, d->init, &nodes)) {
        sc->sym_virtual[s] = 7;
        sc->sym_vexpr[s] = d->init;
        *changed = 1;
    }
}

static void spmd_scan_virtual_exprs(sm_scope *sc)
{
    const kfe_stmt *b = sc->fn->body;
    int pass, i, j, changed;
    if (!b || b->kind != S_BLOCK) return;
    for (pass = 0; pass < 4; pass++) {
        changed = 0;
        for (i = 0; i < b->nbody; i++) {
            const kfe_stmt *st = b->body[i];
            if (!st) continue;
            if (st->kind == S_DECL) {
                spmd_try_vexpr_decl(sc, st, &changed);
            } else if (st->kind == S_BLOCK && rv_is_decl_block(st)) {
                for (j = 0; j < st->nbody; j++)
                    spmd_try_vexpr_decl(sc, st->body[j], &changed);
            }
        }
        if (!changed) break;
    }
}

static void spmd_scan_wave_locals(kfe_program *prog, sm_state *sm, int cid, const kfe_stmt *st, int in_warp)
{
    sm_scope *sc = &sm->scopes[cid];
    int i, k;
    if (!st) return;
    if (st->kind == S_BLOCK) {
        int tidx = spmd_m0_tail_idx(prog, sm, cid, st, 0);
        int lim = (tidx >= 0) ? tidx : st->nbody;
        i = 0;
        while (i < lim) {
            if (!spmd_stmt_stays_in_wave(prog, sm, cid, st->body[i])) {
                spmd_scan_wave_locals(prog, sm, cid, st->body[i], in_warp);
                i++;
                continue;
            }
            int r0 = i;
            while (i < lim && spmd_stmt_stays_in_wave(prog, sm, cid, st->body[i])) i++;
            int r1 = i;
            for (k = r0; k < r1; k++) {
                const kfe_stmt *s = st->body[k];
                if (s && s->kind == S_DECL) {
                    spmd_try_mark_wl(sc, (const kfe_stmt *const *)st->body, r0, r1, s);
                } else if (s && s->kind == S_BLOCK && rv_is_decl_block(s)) {
                    int dj;
                    for (dj = 0; dj < s->nbody; dj++)
                        if (s->body[dj] && s->body[dj]->kind == S_DECL)
                            spmd_try_mark_wl(sc, (const kfe_stmt *const *)st->body, r0, r1, s->body[dj]);
                }
            }
        }
        return;
    }
    if (st->kind == S_IF) {
        if (!spmd_expr_is_varying(sm, cid, st->cond) ||
            (rv_stmt_has_yield(prog, st) && !st->elseb && is_wid_eq_zero(sc, st->cond))) {
            spmd_scan_wave_locals(prog, sm, cid, st->thenb, in_warp);
            spmd_scan_wave_locals(prog, sm, cid, st->elseb, in_warp);
        }
    } else if (st->kind == S_SWITCH) {
        spmd_scan_wave_locals(prog, sm, cid, st->thenb, in_warp);
    } else if (st->kind == S_FOR) {
        if (rv_stmt_has_yield(prog, st->sbody)) {
            int nw = in_warp || (match_warp_stride_for(prog, sm, cid, st).kind != 0);
            spmd_scan_wave_locals(prog, sm, cid, st->sbody, nw);
        } else if (!sm->uses_yz && st->sinit && st->sinit->kind == S_DECL && !st->sinit->is_array &&
                   st->sinit->init && !st->sinit->type.pointer &&
                   !rv_stmt_modifies_sym_or_exits(st->sbody, st->sinit->sym)) {
            int ok_u = (!sc->sym_varying[st->sinit->sym] &&
                        !spmd_expr_is_varying(sm, cid, st->scond) &&
                        !spmd_expr_is_varying(sm, cid, st->sinc));
            if (!ok_u && in_warp) {
                uint8_t gl[KFE_MAX_SYMS];
                memset(gl, 0, sizeof(gl));
                gl[st->sinit->sym] = 1;
                if (expr_is_warp_uniform(sm, cid, st->sinit->init, NULL) &&
                    expr_is_warp_uniform(sm, cid, st->scond, gl) &&
                    expr_is_warp_uniform(sm, cid, st->sinc, gl)) {
                    ok_u = 1;
                    sc->sym_loop_local[st->sinit->sym] = 1;
                }
            }
            if (ok_u)
                spmd_scan_wave_locals(prog, sm, cid, st->sbody, in_warp);
        }
    }
}

/* Try to lower a barrier/shuffle kernel (or M0 grid-stride kernel) via SPMD
 * wave-split + SoA + loop interchange.
 * Returns 0 on success, 1 to fall back to M1/M0, -1 on hard error. */
static int spmd_expr_uses_cvar_or_gid(const sm_scope *sc, const kfe_expr *e, int allow_sym)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_VAR) {
        if (e->cuda_builtin != KFE_CVAR_NONE) return 1;
        if (!e->is_global && e->sym >= 0 && e->sym < KFE_MAX_SYMS && e->sym != allow_sym &&
            (sc->sym_is_gid[e->sym] || sc->sym_is_gstride[e->sym] ||
             sc->sym_is_tid[e->sym] || sc->sym_is_lane[e->sym] ||
             sc->sym_is_wid[e->sym] || sc->sym_is_gwarp[e->sym]))
            return 1;
    }
    if (spmd_expr_uses_cvar_or_gid(sc, e->a, allow_sym) ||
        spmd_expr_uses_cvar_or_gid(sc, e->b, allow_sym) ||
        spmd_expr_uses_cvar_or_gid(sc, e->c, allow_sym))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (spmd_expr_uses_cvar_or_gid(sc, e->args[i], allow_sym)) return 1;
    return 0;
}

/* Check if a barrier-free, SoA-free 1D SPMD kernel uses blockIdx/threadIdx/gridDim
 * ONLY inside pure 1D element grid-stride loops (j = gid; j < lim; j += gstride).
 * When true, every grid-stride loop can partition [0..lim) contiguously across grid[0]
 * and set RVK_FLAG_GRID_STRIDE (1 call/core instead of 64-256 tiny block calls/core!). */
static int spmd_is_pure_grid_stride_1d(const sm_state *sm, int cid, const kfe_stmt *st,
                                       int allow_sym, int *found)
{
    const sm_scope *sc = &sm->scopes[cid];
    int i;
    if (!st) return 1;
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            if (!spmd_is_pure_grid_stride_1d(sm, cid, st->body[i], allow_sym, found)) return 0;
        return 1;
    case S_DECL:
        if (allow_sym < 0 && st->sym >= 0 && st->sym < KFE_MAX_SYMS &&
            (sc->sym_is_gid[st->sym] || sc->sym_is_gstride[st->sym]))
            return 1;
        return !spmd_expr_uses_cvar_or_gid(sc, st->init, allow_sym);
    case S_IF:
        if (spmd_expr_uses_cvar_or_gid(sc, st->cond, allow_sym)) return 0;
        return spmd_is_pure_grid_stride_1d(sm, cid, st->thenb, allow_sym, found) &&
               spmd_is_pure_grid_stride_1d(sm, cid, st->elseb, allow_sym, found);
    case S_FOR: {
        stride_for_match m = match_stride_for(sm, cid, st);
        if (m.kind == 2 && allow_sym < 0) {
            if (spmd_expr_uses_cvar_or_gid(sc, st->scond->b, -1)) return 0;
            /* Body must depend only on loop var m.j_sym and uniform params, not raw gid/tid */
            if (!spmd_is_pure_grid_stride_1d(sm, cid, st->sbody, m.j_sym, found)) return 0;
            *found = 1;
            return 1;
        }
        return 0;
    }
    case S_EXPR:
    case S_RETURN:
        return !spmd_expr_uses_cvar_or_gid(sc, st->expr, allow_sym);
    default:
        return 0;
    }
}

int rv_emit_kernel_spmd(kfe_program *prog, kfe_function *fn, const scan_res *sr,
                        sm_state *sm, sbuf *out, struct rvk_kernel_record *rec,
                        char *why, size_t whysz, rv_trace_buf *tb)
{
    sbuf kbuf;
    rvctx c;
    int i, s, p, wave_open = 0, need_soa = 0;

    int uses_yz = rv_is_cvar_yz_stmt(fn->body);
    for (i = 1; i < sm->nscopes; i++)
        if (rv_is_cvar_yz_stmt(sm->scopes[i].fn->body)) uses_yz = 1;
    sm->uses_yz = uses_yz;

    spmd_analyze_all(sm);
    for (i = 0; i < sm->nscopes; i++)
        spmd_scan_soa_arrays(&sm->scopes[i]);
    if (!spmd_stmt_ok(prog, sm, 0, fn->body, 0, 0))
        return 1;
    for (i = 0; i < sm->nscopes; i++)
        spmd_scan_loop_locals(prog, sm, i, sm->scopes[i].fn->body);

    /* Mark unmodified tid/gid aliases as loop_local if only used to seed stride loops
     * or via direct expression; for M0 kernels require zero SoA & zero shared so _smem can be NULL. */
    for (i = 0; i < sm->nscopes; i++) {
        sm_scope *sc = &sm->scopes[i];
        kfe_function *sfn = sc->fn;
        for (s = 0; s < sfn->nsyms; s++) {
            if (sc->sym_is_shared[s] || !sc->sym_varying[s] || sc->sym_loop_local[s]) continue;
            if (sfn->syms[s].type.base == KFE_VOID && !sfn->syms[s].type.pointer) continue;
            /* Virtualize unmodified tid / lane / wid aliases (1D) and tx / ty / tz (2D/3D):
             * zero SoA [1024] storage and unit-stride indexing in 2D/3D tiled loops! */
            if (s >= sfn->nparams && !sfn->syms[s].is_array &&
                (sfn->syms[s].type.base == KFE_INT || sfn->syms[s].type.base == KFE_UINT) &&
                sfn->syms[s].type.vec == 1 && !sfn->syms[s].type.pointer &&
                !rv_stmt_modifies_sym(sfn->body, s)) {
                if (!uses_yz) {
                    if (sc->sym_is_tid[s])       { sc->sym_virtual[s] = 1; continue; }
                    else if (sc->sym_is_lane[s]) { sc->sym_virtual[s] = 2; continue; }
                    else if (sc->sym_is_wid[s])  { sc->sym_virtual[s] = 3; continue; }
                } else {
                    if (sc->sym_is_tid[s])       { sc->sym_virtual[s] = 4; continue; }
                    else if (sc->sym_is_ty[s])   { sc->sym_virtual[s] = 5; continue; }
                    else if (sc->sym_is_tz[s])   { sc->sym_virtual[s] = 6; continue; }
                }
            }
        }
    }
    for (i = 0; i < sm->nscopes; i++)
        spmd_scan_virtual_exprs(&sm->scopes[i]);
    for (i = 0; i < sm->nscopes; i++)
        spmd_scan_wave_locals(prog, sm, i, sm->scopes[i].fn->body, 0);
    for (i = 0; i < sm->nscopes; i++) {
        sm_scope *sc = &sm->scopes[i];
        kfe_function *sfn = sc->fn;
        for (s = 0; s < sfn->nsyms; s++) {
            if (sc->sym_is_shared[s] || !sc->sym_varying[s] ||
                sc->sym_loop_local[s] || sc->sym_virtual[s] || sc->sym_wave_local[s]) continue;
            if (sfn->syms[s].type.base == KFE_VOID && !sfn->syms[s].type.pointer) continue;
            need_soa = 1;
        }
        if (i > 0 && sc->ret_varying && (sfn->ret.base != KFE_VOID || sfn->ret.pointer))
            need_soa = 1;
    }
    for (i = 0; i < sm->nhoist; i++)
        if (!sm->hoist[i].is_call) need_soa = 1;

    /* If called on a barrier-free M0 kernel (sr all 0), only accept if it has a
     * grid/block-stride loop AND does not need _smem (or uses small stack SoA). */
    if (!sr->has_barrier && !sr->has_shuffle && !sr->has_shared) {
        if (!spmd_stmt_has_stride_for(sm, 0, fn->body))
            return 1;
    }

    if (rv_init_kernel_record(fn, rec, (sm->shared_bytes + 15u) & ~15u,
            (sr->has_barrier ? RVK_FLAG_HAS_BARRIER : 0u) |
            (sr->has_shuffle ? RVK_FLAG_HAS_SHUFFLE : 0u) |
            ((sr->has_shared || need_soa || sm->has_dyn_shared) ? RVK_FLAG_USES_SMEM : 0u),
            why, whysz) != 0)
        return -1;

    memset(&kbuf, 0, sizeof(kbuf));
    memset(&c, 0, sizeof(c));
    c.prog = prog; c.fn = fn; c.out = &kbuf; c.in_kernel = 1;
    c.sm = sm; c.spmd_mode = 1; c.spmd_uses_yz = uses_yz;
    c.spmd_has_atomic = sr->has_atomic;
    c.spmd_grp_g_sym = -1; c.spmd_grp_d_sym = -1;
    if (!sr->has_barrier && !sr->has_shuffle && !sr->has_shared && !sr->has_atomic &&
        !need_soa && !sm->has_dyn_shared && !uses_yz && sm->nscopes == 1) {
        int found_gs = 0;
        if (spmd_is_pure_grid_stride_1d(sm, 0, fn->body, -1, &found_gs) && found_gs) {
            c.spmd_contig_grid = 1;
            rec->flags |= RVK_FLAG_GRID_STRIDE;
        }
    }

    /* 1. Per-block __shared__ struct (placed at offset 0 of _smem / TCM) */
    uint32_t sh_padded_bytes = 0;
    sb_printf(&kbuf, "struct _kfe_sh_%s {\n", fn->name);
    if (sm->nshared == 0) {
        sb_printf(&kbuf, "    uint32_t _dummy;\n");
    } else {
        for (i = 0; i < sm->nshared; i++) {
            char ty[80];
            uint32_t esz = rv_param_size(&sm->shared[i].type);
            uint32_t nbytes = esz * (sm->shared[i].is_array ? (uint32_t)sm->shared[i].array_len : 1u);
            sh_padded_bytes = (sh_padded_bytes + 63u) & ~63u;
            sh_padded_bytes += nbytes;
            if (rv_emit_type_c(&c, &sm->shared[i].type, ty, sizeof(ty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); return -1;
            }
            if (sm->shared[i].is_array)
                sb_printf(&kbuf, "    __attribute__((aligned(64))) %s sh%d[%d];\n",
                          ty, i, sm->shared[i].array_len);
            else
                sb_printf(&kbuf, "    __attribute__((aligned(64))) %s sh%d;\n", ty, i);
        }
    }
    sb_printf(&kbuf, "};\n\n");
    rec->shared_size = (sh_padded_bytes + 63u) & ~63u;

    /* 2. Flat SPMD entry point (ZERO state machine, ZERO switch!)
     * _smem layout: [_sh (static __shared__) | _dyn_smem (extern __shared__) | compact _soa(_nt_pad)]
     * Sizing _soa to _nt_pad = (_nt + 63) & ~63 shrinks per-block working set 4x-16x
     * so static/dynamic __shared__ + _soa fit cleanly in K3 A100's 384 KiB per-core TCM. */
    rv_emit_entry_open(&kbuf, fn->name, 1);
    sb_printf(&kbuf,
        "    const uint32_t _bdimx = _dim->block[0];\n"
        "    const uint32_t _bdimy = _dim->block[1];\n"
        "    const uint32_t _bdimz = _dim->block[2];\n"
        "    const uint32_t _nt = _bdimx * _bdimy * _bdimz;\n"
        "    if (_nt == 0u || _nt > 1024u) return;\n"
        "    const uint32_t _nt_pad = (_nt + 63u) & ~63u;\n"
        "    const uint32_t _nwarps = (_nt + 31u) >> 5;\n"
        "    const uint32_t _w0_len = (_nt < 32u) ? _nt : 32u;\n"
        "    uint8_t *_sb = (uint8_t *)__builtin_assume_aligned(_smem, 64);\n"
        "    size_t _sh_sz = (sizeof(struct _kfe_sh_%s) + 63u) & ~(size_t)63u;\n"
        "    size_t _dyn_sz = ((size_t)_dim->dyn_smem_bytes + 63u) & ~(size_t)63u;\n"
        "    struct _kfe_sh_%s * __restrict__ _sh = (struct _kfe_sh_%s *)_sb;\n"
        "    void * __restrict__ _dyn_smem = (void *)(_sb + _sh_sz);\n"
        "    uint8_t *_soa_p = _sb + _sh_sz + _dyn_sz;\n"
        "    (void)_pb; (void)_dim; (void)_bx; (void)_by; (void)_bz;\n"
        "    (void)_bdimx; (void)_bdimy; (void)_bdimz; (void)_nt_pad; (void)_nwarps; (void)_w0_len;\n"
        "    (void)_sh; (void)_dyn_smem; (void)_soa_p; (void)_rt;\n",
        fn->name, fn->name, fn->name);

    /* 2b. Compact 64B-aligned __restrict__ SoA pointers carved from _soa_p */
    uint32_t soa_bpt = 0;
    for (i = 0; i < sm->nscopes; i++) {
        const sm_scope *sc = &sm->scopes[i];
        kfe_function *sfn = sc->fn;
        if (i > 0 && sc->ret_varying && (sfn->ret.base != KFE_VOID || sfn->ret.pointer)) {
            char rty[80];
            kfe_type rt = sfn->ret;
            if (!rt.pointer) rt.is_const = 0;
            if (rv_emit_type_c(&c, &rt, rty, sizeof(rty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); return -1;
            }
            soa_bpt += rv_param_size(&rt);
            sb_printf(&kbuf,
                "    %s * __restrict__ _soa_c%d_ret = (%s *)__builtin_assume_aligned(_soa_p, 64);\n"
                "    _soa_p += ((size_t)_nt_pad * sizeof(%s) + 63u) & ~(size_t)63u; (void)_soa_c%d_ret;\n",
                rty, i, rty, rty, i);
        }
        for (s = 0; s < sfn->nsyms; s++) {
            char ty[80];
            kfe_type vt;
            if (sc->sym_is_shared[s] || !sc->sym_varying[s] || sc->sym_loop_local[s] ||
                sc->sym_virtual[s] || sc->sym_wave_local[s]) continue;
            if (sfn->syms[s].type.base == KFE_VOID && !sfn->syms[s].type.pointer) continue;
            vt = sfn->syms[s].type;
            if (!vt.pointer) vt.is_const = 0;
            if (rv_emit_type_c(&c, &vt, ty, sizeof(ty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); return -1;
            }
            uint32_t esz = rv_param_size(&vt);
            if (sc->sym_alen[s] > 0 && sc->sym_soa_arr[s]) {
                soa_bpt += esz * (uint32_t)sc->sym_alen[s];
                sb_printf(&kbuf,
                    "    %s (* __restrict__ _soa_c%d_s%d)[_nt_pad] = (%s (*)[_nt_pad])__builtin_assume_aligned(_soa_p, 64);\n"
                    "    _soa_p += ((size_t)%du * (size_t)_nt_pad * sizeof(%s) + 63u) & ~(size_t)63u; (void)_soa_c%d_s%d;\n",
                    ty, i, s, ty, sc->sym_alen[s], ty, i, s);
            } else if (sc->sym_alen[s] > 0) {
                soa_bpt += esz * (uint32_t)sc->sym_alen[s];
                sb_printf(&kbuf,
                    "    %s (* __restrict__ _soa_c%d_s%d)[%d] = (%s (*)[%d])__builtin_assume_aligned(_soa_p, 64);\n"
                    "    _soa_p += ((size_t)_nt_pad * (size_t)%du * sizeof(%s) + 63u) & ~(size_t)63u; (void)_soa_c%d_s%d;\n",
                    ty, i, s, sc->sym_alen[s], ty, sc->sym_alen[s], sc->sym_alen[s], ty, i, s);
            } else {
                soa_bpt += esz;
                sb_printf(&kbuf,
                    "    %s * __restrict__ _soa_c%d_s%d = (%s *)__builtin_assume_aligned(_soa_p, 64);\n"
                    "    _soa_p += ((size_t)_nt_pad * sizeof(%s) + 63u) & ~(size_t)63u; (void)_soa_c%d_s%d;\n",
                    ty, i, s, ty, ty, i, s);
            }
        }
    }
    for (i = 0; i < sm->nhoist; i++) {
        if (!sm->hoist[i].is_call) {
            char ty[80];
            kfe_type ht = sm->hoist[i].type;
            if (!ht.pointer) ht.is_const = 0;
            if (rv_emit_type_c(&c, &ht, ty, sizeof(ty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); return -1;
            }
            soa_bpt += rv_param_size(&ht);
            sb_printf(&kbuf,
                "    %s * __restrict__ _soa_t%d = (%s *)__builtin_assume_aligned(_soa_p, 64);\n"
                "    _soa_p += ((size_t)_nt_pad * sizeof(%s) + 63u) & ~(size_t)63u; (void)_soa_t%d;\n",
                ty, sm->hoist[i].target_id, ty, ty, sm->hoist[i].target_id);
        }
    }
    rec->flags |= RVK_FLAG_COMPACT_SOA |
                  ((soa_bpt > RVK_FLAGS_SOA_MASK ? RVK_FLAGS_SOA_MASK : soa_bpt) << RVK_FLAGS_SOA_SHIFT);

    /* Unpack kernel parameters directly into uniform scalars */
    if (rv_emit_param_unpack(&c, fn, rec, "u_c0_s", 0, 1, why, whysz) != 0) {
        free(kbuf.buf); return -1;
    }
    for (p = 0; p < fn->nparams; p++) {
        if (sm->scopes[0].sym_varying[p]) {
            sb_printf(&kbuf, "    for (uint32_t _t = 0u; _t < _nt; _t++) _soa_c0_s%d[_t] = u_c0_s%d;\n", p, p);
        }
    }

    /* Declare all remaining uniform locals & uniform callee returns */
    for (i = 0; i < sm->nscopes; i++) {
        const sm_scope *sc = &sm->scopes[i];
        kfe_function *sfn = sc->fn;
        if (i > 0 && !sc->ret_varying && (sfn->ret.base != KFE_VOID || sfn->ret.pointer)) {
            char rty[80];
            kfe_type rt = sfn->ret;
            if (!rt.pointer) rt.is_const = 0;
            if (rv_emit_type_c(&c, &rt, rty, sizeof(rty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); return -1;
            }
            sb_printf(&kbuf, "    %s u_c%d_ret = 0;\n", rty, i);
        }
        for (s = (i == 0 ? fn->nparams : 0); s < sfn->nsyms; s++) {
            char ty[80];
            kfe_type ut;
            if (sc->sym_is_shared[s] || sc->sym_varying[s] || sc->sym_loop_local[s]) continue;
            if (sfn->syms[s].type.base == KFE_VOID && !sfn->syms[s].type.pointer) continue;
            ut = sfn->syms[s].type;
            if (!ut.pointer) ut.is_const = 0;
            if (rv_emit_type_c(&c, &ut, ty, sizeof(ty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); return -1;
            }
            if (!ut.pointer && (ut.vec > 1 || ut.base == KFE_STRUCT))
                sb_printf(&kbuf, "    %s u_c%d_s%d = {0};\n", ty, i, s);
            else
                sb_printf(&kbuf, "    %s u_c%d_s%d = (%s)0;\n", ty, i, s, ty);
        }
    }

    sm->cur_cid = 0;
    emit_spmd_stmt(&c, fn->body, 1, &wave_open);
    spmd_close_wave(&c, 1, &wave_open);
    sb_printf(&kbuf, "}\n\n");

    if (kbuf.failed) {
        snprintf(why, whysz, "%s", kbuf.err);
        free(kbuf.buf);
        return -1;
    }
    sb_printf(out, "%s", kbuf.buf);
    free(kbuf.buf);
    rv_trace_commit(fn->name, tb, "SPMD (flags=0x%x, contig=%d)", (unsigned)(rec->flags & 0xFFFFu), c.spmd_contig_grid);
    return 0;
}


/* ---- emit one __global__ kernel (dispatches M0 fast path or M1 SM) ------- */
/* M0 1D row-chunked loop interchange:
 * Matches classic 1D row-major inner-dot kernels such as:
 *   int idx = blockIdx.x * blockDim.x + threadIdx.x;
 *   if (idx >= LIM) return;
 *   int row = idx / N; int col = idx % N;
 *   float acc = INIT;
 *   for (int k = 0; k < K; k++) acc += A[row*K+k] * B[k*N+col];
 *   ... tail ...
 * Chunks active threads into contiguous same-row spans of <=64 elements and
 * interchanges the uniform k-loop outside the contiguous col span -> RVV FMA! */
static int m0_expr_no_tidx_or_calls(const kfe_expr *e)
{
    int i;
    if (!e) return 1;
    if (e->kind == E_VAR && e->cuda_builtin == KFE_CVAR_THREAD_IDX) return 0;
    if (e->kind == E_CALL || e->kind == E_ASSIGN) return 0;
    if (!m0_expr_no_tidx_or_calls(e->a) || !m0_expr_no_tidx_or_calls(e->b) ||
        !m0_expr_no_tidx_or_calls(e->c))
        return 0;
    for (i = 0; i < e->nargs; i++) if (!m0_expr_no_tidx_or_calls(e->args[i])) return 0;
    return 1;
}


/* One bidirectional alias-propagation step over a statement tree (S_DECL and pointer re-assigns):
 * - backward: if lhs pointer is in ptrs, add all pointer syms in rhs to ptrs;
 * - forward:  if rhs uses any pointer in ptrs, add lhs pointer to ptrs. */
int rv_try_emit_m0_rowchunk(rvctx *c, kfe_function *fn, const rv_fn_facts *facts, const scan_res *sr, rv_trace_buf *tb)
{
    const kfe_stmt *b = fn->body;
    const kfe_stmt *stmts[64];
    int nstmts = 0;
    const kfe_stmt *for_st = NULL, *acc_st = NULL, *fb = NULL;
    const kfe_stmt *pre_u[16];
    int n_pre_u = 0;
    int idx_sym = -1, row_sym = -1, col_sym = -1, acc_sym = -1, k_sym = -1;
    int for_idx = -1, i;
    const kfe_expr *lim_e = NULL, *n_e = NULL, *k_lim = NULL;
    uint8_t u_allowed[KFE_MAX_SYMS];

    if (sr->has_barrier || sr->has_shuffle || sr->has_shared || sr->has_atomic) return 0;
    if (rv_is_cvar_yz_stmt(b) || !b || b->kind != S_BLOCK || b->nbody < 2) return 0;

    memset(u_allowed, 0, sizeof(u_allowed));
    for (i = 0; i < fn->nparams && i < KFE_MAX_SYMS; i++) u_allowed[i] = 1;

    /* Flatten top-level block, unwrapping an optional trailing positive guard
     * `if (idx < LIM) { ... }` in addition to early `if (idx >= LIM) return;`. */
    for (i = 0; i < b->nbody && nstmts < 64; i++) {
        const kfe_stmt *s = b->body[i];
        if (!s || (s->kind == S_EXPR && !s->expr) || (s->kind == S_BLOCK && s->nbody == 0))
            continue;
        if (i == b->nbody - 1 && s->kind == S_IF && !s->elseb && s->cond &&
            s->cond->kind == E_BINOP && s->cond->op == OP_LT && s->thenb &&
            s->thenb->kind == S_BLOCK && idx_sym >= 0 && !lim_e &&
            rv_is_var_sym(s->cond->a, idx_sym) && rv_expr_only_syms(s->cond->b, u_allowed)) {
            lim_e = s->cond->b;
            for (int j = 0; j < s->thenb->nbody && nstmts < 64; j++)
                stmts[nstmts++] = s->thenb->body[j];
            break;
        }
        if (s->kind == S_DECL && !s->is_array && !s->type.pointer && s->type.vec == 1 &&
            idx_sym < 0 && (s->type.base == KFE_INT || s->type.base == KFE_UINT) &&
            rv_is_gid1d_expr(s->init)) {
            idx_sym = s->sym;
        } else if (s->kind == S_DECL && !s->is_array && s->init &&
                   rv_expr_only_syms(s->init, u_allowed) &&
                   s->sym >= 0 && s->sym < KFE_MAX_SYMS) {
            u_allowed[s->sym] = 1;
        }
        stmts[nstmts++] = s;
    }
    if (nstmts < 5) return 0;

    /* Reset and flexibly scan flattened statements up to the k-reduction loop */
    idx_sym = -1;
    memset(u_allowed, 0, sizeof(u_allowed));
    for (i = 0; i < fn->nparams && i < KFE_MAX_SYMS; i++) u_allowed[i] = 1;

    for (i = 0; i < nstmts && !for_st; i++) {
        const kfe_stmt *s = stmts[i];
        if (!s || (s->kind == S_EXPR && !s->expr) || (s->kind == S_BLOCK && s->nbody == 0))
            continue;
        if (s->kind == S_DECL && !s->is_array && !s->type.pointer && s->type.vec == 1 &&
            idx_sym < 0 && (s->type.base == KFE_INT || s->type.base == KFE_UINT) &&
            rv_is_gid1d_expr(s->init)) {
            idx_sym = s->sym;
        } else if (s->kind == S_IF && idx_sym >= 0 && !lim_e && !s->elseb && s->cond &&
                   s->cond->kind == E_BINOP && s->cond->op == OP_GE &&
                   rv_is_var_sym(s->cond->a, idx_sym) && rv_expr_only_syms(s->cond->b, u_allowed)) {
            const kfe_stmt *tb = s->thenb;
            while (tb && tb->kind == S_BLOCK && tb->nbody == 1) tb = tb->body[0];
            if (!tb || tb->kind != S_RETURN || tb->expr) return 0;
            lim_e = s->cond->b;
        } else if (s->kind == S_DECL && !s->is_array && !s->type.pointer && s->type.vec == 1 &&
                   idx_sym >= 0 && row_sym < 0 && s->type.base == KFE_INT && s->init &&
                   s->init->kind == E_BINOP && s->init->op == OP_DIV &&
                   rv_is_var_sym(s->init->a, idx_sym) && rv_expr_only_syms(s->init->b, u_allowed)) {
            if (n_e && !rv_expr_same_simple(s->init->b, n_e)) return 0;
            row_sym = s->sym;
            n_e = s->init->b;
        } else if (s->kind == S_DECL && !s->is_array && !s->type.pointer && s->type.vec == 1 &&
                   idx_sym >= 0 && col_sym < 0 && s->type.base == KFE_INT && s->init &&
                   s->init->kind == E_BINOP && s->init->op == OP_MOD &&
                   rv_is_var_sym(s->init->a, idx_sym) && rv_expr_only_syms(s->init->b, u_allowed)) {
            if (n_e && !rv_expr_same_simple(s->init->b, n_e)) return 0;
            col_sym = s->sym;
            n_e = s->init->b;
        } else if (s->kind == S_DECL && !s->is_array && !s->type.pointer && s->type.vec == 1 &&
                   acc_sym < 0 && s->type.base == KFE_FLOAT && s->init &&
                   rv_expr_only_syms(s->init, u_allowed) && idx_sym >= 0 && (row_sym >= 0 || col_sym >= 0)) {
            acc_sym = s->sym;
            acc_st = s;
        } else if (s->kind == S_FOR && idx_sym >= 0 && lim_e && row_sym >= 0 && col_sym >= 0 && acc_sym >= 0) {
            if (!s->sinit || s->sinit->kind != S_DECL || s->sinit->is_array ||
                s->sinit->type.base != KFE_INT || !s->sinit->init ||
                !rv_expr_only_syms(s->sinit->init, u_allowed) ||
                !s->scond || s->scond->kind != E_BINOP || s->scond->op != OP_LT ||
                !rv_is_var_sym(s->scond->a, s->sinit->sym) ||
                !rv_expr_only_syms(s->scond->b, u_allowed) || !s->sinc)
                return 0;
            k_sym = s->sinit->sym;
            k_lim = s->scond->b;
            if (!((s->sinc->kind == E_POSTOP && s->sinc->op == OP_POST_INC && rv_is_var_sym(s->sinc->a, k_sym)) ||
                  (s->sinc->kind == E_UNOP && s->sinc->op == OP_PRE_INC && rv_is_var_sym(s->sinc->a, k_sym)) ||
                  (s->sinc->kind == E_ASSIGN && s->sinc->op == OP_ADD_ASG &&
                   rv_is_var_sym(s->sinc->a, k_sym) && s->sinc->b &&
                   s->sinc->b->kind == E_CONST_INT && s->sinc->b->li == 1)))
                return 0;
            fb = s->sbody;
            while (fb && fb->kind == S_BLOCK && fb->nbody == 1) fb = fb->body[0];
            if (!fb || fb->kind != S_EXPR || !fb->expr || fb->expr->kind != E_ASSIGN ||
                !rv_is_var_sym(fb->expr->a, acc_sym))
                return 0;
            int body_ok = 0;
            if (fb->expr->op == OP_ADD_ASG && m0_expr_no_tidx_or_calls(fb->expr->b) &&
                !rv_expr_has_side_effect(fb->expr->b)) {
                body_ok = 1;
            } else if (fb->expr->op == OP_ASSIGN && fb->expr->b &&
                       fb->expr->b->kind == E_BINOP && fb->expr->b->op == OP_ADD &&
                       ((rv_is_var_sym(fb->expr->b->a, acc_sym) && m0_expr_no_tidx_or_calls(fb->expr->b->b) &&
                         !rv_expr_has_side_effect(fb->expr->b->b)) ||
                        (rv_is_var_sym(fb->expr->b->b, acc_sym) && m0_expr_no_tidx_or_calls(fb->expr->b->a) &&
                         !rv_expr_has_side_effect(fb->expr->b->a)))) {
                body_ok = 1;
            }
            if (!body_ok) return 0;
            for_st = s;
            for_idx = i;
        } else if (s->kind == S_DECL && !s->is_array && s->init &&
                   rv_expr_only_syms(s->init, u_allowed) && n_pre_u < 16) {
            pre_u[n_pre_u++] = s;
            if (s->sym >= 0 && s->sym < KFE_MAX_SYMS) u_allowed[s->sym] = 1;
        } else {
            return 0;
        }
    }
    if (!for_st || !acc_st || !lim_e || !n_e || row_sym < 0 || col_sym < 0 || acc_sym < 0)
        return 0;

    /* Ensure idx/row/col are never modified, tail has no return, and tail never writes
     * to any pointer symbol read in the k-loop or acc initializer (soundness of loop interchange). */
    if ((facts && (facts->is_mutated[idx_sym] || facts->is_mutated[row_sym] || facts->is_mutated[col_sym])) ||
        rv_stmt_modifies_sym(b, idx_sym) || rv_stmt_modifies_sym(b, row_sym) || rv_stmt_modifies_sym(b, col_sym)) {
        RV_REJECT(tb, "m0_rowchunk", "mutated idx/row/col");
        return 0;
    }
    {
        uint8_t k_read_ptrs[KFE_MAX_SYMS];
        int ch;
        memset(k_read_ptrs, 0, sizeof(k_read_ptrs));
        rv_collect_ptr_syms(fn, fb->expr, k_read_ptrs);
        rv_collect_ptr_syms(fn, acc_st->init, k_read_ptrs);
        /* Bidirectional fixed-point alias closure across pre_u and tail statements */
        do {
            ch = 0;
            for (i = 0; i < n_pre_u; i++)
                ch |= rv_alias_step_stmt(fn, pre_u[i], k_read_ptrs);
            for (i = for_idx + 1; i < nstmts; i++)
                ch |= rv_alias_step_stmt(fn, stmts[i], k_read_ptrs);
        } while (ch);
        for (i = for_idx + 1; i < nstmts; i++) {
            if (rv_stmt_contains_return(stmts[i])) return 0;
            if (rv_stmt_writes_any_ptr(stmts[i], k_read_ptrs)) return 0;
            /* Reject mutating uniform pre_u/param scalars across lanes in the tail */
            for (int us = 0; us < fn->nsyms && us < KFE_MAX_SYMS; us++)
                if (u_allowed[us] && rv_stmt_modifies_sym(stmts[i], us)) return 0;
        }
    }

    /* Emit vectorized row-chunked fast path + generic fallback */
    sb_printf(c->out, "    if (_bdimy == 1u && _bdimz == 1u) {\n");
    for (i = 0; i < n_pre_u; i++)
        rv_emit_stmt(c, pre_u[i], 2);
    sb_printf(c->out, "        int32_t _rc_n = (int32_t)("); rv_emit_expr(c, n_e); sb_printf(c->out, ");\n");
    sb_printf(c->out, "        if (_rc_n > 0) {\n");
    sb_printf(c->out, "        int32_t _rc_lim = (int32_t)("); rv_emit_expr(c, lim_e); sb_printf(c->out, ");\n");
    sb_printf(c->out, "        int32_t _rc_base = (int32_t)(_bx * _bdimx);\n");
    sb_printf(c->out, "        int32_t _rc_rem = _rc_lim - _rc_base;\n");
    sb_printf(c->out, "        if (_rc_rem > (int32_t)_bdimx) _rc_rem = (int32_t)_bdimx;\n");
    sb_printf(c->out, "        int32_t _rc_off = 0;\n");
    sb_printf(c->out, "        while (_rc_off < _rc_rem) {\n");
    sb_printf(c->out, "            int32_t _rc_idx0 = _rc_base + _rc_off;\n");
    sb_printf(c->out, "            int32_t s%d = _rc_idx0 / _rc_n;\n", row_sym);
    sb_printf(c->out, "            int32_t _rc_col0 = _rc_idx0 - s%d * _rc_n;\n", row_sym);
    sb_printf(c->out, "            int32_t _span = _rc_n - _rc_col0;\n");
    sb_printf(c->out, "            if (_span > _rc_rem - _rc_off) _span = _rc_rem - _rc_off;\n");
    {
        int rc_w = rv_cur_target()->rowchunk_width;
        if (rc_w <= 0) rc_w = 32;
        sb_printf(c->out, "            if (_span > %d) _span = %d;\n", rc_w, rc_w);
        sb_printf(c->out, "            float _acc_buf[%d];\n", rc_w);
    }
    sb_printf(c->out, "            float _acc_init = "); rv_emit_expr(c, acc_st->init); sb_printf(c->out, ";\n");
    sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
    sb_printf(c->out, "            for (int32_t _d = 0; _d < _span; _d++) _acc_buf[_d] = _acc_init;\n");
    sb_printf(c->out, "            int32_t _rc_klim = (int32_t)("); rv_emit_expr(c, k_lim); sb_printf(c->out, ");\n");
    sb_printf(c->out, "            for (int32_t s%d = (int32_t)(", k_sym); rv_emit_expr(c, for_st->sinit->init);
    sb_printf(c->out, "); s%d < _rc_klim; s%d++) {\n", k_sym, k_sym);
    sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety)\n#endif\n");
    sb_printf(c->out, "                for (int32_t _d = 0; _d < _span; _d++) {\n");
    sb_printf(c->out, "                    int32_t s%d = _rc_idx0 + _d; (void)s%d;\n", idx_sym, idx_sym);
    sb_printf(c->out, "                    int32_t s%d = _rc_col0 + _d; (void)s%d;\n", col_sym, col_sym);
    {
        rv_emit_env _rc_env;
        memset(&_rc_env, 0, sizeof(_rc_env));
        _rc_env.fn = fn;
        _rc_env.m0_acc_sym_p1 = acc_sym + 1;
        sb_printf(c->out, "                    ");
        rv_emit_expr_env(c, &_rc_env, fb->expr);
        sb_printf(c->out, ";\n");
    }
    sb_printf(c->out, "                }\n");
    sb_printf(c->out, "            }\n");
    sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(enable)\n#endif\n");
    sb_printf(c->out, "            for (int32_t _d = 0; _d < _span; _d++) {\n");
    sb_printf(c->out, "                int32_t s%d = _rc_idx0 + _d; (void)s%d;\n", idx_sym, idx_sym);
    sb_printf(c->out, "                int32_t s%d = _rc_col0 + _d; (void)s%d;\n", col_sym, col_sym);
    sb_printf(c->out, "                float s%d = _acc_buf[_d]; (void)s%d;\n", acc_sym, acc_sym);
    for (i = for_idx + 1; i < nstmts; i++)
        rv_emit_stmt(c, stmts[i], 4);
    sb_printf(c->out, "            }\n");
    sb_printf(c->out, "            _rc_off += _span;\n");
    sb_printf(c->out, "        }\n");
    sb_printf(c->out, "        return;\n");
    sb_printf(c->out, "        }\n");
    sb_printf(c->out, "    }\n");
    return 1;
}
