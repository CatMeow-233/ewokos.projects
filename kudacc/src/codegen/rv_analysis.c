/*
 * rv_analysis.c - Shared AST Symbol Facts & pattern analysis layer for kudacc.
 *
 * Provides a single lightweight analysis pass per function (rv_analyze_func)
 * producing Def-Use / Single-Assignment, Uniformity, Thread-ID role, and
 * Pointer-Root/Const facts, plus shared static integer range analysis,
 * warp reduction matchers, and bidirectional pointer-alias closure.
 *
 * SPDX-License-Identifier: MIT
 */
#include "rv_analysis.h"
#include "../kfe/kfe_builtins.h"

#include <string.h>

/* ---- Program lookup & builtin classification ----------------------------- */

int rv_find_struct_idx(kfe_program *p, const kfe_struct *st)
{
    int i;
    for (i = 0; i < p->nstructs; i++)
        if (p->structs[i] == st) return i;
    return -1;
}

int rv_find_func_idx(kfe_program *p, const kfe_function *fn)
{
    int i;
    for (i = 0; i < p->nfuncs; i++)
        if (p->funcs[i] == fn) return i;
    return -1;
}

int rv_is_shfl_builtin(int id)
{
    return id == BI_SHFL || id == BI_SHFL_XOR ||
           id == BI_SHFL_DOWN || id == BI_SHFL_UP;
}

int rv_is_warp_vote_builtin(int id)
{
    return id == BI_BALLOT_SYNC || id == BI_ANY_SYNC || id == BI_ALL_SYNC;
}

int rv_is_warp_collective_builtin(int id)
{
    return rv_is_shfl_builtin(id) || rv_is_warp_vote_builtin(id);
}

int rv_is_atomic_builtin(int id)
{
    return id == BI_ATOMIC_ADD || id == BI_ATOMIC_SUB || id == BI_ATOMIC_EXCH ||
           id == BI_ATOMIC_MIN || id == BI_ATOMIC_MAX || id == BI_ATOMIC_AND ||
           id == BI_ATOMIC_OR  || id == BI_ATOMIC_XOR || id == BI_ATOMIC_CAS;
}

/* ---- Interprocedural feature scanner ------------------------------------- */

void rv_scan_expr(kfe_program *prog, const kfe_expr *e, scan_res *r)
{
    int i;
    if (!e) return;
    if (e->kind == E_VAR && e->is_global && e->gindex >= 0 &&
        e->gindex < prog->nglobals && prog->globals[e->gindex].is_extern_shared) {
        r->has_shared = 1;
    }
    if (e->kind == E_CALL) {
        if (e->is_builtin) {
            if (e->builtin_id == BI_BARRIER || e->builtin_id == BI_SYNCWARP)
                r->has_barrier = 1;
            else if (rv_is_warp_collective_builtin(e->builtin_id))
                r->has_shuffle = 1;
            else if (rv_is_atomic_builtin(e->builtin_id))
                r->has_atomic = 1;
        } else if (e->callee && e->callee->body) {
            int fi = rv_find_func_idx(prog, e->callee);
            if (fi >= 0 && fi < 256 && !r->visited[fi]) {
                r->visited[fi] = 1;
                rv_scan_stmt(prog, e->callee->body, r);
            }
        }
        for (i = 0; i < e->nargs; i++)
            rv_scan_expr(prog, e->args[i], r);
    }
    rv_scan_expr(prog, e->a, r);
    rv_scan_expr(prog, e->b, r);
    rv_scan_expr(prog, e->c, r);
    for (i = 0; i < e->ninit; i++)
        rv_scan_expr(prog, e->init[i], r);
}

void rv_scan_stmt(kfe_program *prog, const kfe_stmt *st, scan_res *r)
{
    int i;
    if (!st) return;
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            rv_scan_stmt(prog, st->body[i], r);
        break;
    case S_DECL:
        if (st->type.as == KFE_AS_LOCAL)
            r->has_shared = 1;
        rv_scan_expr(prog, st->init, r);
        break;
    case S_EXPR:
    case S_RETURN:
    case S_CASE:
        rv_scan_expr(prog, st->expr, r);
        break;
    case S_IF:
    case S_WHILE:
    case S_DOWHILE:
    case S_SWITCH:
        rv_scan_expr(prog, st->cond, r);
        rv_scan_stmt(prog, st->thenb, r);
        rv_scan_stmt(prog, st->elseb, r);
        break;
    case S_FOR:
        rv_scan_stmt(prog, st->sinit, r);
        rv_scan_expr(prog, st->scond, r);
        rv_scan_expr(prog, st->sinc, r);
        rv_scan_stmt(prog, st->sbody, r);
        break;
    default:
        break;
    }
}

int rv_func_needs_sm(kfe_program *prog, const kfe_function *fn)
{
    scan_res sr;
    int fi;
    if (!fn || !fn->body) return 0;
    memset(&sr, 0, sizeof(sr));
    fi = rv_find_func_idx(prog, fn);
    if (fi >= 0 && fi < 256) sr.visited[fi] = 1;
    rv_scan_stmt(prog, fn->body, &sr);
    return sr.has_barrier || sr.has_shuffle || sr.has_shared;
}

int rv_stmt_has_yield(kfe_program *prog, const kfe_stmt *st)
{
    scan_res sr;
    memset(&sr, 0, sizeof(sr));
    rv_scan_stmt(prog, st, &sr);
    return sr.has_barrier || sr.has_shuffle;
}

/* ---- Shared AST predicates ----------------------------------------------- */

int rv_is_var_sym(const kfe_expr *e, int sym)
{
    while (e && e->kind == E_CAST) e = e->a;
    return e && e->kind == E_VAR && !e->is_global &&
           e->cuda_builtin == KFE_CVAR_NONE && e->sym == sym;
}

static char analysis_swiz_field(char ch)
{
    if (ch == 'r' || ch == 0) return 'x';
    if (ch == 'g' || ch == 1) return 'y';
    if (ch == 'b' || ch == 2) return 'z';
    if (ch == 'a' || ch == 3) return 'w';
    return ch;
}

static int is_cvar_comp(const kfe_expr *e, int cvar, char comp)
{
    while (e && e->kind == E_CAST) e = e->a;
    return e && e->kind == E_SWIZZLE && e->nswiz == 1 &&
           analysis_swiz_field(e->swizzle[0]) == comp &&
           e->a && e->a->kind == E_VAR && e->a->cuda_builtin == cvar;
}

int rv_is_cvar_x(const kfe_expr *e, int cvar)
{
    return is_cvar_comp(e, cvar, 'x');
}

int rv_is_bx_bdimx_mul(const kfe_expr *e)
{
    while (e && e->kind == E_CAST) e = e->a;
    if (!e || e->kind != E_BINOP || e->op != OP_MUL) return 0;
    return (rv_is_cvar_x(e->a, KFE_CVAR_BLOCK_IDX) && rv_is_cvar_x(e->b, KFE_CVAR_BLOCK_DIM)) ||
           (rv_is_cvar_x(e->b, KFE_CVAR_BLOCK_IDX) && rv_is_cvar_x(e->a, KFE_CVAR_BLOCK_DIM));
}

int rv_is_gdim_bdim_mul(const kfe_expr *e)
{
    while (e && e->kind == E_CAST) e = e->a;
    if (!e || e->kind != E_BINOP || e->op != OP_MUL) return 0;
    return (rv_is_cvar_x(e->a, KFE_CVAR_GRID_DIM) && rv_is_cvar_x(e->b, KFE_CVAR_BLOCK_DIM)) ||
           (rv_is_cvar_x(e->b, KFE_CVAR_GRID_DIM) && rv_is_cvar_x(e->a, KFE_CVAR_BLOCK_DIM));
}

int rv_is_gid1d_expr(const kfe_expr *e)
{
    while (e && e->kind == E_CAST) e = e->a;
    if (!e || e->kind != E_BINOP || e->op != OP_ADD) return 0;
    return (rv_is_bx_bdimx_mul(e->a) && rv_is_cvar_x(e->b, KFE_CVAR_THREAD_IDX)) ||
           (rv_is_bx_bdimx_mul(e->b) && rv_is_cvar_x(e->a, KFE_CVAR_THREAD_IDX));
}

int rv_is_cvar_yz_expr(const kfe_expr *e)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_SWIZZLE && e->a && e->a->kind == E_VAR &&
        e->a->cuda_builtin == KFE_CVAR_THREAD_IDX) {
        for (i = 0; i < e->nswiz; i++) {
            char f = analysis_swiz_field(e->swizzle[i]);
            if (f != 'x') return 1;
        }
    }
    if (rv_is_cvar_yz_expr(e->a) || rv_is_cvar_yz_expr(e->b) || rv_is_cvar_yz_expr(e->c))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (rv_is_cvar_yz_expr(e->args[i])) return 1;
    for (i = 0; i < e->ninit; i++)
        if (rv_is_cvar_yz_expr(e->init[i])) return 1;
    return 0;
}

int rv_is_cvar_yz_stmt(const kfe_stmt *st)
{
    int i;
    if (!st) return 0;
    if (rv_is_cvar_yz_expr(st->expr) || rv_is_cvar_yz_expr(st->init) ||
        rv_is_cvar_yz_expr(st->cond) || rv_is_cvar_yz_expr(st->scond) ||
        rv_is_cvar_yz_expr(st->sinc))
        return 1;
    if (rv_is_cvar_yz_stmt(st->thenb) || rv_is_cvar_yz_stmt(st->elseb) ||
        rv_is_cvar_yz_stmt(st->sinit) || rv_is_cvar_yz_stmt(st->sbody))
        return 1;
    for (i = 0; i < st->nbody; i++)
        if (rv_is_cvar_yz_stmt(st->body[i])) return 1;
    return 0;
}

int rv_expr_uses_sym(const kfe_expr *e, int sym)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_VAR && !e->is_global && e->cuda_builtin == KFE_CVAR_NONE && e->sym == sym)
        return 1;
    if (rv_expr_uses_sym(e->a, sym) || rv_expr_uses_sym(e->b, sym) || rv_expr_uses_sym(e->c, sym))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (rv_expr_uses_sym(e->args[i], sym)) return 1;
    for (i = 0; i < e->ninit; i++)
        if (rv_expr_uses_sym(e->init[i], sym)) return 1;
    return 0;
}

int rv_stmt_uses_sym(const kfe_stmt *st, int sym)
{
    int i;
    if (!st) return 0;
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            if (rv_stmt_uses_sym(st->body[i], sym)) return 1;
        return 0;
    case S_DECL:
        return rv_expr_uses_sym(st->init, sym);
    case S_EXPR:
    case S_RETURN:
    case S_CASE:
        return rv_expr_uses_sym(st->expr, sym);
    case S_FOR:
        return rv_stmt_uses_sym(st->sinit, sym) ||
               rv_expr_uses_sym(st->scond, sym) ||
               rv_expr_uses_sym(st->sinc, sym) ||
               rv_stmt_uses_sym(st->sbody, sym);
    case S_IF:
    case S_WHILE:
    case S_DOWHILE:
    case S_SWITCH:
        return rv_expr_uses_sym(st->cond, sym) ||
               rv_stmt_uses_sym(st->thenb, sym) ||
               rv_stmt_uses_sym(st->elseb, sym);
    default:
        return 0;
    }
}

int rv_expr_only_syms(const kfe_expr *e, const uint8_t *allowed)
{
    int i;
    if (!e) return 1;
    if (e->kind == E_VAR) {
        if (e->cuda_builtin != KFE_CVAR_NONE) return 0;
        if (e->is_global) return 1;
        return e->sym >= 0 && e->sym < KFE_MAX_SYMS && allowed[e->sym];
    }
    if (!rv_expr_only_syms(e->a, allowed) || !rv_expr_only_syms(e->b, allowed) ||
        !rv_expr_only_syms(e->c, allowed))
        return 0;
    for (i = 0; i < e->nargs; i++)
        if (!rv_expr_only_syms(e->args[i], allowed)) return 0;
    for (i = 0; i < e->ninit; i++)
        if (!rv_expr_only_syms(e->init[i], allowed)) return 0;
    return 1;
}

int rv_expr_has_side_effect(const kfe_expr *e)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_ASSIGN || e->kind == E_POSTOP) return 1;
    if (e->kind == E_UNOP && (e->op == OP_PRE_INC || e->op == OP_PRE_DEC)) return 1;
    if (rv_expr_has_side_effect(e->a) || rv_expr_has_side_effect(e->b) ||
        rv_expr_has_side_effect(e->c))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (rv_expr_has_side_effect(e->args[i])) return 1;
    for (i = 0; i < e->ninit; i++)
        if (rv_expr_has_side_effect(e->init[i])) return 1;
    return 0;
}

static int lhs_root_sym(const kfe_expr *lhs)
{
    while (lhs && (lhs->kind == E_FIELD || lhs->kind == E_SWIZZLE || lhs->kind == E_CAST))
        lhs = lhs->a;
    if (lhs && lhs->kind == E_VAR && !lhs->is_global && lhs->cuda_builtin == KFE_CVAR_NONE)
        return lhs->sym;
    return -1;
}

int rv_expr_modifies_sym(const kfe_expr *e, int sym)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_ASSIGN || e->kind == E_POSTOP ||
        (e->kind == E_UNOP && (e->op == OP_PRE_INC || e->op == OP_PRE_DEC || e->op == OP_ADDR))) {
        if (lhs_root_sym(e->a) == sym) return 1;
    }
    if (rv_expr_modifies_sym(e->a, sym) || rv_expr_modifies_sym(e->b, sym) ||
        rv_expr_modifies_sym(e->c, sym))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (rv_expr_modifies_sym(e->args[i], sym)) return 1;
    for (i = 0; i < e->ninit; i++)
        if (rv_expr_modifies_sym(e->init[i], sym)) return 1;
    return 0;
}

int rv_stmt_modifies_sym(const kfe_stmt *st, int sym)
{
    int i;
    if (!st) return 0;
    if (rv_expr_modifies_sym(st->expr, sym) || rv_expr_modifies_sym(st->init, sym) ||
        rv_expr_modifies_sym(st->cond, sym) || rv_expr_modifies_sym(st->scond, sym) ||
        rv_expr_modifies_sym(st->sinc, sym))
        return 1;
    if (rv_stmt_modifies_sym(st->thenb, sym) || rv_stmt_modifies_sym(st->elseb, sym) ||
        rv_stmt_modifies_sym(st->sinit, sym) || rv_stmt_modifies_sym(st->sbody, sym))
        return 1;
    for (i = 0; i < st->nbody; i++)
        if (rv_stmt_modifies_sym(st->body[i], sym)) return 1;
    return 0;
}

int rv_stmt_modifies_sym_or_exits(const kfe_stmt *st, int sym)
{
    int i;
    if (!st) return 0;
    if (st->kind == S_RETURN || st->kind == S_BREAK || st->kind == S_CONTINUE)
        return 1;
    if (rv_expr_modifies_sym(st->expr, sym) || rv_expr_modifies_sym(st->init, sym) ||
        rv_expr_modifies_sym(st->cond, sym) || rv_expr_modifies_sym(st->scond, sym) ||
        rv_expr_modifies_sym(st->sinc, sym))
        return 1;
    if (rv_stmt_modifies_sym_or_exits(st->thenb, sym) ||
        rv_stmt_modifies_sym_or_exits(st->elseb, sym) ||
        rv_stmt_modifies_sym_or_exits(st->sinit, sym) ||
        rv_stmt_modifies_sym_or_exits(st->sbody, sym))
        return 1;
    for (i = 0; i < st->nbody; i++)
        if (rv_stmt_modifies_sym_or_exits(st->body[i], sym)) return 1;
    return 0;
}

int rv_expr_modifies_any_in(const kfe_expr *e, const uint8_t *mask)
{
    int i, rs;
    if (!e) return 0;
    if (e->kind == E_ASSIGN || e->kind == E_POSTOP ||
        (e->kind == E_UNOP && (e->op == OP_PRE_INC || e->op == OP_PRE_DEC || e->op == OP_ADDR))) {
        rs = lhs_root_sym(e->a);
        if (rs >= 0 && rs < KFE_MAX_SYMS && mask[rs]) return 1;
    }
    if (rv_expr_modifies_any_in(e->a, mask) || rv_expr_modifies_any_in(e->b, mask) ||
        rv_expr_modifies_any_in(e->c, mask))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (rv_expr_modifies_any_in(e->args[i], mask)) return 1;
    for (i = 0; i < e->ninit; i++)
        if (rv_expr_modifies_any_in(e->init[i], mask)) return 1;
    return 0;
}

int rv_stmt_contains_return(const kfe_stmt *st)
{
    int i;
    if (!st) return 0;
    if (st->kind == S_RETURN) return 1;
    if (rv_stmt_contains_return(st->thenb) || rv_stmt_contains_return(st->elseb) ||
        rv_stmt_contains_return(st->sinit) || rv_stmt_contains_return(st->sbody))
        return 1;
    for (i = 0; i < st->nbody; i++)
        if (rv_stmt_contains_return(st->body[i])) return 1;
    return 0;
}

int rv_expr_same_simple(const kfe_expr *a, const kfe_expr *b)
{
    if (a == b) return 1;
    if (!a || !b || a->kind != b->kind) return 0;
    switch (a->kind) {
    case E_CONST_INT:   return a->li == b->li;
    case E_CONST_FLOAT: return a->ld == b->ld;
    case E_VAR:
        return a->is_global == b->is_global && a->gindex == b->gindex &&
               a->cuda_builtin == b->cuda_builtin && a->sym == b->sym;
    case E_CAST:        return rv_expr_same_simple(a->a, b->a);
    case E_SWIZZLE:
        if (a->nswiz != b->nswiz) return 0;
        for (int i = 0; i < a->nswiz; i++)
            if (analysis_swiz_field(a->swizzle[i]) != analysis_swiz_field(b->swizzle[i])) return 0;
        return rv_expr_same_simple(a->a, b->a);
    case E_INDEX:
        return rv_expr_same_simple(a->a, b->a) && rv_expr_same_simple(a->b, b->b);
    case E_FIELD:
        return a->field_index == b->field_index && rv_expr_same_simple(a->a, b->a);
    case E_BINOP:
        return a->op == b->op && rv_expr_same_simple(a->a, b->a) && rv_expr_same_simple(a->b, b->b);
    case E_UNOP:
        return a->op == b->op && rv_expr_same_simple(a->a, b->a);
    default:
        return 0;
    }
}

/* ---- Shared Warp / Shift-Div / Lane-0 / Butterfly Reduction helpers ------ */

int rv_is_warp_shfl_call(const kfe_expr *e, int v_sym, int o_sym, int *is_xor_out)
{
    if (!e || e->kind != E_CALL || !e->is_builtin) return 0;
    if (e->builtin_id != BI_SHFL_DOWN && e->builtin_id != BI_SHFL_XOR) return 0;
    if (e->nargs < 3) return 0;
    if (!rv_is_var_sym(e->args[1], v_sym) || !rv_is_var_sym(e->args[2], o_sym))
        return 0;
    if (e->nargs >= 4 && !(e->args[3]->kind == E_CONST_INT && e->args[3]->li == 32))
        return 0;
    if (is_xor_out) *is_xor_out = (e->builtin_id == BI_SHFL_XOR);
    return 1;
}

int rv_is_shr5_or_div32(const kfe_expr *e, int sym)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return rv_is_shr5_or_div32(e->a, sym);
    if (e->kind != E_BINOP) return 0;
    if ((e->op == OP_SHR && e->b && e->b->kind == E_CONST_INT && e->b->li == 5) ||
        (e->op == OP_DIV && e->b && e->b->kind == E_CONST_INT && e->b->li == 32)) {
        if (sym >= 0) return rv_is_var_sym(e->a, sym);
        if (sym == -2) return rv_is_gid1d_expr(e->a);
        if (sym == -3) return rv_is_cvar_x(e->a, KFE_CVAR_THREAD_IDX);
        return 1;
    }
    return 0;
}

int rv_is_and31_or_mod32(const kfe_expr *e, int sym)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return rv_is_and31_or_mod32(e->a, sym);
    if (e->kind != E_BINOP) return 0;
    if ((e->op == OP_BAND && e->b && e->b->kind == E_CONST_INT && e->b->li == 31) ||
        (e->op == OP_MOD  && e->b && e->b->kind == E_CONST_INT && e->b->li == 32)) {
        if (sym >= 0) return rv_is_var_sym(e->a, sym);
        if (sym == -2) return rv_is_gid1d_expr(e->a);
        if (sym == -3) return rv_is_cvar_x(e->a, KFE_CVAR_THREAD_IDX);
        return 1;
    }
    return 0;
}

int rv_is_lane_eq0(const kfe_expr *e, int lane_sym)
{
    if (!e || e->kind != E_BINOP || e->op != OP_EQ) return 0;
    return (rv_is_var_sym(e->a, lane_sym) && e->b && e->b->kind == E_CONST_INT && e->b->li == 0) ||
           (rv_is_var_sym(e->b, lane_sym) && e->a && e->a->kind == E_CONST_INT && e->a->li == 0);
}

int rv_match_warp_sum_for(const kfe_stmt *st, int acc_sym)
{
    int o_sym, is_xor = 0;
    const kfe_stmt *sb;
    if (!st || st->kind != S_FOR || !st->sinit || st->sinit->kind != S_DECL ||
        !st->sinit->init || st->sinit->init->kind != E_CONST_INT || st->sinit->init->li != 16)
        return 0;
    o_sym = st->sinit->sym;
    if (!st->scond || !rv_is_var_sym(st->scond, o_sym)) {
        if (!st->scond || st->scond->kind != E_BINOP || st->scond->op != OP_GT ||
            !rv_is_var_sym(st->scond->a, o_sym) || !st->scond->b ||
            st->scond->b->kind != E_CONST_INT || st->scond->b->li != 0)
            return 0;
    }
    if (!st->sinc || st->sinc->kind != E_ASSIGN || !rv_is_var_sym(st->sinc->a, o_sym) || !st->sinc->b ||
        !((st->sinc->op == OP_SHR_ASG && st->sinc->b->kind == E_CONST_INT && st->sinc->b->li == 1) ||
          (st->sinc->op == OP_DIV_ASG && st->sinc->b->kind == E_CONST_INT && st->sinc->b->li == 2)))
        return 0;
    sb = st->sbody;
    while (sb && sb->kind == S_BLOCK && sb->nbody == 1) sb = sb->body[0];
    if (!sb || sb->kind != S_EXPR || !sb->expr || sb->expr->kind != E_ASSIGN ||
        sb->expr->op != OP_ADD_ASG || !rv_is_var_sym(sb->expr->a, acc_sym))
        return 0;
    return rv_is_warp_shfl_call(sb->expr->b, acc_sym, o_sym, &is_xor);
}

/* ---- Bidirectional pointer-alias closure & write-hazard checkers --------- */

static int collect_ptr_syms_changed(const kfe_function *fn, const kfe_expr *e, uint8_t *ptrs)
{
    int i, ch = 0;
    if (!e) return 0;
    if (e->kind == E_VAR && !e->is_global && e->cuda_builtin == KFE_CVAR_NONE &&
        e->sym >= 0 && e->sym < fn->nsyms && e->sym < KFE_MAX_SYMS &&
        fn->syms[e->sym].type.pointer && !ptrs[e->sym]) {
        ptrs[e->sym] = 1;
        ch = 1;
    }
    ch |= collect_ptr_syms_changed(fn, e->a, ptrs);
    ch |= collect_ptr_syms_changed(fn, e->b, ptrs);
    ch |= collect_ptr_syms_changed(fn, e->c, ptrs);
    for (i = 0; i < e->nargs; i++) ch |= collect_ptr_syms_changed(fn, e->args[i], ptrs);
    for (i = 0; i < e->ninit; i++) ch |= collect_ptr_syms_changed(fn, e->init[i], ptrs);
    return ch;
}

void rv_collect_ptr_syms(const kfe_function *fn, const kfe_expr *e, uint8_t *ptrs)
{
    (void)collect_ptr_syms_changed(fn, e, ptrs);
}

static int expr_uses_any_ptr(const kfe_expr *e, const uint8_t *ptrs)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_VAR && !e->is_global && e->cuda_builtin == KFE_CVAR_NONE &&
        e->sym >= 0 && e->sym < KFE_MAX_SYMS && ptrs[e->sym])
        return 1;
    if (expr_uses_any_ptr(e->a, ptrs) || expr_uses_any_ptr(e->b, ptrs) ||
        expr_uses_any_ptr(e->c, ptrs))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (expr_uses_any_ptr(e->args[i], ptrs)) return 1;
    for (i = 0; i < e->ninit; i++)
        if (expr_uses_any_ptr(e->init[i], ptrs)) return 1;
    return 0;
}

int rv_alias_step_stmt(const kfe_function *fn, const kfe_stmt *st, uint8_t *ptrs)
{
    int i, ch = 0;
    if (!st) return 0;
    if (st->kind == S_DECL && st->sym >= 0 && st->sym < fn->nsyms && st->sym < KFE_MAX_SYMS &&
        fn->syms[st->sym].type.pointer && st->init) {
        if (ptrs[st->sym])
            ch |= collect_ptr_syms_changed(fn, st->init, ptrs);
        if (!ptrs[st->sym] && expr_uses_any_ptr(st->init, ptrs)) {
            ptrs[st->sym] = 1;
            ch = 1;
        }
    }
    if (st->kind == S_EXPR && st->expr && st->expr->kind == E_ASSIGN &&
        st->expr->a && st->expr->a->kind == E_VAR && !st->expr->a->is_global &&
        st->expr->a->cuda_builtin == KFE_CVAR_NONE &&
        st->expr->a->sym >= 0 && st->expr->a->sym < fn->nsyms && st->expr->a->sym < KFE_MAX_SYMS &&
        fn->syms[st->expr->a->sym].type.pointer) {
        int psym = st->expr->a->sym;
        if (ptrs[psym])
            ch |= collect_ptr_syms_changed(fn, st->expr->b, ptrs);
        if (!ptrs[psym] && expr_uses_any_ptr(st->expr->b, ptrs)) {
            ptrs[psym] = 1;
            ch = 1;
        }
    }
    ch |= rv_alias_step_stmt(fn, st->thenb, ptrs);
    ch |= rv_alias_step_stmt(fn, st->elseb, ptrs);
    ch |= rv_alias_step_stmt(fn, st->sinit, ptrs);
    ch |= rv_alias_step_stmt(fn, st->sbody, ptrs);
    for (i = 0; i < st->nbody; i++)
        ch |= rv_alias_step_stmt(fn, st->body[i], ptrs);
    return ch;
}

void rv_alias_closure_stmts(const kfe_function *fn, const kfe_stmt *const *stmts, int nstmts,
                            uint8_t *ptrs)
{
    int ch, i;
    do {
        ch = 0;
        for (i = 0; i < nstmts; i++)
            ch |= rv_alias_step_stmt(fn, stmts[i], ptrs);
    } while (ch);
}

int rv_expr_writes_any_ptr(const kfe_expr *e, const uint8_t *ptrs)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_ASSIGN || e->kind == E_POSTOP ||
        (e->kind == E_UNOP && (e->op == OP_PRE_INC || e->op == OP_PRE_DEC))) {
        const kfe_expr *lhs = e->a;
        while (lhs && lhs->kind == E_FIELD) lhs = lhs->a;
        if (lhs && (lhs->kind == E_INDEX || (lhs->kind == E_UNOP && lhs->op == OP_DEREF))) {
            const kfe_expr *base = lhs->a;
            while (base && base->kind == E_CAST) base = base->a;
            if (base && base->kind == E_VAR && !base->is_global && base->cuda_builtin == KFE_CVAR_NONE &&
                base->sym >= 0 && base->sym < KFE_MAX_SYMS) {
                if (ptrs[base->sym]) return 1;
            } else {
                return 1;
            }
        }
    }
    if (e->kind == E_CALL) {
        for (i = 0; i < e->nargs; i++)
            if (expr_uses_any_ptr(e->args[i], ptrs)) return 1;
    }
    if (rv_expr_writes_any_ptr(e->a, ptrs) || rv_expr_writes_any_ptr(e->b, ptrs) ||
        rv_expr_writes_any_ptr(e->c, ptrs))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (rv_expr_writes_any_ptr(e->args[i], ptrs)) return 1;
    for (i = 0; i < e->ninit; i++)
        if (rv_expr_writes_any_ptr(e->init[i], ptrs)) return 1;
    return 0;
}

int rv_stmt_writes_any_ptr(const kfe_stmt *st, const uint8_t *ptrs)
{
    int i;
    if (!st) return 0;
    if (rv_expr_writes_any_ptr(st->expr, ptrs) || rv_expr_writes_any_ptr(st->init, ptrs) ||
        rv_expr_writes_any_ptr(st->cond, ptrs) || rv_expr_writes_any_ptr(st->scond, ptrs) ||
        rv_expr_writes_any_ptr(st->sinc, ptrs))
        return 1;
    if (rv_stmt_writes_any_ptr(st->thenb, ptrs) || rv_stmt_writes_any_ptr(st->elseb, ptrs) ||
        rv_stmt_writes_any_ptr(st->sinit, ptrs) || rv_stmt_writes_any_ptr(st->sbody, ptrs))
        return 1;
    for (i = 0; i < st->nbody; i++)
        if (rv_stmt_writes_any_ptr(st->body[i], ptrs)) return 1;
    return 0;
}

/* ---- Pure 1D linear gid checker for M0 fallback -------------------------- */

static int m0_expr_pure_linear_1d(const kfe_expr *e)
{
    int i;
    if (!e) return 1;
    if (rv_is_gid1d_expr(e)) return 1;
    if (e->kind == E_VAR && e->cuda_builtin != KFE_CVAR_NONE)
        return 0;
    if (!m0_expr_pure_linear_1d(e->a) || !m0_expr_pure_linear_1d(e->b) ||
        !m0_expr_pure_linear_1d(e->c))
        return 0;
    for (i = 0; i < e->nargs; i++)
        if (!m0_expr_pure_linear_1d(e->args[i])) return 0;
    for (i = 0; i < e->ninit; i++)
        if (!m0_expr_pure_linear_1d(e->init[i])) return 0;
    return 1;
}

int rv_m0_stmt_pure_linear_1d(const kfe_stmt *st)
{
    int i;
    if (!st) return 1;
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            if (!rv_m0_stmt_pure_linear_1d(st->body[i])) return 0;
        return 1;
    case S_DECL:
        return m0_expr_pure_linear_1d(st->init);
    case S_EXPR:
    case S_RETURN:
    case S_CASE:
        return m0_expr_pure_linear_1d(st->expr);
    case S_IF:
    case S_WHILE:
    case S_DOWHILE:
    case S_SWITCH:
        return m0_expr_pure_linear_1d(st->cond) &&
               rv_m0_stmt_pure_linear_1d(st->thenb) &&
               rv_m0_stmt_pure_linear_1d(st->elseb);
    case S_FOR:
        return rv_m0_stmt_pure_linear_1d(st->sinit) &&
               m0_expr_pure_linear_1d(st->scond) &&
               m0_expr_pure_linear_1d(st->sinc) &&
               rv_m0_stmt_pure_linear_1d(st->sbody);
    default:
        return 1;
    }
}

int rv_f4_split_4sum(const kfe_expr *e, const kfe_expr *parts[4])
{
    if (!e || e->kind != E_BINOP || e->op != OP_ADD) return 0;
    if (e->a && e->a->kind == E_BINOP && e->a->op == OP_ADD &&
        e->a->a && e->a->a->kind == E_BINOP && e->a->a->op == OP_ADD) {
        parts[0] = e->a->a->a;
        parts[1] = e->a->a->b;
        parts[2] = e->a->b;
        parts[3] = e->b;
        return 1;
    }
    if (e->a && e->a->kind == E_BINOP && e->a->op == OP_ADD &&
        e->b && e->b->kind == E_BINOP && e->b->op == OP_ADD) {
        parts[0] = e->a->a;
        parts[1] = e->a->b;
        parts[2] = e->b->a;
        parts[3] = e->b->b;
        return 1;
    }
    return 0;
}

/* ---- Static integer [lo, hi] range analysis (32/64-bit sound) ------------ */

int rv_eval_int_range_ex(const kfe_function *fn, const kfe_expr *e,
                         const uint8_t *has_v, const int64_t *vlo, const int64_t *vhi,
                         int64_t *lo_out, int64_t *hi_out)
{
    int64_t l1, h1, l2, h2;
    if (!e) return 0;
    switch (e->kind) {
    case E_CONST_INT:
        *lo_out = e->li; *hi_out = e->li; return 1;
    case E_VAR:
        if (!e->is_global && e->sym >= 0 && e->sym < KFE_MAX_SYMS && has_v && has_v[e->sym]) {
            *lo_out = vlo[e->sym]; *hi_out = vhi[e->sym]; return 1;
        }
        return 0;
    case E_INDEX:
        if (fn && e->a && e->a->kind == E_VAR && !e->a->is_global &&
            e->a->sym >= 0 && e->a->sym < fn->nsyms &&
            fn->syms[e->a->sym].type.pointer) {
            if (fn->syms[e->a->sym].type.base == KFE_CHAR)  { *lo_out = -128; *hi_out = 127; return 1; }
            if (fn->syms[e->a->sym].type.base == KFE_UCHAR) { *lo_out = 0;    *hi_out = 255; return 1; }
        }
        return 0;
    case E_FIELD:
        if (e->type.base == KFE_CHAR)  { *lo_out = -128; *hi_out = 127; return 1; }
        if (e->type.base == KFE_UCHAR) { *lo_out = 0;    *hi_out = 255; return 1; }
        return 0;
    case E_UNOP:
        if (e->op == OP_NEG && rv_eval_int_range_ex(fn, e->a, has_v, vlo, vhi, &l1, &h1)) {
            *lo_out = -h1; *hi_out = -l1; return 1;
        }
        return 0;
    case E_TERNARY:
        if (rv_eval_int_range_ex(fn, e->b, has_v, vlo, vhi, &l1, &h1) &&
            rv_eval_int_range_ex(fn, e->c, has_v, vlo, vhi, &l2, &h2)) {
            *lo_out = l1 < l2 ? l1 : l2;
            *hi_out = h1 > h2 ? h1 : h2;
            return 1;
        }
        return 0;
    case E_CAST:
        if (e->type.base == KFE_CHAR)  { *lo_out = -128; *hi_out = 127; return 1; }
        if (e->type.base == KFE_UCHAR) { *lo_out = 0;    *hi_out = 255; return 1; }
        if (e->type.base == KFE_INT || e->type.base == KFE_UINT ||
            e->type.base == KFE_SHORT || e->type.base == KFE_USHORT)
            return rv_eval_int_range_ex(fn, e->a, has_v, vlo, vhi, lo_out, hi_out);
        return 0;
    case E_BINOP:
        if (e->op == OP_BAND) {
            if (e->b && e->b->kind == E_CONST_INT && e->b->li >= 0 && e->b->li <= 255) {
                int64_t hi = e->b->li;
                if (rv_eval_int_range_ex(fn, e->a, has_v, vlo, vhi, &l1, &h1) && l1 >= 0 && h1 < hi) hi = h1;
                *lo_out = 0; *hi_out = hi; return 1;
            }
            if (e->a && e->a->kind == E_CONST_INT && e->a->li >= 0 && e->a->li <= 255) {
                int64_t hi = e->a->li;
                if (rv_eval_int_range_ex(fn, e->b, has_v, vlo, vhi, &l1, &h1) && l1 >= 0 && h1 < hi) hi = h1;
                *lo_out = 0; *hi_out = hi; return 1;
            }
            return 0;
        }
        /* Classic sign-extension shift idiom (exact 32-bit or 64-bit signed width):
         *   ((int32_t)(v << 28) >> 28) -> [-8, 7],   ((int32_t)(v << 24) >> 24) -> [-128, 127]
         *   ((int64_t)(v << 60) >> 60) -> [-8, 7],   ((int64_t)(v << 56) >> 56) -> [-128, 127] */
        if (e->op == OP_SHR && e->b && e->b->kind == E_CONST_INT &&
            ((e->type.base == KFE_INT  && e->b->li >= 24 && e->b->li <= 31) ||
             (e->type.base == KFE_LONG && e->b->li >= 56 && e->b->li <= 63))) {
            int width = (e->type.base == KFE_LONG) ? 64 : 32;
            const kfe_expr *sa = e->a;
            while (sa && sa->kind == E_CAST &&
                   ((width == 32 && (sa->type.base == KFE_INT  || sa->type.base == KFE_UINT)) ||
                    (width == 64 && (sa->type.base == KFE_LONG || sa->type.base == KFE_ULONG))))
                sa = sa->a;
            if (sa && sa->kind == E_BINOP && sa->op == OP_SHL && sa->b &&
                sa->b->kind == E_CONST_INT && sa->b->li == e->b->li &&
                ((width == 32 && (sa->type.base == KFE_INT  || sa->type.base == KFE_UINT)) ||
                 (width == 64 && (sa->type.base == KFE_LONG || sa->type.base == KFE_ULONG)))) {
                int bits = (int)(width - e->b->li);
                *lo_out = -(1LL << (bits - 1));
                *hi_out = (1LL << (bits - 1)) - 1;
                return 1;
            }
        }
        if (!rv_eval_int_range_ex(fn, e->a, has_v, vlo, vhi, &l1, &h1)) return 0;
        if (!rv_eval_int_range_ex(fn, e->b, has_v, vlo, vhi, &l2, &h2)) return 0;
        if (e->op == OP_ADD) { *lo_out = l1 + l2; *hi_out = h1 + h2; return 1; }
        if (e->op == OP_SUB) { *lo_out = l1 - h2; *hi_out = h1 - l2; return 1; }
        if (e->op == OP_MUL && l2 == h2 && l2 >= -256 && l2 <= 256) {
            int64_t p1 = l1 * l2, p2 = h1 * l2;
            *lo_out = p1 < p2 ? p1 : p2; *hi_out = p1 > p2 ? p1 : p2; return 1;
        }
        if (e->op == OP_MUL && l1 == h1 && l1 >= -256 && l1 <= 256) {
            int64_t p1 = l1 * l2, p2 = l1 * h2;
            *lo_out = p1 < p2 ? p1 : p2; *hi_out = p1 > p2 ? p1 : p2; return 1;
        }
        if (e->op == OP_MOD && l1 >= 0 && l2 == h2 && l2 > 0 && l2 <= 256) {
            *lo_out = 0; *hi_out = (h1 < l2 - 1) ? h1 : (l2 - 1); return 1;
        }
        if (e->op == OP_DIV && l2 == h2 && l2 > 0) {
            *lo_out = l1 / l2; *hi_out = h1 / l2; return 1;
        }
        if (e->op == OP_SHR && l2 == h2 && l2 >= 0 && l2 < 31 &&
            (l1 >= 0 || (e->type.base != KFE_UINT && e->type.base != KFE_ULONG))) {
            *lo_out = l1 >> l2; *hi_out = h1 >> l2; return 1;
        }
        if (e->op == OP_SHL && l1 >= 0 && l2 == h2 && l2 >= 0 && l2 <= 8) {
            *lo_out = l1 << l2; *hi_out = h1 << l2; return 1;
        }
        if (e->op == OP_BOR && l1 >= 0 && l2 >= 0 && h1 <= 255 && h2 <= 255) {
            int64_t m = h1 | h2;
            m |= m >> 1; m |= m >> 2; m |= m >> 4; m |= m >> 8;
            *lo_out = 0; *hi_out = m; return 1;
        }
        return 0;
    default:
        return 0;
    }
}

int rv_eval_int_range(const rv_fn_facts *f, const kfe_expr *e, int64_t *lo_out, int64_t *hi_out)
{
    return rv_eval_int_range_ex(f ? f->fn : NULL, e, NULL, NULL, NULL, lo_out, hi_out);
}

/* ---- Single-pass Symbol Facts analyzer (rv_analyze_func) ----------------- */

static void facts_scan_writes_expr(const kfe_expr *e, rv_fn_facts *f)
{
    int i, rs;
    if (!e) return;
    if (e->kind == E_ASSIGN || e->kind == E_POSTOP ||
        (e->kind == E_UNOP && (e->op == OP_PRE_INC || e->op == OP_PRE_DEC || e->op == OP_ADDR))) {
        rs = lhs_root_sym(e->a);
        if (rs >= 0 && rs < KFE_MAX_SYMS) {
            if (f->write_count[rs] < 65535u) f->write_count[rs]++;
            f->is_mutated[rs] = 1;
        }
    }
    facts_scan_writes_expr(e->a, f);
    facts_scan_writes_expr(e->b, f);
    facts_scan_writes_expr(e->c, f);
    for (i = 0; i < e->nargs; i++) facts_scan_writes_expr(e->args[i], f);
    for (i = 0; i < e->ninit; i++) facts_scan_writes_expr(e->init[i], f);
}

static void facts_scan_stmt(const kfe_stmt *st, rv_fn_facts *f, uint8_t *decl_seen)
{
    int i;
    if (!st) return;
    if (st->kind == S_DECL && st->sym >= 0 && st->sym < KFE_MAX_SYMS) {
        if (!decl_seen[st->sym]) {
            decl_seen[st->sym] = 1;
            f->decl_init[st->sym] = st->init;
            f->decl_stmt[st->sym] = st;
        } else {
            f->decl_init[st->sym] = NULL;
            f->is_mutated[st->sym] = 1;
        }
        facts_scan_writes_expr(st->init, f);
    }
    facts_scan_writes_expr(st->expr, f);
    facts_scan_writes_expr(st->cond, f);
    facts_scan_writes_expr(st->scond, f);
    facts_scan_writes_expr(st->sinc, f);
    facts_scan_stmt(st->thenb, f, decl_seen);
    facts_scan_stmt(st->elseb, f, decl_seen);
    facts_scan_stmt(st->sinit, f, decl_seen);
    facts_scan_stmt(st->sbody, f, decl_seen);
    for (i = 0; i < st->nbody; i++)
        facts_scan_stmt(st->body[i], f, decl_seen);
}

int rv_facts_expr_ptr_root(const rv_fn_facts *f, const kfe_expr *e)
{
    if (!f || !e) return -1;
    while (e && e->kind == E_CAST) e = e->a;
    if (!e) return -1;
    if (e->kind == E_VAR && !e->is_global && e->cuda_builtin == KFE_CVAR_NONE &&
        e->sym >= 0 && e->sym < KFE_MAX_SYMS)
        return (int)f->ptr_root[e->sym];
    if (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB)) {
        int r = rv_facts_expr_ptr_root(f, e->a);
        if (r >= 0) return r;
        if (e->op == OP_ADD) return rv_facts_expr_ptr_root(f, e->b);
    }
    if (e->kind == E_UNOP && e->op == OP_ADDR && e->a && e->a->kind == E_INDEX)
        return rv_facts_expr_ptr_root(f, e->a->a);
    return -1;
}

int rv_facts_expr_is_uniform(const rv_fn_facts *f, const kfe_expr *e, int allow_block_idx)
{
    int i;
    if (!e) return 1;
    if (e->kind == E_ASSIGN || e->kind == E_POSTOP) return 0;
    if (e->kind == E_UNOP && (e->op == OP_PRE_INC || e->op == OP_PRE_DEC)) return 0;
    if (e->kind == E_CALL) {
        if (!e->is_builtin) return 0;
        if (e->builtin_id == BI_BARRIER || e->builtin_id == BI_SYNCWARP ||
            rv_is_warp_collective_builtin(e->builtin_id) ||
            rv_is_atomic_builtin(e->builtin_id))
            return 0;
    }
    if (e->kind == E_VAR) {
        if (e->cuda_builtin == KFE_CVAR_THREAD_IDX) return 0;
        if (e->cuda_builtin == KFE_CVAR_BLOCK_IDX) return allow_block_idx ? 1 : 0;
        if (e->cuda_builtin == KFE_CVAR_BLOCK_DIM || e->cuda_builtin == KFE_CVAR_GRID_DIM)
            return 1;
        if (e->is_global) return 1;
        if (e->sym < 0 || e->sym >= KFE_MAX_SYMS) return 0;
        return allow_block_idx ? (int)f->is_uniform[e->sym] : (int)f->is_kern_uniform[e->sym];
    }
    if (!rv_facts_expr_is_uniform(f, e->a, allow_block_idx) ||
        !rv_facts_expr_is_uniform(f, e->b, allow_block_idx) ||
        !rv_facts_expr_is_uniform(f, e->c, allow_block_idx))
        return 0;
    for (i = 0; i < e->nargs; i++)
        if (!rv_facts_expr_is_uniform(f, e->args[i], allow_block_idx)) return 0;
    for (i = 0; i < e->ninit; i++)
        if (!rv_facts_expr_is_uniform(f, e->init[i], allow_block_idx)) return 0;
    return 1;
}

static uint8_t classify_tid_role(const rv_fn_facts *f, const kfe_expr *e)
{
    int s;
    if (!e) return RV_TID_NONE;
    while (e && e->kind == E_CAST) e = e->a;
    if (!e) return RV_TID_NONE;
    if (is_cvar_comp(e, KFE_CVAR_THREAD_IDX, 'x')) return RV_TID_TX;
    if (is_cvar_comp(e, KFE_CVAR_THREAD_IDX, 'y')) return RV_TID_TY;
    if (is_cvar_comp(e, KFE_CVAR_THREAD_IDX, 'z')) return RV_TID_TZ;
    if (is_cvar_comp(e, KFE_CVAR_BLOCK_IDX,  'x')) return RV_TID_BX;
    if (is_cvar_comp(e, KFE_CVAR_BLOCK_IDX,  'y')) return RV_TID_BY;
    if (is_cvar_comp(e, KFE_CVAR_BLOCK_IDX,  'z')) return RV_TID_BZ;
    if (is_cvar_comp(e, KFE_CVAR_BLOCK_DIM,  'x')) return RV_TID_BDIMX;
    if (is_cvar_comp(e, KFE_CVAR_GRID_DIM,   'x')) return RV_TID_GDIMX;
    if (rv_is_gid1d_expr(e))                       return RV_TID_GID1D;
    if (rv_is_gdim_bdim_mul(e))                    return RV_TID_GSTRIDE;
    if (rv_is_shr5_or_div32(e, -3))                return RV_TID_WARP_ID;
    if (rv_is_and31_or_mod32(e, -1))               return RV_TID_LANE_ID;
    if (rv_is_shr5_or_div32(e, -2))                return RV_TID_GWARP_ID;
    if (rv_is_and31_or_mod32(e, -2))               return RV_TID_GLANE_ID;
    /* Derived from an already-classified single-assignment tid/gid variable */
    for (s = 0; s < f->fn->nsyms && s < KFE_MAX_SYMS; s++) {
        if (f->tid_role[s] == RV_TID_TX) {
            if (rv_is_shr5_or_div32(e, s))  return RV_TID_WARP_ID;
            if (rv_is_and31_or_mod32(e, s)) return RV_TID_LANE_ID;
        } else if (f->tid_role[s] == RV_TID_GID1D) {
            if (rv_is_shr5_or_div32(e, s))  return RV_TID_GWARP_ID;
            if (rv_is_and31_or_mod32(e, s)) return RV_TID_GLANE_ID;
        }
    }
    return RV_TID_NONE;
}

void rv_analyze_func(const kfe_function *fn, rv_fn_facts *out)
{
    uint8_t decl_seen[KFE_MAX_SYMS];
    int s, ch;
    memset(out, 0, sizeof(*out));
    for (s = 0; s < KFE_MAX_SYMS; s++) out->ptr_root[s] = -1;
    if (!fn) return;
    out->fn = fn;

    memset(decl_seen, 0, sizeof(decl_seen));
    facts_scan_stmt(fn->body, out, decl_seen);

    /* Seed parameters */
    for (s = 0; s < fn->nparams && s < KFE_MAX_SYMS; s++) {
        if (!out->is_mutated[s]) {
            out->is_single_assign[s] = 1;
            out->is_uniform[s]       = 1;
            out->is_kern_uniform[s]  = 1;
        }
        if (fn->syms[s].type.pointer) {
            out->ptr_root[s]       = (int16_t)s;
            out->ptr_root_const[s] = fn->syms[s].type.is_const ? 1u : 0u;
        }
    }

    /* Mark single-assignment locals */
    for (s = fn->nparams; s < fn->nsyms && s < KFE_MAX_SYMS; s++) {
        if (out->decl_init[s] && !out->is_mutated[s])
            out->is_single_assign[s] = 1;
    }

    /* Fixed-point propagation: tid_role, uniformity, pointer root tracking */
    do {
        ch = 0;
        for (s = fn->nparams; s < fn->nsyms && s < KFE_MAX_SYMS; s++) {
            if (!out->is_single_assign[s] || !out->decl_init[s]) continue;
            if (out->tid_role[s] == RV_TID_NONE) {
                uint8_t role = classify_tid_role(out, out->decl_init[s]);
                if (role != RV_TID_NONE) {
                    out->tid_role[s] = role;
                    ch = 1;
                }
            }
            if (!out->is_uniform[s] && rv_facts_expr_is_uniform(out, out->decl_init[s], 1)) {
                out->is_uniform[s] = 1;
                ch = 1;
            }
            if (!out->is_kern_uniform[s] && rv_facts_expr_is_uniform(out, out->decl_init[s], 0)) {
                out->is_kern_uniform[s] = 1;
                ch = 1;
            }
            if (fn->syms[s].type.pointer && out->ptr_root[s] < 0) {
                int r = rv_facts_expr_ptr_root(out, out->decl_init[s]);
                if (r >= 0 && r < fn->nparams) {
                    out->ptr_root[s]       = (int16_t)r;
                    out->ptr_root_const[s] = fn->syms[r].type.is_const ? 1u : 0u;
                    ch = 1;
                }
            }
        }
    } while (ch);
}
