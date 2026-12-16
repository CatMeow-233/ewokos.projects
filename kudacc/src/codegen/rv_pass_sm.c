/*
 * rv_pass_sm.c - M1 cooperative warp/block state-machine pass (barrier/shuffle
 *                universal fallback).
 *
 * SPDX-License-Identifier: MIT
 */
#include "rv_c_internal.h"
#include "../kfe/kfe_builtins.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- M1 state-machine pre-pass & emission -------------------------------- */
int rv_sm_collect_stmt(kfe_program *prog, sm_state *sm, int cid,
                           const kfe_stmt *st, int depth, char *err, size_t errsz);

static int sm_collect_expr(kfe_program *prog, sm_state *sm, int cid,
                           const kfe_expr *e, int depth, char *err, size_t errsz)
{
    int i;
    if (!e) return 0;
    if (sm_collect_expr(prog, sm, cid, e->a, depth, err, errsz) != 0) return -1;
    if (sm_collect_expr(prog, sm, cid, e->b, depth, err, errsz) != 0) return -1;
    if (sm_collect_expr(prog, sm, cid, e->c, depth, err, errsz) != 0) return -1;
    for (i = 0; i < e->ninit; i++)
        if (sm_collect_expr(prog, sm, cid, e->init[i], depth, err, errsz) != 0) return -1;
    if (e->kind == E_CALL) {
        for (i = 0; i < e->nargs; i++)
            if (sm_collect_expr(prog, sm, cid, e->args[i], depth, err, errsz) != 0) return -1;
        if (e->is_builtin && rv_is_warp_collective_builtin(e->builtin_id)) {
            sm_hoist_ent *he;
            if (sm->nhoist >= SM_MAX_HOIST) {
                snprintf(err, errsz, "too many hoisted shuffles (>%d)", SM_MAX_HOIST);
                return -1;
            }
            he = &sm->hoist[sm->nhoist++];
            he->cid       = cid;
            he->expr      = e;
            he->is_call   = 0;
            he->target_id = sm->ntmps++;
            he->type      = e->type;
        } else if (!e->is_builtin && e->callee && rv_func_needs_sm(prog, e->callee)) {
            int child_cid;
            sm_hoist_ent *he;
            if (depth >= 8) {
                snprintf(err, errsz, "barrier callee inlining too deep (>8)");
                return -1;
            }
            if (sm->nscopes >= SM_MAX_SCOPES || sm->nhoist >= SM_MAX_HOIST) {
                snprintf(err, errsz, "too many inlined barrier calls");
                return -1;
            }
            child_cid = sm->nscopes++;
            memset(&sm->scopes[child_cid], 0, sizeof(sm->scopes[child_cid]));
            sm->scopes[child_cid].fn         = e->callee;
            sm->scopes[child_cid].cid        = child_cid;
            sm->scopes[child_cid].parent_cid = cid;
            sm->scopes[child_cid].call_expr  = e;

            he = &sm->hoist[sm->nhoist++];
            he->cid       = cid;
            he->expr      = e;
            he->is_call   = 1;
            he->target_id = child_cid;
            he->type      = e->callee->ret;

            if (rv_sm_collect_stmt(prog, sm, child_cid, e->callee->body, depth + 1, err, errsz) != 0)
                return -1;
        }
    }
    return 0;
}

int rv_sm_collect_stmt(kfe_program *prog, sm_state *sm, int cid,
                           const kfe_stmt *st, int depth, char *err, size_t errsz)
{
    int i;
    if (!st) return 0;
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            if (rv_sm_collect_stmt(prog, sm, cid, st->body[i], depth, err, errsz) != 0) return -1;
        break;
    case S_DECL:
        if (st->type.as == KFE_AS_LOCAL) {
            if (st->is_extern_shared) {
                sm->scopes[cid].sym_is_shared[st->sym] = 1;
                sm->scopes[cid].sym_sh_id[st->sym]     = -1;
                sm->has_dyn_shared = 1;
            } else {
                int sid;
                int esz = kfe_type_size(&st->type);
                int len = st->is_array ? st->array_len : 1;
                uint32_t bytes;
                if (sm->nshared >= SM_MAX_SHARED) {
                    snprintf(err, errsz, "too many __shared__ vars (>%d)", SM_MAX_SHARED);
                    return -1;
                }
                if (esz <= 0) esz = 4;
                sid = sm->nshared++;
                sm->shared[sid].type      = st->type;
                sm->shared[sid].is_array  = st->is_array;
                sm->shared[sid].array_len = len;
                sm->scopes[cid].sym_is_shared[st->sym] = 1;
                sm->scopes[cid].sym_sh_id[st->sym]     = sid;
                bytes = (uint32_t)esz * (uint32_t)len;
                sm->shared_bytes = (sm->shared_bytes + 15u) & ~15u;
                sm->shared_bytes += bytes;
            }
        } else if (st->is_array) {
            sm->scopes[cid].sym_alen[st->sym] = st->array_len;
        }
        if (sm_collect_expr(prog, sm, cid, st->init, depth, err, errsz) != 0) return -1;
        break;
    case S_EXPR:
    case S_RETURN:
    case S_CASE:
        if (sm_collect_expr(prog, sm, cid, st->expr, depth, err, errsz) != 0) return -1;
        break;
    case S_IF:
    case S_WHILE:
    case S_DOWHILE:
        if (sm_collect_expr(prog, sm, cid, st->cond, depth, err, errsz) != 0) return -1;
        if (rv_sm_collect_stmt(prog, sm, cid, st->thenb, depth, err, errsz) != 0) return -1;
        if (rv_sm_collect_stmt(prog, sm, cid, st->elseb, depth, err, errsz) != 0) return -1;
        break;
    case S_SWITCH:
        if (rv_stmt_has_yield(prog, st->thenb)) {
            if (sm->nsw_map >= SM_MAX_SWITCH) {
                snprintf(err, errsz, "too many barrier switches (>%d)", SM_MAX_SWITCH);
                return -1;
            }
            sm->sw_stmts[sm->nsw_map] = st;
            sm->sw_ids[sm->nsw_map]   = sm->nswitch++;
            sm->nsw_map++;
        }
        if (sm_collect_expr(prog, sm, cid, st->cond, depth, err, errsz) != 0) return -1;
        if (rv_sm_collect_stmt(prog, sm, cid, st->thenb, depth, err, errsz) != 0) return -1;
        break;
    case S_FOR:
        if (rv_sm_collect_stmt(prog, sm, cid, st->sinit, depth, err, errsz) != 0) return -1;
        if (sm_collect_expr(prog, sm, cid, st->scond, depth, err, errsz) != 0) return -1;
        if (sm_collect_expr(prog, sm, cid, st->sinc, depth, err, errsz) != 0) return -1;
        if (rv_sm_collect_stmt(prog, sm, cid, st->sbody, depth, err, errsz) != 0) return -1;
        break;
    default:
        break;
    }
    return 0;
}

static void emit_stmt_sm(rvctx *c, const kfe_stmt *st, int ind);

static void emit_shfl_yield(rvctx *c, const kfe_expr *e, int tmp_id, int ind)
{
    int pc = ++c->sm->next_pc;
    if (rv_is_warp_vote_builtin(e->builtin_id)) {
        sb_indent(c->out, ind);
        sb_printf(c->out, "{\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "_wshfl_wr[_tid] = ((");
        rv_emit_expr(c, e->args[1]);
        sb_printf(c->out, ") != 0) ? 1u : 0u;\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "_f->_shfl_arg = (uint32_t)(");
        rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ");\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "_f->_pc = %d; return KFE_YIELD_WARP;\n", pc);
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
        sb_indent(c->out, ind);
        sb_printf(c->out, "case %d:\n", pc);
        sb_indent(c->out, ind);
        sb_printf(c->out, "{\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "uint32_t _wbase = _tid & ~31u;\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "uint32_t _em = _f->_shfl_arg & _wmask;\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "uint32_t _ballot = 0u;\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "for (uint32_t _bm = _em; _bm; ) {\n");
        sb_indent(c->out, ind + 2);
        sb_printf(c->out, "uint32_t _bl = (uint32_t)__builtin_ctz(_bm); _bm &= _bm - 1u;\n");
        sb_indent(c->out, ind + 2);
        sb_printf(c->out, "if (_wshfl_rd[_wbase + _bl]) _ballot |= (1u << _bl);\n");
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "}\n");
        sb_indent(c->out, ind + 1);
        if (e->builtin_id == BI_BALLOT_SYNC)
            sb_printf(c->out, "_f->t%d = _ballot;\n", tmp_id);
        else if (e->builtin_id == BI_ANY_SYNC)
            sb_printf(c->out, "_f->t%d = (_ballot != 0u) ? 1 : 0;\n", tmp_id);
        else
            sb_printf(c->out, "_f->t%d = (_ballot == _em) ? 1 : 0;\n", tmp_id);
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
        return;
    }
    char vty[80];
    int has_width = (e->nargs >= 4);
    if (rv_emit_type_c(c, &e->type, vty, sizeof(vty)) != 0) return;

    sb_indent(c->out, ind);
    sb_printf(c->out, "{\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "%s _sv = (%s)(", vty, vty);
    rv_emit_expr(c, e->args[1]);
    sb_printf(c->out, ");\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "uint32_t _sb = 0u; __builtin_memcpy(&_sb, &_sv, sizeof(_sv) < 4u ? sizeof(_sv) : 4u);\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "_wshfl_wr[_tid] = _sb;\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "_f->_shfl_arg = (uint32_t)(");
    rv_emit_expr(c, e->args[2]);
    sb_printf(c->out, ");\n");
    sb_indent(c->out, ind + 1);
    if (has_width) {
        sb_printf(c->out, "_f->_shfl_w = (uint32_t)(");
        rv_emit_expr(c, e->args[3]);
        sb_printf(c->out, ");\n");
    } else {
        sb_printf(c->out, "_f->_shfl_w = 32u;\n");
    }
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "_f->_pc = %d; return KFE_YIELD_WARP;\n", pc);
    sb_indent(c->out, ind);
    sb_printf(c->out, "}\n");
    sb_indent(c->out, ind);
    sb_printf(c->out, "case %d:\n", pc);
    sb_indent(c->out, ind);
    sb_printf(c->out, "{\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "uint32_t _w = _f->_shfl_w ? _f->_shfl_w : 32u;\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "uint32_t _lane = _tid & 31u, _wbase = _tid & ~31u, _a = _f->_shfl_arg;\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "uint32_t _sub = _lane & (_w - 1u), _sbase = _lane & ~(_w - 1u);\n");
    sb_indent(c->out, ind + 1);
    if (e->builtin_id == BI_SHFL_DOWN)
        sb_printf(c->out, "uint32_t _src = (_sub + _a < _w) ? (_lane + _a) : _lane;\n");
    else if (e->builtin_id == BI_SHFL_UP)
        sb_printf(c->out, "uint32_t _src = (_sub >= _a) ? (_lane - _a) : _lane;\n");
    else if (e->builtin_id == BI_SHFL_XOR)
        sb_printf(c->out, "uint32_t _src = _sbase | (_sub ^ (_a & (_w - 1u)));\n");
    else
        sb_printf(c->out, "uint32_t _src = _sbase | (_a & (_w - 1u));\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "uint32_t _rb = _wshfl_rd[_wbase + _src];\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "__builtin_memcpy(&_f->t%d, &_rb, sizeof(_f->t%d) < 4u ? sizeof(_f->t%d) : 4u);\n",
              tmp_id, tmp_id, tmp_id);
    sb_indent(c->out, ind);
    sb_printf(c->out, "}\n");
}

static void hoist_expr_yields(rvctx *c, const kfe_expr *e, int ind)
{
    int i;
    if (!e || c->out->failed) return;
    hoist_expr_yields(c, e->a, ind);
    hoist_expr_yields(c, e->b, ind);
    hoist_expr_yields(c, e->c, ind);
    for (i = 0; i < e->ninit; i++)
        hoist_expr_yields(c, e->init[i], ind);
    if (e->kind == E_CALL) {
        const sm_hoist_ent *he;
        for (i = 0; i < e->nargs; i++)
            hoist_expr_yields(c, e->args[i], ind);
        he = rv_sm_find_hoist(c->sm, c->sm->cur_cid, e);
        if (he) {
            if (!he->is_call) {
                emit_shfl_yield(c, e, he->target_id, ind);
            } else {
                int child_cid = he->target_id;
                int old_cid = c->sm->cur_cid;
                kfe_function *old_fn = c->fn;
                kfe_function *callee = e->callee;
                /* Evaluate call args in caller scope into callee frame slots */
                for (i = 0; i < callee->nparams && i < e->nargs; i++) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "_f->c%d_s%d = ", child_cid, i);
                    rv_emit_expr(c, e->args[i]);
                    sb_printf(c->out, ";\n");
                }
                c->sm->cur_cid = child_cid;
                c->fn = callee;
                emit_stmt_sm(c, callee->body, ind);
                if (c->sm->scopes[child_cid].used_ret_lbl) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "_kfe_ret_%d:;\n", child_cid);
                }
                c->sm->cur_cid = old_cid;
                c->fn = old_fn;
            }
        }
    }
}

static int sm_find_switch_id(const sm_state *sm, const kfe_stmt *st)
{
    int i;
    for (i = 0; i < sm->nsw_map; i++)
        if (sm->sw_stmts[i] == st) return sm->sw_ids[i];
    return -1;
}

static void emit_switch_sm(rvctx *c, const kfe_stmt *st, int ind)
{
    int sw_id = sm_find_switch_id(c->sm, st);
    const kfe_stmt *blk = st->thenb;
    int i, first = 1;

    hoist_expr_yields(c, st->cond, ind);
    if (sw_id < 0 || !blk || blk->kind != S_BLOCK) {
        sb_indent(c->out, ind);
        sb_printf(c->out, "switch (");
        rv_emit_expr(c, st->cond);
        sb_printf(c->out, ")\n");
        emit_stmt_sm(c, st->thenb, ind);
        return;
    }

    sb_indent(c->out, ind);
    sb_printf(c->out, "_f->sw%d = (int64_t)(", sw_id);
    rv_emit_expr(c, st->cond);
    sb_printf(c->out, ");\n");

    /* Lower structured case/default clauses (each ending with break) to if/else-if/else */
    i = 0;
    while (i < blk->nbody) {
        int is_def = 0;
        const kfe_expr *cases[16];
        int ncases = 0;
        int start, end, k;

        while (i < blk->nbody &&
               (blk->body[i]->kind == S_CASE || blk->body[i]->kind == S_DEFAULT)) {
            if (blk->body[i]->kind == S_DEFAULT) is_def = 1;
            else if (ncases < 16) cases[ncases++] = blk->body[i]->expr;
            i++;
        }
        start = i;
        while (i < blk->nbody &&
               blk->body[i]->kind != S_CASE && blk->body[i]->kind != S_DEFAULT)
            i++;
        end = i;
        if (!is_def && ncases == 0) continue;

        sb_indent(c->out, ind);
        if (is_def) {
            sb_printf(c->out, "%s{\n", first ? "" : "else ");
        } else {
            sb_printf(c->out, "%sif (", first ? "" : "else ");
            for (k = 0; k < ncases; k++) {
                if (k > 0) sb_printf(c->out, " || ");
                sb_printf(c->out, "(_f->sw%d == (int64_t)(", sw_id);
                rv_emit_expr(c, cases[k]);
                sb_printf(c->out, "))");
            }
            sb_printf(c->out, ") {\n");
        }
        first = 0;
        for (k = start; k < end; k++) {
            if (blk->body[k]->kind == S_BREAK) break;
            emit_stmt_sm(c, blk->body[k], ind + 1);
        }
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
    }
}

/* Match canonical full-warp butterfly reduction loops:
 *   for (int o = 16; o; o >>= 1) v += __shfl_down_sync|__shfl_xor_sync(m, v, o);
 *   for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_down_sync|__shfl_xor_sync(m, v, o));
 *   for (int o = 16; o; o >>= 1) { float w = __shfl_down_sync(m, v, o); v = c ? fmaxf(v, w) : v + w; }
 * Lowers 5 shuffle yields (160 step calls) -> 1 yield + RVV vfredusum/vfredmax. */
static int is_arr_idx_sym(const kfe_expr *e, int arr_sym, int idx_sym)
{
    return e && e->kind == E_INDEX &&
           rv_is_var_sym(e->a, arr_sym) && rv_is_var_sym(e->b, idx_sym);
}

static int is_warp_shfl_arr_call(const kfe_expr *e, int arr_sym, int g_sym, int o_sym, int *is_xor_out)
{
    if (!e || e->kind != E_CALL || !e->is_builtin || e->nargs < 3) return 0;
    if (e->builtin_id != BI_SHFL_DOWN && e->builtin_id != BI_SHFL_XOR) return 0;
    if (!is_arr_idx_sym(e->args[1], arr_sym, g_sym)) return 0;
    if (!rv_is_var_sym(e->args[2], o_sym)) return 0;
    if (e->nargs >= 4 && !(e->args[3]->kind == E_CONST_INT && e->args[3]->li == 32))
        return 0;
    *is_xor_out = (e->builtin_id == BI_SHFL_XOR);
    return 1;
}

warp_red_match rv_match_warp_reduce_for(const sm_scope *sc, const kfe_stmt *st)
{
    warp_red_match m;
    int o_sym;
    const kfe_stmt *body;
    memset(&m, 0, sizeof(m));
    if (!st || st->kind != S_FOR || !st->sinit || !st->scond || !st->sinc || !st->sbody)
        return m;
    if (st->sinit->kind != S_DECL || st->sinit->is_array || !st->sinit->init)
        return m;
    if (st->sinit->init->kind == E_CONST_INT && st->sinit->init->li == 16) {
        m.lw_expr = NULL;
    } else if (st->sinit->init->kind == E_BINOP && st->sinit->init->op == OP_SHR &&
               st->sinit->init->b && st->sinit->init->b->kind == E_CONST_INT &&
               st->sinit->init->b->li == 1 && st->sinit->init->a) {
        /* Sub-warp butterfly: for (int o = lw >> 1; o; o >>= 1) */
        const kfe_expr *lwe = st->sinit->init->a;
        if (lwe->kind == E_VAR && !lwe->is_global && lwe->cuda_builtin == KFE_CVAR_NONE &&
            lwe->sym >= 0 && lwe->sym < KFE_MAX_SYMS && !sc->sym_varying[lwe->sym])
            m.lw_expr = lwe;
        else
            return m;
    } else {
        return m;
    }
    o_sym = st->sinit->sym;
    if (!rv_is_var_sym(st->scond, o_sym)) {
        if (st->scond->kind != E_BINOP ||
            (st->scond->op != OP_GT && st->scond->op != OP_NE) ||
            !rv_is_var_sym(st->scond->a, o_sym) ||
            !st->scond->b || st->scond->b->kind != E_CONST_INT || st->scond->b->li != 0)
            return m;
    }
    if (st->sinc->kind != E_ASSIGN || st->sinc->op != OP_SHR_ASG ||
        !rv_is_var_sym(st->sinc->a, o_sym) ||
        !st->sinc->b || st->sinc->b->kind != E_CONST_INT || st->sinc->b->li != 1)
        return m;

    body = st->sbody;
    while (body && body->kind == S_BLOCK && body->nbody == 1)
        body = body->body[0];
    if (!body) return m;

    /* Nested uniform loop over SoA float array:
     *   for (int g = 0; g < G; g++) s[g] += __shfl_xor_sync(m, s[g], o); */
    if (body->kind == S_FOR && body->sinit && body->sinit->kind == S_DECL &&
        !body->sinit->is_array && body->sinit->init &&
        body->sinit->init->kind == E_CONST_INT && body->sinit->init->li == 0 &&
        body->scond && body->scond->kind == E_BINOP && body->scond->op == OP_LT &&
        rv_is_var_sym(body->scond->a, body->sinit->sym) && body->scond->b &&
        body->scond->b->kind == E_CONST_INT && body->scond->b->li > 0 &&
        body->sinc &&
        ((body->sinc->kind == E_POSTOP && body->sinc->op == OP_POST_INC &&
          rv_is_var_sym(body->sinc->a, body->sinit->sym)) ||
         (body->sinc->kind == E_UNOP && body->sinc->op == OP_PRE_INC &&
          rv_is_var_sym(body->sinc->a, body->sinit->sym)))) {
        int gs = body->sinit->sym;
        const kfe_stmt *ib = body->sbody;
        while (ib && ib->kind == S_BLOCK && ib->nbody == 1) ib = ib->body[0];
        if (ib && ib->kind == S_EXPR && ib->expr && ib->expr->kind == E_ASSIGN &&
            ib->expr->op == OP_ADD_ASG && ib->expr->a && ib->expr->a->kind == E_INDEX &&
            ib->expr->a->a && ib->expr->a->a->kind == E_VAR &&
            !ib->expr->a->a->is_global && ib->expr->a->a->cuda_builtin == KFE_CVAR_NONE &&
            rv_is_var_sym(ib->expr->a->b, gs)) {
            int as = ib->expr->a->a->sym;
            if (as >= 0 && as < sc->fn->nsyms && !sc->sym_is_shared[as] &&
                sc->sym_alen[as] > 0 && sc->sym_soa_arr[as] &&
                sc->fn->syms[as].type.base == KFE_FLOAT &&
                sc->fn->syms[as].type.vec == 1 && !sc->fn->syms[as].type.pointer &&
                is_warp_shfl_arr_call(ib->expr->b, as, gs, o_sym, &m.is_xor)) {
                m.matched = 1; m.v_sym = as; m.op_kind = 0;
                m.is_arr_loop = 1; m.g_sym = gs; m.g_lim = body->scond->b;
                return m;
            }
        }
    }

    if (m.lw_expr) return m; /* sub-warp scalar forms only needed if matched above or below */

    if (body->kind == S_EXPR && body->expr && body->expr->kind == E_ASSIGN &&
        body->expr->a && body->expr->a->kind == E_VAR &&
        !body->expr->a->is_global && body->expr->a->cuda_builtin == KFE_CVAR_NONE) {
        int vs = body->expr->a->sym;
        if (vs < 0 || vs >= sc->fn->nsyms || sc->sym_is_shared[vs]) return m;
        if (sc->fn->syms[vs].type.base != KFE_FLOAT ||
            sc->fn->syms[vs].type.vec != 1 || sc->fn->syms[vs].type.pointer)
            return m;
        if (body->expr->op == OP_ADD_ASG &&
            rv_is_warp_shfl_call(body->expr->b, vs, o_sym, &m.is_xor)) {
            m.matched = 1; m.v_sym = vs; m.op_kind = 0;
            return m;
        }
        if (body->expr->op == OP_ASSIGN && body->expr->b &&
            body->expr->b->kind == E_CALL && body->expr->b->is_builtin &&
            body->expr->b->builtin_id == BI_FMAX && body->expr->b->nargs == 2 &&
            rv_is_var_sym(body->expr->b->args[0], vs) &&
            rv_is_warp_shfl_call(body->expr->b->args[1], vs, o_sym, &m.is_xor)) {
            m.matched = 1; m.v_sym = vs; m.op_kind = 1;
            return m;
        }
    }

    if (body->kind == S_BLOCK && body->nbody == 2 &&
        body->body[0] && body->body[0]->kind == S_DECL && !body->body[0]->is_array &&
        body->body[0]->init &&
        body->body[1] && body->body[1]->kind == S_EXPR &&
        body->body[1]->expr && body->body[1]->expr->kind == E_ASSIGN &&
        body->body[1]->expr->op == OP_ASSIGN &&
        body->body[1]->expr->a && body->body[1]->expr->a->kind == E_VAR &&
        !body->body[1]->expr->a->is_global &&
        body->body[1]->expr->a->cuda_builtin == KFE_CVAR_NONE &&
        body->body[1]->expr->b && body->body[1]->expr->b->kind == E_TERNARY) {
        int ws = body->body[0]->sym;
        int vs = body->body[1]->expr->a->sym;
        const kfe_expr *tern = body->body[1]->expr->b;
        if (vs < 0 || vs >= sc->fn->nsyms || sc->sym_is_shared[vs]) return m;
        if (sc->fn->syms[vs].type.base != KFE_FLOAT ||
            sc->fn->syms[vs].type.vec != 1 || sc->fn->syms[vs].type.pointer)
            return m;
        if (rv_is_warp_shfl_call(body->body[0]->init, vs, o_sym, &m.is_xor) &&
            tern->b && tern->b->kind == E_CALL && tern->b->is_builtin &&
            tern->b->builtin_id == BI_FMAX && tern->b->nargs == 2 &&
            rv_is_var_sym(tern->b->args[0], vs) && rv_is_var_sym(tern->b->args[1], ws) &&
            tern->c && tern->c->kind == E_BINOP && tern->c->op == OP_ADD &&
            rv_is_var_sym(tern->c->a, vs) && rv_is_var_sym(tern->c->b, ws)) {
            m.matched = 1; m.v_sym = vs; m.op_kind = 2; m.cond_expr = tern->a;
            return m;
        }
    }
    return m;
}

static void emit_stmt_sm(rvctx *c, const kfe_stmt *st, int ind)
{
    int i;
    if (!st || c->out->failed) return;
    switch (st->kind) {
    case S_BLOCK:
        if (rv_is_decl_block(st)) {
            for (i = 0; i < st->nbody; i++)
                emit_stmt_sm(c, st->body[i], ind);
        } else {
            sb_indent(c->out, ind);
            sb_printf(c->out, "{\n");
            for (i = 0; i < st->nbody; i++)
                emit_stmt_sm(c, st->body[i], ind + 1);
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
        }
        break;
    case S_DECL:
        if (st->type.as == KFE_AS_LOCAL)
            break; /* already allocated in struct _sh */
        if (!st->init)
            break; /* already allocated in struct _tf */
        if (st->is_array && st->init->kind == E_COMPOUND) {
            for (i = 0; i < st->init->ninit; i++) {
                hoist_expr_yields(c, st->init->init[i], ind);
                sb_indent(c->out, ind);
                sb_printf(c->out, "_f->c%d_s%d[%d] = ", c->sm->cur_cid, st->sym, i);
                rv_emit_expr(c, st->init->init[i]);
                sb_printf(c->out, ";\n");
            }
            for (i = st->init->ninit; i < st->array_len; i++) {
                sb_indent(c->out, ind);
                sb_printf(c->out, "_f->c%d_s%d[%d] = 0;\n", c->sm->cur_cid, st->sym, i);
            }
        } else {
            hoist_expr_yields(c, st->init, ind);
            sb_indent(c->out, ind);
            sb_printf(c->out, "_f->c%d_s%d = ", c->sm->cur_cid, st->sym);
            rv_emit_expr(c, st->init);
            sb_printf(c->out, ";\n");
        }
        break;
    case S_EXPR:
        if (!st->expr) break;
        if (st->expr->kind == E_CALL && st->expr->is_builtin &&
            (st->expr->builtin_id == BI_BARRIER || st->expr->builtin_id == BI_SYNCWARP)) {
            int pc = ++c->sm->next_pc;
            int yk = (st->expr->builtin_id == BI_BARRIER) ? 1 : 2;
            sb_indent(c->out, ind);
            sb_printf(c->out, "_f->_pc = %d; return %s;\n",
                      pc, yk == 1 ? "KFE_YIELD_BARRIER" : "KFE_YIELD_WARP");
            sb_indent(c->out, ind);
            sb_printf(c->out, "case %d:;\n", pc);
            break;
        }
        hoist_expr_yields(c, st->expr, ind);
        /* Avoid emitting a redundant `((void)0);` for inlined void calls */
        if (st->expr->kind == E_CALL && rv_sm_find_hoist(c->sm, c->sm->cur_cid, st->expr))
            break;
        sb_indent(c->out, ind);
        rv_emit_expr(c, st->expr);
        sb_printf(c->out, ";\n");
        break;
    case S_IF:
        hoist_expr_yields(c, st->cond, ind);
        sb_indent(c->out, ind);
        sb_printf(c->out, "if (");
        rv_emit_expr(c, st->cond);
        sb_printf(c->out, ") {\n");
        emit_stmt_sm(c, st->thenb, ind + 1);
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
        if (st->elseb) {
            sb_indent(c->out, ind);
            sb_printf(c->out, "else {\n");
            emit_stmt_sm(c, st->elseb, ind + 1);
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
        }
        break;
    case S_WHILE:
        sb_indent(c->out, ind);
        sb_printf(c->out, "while (");
        rv_emit_expr(c, st->cond);
        sb_printf(c->out, ") {\n");
        emit_stmt_sm(c, st->thenb, ind + 1);
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
        break;
    case S_DOWHILE:
        sb_indent(c->out, ind);
        sb_printf(c->out, "do {\n");
        emit_stmt_sm(c, st->thenb, ind + 1);
        sb_indent(c->out, ind);
        sb_printf(c->out, "} while (");
        rv_emit_expr(c, st->cond);
        sb_printf(c->out, ");\n");
        break;
    case S_FOR: {
        warp_red_match wm = rv_match_warp_reduce_for(&c->sm->scopes[c->sm->cur_cid], st);
        if (wm.matched) {
            int pc = ++c->sm->next_pc;
            int cid = c->sm->cur_cid;
            sb_indent(c->out, ind);
            sb_printf(c->out, "{\n");
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "uint32_t _sb; float _sv = _f->c%d_s%d; __builtin_memcpy(&_sb, &_sv, 4);\n",
                      cid, wm.v_sym);
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "_wshfl_wr[_tid] = _sb;\n");
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "_f->_pc = %d; return KFE_YIELD_WARP;\n", pc);
            sb_indent(c->out, ind);
            sb_printf(c->out, "case %d:;\n", pc);
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "uint32_t _wbase = _tid & ~31u;\n");
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "uint32_t _nt_tot = _bdimx * _bdimy * _bdimz;\n");
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "uint32_t _wlen = (_wbase + 32u <= _nt_tot) ? 32u : (_nt_tot - _wbase);\n");
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "if ((_tid & 31u) == 0u) {\n");
            sb_indent(c->out, ind + 2);
            if (wm.op_kind == 0) {
                sb_printf(c->out, "float _rr = kfe_rvv_warp_sum_f32(_wshfl_rd + _wbase, _wlen);\n");
            } else if (wm.op_kind == 1) {
                sb_printf(c->out, "float _rr = kfe_rvv_warp_max_f32(_wshfl_rd + _wbase, _wlen);\n");
            } else {
                sb_printf(c->out, "float _rr = (");
                rv_emit_expr(c, wm.cond_expr);
                sb_printf(c->out, ") ? kfe_rvv_warp_max_f32(_wshfl_rd + _wbase, _wlen) : kfe_rvv_warp_sum_f32(_wshfl_rd + _wbase, _wlen);\n");
            }
            sb_indent(c->out, ind + 2);
            sb_printf(c->out, "uint32_t _rb; __builtin_memcpy(&_rb, &_rr, 4);\n");
            sb_indent(c->out, ind + 2);
            sb_printf(c->out, "_wshfl_rd[_wbase] = _rb;\n");
            sb_indent(c->out, ind + 2);
            sb_printf(c->out, "_f->c%d_s%d = _rr;\n", cid, wm.v_sym);
            sb_indent(c->out, ind + 1);
            if (wm.is_xor) {
                sb_printf(c->out, "} else {\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "float _rr; __builtin_memcpy(&_rr, &_wshfl_rd[_wbase], 4);\n");
                sb_indent(c->out, ind + 2);
                sb_printf(c->out, "_f->c%d_s%d = _rr;\n", cid, wm.v_sym);
                sb_indent(c->out, ind + 1);
                sb_printf(c->out, "}\n");
            } else {
                sb_printf(c->out, "}\n");
            }
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
            break;
        }
        if (st->sinit) emit_stmt_sm(c, st->sinit, ind);
        if (!rv_stmt_has_yield(c->prog, st->sbody))
            sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(enable)\n#endif\n");
        sb_indent(c->out, ind);
        sb_printf(c->out, "for (; ");
        if (st->scond) rv_emit_expr(c, st->scond);
        sb_printf(c->out, "; ");
        if (st->sinc) rv_emit_expr(c, st->sinc);
        sb_printf(c->out, ") {\n");
        emit_stmt_sm(c, st->sbody, ind + 1);
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
        break;
    }
    case S_RETURN:
        if (c->sm->cur_cid == 0) {
            sb_indent(c->out, ind);
            sb_printf(c->out, "_f->_pc = -1; return KFE_YIELD_DONE;\n");
        } else {
            sm_scope *sc = &c->sm->scopes[c->sm->cur_cid];
            if (st->expr) {
                hoist_expr_yields(c, st->expr, ind);
                if (sc->fn->ret.base != KFE_VOID || sc->fn->ret.pointer) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "_f->c%d_ret = ", c->sm->cur_cid);
                    rv_emit_expr(c, st->expr);
                    sb_printf(c->out, ";\n");
                }
            }
            sc->used_ret_lbl = 1;
            sb_indent(c->out, ind);
            sb_printf(c->out, "goto _kfe_ret_%d;\n", c->sm->cur_cid);
        }
        break;
    case S_BREAK:
        sb_indent(c->out, ind);
        sb_printf(c->out, "break;\n");
        break;
    case S_CONTINUE:
        sb_indent(c->out, ind);
        sb_printf(c->out, "continue;\n");
        break;
    case S_SWITCH:
        emit_switch_sm(c, st, ind);
        break;
    case S_CASE:
        sb_indent(c->out, ind > 0 ? ind - 1 : 0);
        sb_printf(c->out, "case ");
        rv_emit_expr(c, st->expr);
        sb_printf(c->out, ":\n");
        break;
    case S_DEFAULT:
        sb_indent(c->out, ind > 0 ? ind - 1 : 0);
        sb_printf(c->out, "default:\n");
        break;
    }
}


/* ---- emit M1 barrier/shuffle/shared kernel via state machine ------------- */
int rv_emit_kernel_sm(kfe_program *prog, kfe_function *fn, const scan_res *sr,
                      sbuf *out, struct rvk_kernel_record *rec,
                      char *why, size_t whysz, rv_trace_buf *tb)
{
    sm_state *sm;
    sbuf kbuf;
    rvctx c;
    int i, s, p;

    sm = (sm_state *)calloc(1, sizeof(*sm));
    if (!sm) { snprintf(why, whysz, "out of memory"); return -1; }
    sm->nscopes = 1;
    sm->scopes[0].fn  = fn;
    sm->scopes[0].cid = 0;

    if (rv_sm_collect_stmt(prog, sm, 0, fn->body, 0, why, whysz) != 0) {
        free(sm);
        return -1;
    }

    /* Try M3 SPMD wave-split + SoA + stride-loop interchange first! */
    {
        int sr_spmd = rv_emit_kernel_spmd(prog, fn, sr, sm, out, rec, why, whysz, tb);
        if (sr_spmd == 0) { free(sm); return 0; }
        if (sr_spmd < 0)  { free(sm); return -1; }
    }

    if (rv_init_kernel_record(fn, rec, (sm->shared_bytes + 15u) & ~15u,
            (sr->has_barrier ? RVK_FLAG_HAS_BARRIER : 0u) |
            (sr->has_shuffle ? RVK_FLAG_HAS_SHUFFLE : 0u) |
            (sr->has_shared  ? RVK_FLAG_USES_SMEM   : 0u),
            why, whysz) != 0) {
        free(sm);
        return -1;
    }

    memset(&kbuf, 0, sizeof(kbuf));
    memset(&c, 0, sizeof(c));
    c.prog = prog; c.fn = fn; c.out = &kbuf; c.in_kernel = 1; c.sm = sm;

    /* 1. Per-block __shared__ struct */
    sb_printf(&kbuf, "struct _kfe_sh_%s {\n", fn->name);
    if (sm->nshared == 0) {
        sb_printf(&kbuf, "    uint32_t _dummy;\n");
    } else {
        for (i = 0; i < sm->nshared; i++) {
            char ty[80];
            if (rv_emit_type_c(&c, &sm->shared[i].type, ty, sizeof(ty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); free(sm); return -1;
            }
            if (sm->shared[i].is_array)
                sb_printf(&kbuf, "    __attribute__((aligned(16))) %s sh%d[%d];\n",
                          ty, i, sm->shared[i].array_len);
            else
                sb_printf(&kbuf, "    __attribute__((aligned(16))) %s sh%d;\n",
                          ty, i);
        }
    }
    sb_printf(&kbuf, "};\n\n");

    /* 2. Per-thread state-machine frame struct */
    sb_printf(&kbuf, "struct _kfe_tf_%s {\n", fn->name);
    sb_printf(&kbuf, "    int32_t  _pc;\n");
    sb_printf(&kbuf, "    uint32_t _shfl_arg;\n");
    sb_printf(&kbuf, "    uint32_t _shfl_w;\n");
    for (i = 0; i < sm->nscopes; i++) {
        const sm_scope *sc = &sm->scopes[i];
        kfe_function *sfn = sc->fn;
        if (i > 0 && (sfn->ret.base != KFE_VOID || sfn->ret.pointer)) {
            char rty[80];
            if (rv_emit_type_c(&c, &sfn->ret, rty, sizeof(rty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); free(sm); return -1;
            }
            sb_printf(&kbuf, "    %s c%d_ret;\n", rty, i);
        }
        for (s = 0; s < sfn->nsyms; s++) {
            char ty[80];
            if (sc->sym_is_shared[s]) continue;
            if (sfn->syms[s].type.base == KFE_VOID && !sfn->syms[s].type.pointer) continue;
            if (rv_emit_type_c(&c, &sfn->syms[s].type, ty, sizeof(ty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); free(sm); return -1;
            }
            if (sc->sym_alen[s] > 0)
                sb_printf(&kbuf, "    %s c%d_s%d[%d];\n", ty, i, s, sc->sym_alen[s]);
            else
                sb_printf(&kbuf, "    %s c%d_s%d;\n", ty, i, s);
        }
    }
    for (i = 0; i < sm->nhoist; i++) {
        if (!sm->hoist[i].is_call) {
            char ty[80];
            if (rv_emit_type_c(&c, &sm->hoist[i].type, ty, sizeof(ty)) != 0) {
                snprintf(why, whysz, "%s", kbuf.err);
                free(kbuf.buf); free(sm); return -1;
            }
            sb_printf(&kbuf, "    %s t%d;\n", ty, sm->hoist[i].target_id);
        }
    }
    for (i = 0; i < sm->nswitch; i++)
        sb_printf(&kbuf, "    int64_t sw%d;\n", i);
    sb_printf(&kbuf, "};\n\n");

    /* 3. Per-thread step function (Duff's Device state machine) */
    sb_printf(&kbuf,
        "static int __kuda_rv_step_%s(\n"
        "    struct _kfe_tf_%s * __restrict__ _f, struct _kfe_sh_%s * __restrict__ _sh,\n"
        "    void * __restrict__ _dyn_smem,\n"
        "    uint32_t * __restrict__ _wshfl_rd, uint32_t * __restrict__ _wshfl_wr,\n"
        "    uint32_t _wmask,\n"
        "    const kuda_rv_dim_t * __restrict__ _dim, uint32_t _bx, uint32_t _by, uint32_t _bz,\n"
        "    uint32_t _tid, const kuda_rv_rt_t * __restrict__ _rt)\n"
        "{\n"
        "    const uint32_t _bdimx = _dim->block[0];\n"
        "    const uint32_t _bdimy = _dim->block[1];\n"
        "    const uint32_t _bdimz = _dim->block[2];\n"
        "    uint32_t _tx, _ty, _tz;\n"
        "    if (_bdimy == 1u && _bdimz == 1u) { _tx = _tid; _ty = 0u; _tz = 0u; }\n"
        "    else {\n"
        "        uint32_t _t = _tid;\n"
        "        _tx = _t %% _bdimx; _t /= _bdimx;\n"
        "        _ty = _t %% _bdimy; _tz = _t / _bdimy;\n"
        "    }\n"
        "    (void)_sh; (void)_dyn_smem; (void)_wshfl_rd; (void)_wshfl_wr; (void)_wmask;\n"
        "    (void)_dim; (void)_bx; (void)_by; (void)_bz;\n"
        "    (void)_tx; (void)_ty; (void)_tz; (void)_bdimx; (void)_bdimy; (void)_bdimz; (void)_rt;\n"
        "    switch (_f->_pc) {\n"
        "    case 0:\n",
        fn->name, fn->name, fn->name);

    sm->cur_cid = 0;
    emit_stmt_sm(&c, fn->body, 2);

    sb_printf(&kbuf,
        "        _f->_pc = -1;\n"
        "        return KFE_YIELD_DONE;\n"
        "    }\n"
        "    _f->_pc = -1;\n"
        "    return KFE_YIELD_DONE;\n"
        "}\n\n");

    /* 4. Block-level entry point with per-warp lockstep + block barrier scheduler */
    rv_emit_entry_open(&kbuf, fn->name, 0);
    sb_printf(&kbuf,
        "    uint32_t _nt = _dim->block[0] * _dim->block[1] * _dim->block[2];\n"
        "    if (_nt == 0u || _nt > 1024u) return;\n"
        "    uint8_t *_sb = (uint8_t *)__builtin_assume_aligned(_smem, 64);\n"
        "    size_t _sh_sz = (sizeof(struct _kfe_sh_%s) + 63u) & ~(size_t)63u;\n"
        "    struct _kfe_sh_%s *_sh = (struct _kfe_sh_%s *)_sb;\n"
        "    uint32_t *_wshfl_a = (uint32_t *)(_sb + _sh_sz);\n"
        "    uint32_t *_wshfl_b = (uint32_t *)(_sb + _sh_sz + 4096u);\n"
        "    struct _kfe_tf_%s *_frames = (struct _kfe_tf_%s *)(_sb + _sh_sz + 8192u);\n"
        "    size_t _fr_sz = ((size_t)_nt * sizeof(struct _kfe_tf_%s) + 63u) & ~(size_t)63u;\n"
        "    void *_dyn_smem = (void *)(_sb + _sh_sz + 8192u + _fr_sz);\n"
        "    (void)_pb; (void)_dyn_smem;\n",
        fn->name, fn->name, fn->name, fn->name, fn->name, fn->name);

    if (rv_emit_param_unpack(&c, fn, rec, "_p", 0, 0, why, whysz) != 0) {
        free(kbuf.buf); free(sm); return -1;
    }

    sb_printf(&kbuf, "    for (uint32_t _t = 0u; _t < _nt; _t++) {\n");
    sb_printf(&kbuf, "        _frames[_t]._pc = 0;\n");
    for (p = 0; p < fn->nparams; p++)
        sb_printf(&kbuf, "        _frames[_t].c0_s%d = _p%d;\n", p, p);
    sb_printf(&kbuf,
        "    }\n"
        "    uint32_t _nwarps = (_nt + 31u) >> 5;\n"
        "    uint32_t _alive[32];\n"
        "    for (uint32_t _w = 0u; _w < _nwarps; _w++) {\n"
        "        uint32_t _rem = _nt - (_w << 5);\n"
        "        _alive[_w] = (_rem >= 32u) ? 0xffffffffu : ((1u << _rem) - 1u);\n"
        "    }\n"
        "    for (;;) {\n"
        "        int _any_alive = 0;\n"
        "        for (uint32_t _w = 0u; _w < _nwarps; _w++) {\n"
        "            if (_alive[_w] == 0u) continue;\n"
        "            uint32_t _t0 = _w << 5;\n"
        "            uint32_t *_rd = _wshfl_a, *_wr = _wshfl_b;\n"
        "            for (;;) {\n"
        "                int _warp_shfl = 0;\n"
        "                uint32_t _wmask = _alive[_w];\n"
        "                uint32_t _m = _wmask;\n"
        "                while (_m) {\n"
        "                    uint32_t _l = (uint32_t)__builtin_ctz(_m);\n"
        "                    _m &= _m - 1u;\n"
        "                    uint32_t _t = _t0 + _l;\n"
        "                    int _st = __kuda_rv_step_%s(&_frames[_t], _sh, _dyn_smem, _rd, _wr, _wmask, _dim, _bx, _by, _bz, _t, _rt);\n"
        "                    if (_st == KFE_YIELD_WARP) _warp_shfl = 1;\n"
        "                    else if (_st == KFE_YIELD_DONE) _alive[_w] &= ~(1u << _l);\n"
        "                }\n"
        "                if (!_warp_shfl) break;\n"
        "                uint32_t *_swp = _rd; _rd = _wr; _wr = _swp;\n"
        "            }\n"
        "            if (_alive[_w]) _any_alive = 1;\n"
        "        }\n"
        "        if (!_any_alive) break;\n"
        "    }\n"
        "}\n\n",
        fn->name);

    if (kbuf.failed) {
        snprintf(why, whysz, "%s", kbuf.err);
        free(kbuf.buf);
        free(sm);
        return -1;
    }
    sb_printf(out, "%s", kbuf.buf);
    free(kbuf.buf);
    free(sm);
    rv_trace_commit(fn->name, tb, "M1_SM (flags=0x%x)", (unsigned)(rec->flags & 0xFFFFu));
    return 0;
}
