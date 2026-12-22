/*
 * rv_pass_qdot.c - Row-Parallel Dot Passes (Layer 1 AST canonicalization +
 *                  Layer 2 RV64GCV lowering + Layer-1 target extraction services):
 *   - try_emit_grid_unroll_jam (quantized / INT8 / __dp4a / affine-quant dot)
 *   - try_emit_warp_row_dot    (FP32 warp-per-row dot collapse)
 *
 * SPDX-License-Identifier: MIT
 */
#include "rv_c_internal.h"
#include "../kfe/kfe_builtins.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Generic Grid-Stride Contiguous Partition + 4-Row Unroll-and-Jam +
 *      AST-to-RVV Fixed-Width Accumulator Vectorization (ZERO name matching!) ---- */
enum {
    UJ_VNONE = 0,
    UJ_SF32, UJ_SI32, UJ_SU32,
    UJ_VF32, UJ_VI32, UJ_VU32
};

static int uj_is_vec(int k) { return k >= UJ_VF32; }

static int uj_expr_has_cvar(const kfe_expr *e)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_VAR && e->cuda_builtin != KFE_CVAR_NONE) return 1;
    if (uj_expr_has_cvar(e->a) || uj_expr_has_cvar(e->b) || uj_expr_has_cvar(e->c)) return 1;
    for (i = 0; i < e->nargs; i++) if (uj_expr_has_cvar(e->args[i])) return 1;
    for (i = 0; i < e->ninit; i++) if (uj_expr_has_cvar(e->init[i])) return 1;
    return 0;
}

static int uj_stmt_has_cvar(const kfe_stmt *st)
{
    int i;
    if (!st) return 0;
    if (uj_expr_has_cvar(st->expr) || uj_expr_has_cvar(st->init) ||
        uj_expr_has_cvar(st->cond) || uj_expr_has_cvar(st->scond) ||
        uj_expr_has_cvar(st->sinc))
        return 1;
    if (uj_stmt_has_cvar(st->thenb) || uj_stmt_has_cvar(st->elseb) ||
        uj_stmt_has_cvar(st->sinit) || uj_stmt_has_cvar(st->sbody))
        return 1;
    for (i = 0; i < st->nbody; i++) if (uj_stmt_has_cvar(st->body[i])) return 1;
    return 0;
}

static int uj_expr_writes_ptr(const kfe_function *fn, const kfe_expr *e)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_ASSIGN) {
        if (e->a && (e->a->kind == E_INDEX || (e->a->kind == E_UNOP && e->a->op == OP_DEREF))) {
            const kfe_expr *base = (e->a->kind == E_INDEX) ? e->a->a : e->a->a;
            if (!(base && base->kind == E_VAR && !base->is_global &&
                  base->sym >= fn->nparams && base->sym < fn->nsyms && fn->syms[base->sym].is_array))
                return 1;
        }
    }
    if (uj_expr_writes_ptr(fn, e->a) || uj_expr_writes_ptr(fn, e->b) || uj_expr_writes_ptr(fn, e->c))
        return 1;
    for (i = 0; i < e->nargs; i++) if (uj_expr_writes_ptr(fn, e->args[i])) return 1;
    for (i = 0; i < e->ninit; i++) if (uj_expr_writes_ptr(fn, e->init[i])) return 1;
    return 0;
}

static int uj_stmt_writes_ptr(const kfe_function *fn, const kfe_stmt *st)
{
    int i;
    if (!st) return 0;
    if (uj_expr_writes_ptr(fn, st->expr) || uj_expr_writes_ptr(fn, st->init) ||
        uj_expr_writes_ptr(fn, st->cond) || uj_expr_writes_ptr(fn, st->scond) ||
        uj_expr_writes_ptr(fn, st->sinc))
        return 1;
    if (uj_stmt_writes_ptr(fn, st->thenb) || uj_stmt_writes_ptr(fn, st->elseb) ||
        uj_stmt_writes_ptr(fn, st->sinit) || uj_stmt_writes_ptr(fn, st->sbody))
        return 1;
    for (i = 0; i < st->nbody; i++) if (uj_stmt_writes_ptr(fn, st->body[i])) return 1;
    return 0;
}

static int uj_expr_uses_l_or_vlocal(const kfe_expr *e, int l_sym, const uint8_t *vlocal)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_VAR && !e->is_global) {
        if (e->sym == l_sym) return 1;
        if (vlocal && e->sym >= 0 && e->sym < KFE_MAX_SYMS && vlocal[e->sym]) return 1;
    }
    if (uj_expr_uses_l_or_vlocal(e->a, l_sym, vlocal)) return 1;
    if (uj_expr_uses_l_or_vlocal(e->b, l_sym, vlocal)) return 1;
    if (uj_expr_uses_l_or_vlocal(e->c, l_sym, vlocal)) return 1;
    for (i = 0; i < e->nargs; i++)
        if (uj_expr_uses_l_or_vlocal(e->args[i], l_sym, vlocal)) return 1;
    return 0;
}

/* uj_idx_l is defined in rv_target.h */

static int uj_match_index_l_gen(const kfe_expr *idx, int l_sym, const uint8_t *vlocal,
                                uj_idx_l *out)
{
    if (!idx) return 0;
    if (rv_is_var_sym(idx, l_sym)) return 1;
    if (idx->kind == E_BINOP && idx->op == OP_ADD) {
        int a_has = uj_expr_uses_l_or_vlocal(idx->a, l_sym, vlocal);
        int b_has = uj_expr_uses_l_or_vlocal(idx->b, l_sym, vlocal);
        if (a_has && !b_has) {
            if (idx->b->kind == E_CONST_INT) out->off += idx->b->li;
            else if (out->nbase < 4) out->base[out->nbase++] = idx->b;
            else return 0;
            return uj_match_index_l_gen(idx->a, l_sym, vlocal, out);
        }
        if (b_has && !a_has) {
            if (idx->a->kind == E_CONST_INT) out->off += idx->a->li;
            else if (out->nbase < 4) out->base[out->nbase++] = idx->a;
            else return 0;
            return uj_match_index_l_gen(idx->b, l_sym, vlocal, out);
        }
    }
    return 0;
}

static void uj_emit_ptr_plus_idx(rvctx *c, const kfe_expr *ptr_e, const uj_idx_l *u)
{
    sb_printf(c->out, "((");
    rv_emit_expr(c, ptr_e);
    sb_printf(c->out, ")");
    for (int i = 0; i < u->nbase; i++) {
        sb_printf(c->out, " + (ptrdiff_t)(");
        rv_emit_expr(c, u->base[i]);
        sb_printf(c->out, ")");
    }
    if (u->off != 0)
        sb_printf(c->out, " + %lld", (long long)u->off);
    sb_printf(c->out, ")");
}

static int uj_scalar_kind(const kfe_type *t)
{
    if (t->pointer || t->vec != 1) return UJ_VNONE;
    if (t->base == KFE_FLOAT) return UJ_SF32;
    if (t->base == KFE_INT || t->base == KFE_CHAR || t->base == KFE_SHORT) return UJ_SI32;
    if (t->base == KFE_UINT || t->base == KFE_UCHAR || t->base == KFE_USHORT) return UJ_SU32;
    return UJ_VNONE;
}

static int uj_vkind(const kfe_function *fn, int l_sym, const uint8_t *vlocal, const kfe_expr *e)
{
    if (!e) return UJ_VNONE;
    switch (e->kind) {
    case E_CONST_FLOAT: return UJ_SF32;
    case E_CONST_INT:
        return (e->type.base == KFE_UINT || e->type.base == KFE_ULONG) ? UJ_SU32 : UJ_SI32;
    case E_VAR:
        if (e->is_global || e->cuda_builtin != KFE_CVAR_NONE || e->sym == l_sym) return UJ_VNONE;
        if (e->sym < 0 || e->sym >= fn->nsyms) return UJ_VNONE;
        if (vlocal[e->sym]) return vlocal[e->sym];
        return uj_scalar_kind(&fn->syms[e->sym].type);
    case E_INDEX: {
        uj_idx_l u;
        memset(&u, 0, sizeof(u));
        if (!uj_match_index_l_gen(e->b, l_sym, vlocal, &u)) return UJ_VNONE;
        if (!e->a || e->a->kind != E_VAR || e->a->is_global || e->a->cuda_builtin != KFE_CVAR_NONE)
            return UJ_VNONE;
        if (e->a->sym < 0 || e->a->sym >= fn->nsyms) return UJ_VNONE;
        const kfe_type *pt = &fn->syms[e->a->sym].type;
        if (!pt->pointer || pt->vec != 1) return UJ_VNONE;
        if (pt->base == KFE_FLOAT) return UJ_VF32;
        if (pt->base == KFE_CHAR)  return UJ_VI32;
        if (pt->base == KFE_UCHAR) return UJ_VU32;
        return UJ_VNONE;
    }
    case E_CAST: {
        int ak = uj_vkind(fn, l_sym, vlocal, e->a);
        if (!ak) return UJ_VNONE;
        if (e->type.pointer || e->type.vec != 1) return UJ_VNONE;
        if (uj_is_vec(ak)) {
            if (e->type.base == KFE_FLOAT) return UJ_VF32;
            if (e->type.base == KFE_INT || e->type.base == KFE_CHAR || e->type.base == KFE_SHORT) return UJ_VI32;
            if (e->type.base == KFE_UINT || e->type.base == KFE_UCHAR || e->type.base == KFE_USHORT) return UJ_VU32;
            return UJ_VNONE;
        }
        return uj_scalar_kind(&e->type);
    }
    case E_BINOP: {
        int ak = uj_vkind(fn, l_sym, vlocal, e->a);
        int bk = uj_vkind(fn, l_sym, vlocal, e->b);
        if (!ak || !bk) return UJ_VNONE;
        int av = uj_is_vec(ak), bv = uj_is_vec(bk);
        if (!av && !bv) {
            if (ak == UJ_SF32 || bk == UJ_SF32) return UJ_SF32;
            if (ak == UJ_SU32 || bk == UJ_SU32) return UJ_SU32;
            return UJ_SI32;
        }
        switch (e->op) {
        case OP_ADD: case OP_SUB: case OP_MUL:
            if (ak == UJ_VF32 || bk == UJ_VF32 || ak == UJ_SF32 || bk == UJ_SF32) {
                if ((ak == UJ_VF32 || ak == UJ_SF32) && (bk == UJ_VF32 || bk == UJ_SF32))
                    return UJ_VF32;
                return UJ_VNONE;
            }
            if (e->op == OP_MUL) return UJ_VNONE;
            if (av && bv && ak != bk) return UJ_VNONE;
            return av ? ak : bk;
        case OP_BAND: case OP_BOR: case OP_BXOR:
            if (ak == UJ_VF32 || bk == UJ_VF32 || ak == UJ_SF32 || bk == UJ_SF32) return UJ_VNONE;
            if (av && bv) return (ak == UJ_VU32 || bk == UJ_VU32) ? UJ_VU32 : UJ_VI32;
            if (av) return ak;
            return bk;
        case OP_SHR: case OP_SHL:
            if (!av || bv || ak == UJ_VF32 || bk == UJ_SF32) return UJ_VNONE;
            return ak;
        default:
            return UJ_VNONE;
        }
    }
    default:
        return UJ_VNONE;
    }
}

static void uj_emit_vexpr(rvctx *c, const kfe_function *fn, int l_sym,
                          const uint8_t *vlocal, const kfe_expr *e,
                          const char *lm, const char *qm, int want_kind);

static void uj_emit_to_kind(rvctx *c, const kfe_function *fn, int l_sym,
                            const uint8_t *vlocal, const kfe_expr *e,
                            const char *lm, const char *qm, int have_k, int want_k)
{
    if (have_k == want_k) {
        uj_emit_vexpr(c, fn, l_sym, vlocal, e, lm, qm, have_k);
        return;
    }
    if (want_k == UJ_VF32) {
        if (have_k == UJ_VI32) {
            sb_printf(c->out, "__riscv_vfcvt_f_x_v_f32%s(", lm);
            uj_emit_vexpr(c, fn, l_sym, vlocal, e, lm, qm, UJ_VI32);
            sb_printf(c->out, ", _vl)");
        } else if (have_k == UJ_VU32) {
            sb_printf(c->out, "__riscv_vfcvt_f_xu_v_f32%s(", lm);
            uj_emit_vexpr(c, fn, l_sym, vlocal, e, lm, qm, UJ_VU32);
            sb_printf(c->out, ", _vl)");
        } else {
            sb_printf(c->out, "__riscv_vfmv_v_f_f32%s((float)(", lm);
            rv_emit_expr(c, e);
            sb_printf(c->out, "), _vl)");
        }
    } else if (want_k == UJ_VI32) {
        if (have_k == UJ_VU32) {
            sb_printf(c->out, "__riscv_vreinterpret_v_u32%s_i32%s(", lm, lm);
            uj_emit_vexpr(c, fn, l_sym, vlocal, e, lm, qm, UJ_VU32);
            sb_printf(c->out, ")");
        } else {
            sb_printf(c->out, "__riscv_vmv_v_x_i32%s((int32_t)(", lm);
            rv_emit_expr(c, e);
            sb_printf(c->out, "), _vl)");
        }
    } else if (want_k == UJ_VU32) {
        if (have_k == UJ_VI32) {
            sb_printf(c->out, "__riscv_vreinterpret_v_i32%s_u32%s(", lm, lm);
            uj_emit_vexpr(c, fn, l_sym, vlocal, e, lm, qm, UJ_VI32);
            sb_printf(c->out, ")");
        } else {
            sb_printf(c->out, "__riscv_vmv_v_x_u32%s((uint32_t)(", lm);
            rv_emit_expr(c, e);
            sb_printf(c->out, "), _vl)");
        }
    }
}

static void uj_emit_vexpr(rvctx *c, const kfe_function *fn, int l_sym,
                          const uint8_t *vlocal, const kfe_expr *e,
                          const char *lm, const char *qm, int want_kind)
{
    int k = uj_vkind(fn, l_sym, vlocal, e);
    if (!uj_is_vec(k)) {
        if (uj_is_vec(want_kind)) {
            uj_emit_to_kind(c, fn, l_sym, vlocal, e, lm, qm, k, want_kind);
        } else {
            rv_emit_expr(c, e);
        }
        return;
    }
    if (want_kind && k != want_kind) {
        uj_emit_to_kind(c, fn, l_sym, vlocal, e, lm, qm, k, want_kind);
        return;
    }
    switch (e->kind) {
    case E_VAR:
        sb_printf(c->out, "_vv%d_s%d", c->env ? c->env->uj_lane : 0, e->sym);
        break;
    case E_INDEX: {
        uj_idx_l u;
        memset(&u, 0, sizeof(u));
        const kfe_type *pt = &fn->syms[e->a->sym].type;
        uj_match_index_l_gen(e->b, l_sym, vlocal, &u);
        if (pt->base == KFE_FLOAT) {
            sb_printf(c->out, "__riscv_vle32_v_f32%s(", lm);
            uj_emit_ptr_plus_idx(c, e->a, &u);
            sb_printf(c->out, " + _vl0, _vl)");
        } else if (pt->base == KFE_CHAR) {
            sb_printf(c->out, "__riscv_vsext_vf4_i32%s(__riscv_vle8_v_i8%s(", lm, qm);
            uj_emit_ptr_plus_idx(c, e->a, &u);
            sb_printf(c->out, " + _vl0, _vl), _vl)");
        } else {
            sb_printf(c->out, "__riscv_vzext_vf4_u32%s(__riscv_vle8_v_u8%s(", lm, qm);
            uj_emit_ptr_plus_idx(c, e->a, &u);
            sb_printf(c->out, " + _vl0, _vl), _vl)");
        }
        break;
    }
    case E_CAST: {
        int ak = uj_vkind(fn, l_sym, vlocal, e->a);
        uj_emit_to_kind(c, fn, l_sym, vlocal, e->a, lm, qm, ak, k);
        break;
    }
    case E_BINOP: {
        int ak = uj_vkind(fn, l_sym, vlocal, e->a);
        int bk = uj_vkind(fn, l_sym, vlocal, e->b);
        int av = uj_is_vec(ak), bv = uj_is_vec(bk);
        if (k == UJ_VF32) {
            if (e->op == OP_MUL) {
                if (av && bv) {
                    sb_printf(c->out, "__riscv_vfmul_vv_f32%s(", lm);
                    uj_emit_vexpr(c, fn, l_sym, vlocal, e->a, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", ");
                    uj_emit_vexpr(c, fn, l_sym, vlocal, e->b, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", _vl)");
                } else {
                    const kfe_expr *ve = av ? e->a : e->b;
                    const kfe_expr *se = av ? e->b : e->a;
                    /* Zvfh bit-exact fast path: (float)(i8_ptr[base + l + off]) * fp16_scale -> vfwcvt + vfwmul */
                    const kfe_expr *vi = ve;
                    if (vi && vi->kind == E_CAST && vi->type.base == KFE_FLOAT) vi = vi->a;
                    if (vi && vi->kind == E_CAST && vi->type.base == KFE_INT) vi = vi->a;
                    uj_idx_l iu;
                    memset(&iu, 0, sizeof(iu));
                    if (c->env && c->env->uj_fp16 && se && se->kind == E_VAR && !se->is_global &&
                        se->sym >= 0 && se->sym < KFE_MAX_SYMS && c->env->uj_fp16[se->sym] &&
                        vi && vi->kind == E_INDEX && vi->a && vi->a->kind == E_VAR &&
                        !vi->a->is_global && vi->a->sym >= 0 && vi->a->sym < fn->nsyms &&
                        fn->syms[vi->a->sym].type.pointer && fn->syms[vi->a->sym].type.base == KFE_CHAR &&
                        uj_match_index_l_gen(vi->b, l_sym, vlocal, &iu)) {
                        sb_printf(c->out, "kfe_rvv_i8_scale_%s(__riscv_vle8_v_i8%s(", lm, qm);
                        uj_emit_ptr_plus_idx(c, vi->a, &iu);
                        sb_printf(c->out, " + _vl0, _vl), ");
                        if (c->env && c->env->uj_shared && c->env->uj_shared[se->sym])
                            sb_printf(c->out, "us_h%d", se->sym);
                        else
                            sb_printf(c->out, "ur%d_h%d", c->env ? c->env->uj_lane : 0, se->sym);
                        sb_printf(c->out, ", _vl)");
                    } else {
                        sb_printf(c->out, "__riscv_vfmul_vf_f32%s(", lm);
                        uj_emit_vexpr(c, fn, l_sym, vlocal, ve, lm, qm, UJ_VF32);
                        sb_printf(c->out, ", (float)("); rv_emit_expr(c, se); sb_printf(c->out, "), _vl)");
                    }
                }
            } else if (e->op == OP_ADD) {
                if (av && bv) {
                    sb_printf(c->out, "__riscv_vfadd_vv_f32%s(", lm);
                    uj_emit_vexpr(c, fn, l_sym, vlocal, e->a, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", ");
                    uj_emit_vexpr(c, fn, l_sym, vlocal, e->b, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", _vl)");
                } else {
                    const kfe_expr *ve = av ? e->a : e->b;
                    const kfe_expr *se = av ? e->b : e->a;
                    sb_printf(c->out, "__riscv_vfadd_vf_f32%s(", lm);
                    uj_emit_vexpr(c, fn, l_sym, vlocal, ve, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", (float)("); rv_emit_expr(c, se); sb_printf(c->out, "), _vl)");
                }
            } else { /* OP_SUB */
                if (av && bv) {
                    sb_printf(c->out, "__riscv_vfsub_vv_f32%s(", lm);
                    uj_emit_vexpr(c, fn, l_sym, vlocal, e->a, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", ");
                    uj_emit_vexpr(c, fn, l_sym, vlocal, e->b, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", _vl)");
                } else if (av) {
                    sb_printf(c->out, "__riscv_vfsub_vf_f32%s(", lm);
                    uj_emit_vexpr(c, fn, l_sym, vlocal, e->a, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", (float)("); rv_emit_expr(c, e->b); sb_printf(c->out, "), _vl)");
                } else {
                    sb_printf(c->out, "__riscv_vfrsub_vf_f32%s(", lm);
                    uj_emit_vexpr(c, fn, l_sym, vlocal, e->b, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", (float)("); rv_emit_expr(c, e->a); sb_printf(c->out, "), _vl)");
                }
            }
        } else {
            const char *ts = (k == UJ_VU32) ? "u32" : "i32";
            const char *sc = (k == UJ_VU32) ? "(uint32_t)" : "(int32_t)";
            const char *opn = (e->op == OP_ADD) ? "vadd" : (e->op == OP_SUB) ? "vsub" :
                              (e->op == OP_BAND) ? "vand" : (e->op == OP_BOR) ? "vor" :
                              (e->op == OP_BXOR) ? "vxor" : (e->op == OP_SHL) ? "vsll" :
                              (k == UJ_VU32) ? "vsrl" : "vsra";
            if (e->op == OP_SHR || e->op == OP_SHL) {
                sb_printf(c->out, "__riscv_%s_vx_%s%s(", opn, ts, lm);
                uj_emit_vexpr(c, fn, l_sym, vlocal, e->a, lm, qm, k);
                sb_printf(c->out, ", (size_t)("); rv_emit_expr(c, e->b); sb_printf(c->out, "), _vl)");
            } else if (av && bv) {
                sb_printf(c->out, "__riscv_%s_vv_%s%s(", opn, ts, lm);
                uj_emit_vexpr(c, fn, l_sym, vlocal, e->a, lm, qm, k);
                sb_printf(c->out, ", ");
                uj_emit_vexpr(c, fn, l_sym, vlocal, e->b, lm, qm, k);
                sb_printf(c->out, ", _vl)");
            } else if (av || e->op != OP_SUB) {
                const kfe_expr *ve = av ? e->a : e->b;
                const kfe_expr *se = av ? e->b : e->a;
                sb_printf(c->out, "__riscv_%s_vx_%s%s(", opn, ts, lm);
                uj_emit_vexpr(c, fn, l_sym, vlocal, ve, lm, qm, k);
                sb_printf(c->out, ", %s(", sc); rv_emit_expr(c, se); sb_printf(c->out, "), _vl)");
            } else {
                sb_printf(c->out, "__riscv_vrsub_vx_%s%s(", ts, lm);
                uj_emit_vexpr(c, fn, l_sym, vlocal, e->b, lm, qm, k);
                sb_printf(c->out, ", %s(", sc); rv_emit_expr(c, e->a); sb_printf(c->out, "), _vl)");
            }
        }
        break;
    }
    default: break;
    }
}

static void uj_emit_vacc_add(rvctx *c, const kfe_function *fn, int l_sym,
                             const uint8_t *vlocal, const char *va_name,
                             const kfe_expr *rhs, const char *lm, const char *qm, int ind)
{
    if (rhs->kind == E_BINOP && rhs->op == OP_ADD &&
        uj_vkind(fn, l_sym, vlocal, rhs->a) == UJ_VF32 &&
        uj_vkind(fn, l_sym, vlocal, rhs->b) == UJ_VF32) {
        uj_emit_vacc_add(c, fn, l_sym, vlocal, va_name, rhs->a, lm, qm, ind);
        uj_emit_vacc_add(c, fn, l_sym, vlocal, va_name, rhs->b, lm, qm, ind);
        return;
    }
    if (rhs->kind == E_BINOP && rhs->op == OP_MUL) {
        int ak = uj_vkind(fn, l_sym, vlocal, rhs->a);
        int bk = uj_vkind(fn, l_sym, vlocal, rhs->b);
        if (ak == UJ_VF32 && bk == UJ_VF32) {
            sb_indent(c->out, ind);
            sb_printf(c->out, "%s = __riscv_vfmacc_vv_f32%s(%s, ", va_name, lm, va_name);
            uj_emit_vexpr(c, fn, l_sym, vlocal, rhs->a, lm, qm, UJ_VF32);
            sb_printf(c->out, ", ");
            uj_emit_vexpr(c, fn, l_sym, vlocal, rhs->b, lm, qm, UJ_VF32);
            sb_printf(c->out, ", _vl);\n");
            return;
        }
        if ((ak == UJ_VF32 && bk == UJ_SF32) || (ak == UJ_SF32 && bk == UJ_VF32)) {
            const kfe_expr *ve = (ak == UJ_VF32) ? rhs->a : rhs->b;
            const kfe_expr *se = (ak == UJ_VF32) ? rhs->b : rhs->a;
            sb_indent(c->out, ind);
            sb_printf(c->out, "%s = __riscv_vfmacc_vf_f32%s(%s, (float)(", va_name, lm, va_name);
            rv_emit_expr(c, se);
            sb_printf(c->out, "), ");
            uj_emit_vexpr(c, fn, l_sym, vlocal, ve, lm, qm, UJ_VF32);
            sb_printf(c->out, ", _vl);\n");
            return;
        }
    }
    sb_indent(c->out, ind);
    sb_printf(c->out, "%s = __riscv_vfadd_vv_f32%s(%s, ", va_name, lm, va_name);
    uj_emit_vexpr(c, fn, l_sym, vlocal, rhs, lm, qm, UJ_VF32);
    sb_printf(c->out, ", _vl);\n");
}

/* uj_plan is defined in rv_c_internal.h */

static int uj_is_unit_for(const kfe_stmt *st, int *iv_out, int64_t *lim_out);

/* Pure structural AST matcher for 16-bit load + FP16-to-FP32 decode (ZERO function-name checks!):
 * Matches direct __half2float(*(const __half *)p), __half2float(__ushort_as_half(*(const uint16_t *)p)),
 * or any 1-arg __device__ wrapper function whose single return statement performs those builtins/loads. */
static const kfe_expr *uj_single_ret_expr(const kfe_function *f)
{
    const kfe_stmt *b;
    if (!f || !f->body) return NULL;
    b = f->body;
    while (b && b->kind == S_BLOCK && b->nbody == 1) b = b->body[0];
    if (b && b->kind == S_RETURN && b->expr) return b->expr;
    return NULL;
}

static const kfe_expr *uj_match_u16_deref(const kfe_expr *e)
{
    if (!e) return NULL;
    if (e->kind == E_CAST && (e->type.base == KFE_USHORT || e->type.base == KFE_HALF ||
                              e->type.base == KFE_UINT || e->type.base == KFE_INT))
        e = e->a;
    if (!e) return NULL;
    /* Direct *(const uint16_t *)ptr or *(const __half *)ptr */
    if (e->kind == E_UNOP && e->op == OP_DEREF && e->a) {
        const kfe_expr *p = e->a;
        if (p->kind == E_CAST && p->type.pointer &&
            (p->type.base == KFE_USHORT || p->type.base == KFE_HALF))
            return p->a;
        if (p->type.pointer && (p->type.base == KFE_USHORT || p->type.base == KFE_HALF))
            return p;
    }
    /* Direct p[0] | (p[1] << 8) */
    if (e->kind == E_BINOP && e->op == OP_BOR && e->a && e->b) {
        const kfe_expr *lo = e->a, *hi = e->b;
        if (lo->kind == E_CAST) lo = lo->a;
        if (hi->kind == E_CAST) hi = hi->a;
        if (lo && lo->kind == E_INDEX && lo->b && lo->b->kind == E_CONST_INT && lo->b->li == 0 &&
            hi && hi->kind == E_BINOP && hi->op == OP_SHL && hi->b &&
            hi->b->kind == E_CONST_INT && hi->b->li == 8 && hi->a) {
            const kfe_expr *ha = hi->a;
            if (ha->kind == E_CAST) ha = ha->a;
            if (ha && ha->kind == E_INDEX && ha->b && ha->b->kind == E_CONST_INT && ha->b->li == 1 &&
                lo->a && ha->a && lo->a->kind == E_VAR && ha->a->kind == E_VAR &&
                lo->a->sym == ha->a->sym)
                return lo->a;
        }
    }
    /* Any 1-arg __device__ wrapper returning a 16-bit load of param 0 */
    if (e->kind == E_CALL && !e->is_builtin && e->callee && e->nargs == 1 &&
        e->callee->nparams == 1) {
        const kfe_expr *re = uj_single_ret_expr(e->callee);
        const kfe_expr *inner = uj_match_u16_deref(re);
        if (inner && rv_is_var_sym(inner, 0))
            return e->args[0];
    }
    return NULL;
}

static const kfe_expr *uj_match_fp16_load(const kfe_expr *e)
{
    if (!e) return NULL;
    /* Direct __half2float(x) or __half2float(__ushort_as_half(u16)) */
    if (e->kind == E_CALL && e->is_builtin && e->builtin_id == BI_H2F && e->nargs == 1) {
        const kfe_expr *a = e->args[0];
        if (a && a->kind == E_CALL && a->is_builtin && a->builtin_id == BI_USHORT_AS_HALF && a->nargs == 1)
            a = a->args[0];
        return uj_match_u16_deref(a);
    }
    /* Any 1-arg __device__ wrapper returning __half2float([__ushort_as_half](param0)) */
    if (e->kind == E_CALL && !e->is_builtin && e->callee && e->nargs == 1 &&
        e->callee->nparams == 1 && e->callee->ret.base == KFE_FLOAT && !e->callee->ret.pointer) {
        const kfe_expr *re = uj_single_ret_expr(e->callee);
        if (re && re->kind == E_CALL && re->is_builtin && re->builtin_id == BI_H2F && re->nargs == 1) {
            const kfe_expr *ra = re->args[0];
            if (ra && ra->kind == E_CALL && ra->is_builtin && ra->builtin_id == BI_USHORT_AS_HALF && ra->nargs == 1)
                ra = ra->args[0];
            if (ra && ra->kind == E_CAST) ra = ra->a;
            if (ra && rv_is_var_sym(ra, 0))
                return uj_match_u16_deref(e->args[0]);
        }
    }
    return NULL;
}

static int uj_find_acc(const uj_plan *pl, int sym)
{
    int i;
    for (i = 0; i < pl->nacc; i++) if (pl->acc_syms[i] == sym) return i;
    return -1;
}

static int uj_is_unit_for(const kfe_stmt *st, int *iv_out, int64_t *lim_out)
{
    if (!st || st->kind != S_FOR || !st->sinit || !st->scond || !st->sinc || !st->sbody)
        return 0;
    if (st->sinit->kind != S_DECL || st->sinit->is_array || !st->sinit->init ||
        st->sinit->init->kind != E_CONST_INT || st->sinit->init->li != 0)
        return 0;
    int iv = st->sinit->sym;
    if (st->scond->kind != E_BINOP || st->scond->op != OP_LT ||
        !rv_is_var_sym(st->scond->a, iv) || !st->scond->b || st->scond->b->kind != E_CONST_INT)
        return 0;
    if (!((st->sinc->kind == E_POSTOP && st->sinc->op == OP_POST_INC && rv_is_var_sym(st->sinc->a, iv)) ||
          (st->sinc->kind == E_UNOP && st->sinc->op == OP_PRE_INC && rv_is_var_sym(st->sinc->a, iv))))
        return 0;
    if (rv_stmt_modifies_sym_or_exits(st->sbody, iv)) return 0;
    *iv_out = iv;
    *lim_out = st->scond->b->li;
    return 1;
}

/* Match any equivalent accumulator update form inside an inner dot loop:
 *   1) target += term
 *   2) target = target + term   (or term + target)
 *   3) target = fmaf(a, b, target) / __fmaf_rn(a, b, target)
 * Returns 1 on match; sets either *term_out (additive term) OR (*fma_a, *fma_b). */
static int uj_is_acc_lhs(const kfe_expr *a, int target_sym, int is_array_acc, int l_sym)
{
    if (!a) return 0;
    if (is_array_acc) {
        return a->kind == E_INDEX && a->a && a->a->kind == E_VAR &&
               !a->a->is_global && a->a->sym == target_sym &&
               rv_is_var_sym(a->b, l_sym);
    }
    return a->kind == E_VAR && !a->is_global && a->sym == target_sym;
}

static int uj_match_acc_update(const kfe_expr *e, int target_sym, int is_array_acc, int l_sym,
                               const kfe_expr **term_out, const kfe_expr **fma_a,
                               const kfe_expr **fma_b)
{
    *term_out = NULL;
    *fma_a = NULL;
    *fma_b = NULL;
    if (!e || e->kind != E_ASSIGN || !uj_is_acc_lhs(e->a, target_sym, is_array_acc, l_sym))
        return 0;
    if (e->op == OP_ADD_ASG && e->b) {
        *term_out = e->b;
        return 1;
    }
    if (e->op == OP_ASSIGN && e->b) {
        const kfe_expr *rhs = e->b;
        if (rhs->kind == E_BINOP && rhs->op == OP_ADD) {
            if (uj_is_acc_lhs(rhs->a, target_sym, is_array_acc, l_sym)) {
                *term_out = rhs->b;
                return 1;
            }
            if (uj_is_acc_lhs(rhs->b, target_sym, is_array_acc, l_sym)) {
                *term_out = rhs->a;
                return 1;
            }
        }
        if (rhs->kind == E_CALL && rhs->is_builtin &&
            (rhs->builtin_id == BI_FMA || rhs->builtin_id == BI_MAD) &&
            rhs->nargs == 3 &&
            uj_is_acc_lhs(rhs->args[2], target_sym, is_array_acc, l_sym)) {
            *fma_a = rhs->args[0];
            *fma_b = rhs->args[1];
            return 1;
        }
    }
    return 0;
}

static int uj_expr_modifies_any_shared(const kfe_expr *e, const uint8_t *shared)
{
    int i;
    if (!e) return 0;
    if ((e->kind == E_ASSIGN || e->kind == E_POSTOP ||
         (e->kind == E_UNOP && (e->op == OP_PRE_INC || e->op == OP_PRE_DEC || e->op == OP_ADDR))) &&
        e->a && e->a->kind == E_VAR && !e->a->is_global &&
        e->a->sym >= 0 && e->a->sym < KFE_MAX_SYMS && shared[e->a->sym])
        return 1;
    if (uj_expr_modifies_any_shared(e->a, shared) ||
        uj_expr_modifies_any_shared(e->b, shared) ||
        uj_expr_modifies_any_shared(e->c, shared))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (uj_expr_modifies_any_shared(e->args[i], shared)) return 1;
    for (i = 0; i < e->ninit; i++)
        if (uj_expr_modifies_any_shared(e->init[i], shared)) return 1;
    return 0;
}

static int uj_stmts_modify_sym(const kfe_stmt *const *stmts, int start, int end, int sym)
{
    for (int i = start; i < end; i++)
        if (rv_stmt_modifies_sym(stmts[i], sym)) return 1;
    return 0;
}

/* Find which accumulator target an inner-loop update expression writes:
 * returns >= 0 for pl->acc_syms[idx], or -(2 + bidx) for pl->bsum_syms[bidx], or -1 if none. */
static int uj_match_any_acc_update(const uj_plan *pl, const kfe_expr *e, int l_sym,
                                   const kfe_expr **term_out, const kfe_expr **fma_a,
                                   const kfe_expr **fma_b)
{
    int ai, bi;
    for (bi = 0; bi < pl->n_bsums; bi++) {
        if (uj_match_acc_update(e, pl->bsum_syms[bi], 0, l_sym, term_out, fma_a, fma_b))
            return -(2 + bi);
    }
    for (ai = 0; ai < pl->nacc; ai++) {
        if (uj_match_acc_update(e, pl->acc_syms[ai], !pl->scalar_acc, l_sym,
                                term_out, fma_a, fma_b))
            return ai;
    }
    return -1;
}

static int uj_check_vec_inner_for(const uj_plan *pl, const kfe_stmt *st)
{
    int l_sym, i, j;
    int64_t lim;
    uint8_t vlocal[KFE_MAX_SYMS];
    if (!uj_is_unit_for(st, &l_sym, &lim)) return 0;
    if (pl->vec_len > 0) {
        if (lim != pl->vec_len) return 0;
    } else {
        if (lim != 16 && lim != 32) return 0;
    }
    memset(vlocal, 0, sizeof(vlocal));
    const kfe_stmt *body = st->sbody;
    const kfe_stmt *flat[32]; int nf = 0;
    if (body->kind == S_BLOCK) {
        for (i = 0; i < body->nbody && nf < 32; i++) {
            const kfe_stmt *s = body->body[i];
            if (s && s->kind == S_BLOCK && rv_is_decl_block(s)) {
                for (j = 0; j < s->nbody && nf < 32; j++) flat[nf++] = s->body[j];
            } else if (s) flat[nf++] = s;
        }
    } else flat[nf++] = body;
    if (nf == 0) return 0;
    int any_acc = 0;
    for (i = 0; i < nf; i++) {
        const kfe_stmt *s = flat[i];
        const kfe_expr *term_e = NULL, *fa = NULL, *fb = NULL;
        if (s->kind == S_DECL && !s->is_array && s->init) {
            int vk = uj_vkind(pl->callee, l_sym, vlocal, s->init);
            if (!uj_is_vec(vk)) return 0;
            if (s->type.base == KFE_FLOAT) vlocal[s->sym] = UJ_VF32;
            else if (s->type.base == KFE_UCHAR || s->type.base == KFE_USHORT || s->type.base == KFE_UINT)
                vlocal[s->sym] = UJ_VU32;
            else if (s->type.base == KFE_CHAR || s->type.base == KFE_SHORT || s->type.base == KFE_INT)
                vlocal[s->sym] = UJ_VI32;
            else return 0;
        } else if (s->kind == S_EXPR && s->expr &&
                   uj_match_any_acc_update(pl, s->expr, l_sym, &term_e, &fa, &fb) != -1) {
            if (term_e) {
                if (uj_vkind(pl->callee, l_sym, vlocal, term_e) != UJ_VF32) return 0;
            } else {
                int ka = uj_vkind(pl->callee, l_sym, vlocal, fa);
                int kb = uj_vkind(pl->callee, l_sym, vlocal, fb);
                if (!uj_is_vec(ka) && !uj_is_vec(kb)) return 0;
                if (ka == UJ_VNONE || kb == UJ_VNONE) return 0;
            }
            any_acc = 1;
        } else {
            return 0;
        }
    }
    return any_acc;
}

static int uj_expr_uses_any_acc(const uj_plan *pl, const kfe_expr *e);

/* Check if an outer-body expression is a factored block-sum accumulation:
 *   acc += scale * bsum;   or   acc += bsum * scale;   or   acc = fmaf(scale, bsum, acc);
 *   or   acc += bsum; (scale = NULL -> 1.0f) */
static int uj_match_bsum_acc_stmt(const uj_plan *pl, const kfe_stmt *st,
                                  int bsum_sym, const kfe_expr **scale_out)
{
    const kfe_expr *term = NULL, *fa = NULL, *fb = NULL;
    *scale_out = NULL;
    if (!st || st->kind != S_EXPR || !st->expr) return 0;
    if (!uj_match_acc_update(st->expr, pl->acc_syms[0], 0, -1, &term, &fa, &fb))
        return 0;
    if (fa && fb) {
        if (rv_is_var_sym(fa, bsum_sym) && !rv_expr_uses_sym(fb, bsum_sym) && !uj_expr_uses_any_acc(pl, fb)) {
            *scale_out = fb; return 1;
        }
        if (rv_is_var_sym(fb, bsum_sym) && !rv_expr_uses_sym(fa, bsum_sym) && !uj_expr_uses_any_acc(pl, fa)) {
            *scale_out = fa; return 1;
        }
        return 0;
    }
    if (!term) return 0;
    if (rv_is_var_sym(term, bsum_sym)) { *scale_out = NULL; return 1; }
    if (term->kind == E_BINOP && term->op == OP_MUL) {
        if (rv_is_var_sym(term->a, bsum_sym) && !rv_expr_uses_sym(term->b, bsum_sym) && !uj_expr_uses_any_acc(pl, term->b)) {
            *scale_out = term->b; return 1;
        }
        if (rv_is_var_sym(term->b, bsum_sym) && !rv_expr_uses_sym(term->a, bsum_sym) && !uj_expr_uses_any_acc(pl, term->a)) {
            *scale_out = term->a; return 1;
        }
    }
    return 0;
}

/* Match a signed __dp4a accumulator statement:
 *   isum = __dp4a(a, b, isum);   or   isum += __dp4a(a, b, 0); */
static int uj_match_dp4a_call_stmt(const kfe_stmt *s, int isum_sym,
                                   const kfe_expr **a_out, const kfe_expr **b_out)
{
    if (!s || s->kind != S_EXPR || !s->expr || s->expr->kind != E_ASSIGN)
        return 0;
    const kfe_expr *ae = s->expr;
    const kfe_expr *dp = NULL;
    if (ae->op == OP_ASSIGN && rv_is_var_sym(ae->a, isum_sym) &&
        ae->b && ae->b->kind == E_CALL && ae->b->is_builtin &&
        ae->b->builtin_id == BI_DP4A && ae->b->nargs == 3 &&
        rv_is_var_sym(ae->b->args[2], isum_sym)) {
        dp = ae->b;
    } else if (ae->op == OP_ADD_ASG && rv_is_var_sym(ae->a, isum_sym) &&
               ae->b && ae->b->kind == E_CALL && ae->b->is_builtin &&
               ae->b->builtin_id == BI_DP4A && ae->b->nargs == 3 &&
               ae->b->args[2]->kind == E_CONST_INT && ae->b->args[2]->li == 0) {
        dp = ae->b;
    } else {
        return 0;
    }
    /* Only signed int x signed int __dp4a maps cleanly to IME2 vmadot.s8 */
    if (dp->args[0]->type.base == KFE_UINT || dp->args[0]->type.base == KFE_UCHAR ||
        dp->args[1]->type.base == KFE_UINT || dp->args[1]->type.base == KFE_UCHAR)
        return 0;
    if (rv_expr_uses_sym(dp->args[0], isum_sym) || rv_expr_uses_sym(dp->args[1], isum_sym))
        return 0;
    *a_out = dp->args[0];
    *b_out = dp->args[1];
    return 1;
}

static const kfe_expr *uj_peel_int_cast(const kfe_expr *e)
{
    while (e && e->kind == E_CAST && !e->type.pointer && e->type.base == KFE_INT)
        e = e->a;
    return e;
}

/* Match a signed integer multiply-accumulate statement:
 *   isum += (int)a * (int)b;   or   isum = isum + (int)a * (int)b; */
static int uj_match_i8_mul_add_stmt(const kfe_stmt *s, int isum_sym,
                                    const kfe_expr **a_out, const kfe_expr **b_out)
{
    if (!s || s->kind != S_EXPR || !s->expr || s->expr->kind != E_ASSIGN)
        return 0;
    const kfe_expr *ae = s->expr;
    const kfe_expr *prod = NULL;
    if (!rv_is_var_sym(ae->a, isum_sym) || !ae->b) return 0;
    if (ae->op == OP_ADD_ASG) {
        prod = ae->b;
    } else if (ae->op == OP_ASSIGN && ae->b->kind == E_BINOP && ae->b->op == OP_ADD) {
        if (rv_is_var_sym(ae->b->a, isum_sym))      prod = ae->b->b;
        else if (rv_is_var_sym(ae->b->b, isum_sym)) prod = ae->b->a;
        else return 0;
    } else {
        return 0;
    }
    prod = uj_peel_int_cast(prod);
    if (!prod || prod->kind != E_BINOP || prod->op != OP_MUL || !prod->a || !prod->b)
        return 0;
    const kfe_expr *ea = uj_peel_int_cast(prod->a);
    const kfe_expr *eb = uj_peel_int_cast(prod->b);
    if (!ea || !eb || rv_expr_uses_sym(ea, isum_sym) || rv_expr_uses_sym(eb, isum_sym))
        return 0;
    *a_out = ea;
    *b_out = eb;
    return 1;
}

/* Check if an inner loop is a __dp4a block-dot (lim=4|8) OR scalar int8xint8 block-dot (lim=16|32):
 *   for (int l = 0; l < 4|8; l++)   { [int decls...] isum = __dp4a(a, b, isum); }
 *   for (int l = 0; l < 16|32; l++) { [int decls...] isum += (int)a * (int)b; } */
static int uj_check_dp4a_inner_for(uj_plan *pl, const kfe_stmt *st)
{
    int l_sym, i, j;
    int64_t lim;
    if (pl->dp4a_isum_sym < 0 || pl->dp4a_for != NULL || pl->dp4a_n_unrolled > 0) return 0;
    if (!uj_is_unit_for(st, &l_sym, &lim)) return 0;
    int want_dp4a = (lim == 4 || lim == 8);
    int want_i8   = (lim == 16 || lim == 32);
    if (!want_dp4a && !want_i8) return 0;

    const kfe_stmt *body = st->sbody;
    const kfe_stmt *flat[16]; int nf = 0;
    if (body->kind == S_BLOCK) {
        for (i = 0; i < body->nbody && nf < 16; i++) {
            const kfe_stmt *s = body->body[i];
            if (s && s->kind == S_BLOCK && rv_is_decl_block(s)) {
                for (j = 0; j < s->nbody && nf < 16; j++) flat[nf++] = s->body[j];
            } else if (s) flat[nf++] = s;
        }
    } else flat[nf++] = body;
    if (nf == 0) return 0;
    const kfe_expr *wa = NULL, *xb = NULL;
    for (i = 0; i < nf; i++) {
        const kfe_stmt *s = flat[i];
        if (s->kind == S_DECL && !s->is_array && s->init && s->type.base != KFE_FLOAT &&
            !rv_expr_uses_sym(s->init, pl->dp4a_isum_sym)) {
            continue;
        } else if (!wa && want_dp4a && uj_match_dp4a_call_stmt(s, pl->dp4a_isum_sym, &wa, &xb)) {
            continue;
        } else if (!wa && want_i8 && uj_match_i8_mul_add_stmt(s, pl->dp4a_isum_sym, &wa, &xb)) {
            continue;
        } else {
            return 0;
        }
    }
    if (!wa || !xb) return 0;
    pl->dp4a_for        = st;
    pl->dp4a_w_e        = wa;
    pl->dp4a_x_e        = xb;
    pl->dp4a_elem_bytes = want_dp4a ? 4 : 1;
    pl->dp4a_loop_kind  = RV_QDOT_LOOP_BLOCK;
    pl->vec_len         = (int)lim;
    pl->is_dp4a         = 1;
    return 1;
}

/* Check if a single flat loop body is a flat INT8 dot product:
 *   for (int k = 0; k < K; k++) { [int decls...] isum += (int)W[row*K+k] * (int)X[k]; }
 *   for (int k = 0; k < K4; k++) { [int decls...] isum = __dp4a(W[row*K4+k], X[k], isum); } */
static int uj_check_flat_i8_body(uj_plan *pl, const kfe_stmt *st)
{
    int i, j;
    const kfe_stmt *body = st->sbody;
    const kfe_stmt *flat[16]; int nf = 0;
    if (!body) return 0;
    if (body->kind == S_BLOCK) {
        for (i = 0; i < body->nbody && nf < 16; i++) {
            const kfe_stmt *s = body->body[i];
            if (s && s->kind == S_BLOCK && rv_is_decl_block(s)) {
                for (j = 0; j < s->nbody && nf < 16; j++) flat[nf++] = s->body[j];
            } else if (s) flat[nf++] = s;
        }
    } else flat[nf++] = body;
    if (nf == 0) return 0;

    const kfe_expr *wa = NULL, *xb = NULL;
    int eb = 0;
    for (i = 0; i < nf; i++) {
        const kfe_stmt *s = flat[i];
        if (s->kind == S_DECL && !s->is_array && s->init && s->type.base != KFE_FLOAT &&
            !rv_expr_uses_sym(s->init, pl->dp4a_isum_sym)) {
            continue;
        } else if (!wa && uj_match_dp4a_call_stmt(s, pl->dp4a_isum_sym, &wa, &xb)) {
            eb = 4;
        } else if (!wa && uj_match_i8_mul_add_stmt(s, pl->dp4a_isum_sym, &wa, &xb)) {
            eb = 1;
        } else {
            return 0;
        }
    }
    if (!wa || !xb || !eb) return 0;
    pl->dp4a_for        = st;
    pl->dp4a_w_e        = wa;
    pl->dp4a_x_e        = xb;
    pl->dp4a_elem_bytes = eb;
    pl->dp4a_loop_kind  = RV_QDOT_LOOP_FLAT;
    pl->vec_len         = 16 / eb;
    pl->is_dp4a         = 1;
    return 1;
}

static int uj_is_cast_of_sym(const kfe_expr *e, int sym)
{
    if (!e) return 0;
    if (e->kind == E_CAST && e->type.base == KFE_FLOAT) e = e->a;
    return rv_is_var_sym(e, sym);
}

static int uj_match_dp4a_acc_stmt(const uj_plan *pl, const kfe_stmt *st,
                                  int isum_sym, const kfe_expr **scale_out)
{
    const kfe_expr *term = NULL, *fa = NULL, *fb = NULL;
    *scale_out = NULL;
    if (!st || st->kind != S_EXPR || !st->expr) return 0;
    if (!uj_match_acc_update(st->expr, pl->acc_syms[0], 0, -1, &term, &fa, &fb))
        return 0;
    if (fa && fb) {
        if (uj_is_cast_of_sym(fa, isum_sym) && !rv_expr_uses_sym(fb, isum_sym) && !uj_expr_uses_any_acc(pl, fb)) {
            *scale_out = fb; return 1;
        }
        if (uj_is_cast_of_sym(fb, isum_sym) && !rv_expr_uses_sym(fa, isum_sym) && !uj_expr_uses_any_acc(pl, fa)) {
            *scale_out = fa; return 1;
        }
        return 0;
    }
    if (!term) return 0;
    if (uj_is_cast_of_sym(term, isum_sym)) { *scale_out = NULL; return 1; }
    if (term->kind == E_BINOP && term->op == OP_MUL) {
        if (uj_is_cast_of_sym(term->a, isum_sym) && !rv_expr_uses_sym(term->b, isum_sym) && !uj_expr_uses_any_acc(pl, term->b)) {
            *scale_out = term->b; return 1;
        }
        if (uj_is_cast_of_sym(term->b, isum_sym) && !rv_expr_uses_sym(term->a, isum_sym) && !uj_expr_uses_any_acc(pl, term->a)) {
            *scale_out = term->a; return 1;
        }
    }
    return 0;
}

static int uj_expr_uses_any_acc(const uj_plan *pl, const kfe_expr *e)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_VAR && !e->is_global && uj_find_acc(pl, e->sym) >= 0) return 1;
    if (uj_expr_uses_any_acc(pl, e->a) || uj_expr_uses_any_acc(pl, e->b) || uj_expr_uses_any_acc(pl, e->c))
        return 1;
    for (i = 0; i < e->nargs; i++) if (uj_expr_uses_any_acc(pl, e->args[i])) return 1;
    for (i = 0; i < e->ninit; i++) if (uj_expr_uses_any_acc(pl, e->init[i])) return 1;
    return 0;
}

static int uj_check_outer_body(uj_plan *pl, const kfe_stmt *st, int *found_vec)
{
    int i;
    if (!st) return 1;
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            if (!uj_check_outer_body(pl, st->body[i], found_vec)) return 0;
        return 1;
    case S_DECL:
        if (st->is_array || uj_expr_uses_any_acc(pl, st->init)) return 0;
        /* Canonicalize block-local float bsum_k = 0.0f; (up to 4, e.g. q6k_gemv a0..a3) */
        if (pl->scalar_acc && !pl->is_dp4a && pl->n_bsums < UJ_MAX_BSUMS && !st->type.pointer &&
            st->type.base == KFE_FLOAT && st->type.vec == 1 && st->init &&
            st->init->kind == E_CONST_FLOAT && st->init->ld == 0.0) {
            int bi = pl->n_bsums++;
            pl->bsum_syms[bi]    = st->sym;
            pl->bsum_decl_st[bi] = st;
            pl->bsum_add_st[bi]  = NULL;
            pl->bsum_scale_e[bi] = NULL;
            return 1;
        }
        /* Canonicalize block-local int isum = 0; for explicit CUDA __dp4a / scalar i8 block dots */
        if (pl->scalar_acc && pl->n_bsums == 0 && pl->dp4a_isum_sym < 0 && !st->type.pointer &&
            st->type.base == KFE_INT && st->type.vec == 1 && st->init &&
            st->init->kind == E_CONST_INT && st->init->li == 0) {
            pl->dp4a_isum_sym = st->sym;
            pl->dp4a_decl_st  = st;
            return 1;
        }
        /* Only mark a local decl as shared if it is NEVER mutated in main_for->sbody (P0-6) */
        if (st->init && rv_expr_only_syms(st->init, pl->shared) &&
            !rv_stmt_modifies_sym(pl->main_for->sbody, st->sym))
            pl->shared[st->sym] = 1;
        if (st->type.base == KFE_FLOAT && !st->type.pointer && st->init &&
            uj_match_fp16_load(st->init) != NULL)
            pl->fp16_sym[st->sym] = 1;
        return 1;
    case S_EXPR: {
        const kfe_expr *sc = NULL;
        const kfe_expr *da = NULL, *db = NULL;
        for (int bi = 0; bi < pl->n_bsums; bi++) {
            if (!pl->bsum_add_st[bi] &&
                uj_match_bsum_acc_stmt(pl, st, pl->bsum_syms[bi], &sc)) {
                pl->bsum_scale_e[bi] = sc;
                pl->bsum_add_st[bi]  = st;
                return 1;
            }
        }
        /* Match manually unrolled __dp4a(w_k, x_k, isum) statements (4 or 8 per block) */
        if (pl->dp4a_isum_sym >= 0 && !pl->dp4a_for && !pl->dp4a_add_st &&
            pl->dp4a_n_unrolled < 8 &&
            uj_match_dp4a_call_stmt(st, pl->dp4a_isum_sym, &da, &db)) {
            int k = pl->dp4a_n_unrolled++;
            pl->dp4a_unrolled_st[k] = st;
            pl->dp4a_unrolled_w[k]  = da;
            pl->dp4a_unrolled_x[k]  = db;
            pl->dp4a_elem_bytes     = 4;
            pl->dp4a_loop_kind      = RV_QDOT_LOOP_UNROLLED;
            pl->vec_len             = pl->dp4a_n_unrolled;
            pl->is_dp4a             = (pl->dp4a_n_unrolled == 4 || pl->dp4a_n_unrolled == 8);
            *found_vec              = pl->is_dp4a;
            return 1;
        }
        if (pl->is_dp4a && pl->dp4a_isum_sym >= 0 && !pl->dp4a_add_st &&
            uj_match_dp4a_acc_stmt(pl, st, pl->dp4a_isum_sym, &sc)) {
            pl->dp4a_scale_e = sc;
            pl->dp4a_add_st  = st;
            return 1;
        }
        if (uj_expr_uses_any_acc(pl, st->expr)) return 0;
        for (int bi = 0; bi < pl->n_bsums; bi++)
            if (rv_expr_uses_sym(st->expr, pl->bsum_syms[bi])) return 0;
        if (pl->dp4a_isum_sym >= 0 && rv_expr_uses_sym(st->expr, pl->dp4a_isum_sym)) return 0;
        /* Soundness (P0-6): forbid S_EXPR from mutating any pl->shared variable */
        if (uj_expr_modifies_any_shared(st->expr, pl->shared)) return 0;
        return 1;
    }
    case S_FOR:
        if (!pl->is_dp4a && uj_check_vec_inner_for(pl, st)) {
            if (pl->vec_len == 0) {
                int l_iv; int64_t l_lim;
                if (uj_is_unit_for(st, &l_iv, &l_lim)) pl->vec_len = (int)l_lim;
            }
            *found_vec = 1;
            return 1;
        }
        if (!(*found_vec) && pl->dp4a_isum_sym >= 0 && uj_check_dp4a_inner_for(pl, st)) {
            *found_vec = 1;
            return 1;
        }
        /* Allow invariant-trip nested outer loops (e.g. for (p=0;p<4;p++), for (n=0;n<256;n+=128)) */
        if (st->sinit && st->sinit->kind == S_DECL && !st->sinit->is_array && st->sinit->init &&
            rv_expr_only_syms(st->sinit->init, pl->shared) &&
            !rv_stmt_modifies_sym_or_exits(st->sbody, st->sinit->sym)) {
            int iv = st->sinit->sym;
            pl->shared[iv] = 1;
            pl->has_nested_for = 1;
            if (rv_expr_only_syms(st->scond, pl->shared) &&
                rv_expr_only_syms(st->sinc, pl->shared) &&
                uj_check_outer_body(pl, st->sbody, found_vec))
                return 1;
            pl->shared[iv] = 0;
        }
        return 0;
    default:
        return 0;
    }
}

static void uj_emit_vec_inner_for(rvctx *c, const uj_plan *pl, const kfe_stmt *st,
                                  const char *lm, const char *qm, int ind)
{
    int l_sym = st->sinit->sym, i, j;
    uint8_t vlocal[KFE_MAX_SYMS];
    memset(vlocal, 0, sizeof(vlocal));
    const kfe_stmt *body = st->sbody;
    const kfe_stmt *flat[32]; int nf = 0;
    if (body->kind == S_BLOCK) {
        for (i = 0; i < body->nbody && nf < 32; i++) {
            const kfe_stmt *s = body->body[i];
            if (s && s->kind == S_BLOCK && rv_is_decl_block(s)) {
                for (j = 0; j < s->nbody && nf < 32; j++) flat[nf++] = s->body[j];
            } else if (s) flat[nf++] = s;
        }
    } else flat[nf++] = body;

    for (i = 0; i < nf; i++) {
        const kfe_stmt *s = flat[i];
        if (s->kind == S_DECL) {
            int vk = uj_vkind(pl->callee, l_sym, vlocal, s->init);
            int dk = (s->type.base == KFE_FLOAT) ? UJ_VF32 :
                     (s->type.base == KFE_UCHAR || s->type.base == KFE_USHORT || s->type.base == KFE_UINT) ? UJ_VU32 : UJ_VI32;
            const char *vty = (dk == UJ_VF32) ? "vfloat32" : (dk == UJ_VU32) ? "vuint32" : "vint32";
            (void)vk;
            sb_indent(c->out, ind);
            sb_printf(c->out, "%s%s_t _vv%d_s%d = ", vty, lm, c->env ? c->env->uj_lane : 0, s->sym);
            uj_emit_vexpr(c, pl->callee, l_sym, vlocal, s->init, lm, qm, dk);
            sb_printf(c->out, ";\n");
            vlocal[s->sym] = (uint8_t)dk;
        } else {
            const kfe_expr *term_e = NULL, *fa = NULL, *fb = NULL;
            int tgt = uj_match_any_acc_update(pl, s->expr, l_sym, &term_e, &fa, &fb);
            char vname[32];
            if (tgt <= -2)
                snprintf(vname, sizeof(vname), "_vb_%d_%d", c->env ? c->env->uj_lane : 0, -tgt - 2);
            else
                snprintf(vname, sizeof(vname), "_va_%d_%d", c->env ? c->env->uj_lane : 0, tgt);
            if (term_e) {
                uj_emit_vacc_add(c, pl->callee, l_sym, vlocal, vname, term_e, lm, qm, ind);
            } else if (fa && fb) {
                int ka = uj_vkind(pl->callee, l_sym, vlocal, fa);
                int kb = uj_vkind(pl->callee, l_sym, vlocal, fb);
                sb_indent(c->out, ind);
                if (uj_is_vec(ka) && uj_is_vec(kb)) {
                    sb_printf(c->out, "%s = __riscv_vfmacc_vv_f32%s(%s, ", vname, lm, vname);
                    uj_emit_vexpr(c, pl->callee, l_sym, vlocal, fa, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", ");
                    uj_emit_vexpr(c, pl->callee, l_sym, vlocal, fb, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", _vl);\n");
                } else {
                    const kfe_expr *sc = uj_is_vec(ka) ? fb : fa;
                    const kfe_expr *ve = uj_is_vec(ka) ? fa : fb;
                    sb_printf(c->out, "%s = __riscv_vfmacc_vf_f32%s(%s, (float)(", vname, lm, vname);
                    rv_emit_expr(c, sc);
                    sb_printf(c->out, "), ");
                    uj_emit_vexpr(c, pl->callee, l_sym, vlocal, ve, lm, qm, UJ_VF32);
                    sb_printf(c->out, ", _vl);\n");
                }
            }
        }
    }
}

static void uj_emit_jammed_stmt(rvctx *c, const uj_plan *pl, const kfe_stmt *st,
                                int uf, const char *lm, const char *qm, int ind)
{
    int i, ln, bi;
    if (!st || c->out->failed) return;
    for (bi = 0; bi < pl->n_bsums; bi++) {
        if (st == pl->bsum_decl_st[bi]) {
            for (ln = 0; ln < uf; ln++) {
                sb_indent(c->out, ind);
                sb_printf(c->out, "vfloat32%s_t _vb_%d_%d = __riscv_vfmv_v_f_f32%s(0.0f, _vl);\n",
                          lm, ln, bi, lm);
            }
            return;
        }
        if (st == pl->bsum_add_st[bi]) {
            rv_emit_env env = { pl->callee, RV_BIND_UJ, 0, pl->shared, pl->fp16_sym, 0 };
            for (ln = 0; ln < uf; ln++) {
                env.uj_lane = ln;
                sb_indent(c->out, ind);
                if (pl->bsum_scale_e[bi]) {
                    sb_printf(c->out, "_va_%d_0 = __riscv_vfmacc_vf_f32%s(_va_%d_0, (float)(", ln, lm, ln);
                    rv_emit_expr_env(c, &env, pl->bsum_scale_e[bi]);
                    sb_printf(c->out, "), _vb_%d_%d, _vl);\n", ln, bi);
                } else {
                    sb_printf(c->out, "_va_%d_0 = __riscv_vfadd_vv_f32%s(_va_%d_0, _vb_%d_%d, _vl);\n",
                              ln, lm, ln, ln, bi);
                }
            }
            return;
        }
    }
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            uj_emit_jammed_stmt(c, pl, st->body[i], uf, lm, qm, ind);
        break;
    case S_DECL: {
        char ty[80];
        rv_emit_env env = { pl->callee, RV_BIND_UJ, 0, pl->shared, pl->fp16_sym, 0 };
        if (rv_emit_type_c(c, &st->type, ty, sizeof(ty)) != 0) return;
        const kfe_expr *hptr = (pl->fp16_sym[st->sym] && st->init) ? uj_match_fp16_load(st->init) : NULL;
        if (pl->shared[st->sym]) {
            sb_indent(c->out, ind);
            sb_printf(c->out, "%s us_s%d", ty, st->sym);
            if (st->init) { sb_printf(c->out, " = "); rv_emit_expr_env(c, &env, st->init); }
            sb_printf(c->out, "; (void)us_s%d;\n", st->sym);
            if (hptr) {
                sb_printf(c->out, "#ifdef __riscv_zvfh\n");
                sb_indent(c->out, ind);
                sb_printf(c->out, "_Float16 us_h%d = *(const _Float16 *)__builtin_assume_aligned((", st->sym);
                rv_emit_expr_env(c, &env, hptr);
                sb_printf(c->out, "), 2); (void)us_h%d;\n#else\n", st->sym);
                sb_indent(c->out, ind);
                sb_printf(c->out, "float us_h%d = us_s%d; (void)us_h%d;\n#endif\n", st->sym, st->sym, st->sym);
            }
        } else {
            for (ln = 0; ln < uf; ln++) {
                env.uj_lane = ln;
                sb_indent(c->out, ind);
                sb_printf(c->out, "%s ur%d_s%d", ty, ln, st->sym);
                if (st->init) { sb_printf(c->out, " = "); rv_emit_expr_env(c, &env, st->init); }
                sb_printf(c->out, "; (void)ur%d_s%d;\n", ln, st->sym);
                if (hptr) {
                    sb_printf(c->out, "#ifdef __riscv_zvfh\n");
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "_Float16 ur%d_h%d = *(const _Float16 *)__builtin_assume_aligned((", ln, st->sym);
                    rv_emit_expr_env(c, &env, hptr);
                    sb_printf(c->out, "), 2); (void)ur%d_h%d;\n#else\n", ln, st->sym);
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "float ur%d_h%d = ur%d_s%d; (void)ur%d_h%d;\n#endif\n",
                              ln, st->sym, ln, st->sym, ln, st->sym);
                }
            }
        }
        break;
    }
    case S_EXPR: {
        rv_emit_env env = { pl->callee, RV_BIND_UJ, 0, pl->shared, pl->fp16_sym, 0 };
        for (ln = 0; ln < uf; ln++) {
            env.uj_lane = ln;
            sb_indent(c->out, ind);
            rv_emit_expr_env(c, &env, st->expr);
            sb_printf(c->out, ";\n");
        }
        break;
    }
    case S_FOR:
        if (uj_check_vec_inner_for(pl, st)) {
            rv_emit_env env = { pl->callee, RV_BIND_UJ, 0, pl->shared, pl->fp16_sym, 0 };
            const rv_emit_env *prev = c->env;
            for (ln = 0; ln < uf; ln++) {
                env.uj_lane = ln;
                c->env = &env;
                uj_emit_vec_inner_for(c, pl, st, lm, qm, ind);
            }
            c->env = prev;
        } else {
            char ty[80];
            int iv = st->sinit->sym;
            rv_emit_env env = { pl->callee, RV_BIND_UJ, 0, pl->shared, pl->fp16_sym, 0 };
            if (rv_emit_type_c(c, &st->sinit->type, ty, sizeof(ty)) != 0) return;
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (%s us_s%d = ", ty, iv);
            rv_emit_expr_env(c, &env, st->sinit->init);
            sb_printf(c->out, "; ");
            rv_emit_expr_env(c, &env, st->scond);
            sb_printf(c->out, "; ");
            rv_emit_expr_env(c, &env, st->sinc);
            sb_printf(c->out, ") {\n");
            uj_emit_jammed_stmt(c, pl, st->sbody, uf, lm, qm, ind + 1);
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
        }
        break;
    default: break;
    }
}

/* Layer 1: Target-independent affine quantized dot-product matcher (rv_qdot_desc in rv_target.h) */

static int uj_expr_same(const kfe_expr *a, const kfe_expr *b)
{
    int i;
    if (a == b) return 1;
    if (!a || !b || a->kind != b->kind) return 0;
    switch (a->kind) {
    case E_CONST_INT:   return a->li == b->li;
    case E_CONST_FLOAT: return a->ld == b->ld;
    case E_VAR:         return a->is_global == b->is_global && a->sym == b->sym &&
                               a->cuda_builtin == b->cuda_builtin;
    case E_BINOP:
    case E_UNOP:
    case E_POSTOP:      return a->op == b->op && uj_expr_same(a->a, b->a) && uj_expr_same(a->b, b->b);
    case E_CAST:        return a->type.base == b->type.base && a->type.pointer == b->type.pointer &&
                               uj_expr_same(a->a, b->a);
    case E_INDEX:       return uj_expr_same(a->a, b->a) && uj_expr_same(a->b, b->b);
    case E_CALL:
        if (a->is_builtin != b->is_builtin || a->builtin_id != b->builtin_id ||
            a->callee != b->callee || a->nargs != b->nargs)
            return 0;
        for (i = 0; i < a->nargs; i++)
            if (!uj_expr_same(a->args[i], b->args[i])) return 0;
        return 1;
    default: return 0;
    }
}

static void uj_qdot_find_vec_for(const uj_plan *pl, const kfe_stmt *st,
                                 const kfe_stmt **found, int *cnt)
{
    int i;
    if (!st) return;
    if (st->kind == S_BLOCK) {
        for (i = 0; i < st->nbody; i++) uj_qdot_find_vec_for(pl, st->body[i], found, cnt);
    } else if (st->kind == S_FOR) {
        if (uj_check_vec_inner_for(pl, st)) {
            *found = st;
            (*cnt)++;
        } else {
            uj_qdot_find_vec_for(pl, st->sbody, found, cnt);
        }
    }
}

static int uj_qdot_collect_adds(const kfe_expr *e, const kfe_expr **terms, int *nt, int max_t)
{
    if (!e) return 0;
    if (e->kind == E_BINOP && e->op == OP_ADD)
        return uj_qdot_collect_adds(e->a, terms, nt, max_t) &&
               uj_qdot_collect_adds(e->b, terms, nt, max_t);
    if (*nt >= max_t) return 0;
    terms[(*nt)++] = e;
    return 1;
}

static int uj_qdot_collect_muls(const kfe_expr *e, const kfe_expr **facs, int *nf, int max_f)
{
    if (!e) return 0;
    if (e->kind == E_BINOP && e->op == OP_MUL)
        return uj_qdot_collect_muls(e->a, facs, nf, max_f) &&
               uj_qdot_collect_muls(e->b, facs, nf, max_f);
    if (*nf >= max_f) return 0;
    facs[(*nf)++] = e;
    return 1;
}

/* Trace a local pointer decl back to its root float* parameter in callee/fn */
static void uj_collect_decl_inits(const kfe_stmt *st, const kfe_expr **inits)
{
    int i;
    if (!st) return;
    if (st->kind == S_BLOCK) {
        for (i = 0; i < st->nbody; i++) uj_collect_decl_inits(st->body[i], inits);
    } else if (st->kind == S_DECL && st->sym >= 0 && st->sym < KFE_MAX_SYMS) {
        inits[st->sym] = st->init;
    } else if (st->kind == S_FOR) {
        uj_collect_decl_inits(st->sbody, inits);
    }
}

static int uj_trace_float_ptr_param(const kfe_function *fn, const kfe_expr *const *inits,
                                    int sym, int out_sym, int depth)
{
    if (depth > 8 || sym < 0 || sym >= fn->nsyms) return -1;
    if (sym < fn->nparams) {
        if (sym != out_sym && fn->syms[sym].type.pointer &&
            fn->syms[sym].type.base == KFE_FLOAT && fn->syms[sym].type.vec == 1)
            return sym;
        return -1;
    }
    const kfe_expr *ini = inits[sym];
    if (!ini) return -1;
    for (int s = 0; s < fn->nsyms; s++) {
        if (s != sym && fn->syms[s].type.pointer && fn->syms[s].type.base == KFE_FLOAT &&
            rv_expr_uses_sym(ini, s)) {
            int r = uj_trace_float_ptr_param(fn, inits, s, out_sym, depth + 1);
            if (r >= 0) return r;
        }
    }
    return -1;
}

static int uj_term_scale_same(const rv_qdot_term *a, const rv_qdot_term *b)
{
    int i;
    if (a->n_scale_f != b->n_scale_f) return 0;
    for (i = 0; i < a->n_scale_f; i++)
        if (!uj_expr_same(a->scale_f[i], b->scale_f[i])) return 0;
    if (a->bias_neg != b->bias_neg || a->bias_scale_n != b->bias_scale_n ||
        a->q_shift != b->q_shift)
        return 0;
    return uj_expr_same(a->bias_e, b->bias_e);
}

static void uj_emit_term_scale(rvctx *c, const rv_qdot_term *t)
{
    int i;
    if (t->n_scale_f <= 0) { sb_printf(c->out, "1.0f"); return; }
    for (i = 0; i < t->n_scale_f; i++) {
        if (i > 0) sb_printf(c->out, " * ");
        sb_printf(c->out, "(float)(");
        rv_emit_expr(c, t->scale_f[i]);
        sb_printf(c->out, ")");
    }
}

static void uj_emit_term_bias_eff(rvctx *c, const rv_qdot_term *t)
{
    if (!t->bias_e) {
        if (t->q_shift == 0) { sb_printf(c->out, "0.0f"); return; }
        sb_printf(c->out, "((float)(%d) * (", t->q_shift);
        uj_emit_term_scale(c, t);
        sb_printf(c->out, "))");
    } else {
        sb_printf(c->out, "(%s(float)(", t->bias_neg ? "-" : "");
        rv_emit_expr(c, t->bias_e);
        sb_printf(c->out, ")");
        for (int i = 0; i < t->bias_scale_n; i++) {
            sb_printf(c->out, " * (float)(");
            rv_emit_expr(c, t->scale_f[i]);
            sb_printf(c->out, ")");
        }
        if (t->q_shift != 0) {
            sb_printf(c->out, " + (float)(%d) * (", t->q_shift);
            uj_emit_term_scale(c, t);
            sb_printf(c->out, ")");
        }
        sb_printf(c->out, ")");
    }
}

/* Decompose a weight expression w_e into affine form:
 *   (scale_prod * (float)q_e) [+/- bias_e]
 * or factored:
 *   scale_prod * ((float)q_e [+/- bias_e])
 * where scale_prod and bias_e are loop-invariant wrt (l_sym, vlocal).
 * Any outer scales already collected in t->scale_f[0..outer_n-1] multiply the entire w_e. */
static int uj_decompose_affine_w(const kfe_expr *w_e, int l_sym, const uint8_t *vlocal,
                                 rv_qdot_term *t)
{
    const kfe_expr *prod = w_e;
    int outer_n = t->n_scale_f;
    if (!w_e) return 0;

    /* Peel outer additive bias: (scale * q) +/- m  or  m + (scale * q) */
    if (w_e->kind == E_BINOP && (w_e->op == OP_ADD || w_e->op == OP_SUB)) {
        int a_inv = !uj_expr_uses_l_or_vlocal(w_e->a, l_sym, vlocal);
        int b_inv = !uj_expr_uses_l_or_vlocal(w_e->b, l_sym, vlocal);
        if (!a_inv && b_inv) {
            prod = w_e->a;
            t->bias_e = w_e->b;
            t->bias_neg = (w_e->op == OP_SUB);
            t->bias_scale_n = outer_n;
        } else if (a_inv && !b_inv && w_e->op == OP_ADD) {
            prod = w_e->b;
            t->bias_e = w_e->a;
            t->bias_neg = 0;
            t->bias_scale_n = outer_n;
        } else {
            return 0;
        }
    }

    const kfe_expr *facs[6]; int nf = 0;
    if (!uj_qdot_collect_muls(prod, facs, &nf, 6) || nf < 1) return 0;
    const kfe_expr *qf = NULL;
    for (int f = 0; f < nf; f++) {
        if (!uj_expr_uses_l_or_vlocal(facs[f], l_sym, vlocal)) {
            if (t->n_scale_f >= 4) return 0;
            t->scale_f[t->n_scale_f++] = facs[f];
        } else {
            if (qf) return 0; /* >1 varying factor in weight expr */
            qf = facs[f];
        }
    }
    if (!qf) return 0;

    /* Peel optional factored zero-point: scale * ((float)q +/- zp) when bias_e not yet set */
    if (!t->bias_e && qf->kind == E_BINOP && (qf->op == OP_ADD || qf->op == OP_SUB)) {
        int a_inv = !uj_expr_uses_l_or_vlocal(qf->a, l_sym, vlocal);
        int b_inv = !uj_expr_uses_l_or_vlocal(qf->b, l_sym, vlocal);
        if (!a_inv && b_inv && qf->b->kind != E_CONST_INT) {
            t->bias_e = qf->b;
            t->bias_neg = (qf->op == OP_SUB);
            t->bias_scale_n = t->n_scale_f;
            qf = qf->a;
        } else if (a_inv && !b_inv && qf->op == OP_ADD && qf->a->kind != E_CONST_INT) {
            t->bias_e = qf->a;
            t->bias_neg = 0;
            t->bias_scale_n = t->n_scale_f;
            qf = qf->b;
        }
    }
    if (qf->kind == E_CAST && qf->type.base == KFE_FLOAT) qf = qf->a;
    t->q_e = qf;
    return 1;
}

/* Expand local float temporaries declared inside the l-loop (copy propagation)
 * while preserving integer vlocal symbols (so interval analysis & extract_strip_fn
 * keep integer bit-unpacking variables intact). */
static int uj_qdot_collect_muls_ex(const kfe_function *fn, const kfe_expr *e,
                                   const kfe_expr *const *vlocal_init,
                                   const kfe_expr **facs, int *nf, int max_f, int depth)
{
    if (!e || depth > 8) return 0;
    if (e->kind == E_VAR && !e->is_global && e->sym >= 0 && e->sym < fn->nsyms &&
        vlocal_init && vlocal_init[e->sym] && fn->syms[e->sym].type.base == KFE_FLOAT &&
        !fn->syms[e->sym].type.pointer) {
        return uj_qdot_collect_muls_ex(fn, vlocal_init[e->sym], vlocal_init, facs, nf, max_f, depth + 1);
    }
    if (e->kind == E_BINOP && e->op == OP_MUL)
        return uj_qdot_collect_muls_ex(fn, e->a, vlocal_init, facs, nf, max_f, depth + 1) &&
               uj_qdot_collect_muls_ex(fn, e->b, vlocal_init, facs, nf, max_f, depth + 1);
    if (*nf >= max_f) return 0;
    facs[(*nf)++] = e;
    return 1;
}

static int uj_trace_any_ptr_param(const kfe_function *fn, const kfe_expr *const *inits,
                                  int sym, int out_sym, int depth)
{
    if (depth > 8 || sym < 0 || sym >= fn->nsyms) return -1;
    if (sym < fn->nparams) {
        if (sym != out_sym && fn->syms[sym].type.pointer)
            return sym;
        return -1;
    }
    const kfe_expr *ini = inits[sym];
    if (!ini) return -1;
    for (int s = 0; s < fn->nsyms; s++) {
        if (s != sym && fn->syms[s].type.pointer && rv_expr_uses_sym(ini, s)) {
            int r = uj_trace_any_ptr_param(fn, inits, s, out_sym, depth + 1);
            if (r >= 0) return r;
        }
    }
    return -1;
}

/* Decompose an index expression without loop var into shared base terms + constant offset */
static int uj_split_const_off(const kfe_expr *e, const uint8_t *shared, uj_idx_l *out)
{
    if (!e) return 0;
    if (e->kind == E_CONST_INT) {
        out->off += e->li;
        return 1;
    }
    if (e->kind == E_BINOP && e->op == OP_ADD)
        return uj_split_const_off(e->a, shared, out) && uj_split_const_off(e->b, shared, out);
    if (e->kind == E_BINOP && e->op == OP_SUB && e->b && e->b->kind == E_CONST_INT) {
        out->off -= e->b->li;
        return uj_split_const_off(e->a, shared, out);
    }
    if (!rv_expr_only_syms(e, shared) || out->nbase >= 4) return 0;
    out->base[out->nbase++] = e;
    return 1;
}

/* Match an activation load x_ptr[idx] for INT8/dp4a dot products.
 * When l_sym >= 0, requires unit stride in l_sym; when l_sym < 0 (unrolled), splits const offset. */
static int uj_match_i8_x_elem(const kfe_function *callee, const uint8_t *shared_no_l,
                              const kfe_expr *fe, int l_sym,
                              const uint8_t *vlocal, const kfe_expr *const *vlocal_init,
                              int elem_bytes, const kfe_expr **x_ptr_out, uj_idx_l *xidx_out)
{
    int depth = 0;
    while (fe && depth++ < 4) {
        fe = uj_peel_int_cast(fe);
        if (fe && fe->kind == E_VAR && !fe->is_global &&
            fe->sym >= 0 && fe->sym < KFE_MAX_SYMS && vlocal && vlocal[fe->sym] &&
            vlocal_init && vlocal_init[fe->sym]) {
            fe = vlocal_init[fe->sym];
            continue;
        }
        break;
    }
    if (!fe || fe->kind != E_INDEX || !fe->a || fe->a->kind != E_VAR ||
        fe->a->is_global || fe->a->sym < 0 || fe->a->sym >= callee->nsyms)
        return 0;
    int psym = fe->a->sym;
    if (!shared_no_l[psym] || (vlocal && vlocal[psym]) || !callee->syms[psym].type.pointer)
        return 0;
    int bt = callee->syms[psym].type.base;
    int vt = callee->syms[psym].type.vec;
    if (elem_bytes == 4) {
        if (!(((bt == KFE_INT || bt == KFE_UINT) && vt == 1) || (bt == KFE_CHAR && vt == 4)))
            return 0;
    } else if (elem_bytes == 1) {
        if (!(bt == KFE_CHAR && vt == 1))
            return 0;
    } else {
        return 0;
    }
    memset(xidx_out, 0, sizeof(*xidx_out));
    if (l_sym >= 0) {
        if (!uj_match_index_l_gen(fe->b, l_sym, vlocal, xidx_out)) return 0;
        for (int bi = 0; bi < xidx_out->nbase; bi++)
            if (!rv_expr_only_syms(xidx_out->base[bi], shared_no_l)) return 0;
    } else {
        if (!uj_split_const_off(fe->b, shared_no_l, xidx_out)) return 0;
    }
    *x_ptr_out = fe->a;
    return 1;
}

/* Layer 1 matcher for INT8xINT8 quantized GEMV:
 *   1) Looped __dp4a block-dot:        for (l = 0; l < 4|8; l++) isum = __dp4a(w, x, isum);
 *   2) Looped scalar int8xint8 block:  for (l = 0; l < 16|32; l++) isum += (int)w * (int)x;
 *   3) Manually unrolled __dp4a:       4 or 8 consecutive __dp4a(w_k, x_k, isum) statements
 *   4) Single flat INT8/__dp4a loop:   for (k = 0; k < K; k++) isum += (int)w * (int)x; (or __dp4a) */
static int uj_match_dp4a_dot(const uj_plan *pl, const kfe_function *fn,
                             const kfe_stmt *const *pre_stmts, int n_pre,
                             const uint8_t *k_uniform, int out_sym, rv_qdot_desc *qd)
{
    const kfe_function *callee = pl->callee;
    const kfe_expr *decl_inits[KFE_MAX_SYMS];
    uint8_t shared_no_l[KFE_MAX_SYMS];
    int i, p, j;
    memset(decl_inits, 0, sizeof(decl_inits));
    for (i = 0; i < n_pre; i++) uj_collect_decl_inits(pre_stmts[i], decl_inits);
    uj_collect_decl_inits(pl->main_for->sbody, decl_inits);
    memcpy(shared_no_l, pl->shared, sizeof(shared_no_l));

    memset(qd, 0, sizeof(*qd));
    qd->x_p        = -1;
    qd->mode       = RV_QDOT_DP4A_I8;
    qd->loop_kind  = pl->dp4a_loop_kind;
    qd->elem_bytes = pl->dp4a_elem_bytes;
    qd->nterms     = 1;

    if (pl->dp4a_loop_kind == RV_QDOT_LOOP_UNROLLED) {
        /* Case 3: Manually unrolled 4 or 8 __dp4a statements (in-place per-statement extraction) */
        int nu = pl->dp4a_n_unrolled;
        if ((nu != 4 && nu != 8) || pl->dp4a_elem_bytes != 4 || pl->has_nested_for) return 0;
        int x_slot = -1;
        const kfe_expr *x_ptr0 = NULL;
        uj_idx_l xidx0;
        memset(&xidx0, 0, sizeof(xidx0));
        for (int ci = 0; ci < 2; ci++) {
            const kfe_expr *fe0 = (ci == 0) ? pl->dp4a_unrolled_w[0] : pl->dp4a_unrolled_x[0];
            const kfe_expr *xp_e = NULL;
            uj_idx_l tmp0;
            if (uj_match_i8_x_elem(callee, shared_no_l, fe0, -1, NULL, NULL, 4, &xp_e, &tmp0)) {
                x_slot = ci; x_ptr0 = xp_e; xidx0 = tmp0; break;
            }
        }
        if (x_slot < 0 || !x_ptr0) return 0;
        int xp = uj_trace_any_ptr_param(callee, decl_inits, x_ptr0->sym,
                                        pl->inline_body ? out_sym : -1, 0);
        if (xp < 0) return 0;
        for (int k = 0; k < nu; k++) {
            const kfe_expr *x_k = (x_slot == 0) ? pl->dp4a_unrolled_w[k] : pl->dp4a_unrolled_x[k];
            const kfe_expr *w_k = (x_slot == 0) ? pl->dp4a_unrolled_x[k] : pl->dp4a_unrolled_w[k];
            const kfe_expr *xp_k = NULL;
            uj_idx_l tmpk;
            if (!uj_match_i8_x_elem(callee, shared_no_l, x_k, -1, NULL, NULL, 4, &xp_k, &tmpk))
                return 0;
            if (!xp_k || xp_k->sym != x_ptr0->sym || tmpk.nbase != xidx0.nbase ||
                tmpk.off != xidx0.off + k)
                return 0;
            for (int bi = 0; bi < xidx0.nbase; bi++)
                if (!uj_expr_same(tmpk.base[bi], xidx0.base[bi])) return 0;
            if (rv_expr_uses_sym(w_k, xp)) return 0;
            qd->unrolled_st[k] = pl->dp4a_unrolled_st[k];
            qd->unrolled_q[k]  = w_k;
        }
        qd->x_p              = xp;
        qd->vec_for          = NULL;
        qd->l_sym            = -1;
        qd->vec_len          = nu;
        qd->terms[0].q_e     = qd->unrolled_q[0];
        qd->terms[0].x_ptr_e = x_ptr0;
        qd->terms[0].x_idx   = xidx0;
    } else {
        /* Cases 1, 2, 4: Looped __dp4a (lim=4|8), scalar int8 (lim=16|32), or flat 1-loop (k=0..K) */
        const kfe_stmt *vf = pl->dp4a_for;
        int l_sym = -1;
        int64_t lim = 0;
        if (!vf) return 0;
        if (pl->dp4a_loop_kind == RV_QDOT_LOOP_FLAT) {
            if (!vf->sinit || vf->sinit->kind != S_DECL) return 0;
            l_sym = vf->sinit->sym;
            shared_no_l[l_sym] = 0;
            lim = 16 / pl->dp4a_elem_bytes;
        } else {
            if (!uj_is_unit_for(vf, &l_sym, &lim)) return 0;
            if (pl->dp4a_elem_bytes == 4 && lim != 4 && lim != 8) return 0;
            if (pl->dp4a_elem_bytes == 1 && lim != 16 && lim != 32) return 0;
            shared_no_l[l_sym] = 0;
        }

        const kfe_stmt *flat[16]; int nf = 0;
        const kfe_stmt *vbody = vf->sbody;
        if (vbody->kind == S_BLOCK) {
            for (i = 0; i < vbody->nbody && nf < 16; i++) {
                const kfe_stmt *s = vbody->body[i];
                if (s && s->kind == S_BLOCK && rv_is_decl_block(s)) {
                    for (j = 0; j < s->nbody && nf < 16; j++) flat[nf++] = s->body[j];
                } else if (s) flat[nf++] = s;
            }
        } else flat[nf++] = vbody;

        uint8_t vlocal[KFE_MAX_SYMS], has_v[KFE_MAX_SYMS];
        int64_t vlo[KFE_MAX_SYMS], vhi[KFE_MAX_SYMS];
        const kfe_expr *vlocal_init[KFE_MAX_SYMS];
        memset(vlocal, 0, sizeof(vlocal));
        memset(has_v, 0, sizeof(has_v));
        memset(vlocal_init, 0, sizeof(vlocal_init));
        for (i = 0; i < nf; i++) {
            const kfe_stmt *s = flat[i];
            if (s && s->kind == S_DECL && s->sym >= 0 && s->sym < KFE_MAX_SYMS) {
                vlocal[s->sym]      = 1;
                vlocal_init[s->sym] = s->init;
                int64_t lo = 0, hi = 0;
                if (s->init && rv_eval_int_range_ex(callee, s->init, has_v, vlo, vhi, &lo, &hi)) {
                    has_v[s->sym] = 1; vlo[s->sym] = lo; vhi[s->sym] = hi;
                }
            }
        }

        const kfe_expr *cand[2] = { pl->dp4a_w_e, pl->dp4a_x_e };
        int x_slot = -1;
        const kfe_expr *x_ptr_e = NULL;
        uj_idx_l xidx;
        memset(&xidx, 0, sizeof(xidx));
        for (int ci = 0; ci < 2; ci++) {
            if (uj_match_i8_x_elem(callee, shared_no_l, cand[ci], l_sym,
                                   vlocal, vlocal_init, pl->dp4a_elem_bytes,
                                   &x_ptr_e, &xidx)) {
                x_slot = ci; break;
            }
        }
        if (x_slot < 0 || !x_ptr_e) return 0;
        const kfe_expr *w_arg = cand[1 - x_slot];
        int xp = uj_trace_any_ptr_param(callee, decl_inits, x_ptr_e->sym,
                                        pl->inline_body ? out_sym : -1, 0);
        if (xp < 0) return 0;
        if (rv_expr_uses_sym(w_arg, xp)) return 0;

        /* For scalar int8_t x int8_t, soundly prove weight fits signed [-128, 127] */
        if (pl->dp4a_elem_bytes == 1) {
            int64_t wlo = 0, whi = 0;
            if (!rv_eval_int_range_ex(callee, w_arg, has_v, vlo, vhi, &wlo, &whi)) return 0;
            if (wlo < -128 || whi > 127) return 0;
        }

        qd->x_p              = xp;
        qd->vec_for          = vf;
        qd->l_sym            = l_sym;
        qd->vec_len          = (int)lim;
        qd->terms[0].q_e     = w_arg;
        qd->terms[0].x_ptr_e = x_ptr_e;
        qd->terms[0].x_idx   = xidx;
    }

    /* Split pl->dp4a_scale_e into row-varying weight scales (terms[0].scale_f)
     * and row-invariant activation scales (qd->x_scale_f).
     * P0-5: use uj_qdot_collect_muls_ex to expand local float temps (e.g. float sx = Sx[b];),
     * and verify every x_scale_f references ONLY kernel-level uniforms + biv (never undeclared
     * block-local variables or nested loop induction variables!). */
    if (pl->dp4a_loop_kind != RV_QDOT_LOOP_FLAT && pl->dp4a_scale_e) {
        uint8_t xs_allowed[KFE_MAX_SYMS];
        memset(xs_allowed, 0, sizeof(xs_allowed));
        if (pl->inline_body) {
            memcpy(xs_allowed, k_uniform, sizeof(xs_allowed));
        } else {
            for (p = 0; p < callee->nparams && p < KFE_MAX_SYMS; p++)
                if (pl->shared[p]) xs_allowed[p] = 1;
        }
        int biv = pl->main_for->sinit->sym;
        if (biv >= 0 && biv < KFE_MAX_SYMS) xs_allowed[biv] = 1;

        const kfe_expr *sf[8]; int nsf = 0;
        if (!uj_qdot_collect_muls_ex(callee, pl->dp4a_scale_e, decl_inits, sf, &nsf, 8, 0))
            return 0;
        for (i = 0; i < nsf; i++) {
            if (rv_expr_only_syms(sf[i], pl->shared)) {
                if (!rv_expr_only_syms(sf[i], xs_allowed)) return 0;
                if (qd->n_x_scale_f >= 4) return 0;
                qd->x_scale_f[qd->n_x_scale_f++] = sf[i];
            } else {
                if (qd->terms[0].n_scale_f >= 4) return 0;
                qd->terms[0].scale_f[qd->terms[0].n_scale_f++] = sf[i];
            }
        }
    }

    if (!pl->inline_body) {
        for (p = 0; p < callee->nparams; p++) {
            if (!pl->shared[p]) {
                if (!callee->syms[p].type.pointer) return 0;
                if (qd->nkeys >= (int)KUDA_RV_MAX_TILE_KEYS) return 0;
                qd->key_p[qd->nkeys++] = p;
            }
        }
    } else {
        for (p = 0; p < fn->nparams; p++) {
            if (p == out_sym || p == qd->x_p) continue;
            if (!fn->syms[p].type.pointer) continue;
            int in_w = 0;
            if (qd->loop_kind == RV_QDOT_LOOP_UNROLLED) {
                for (i = 0; i < qd->vec_len && !in_w; i++)
                    if (rv_expr_uses_sym(qd->unrolled_q[i], p)) in_w = 1;
            } else {
                if (rv_expr_uses_sym(qd->terms[0].q_e, p)) in_w = 1;
            }
            for (i = 0; i < qd->terms[0].n_scale_f && !in_w; i++)
                if (rv_expr_uses_sym(qd->terms[0].scale_f[i], p)) in_w = 1;
            for (i = 0; i < n_pre && !in_w; i++)
                if (!pl->shared[pre_stmts[i]->sym] && rv_stmt_uses_sym(pre_stmts[i], p)) in_w = 1;
            if (!in_w && pl->main_for && pl->main_for->sbody->kind == S_BLOCK) {
                for (i = 0; i < pl->main_for->sbody->nbody && !in_w; i++) {
                    const kfe_stmt *ms = pl->main_for->sbody->body[i];
                    if (ms && ((ms->kind == S_DECL && !pl->shared[ms->sym]) ||
                               ms->kind == S_EXPR) && rv_stmt_uses_sym(ms, p))
                        in_w = 1;
                }
            }
            if (!in_w && qd->vec_for && qd->vec_for != pl->main_for &&
                qd->vec_for->sbody && qd->vec_for->sbody->kind == S_BLOCK) {
                for (i = 0; i < qd->vec_for->sbody->nbody && !in_w; i++) {
                    const kfe_stmt *ms = qd->vec_for->sbody->body[i];
                    if (ms && ms->kind == S_DECL && rv_stmt_uses_sym(ms, p))
                        in_w = 1;
                }
            }
            if (in_w) {
                if (qd->nkeys >= (int)KUDA_RV_MAX_TILE_KEYS) return 0;
                qd->key_p[qd->nkeys++] = p;
            }
        }
    }
    return (qd->nkeys > 0 && qd->x_p >= 0);
}

/* Layer 1: Target-independent pure-AST affine quantized dot-product matcher:
 *   - ZERO kernel-name, helper-name, or hardware ISA assumptions
 *   - Supports helper-call AND inline __global__ kernels
 *   - Supports float vsum[16/32], scalar float acc, factored block bsum, fmaf(), float temps, and __dp4a
 *   - Supports 1..4 row-varying pointer keys (packed W, or split W + S)
 *   - Supports symmetric (s*q*x) AND affine zero-point ((s*q +/- m)*x, s*(q +/- z)*x)
 *   - Classifies weight bitwidth purely via sound static interval analysis:
 *     span <= 15 -> RV_QDOT_I4, span <= 255 -> RV_QDOT_I8. */
static int uj_match_quant_dot(const uj_plan *pl, const kfe_function *fn,
                              const kfe_stmt *const *pre_stmts, int n_pre,
                              const uint8_t *k_uniform, int out_sym, rv_qdot_desc *qd)
{
    const kfe_function *callee = pl->callee;
    int p, i, j;
    memset(qd, 0, sizeof(*qd));
    qd->x_p = -1;
    if (pl->is_dp4a)
        return uj_match_dp4a_dot(pl, fn, pre_stmts, n_pre, k_uniform, out_sym, qd);
    if (pl->vec_len != 16 && pl->vec_len != 32) return 0;
    if (!pl->main_for->scond || pl->main_for->scond->kind != E_BINOP ||
        pl->main_for->scond->op != OP_LT)
        return 0;

    const kfe_stmt *vf = NULL; int vcnt = 0;
    uj_qdot_find_vec_for(pl, pl->main_for->sbody, &vf, &vcnt);
    if (vcnt != 1 || !vf) return 0;
    int l_sym = 0; int64_t lim = 0;
    if (!uj_is_unit_for(vf, &l_sym, &lim) || (lim != 16 && lim != 32)) return 0;
    qd->vec_for    = vf;
    qd->l_sym      = l_sym;
    qd->vec_len    = (int)lim;
    qd->loop_kind  = RV_QDOT_LOOP_BLOCK;
    qd->elem_bytes = 1;

    const kfe_stmt *flat[32]; int nf = 0;
    const kfe_stmt *body = vf->sbody;
    if (body->kind == S_BLOCK) {
        for (i = 0; i < body->nbody && nf < 32; i++) {
            const kfe_stmt *s = body->body[i];
            if (s && s->kind == S_BLOCK && rv_is_decl_block(s)) {
                for (j = 0; j < s->nbody && nf < 32; j++) flat[nf++] = s->body[j];
            } else if (s) flat[nf++] = s;
        }
    } else flat[nf++] = body;

    uint8_t vlocal[KFE_MAX_SYMS], has_v[KFE_MAX_SYMS];
    int64_t vlo[KFE_MAX_SYMS], vhi[KFE_MAX_SYMS];
    const kfe_expr *vlocal_init[KFE_MAX_SYMS];
    memset(vlocal, 0, sizeof(vlocal));
    memset(has_v, 0, sizeof(has_v));
    memset(vlocal_init, 0, sizeof(vlocal_init));
    const kfe_expr *raw_a[8], *raw_b[8];
    int raw_bsum[8]; /* P0-2 / P1-3: -1 = direct acc write, >= 0 = pl->bsum_syms[idx] */
    int nt = 0;
    for (i = 0; i < nf; i++) {
        const kfe_stmt *s = flat[i];
        const kfe_expr *term_e = NULL, *fa = NULL, *fb = NULL;
        int tgt = -1;
        if (s->kind == S_DECL) {
            if (s->sym < 0 || s->sym >= KFE_MAX_SYMS || !s->init) return 0;
            vlocal[s->sym] = 1;
            vlocal_init[s->sym] = s->init;
            int64_t lo = 0, hi = 0;
            if (rv_eval_int_range_ex(callee, s->init, has_v, vlo, vhi, &lo, &hi)) {
                has_v[s->sym] = 1; vlo[s->sym] = lo; vhi[s->sym] = hi;
            }
        } else if (s->kind == S_EXPR && s->expr &&
                   (tgt = uj_match_any_acc_update(pl, s->expr, l_sym, &term_e, &fa, &fb)) != -1) {
            int bi = (tgt <= -2) ? (-tgt - 2) : -1;
            if (term_e) {
                const kfe_expr *adds[8]; int na = 0;
                if (!uj_qdot_collect_adds(term_e, adds, &na, 8)) return 0;
                for (int k = 0; k < na; k++) {
                    if (nt >= 8) return 0;
                    raw_a[nt] = adds[k]; raw_b[nt] = NULL; raw_bsum[nt] = bi; nt++;
                }
            } else {
                if (nt >= 8) return 0;
                raw_a[nt] = fa; raw_b[nt] = fb; raw_bsum[nt] = bi; nt++;
            }
        } else return 0;
    }
    if (nt <= 0) return 0;

    const kfe_expr *decl_inits[KFE_MAX_SYMS];
    memset(decl_inits, 0, sizeof(decl_inits));
    for (i = 0; i < n_pre; i++) uj_collect_decl_inits(pre_stmts[i], decl_inits);
    uj_collect_decl_inits(pl->main_for->sbody, decl_inits);

    int64_t t_qlo[8], t_qhi[8];
    int all_fit_i4 = 1;
    for (i = 0; i < nt; i++) {
        const kfe_expr *facs[8]; int nfac = 0;
        if (!uj_qdot_collect_muls_ex(callee, raw_a[i], vlocal_init, facs, &nfac, 8, 0))
            return 0;
        if (raw_b[i] && !uj_qdot_collect_muls_ex(callee, raw_b[i], vlocal_init, facs, &nfac, 8, 0))
            return 0;
        if (nfac < 2) return 0;
        int xi = -1;
        uj_idx_l xidx;
        memset(&xidx, 0, sizeof(xidx));
        for (int f = 0; f < nfac; f++) {
            const kfe_expr *fe = facs[f];
            uj_idx_l tmp;
            memset(&tmp, 0, sizeof(tmp));
            if (xi < 0 && fe->kind == E_INDEX && fe->a && fe->a->kind == E_VAR &&
                !fe->a->is_global && fe->a->sym >= 0 && fe->a->sym < callee->nsyms &&
                pl->shared[fe->a->sym] && !vlocal[fe->a->sym] &&
                callee->syms[fe->a->sym].type.pointer &&
                callee->syms[fe->a->sym].type.base == KFE_FLOAT &&
                uj_match_index_l_gen(fe->b, l_sym, vlocal, &tmp)) {
                int base_ok = 1;
                for (int bi = 0; bi < tmp.nbase; bi++)
                    if (!rv_expr_only_syms(tmp.base[bi], pl->shared)) base_ok = 0;
                if (base_ok) { xi = f; xidx = tmp; break; }
            }
        }
        if (xi < 0) return 0;

        int xp = uj_trace_float_ptr_param(callee, decl_inits, facs[xi]->a->sym,
                                          pl->inline_body ? out_sym : -1, 0);
        if (xp < 0) return 0;
        if (qd->x_p < 0) qd->x_p = xp;
        else if (qd->x_p != xp) return 0;

        rv_qdot_term *tm = &qd->terms[i];
        memset(tm, 0, sizeof(*tm));
        /* P0-2 / P1-3: Fold hoisted block-sum scale ONLY into terms targeting that bsum_syms[bi]! */
        if (raw_bsum[i] >= 0 && pl->bsum_scale_e[raw_bsum[i]]) {
            if (!uj_qdot_collect_muls(pl->bsum_scale_e[raw_bsum[i]], tm->scale_f, &tm->n_scale_f, 4))
                return 0;
        }
        const kfe_expr *w_var = NULL;
        for (int f = 0; f < nfac; f++) {
            if (f == xi) continue;
            if (!uj_expr_uses_l_or_vlocal(facs[f], l_sym, vlocal)) {
                if (tm->n_scale_f >= 4) return 0;
                tm->scale_f[tm->n_scale_f++] = facs[f];
            } else {
                if (w_var) return 0;
                w_var = facs[f];
            }
        }
        if (!w_var || !uj_decompose_affine_w(w_var, l_sym, vlocal, tm))
            return 0;
        if (rv_expr_uses_sym(tm->q_e, qd->x_p)) return 0;

        int64_t qlo = 0, qhi = 0;
        if (!rv_eval_int_range_ex(callee, tm->q_e, has_v, vlo, vhi, &qlo, &qhi))
            return 0;
        if (qhi - qlo > 255) return 0;
        if (qhi - qlo > 15) all_fit_i4 = 0;
        t_qlo[i] = qlo;
        t_qhi[i] = qhi;

        tm->x_ptr_e = facs[xi]->a;
        tm->x_idx   = xidx;
    }

    if (!pl->inline_body) {
        for (p = 0; p < callee->nparams; p++) {
            if (!pl->shared[p]) {
                if (!callee->syms[p].type.pointer) return 0;
                if (qd->nkeys >= (int)KUDA_RV_MAX_TILE_KEYS) return 0;
                qd->key_p[qd->nkeys++] = p;
            }
        }
    } else {
        for (p = 0; p < fn->nparams; p++) {
            if (p == out_sym || p == qd->x_p) continue;
            if (!fn->syms[p].type.pointer) continue;
            int used = rv_stmt_uses_sym(pl->main_for, p);
            for (i = 0; i < n_pre && !used; i++)
                if (rv_stmt_uses_sym(pre_stmts[i], p)) used = 1;
            if (used) {
                if (qd->nkeys >= (int)KUDA_RV_MAX_TILE_KEYS) return 0;
                qd->key_p[qd->nkeys++] = p;
            }
        }
    }
    if (qd->nkeys <= 0 || qd->x_p < 0) return 0;

    qd->nterms = nt;
    if (all_fit_i4 &&
        ((qd->vec_len == 16 && nt == 2 && uj_term_scale_same(&qd->terms[0], &qd->terms[1]) &&
          t_qlo[0] == t_qlo[1] && t_qhi[0] == t_qhi[1]) ||
         (qd->vec_len == 32 && nt >= 1))) {
        qd->mode = RV_QDOT_I4;
        for (i = 0; i < nt; i++) {
            if (t_qlo[i] >= -8 && t_qhi[i] <= 7) qd->terms[i].q_shift = 0;
            else qd->terms[i].q_shift = (int)(t_qlo[i] + 8);
        }
    } else {
        qd->mode = RV_QDOT_I8;
        for (i = 0; i < nt; i++) {
            if (t_qlo[i] >= -128 && t_qhi[i] <= 127) qd->terms[i].q_shift = 0;
            else qd->terms[i].q_shift = (int)(t_qlo[i] + 128);
        }
    }
    qd->has_bias = 0;
    for (i = 0; i < nt; i++)
        if (qd->terms[i].bias_e != NULL || qd->terms[i].q_shift != 0)
            qd->has_bias = 1;
    return 1;
}

/* ---- Shared Warp / Shift-Div / Lane-0 / Butterfly Reduction helpers (P1-4) ----
 * Reused by both try_emit_grid_unroll_jam and try_emit_warp_row_dot. */

static int uj_expr_bdim_div32(const kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return uj_expr_bdim_div32(e->a);
    if (e->kind != E_BINOP) return 0;
    return (e->op == OP_SHR && rv_is_cvar_x(e->a, KFE_CVAR_BLOCK_DIM) && e->b && e->b->kind == E_CONST_INT && e->b->li == 5) ||
           (e->op == OP_DIV && rv_is_cvar_x(e->a, KFE_CVAR_BLOCK_DIM) && e->b && e->b->kind == E_CONST_INT && e->b->li == 32);
}

/* Match canonical warp butterfly sum reduction:
 *   for (int o = 16; o > 0 (or o); o >>= 1 (or o /= 2)) acc += __shfl_{down,xor}_sync(mask, acc, o); */
/* Verify that an epilogue expression `y[i] = epilogue(acc, i, uniforms)` is pure,
 * side-effect free, does not reference out_sym, and uses only {acc_sym, i_sym} U k_uniform. */
static int uj_epilogue_expr_ok(const kfe_function *fn, const kfe_expr *e,
                               int acc_sym, int i_sym, int out_sym,
                               const uint8_t *k_uniform, int *saw_acc)
{
    int i;
    if (!e) return 1;
    switch (e->kind) {
    case E_CONST_INT:
    case E_CONST_FLOAT:
        return 1;
    case E_VAR:
        if (e->cuda_builtin != KFE_CVAR_NONE) return 0;
        if (e->is_global) return 1;
        if (e->sym == acc_sym) { *saw_acc = 1; return 1; }
        if (e->sym == out_sym) return 0;
        if (e->sym == i_sym) return 1;
        return e->sym >= 0 && e->sym < KFE_MAX_SYMS && k_uniform[e->sym];
    case E_ASSIGN:
    case E_POSTOP:
        return 0;
    case E_UNOP:
        if (e->op == OP_PRE_INC || e->op == OP_PRE_DEC || e->op == OP_ADDR) return 0;
        return uj_epilogue_expr_ok(fn, e->a, acc_sym, i_sym, out_sym, k_uniform, saw_acc);
    case E_BINOP:
    case E_INDEX:
        return uj_epilogue_expr_ok(fn, e->a, acc_sym, i_sym, out_sym, k_uniform, saw_acc) &&
               uj_epilogue_expr_ok(fn, e->b, acc_sym, i_sym, out_sym, k_uniform, saw_acc);
    case E_CAST:
    case E_FIELD:
    case E_SWIZZLE:
        return uj_epilogue_expr_ok(fn, e->a, acc_sym, i_sym, out_sym, k_uniform, saw_acc);
    case E_TERNARY:
        return uj_epilogue_expr_ok(fn, e->a, acc_sym, i_sym, out_sym, k_uniform, saw_acc) &&
               uj_epilogue_expr_ok(fn, e->b, acc_sym, i_sym, out_sym, k_uniform, saw_acc) &&
               uj_epilogue_expr_ok(fn, e->c, acc_sym, i_sym, out_sym, k_uniform, saw_acc);
    case E_CALL:
        if (!e->is_builtin) return 0;
        if (e->builtin_id == BI_BARRIER || e->builtin_id == BI_SYNCWARP ||
            e->builtin_id == BI_SHFL || e->builtin_id == BI_SHFL_DOWN ||
            e->builtin_id == BI_SHFL_UP || e->builtin_id == BI_SHFL_XOR ||
            e->builtin_id == BI_ATOMIC_ADD || e->builtin_id == BI_ATOMIC_SUB ||
            e->builtin_id == BI_ATOMIC_EXCH || e->builtin_id == BI_ATOMIC_MIN ||
            e->builtin_id == BI_ATOMIC_MAX || e->builtin_id == BI_ATOMIC_AND ||
            e->builtin_id == BI_ATOMIC_OR || e->builtin_id == BI_ATOMIC_XOR ||
            e->builtin_id == BI_ATOMIC_CAS)
            return 0;
        for (i = 0; i < e->nargs; i++)
            if (!uj_epilogue_expr_ok(fn, e->args[i], acc_sym, i_sym, out_sym, k_uniform, saw_acc))
                return 0;
        return 1;
    default:
        return 0;
    }
}

/* Emit a clean portable scalar row computation for normalized block-dot loops
 * (used by is_dp4a tail/portable path and #else scalar fallback). */
static void uj_emit_scalar_row_body(rvctx *c, kfe_function *fn, const kfe_function *callee,
                                    const uj_plan *pl, const kfe_expr *call,
                                    const kfe_stmt *const *pre_stmts, int n_pre,
                                    int i_sym, int out_sym, int acc_sym,
                                    const kfe_expr *epilogue_expr, const kfe_expr *b_lim_expr,
                                    int ind)
{
    int p, i;
    if (!pl->inline_body) {
        sb_indent(c->out, ind);
        sb_printf(c->out, "int32_t s%d = _r; (void)s%d;\n", i_sym, i_sym);
        sb_indent(c->out, ind);
        sb_printf(c->out, "float _sres = ");
        rv_emit_expr(c, call);
        sb_printf(c->out, ";\n");
        sb_indent(c->out, ind);
        if (epilogue_expr) {
            sb_printf(c->out, "float s%d = _sres; (void)s%d; s%d[_r] = (", acc_sym, acc_sym, out_sym);
            rv_emit_expr(c, epilogue_expr);
            sb_printf(c->out, ");\n");
        } else {
            sb_printf(c->out, "s%d[_r] = _sres;\n", out_sym);
        }
        return;
    }
    sb_indent(c->out, ind);
    sb_printf(c->out, "int32_t s%d = _r; (void)s%d;\n", i_sym, i_sym);
    for (i = 0; i < n_pre; i++)
        rv_emit_stmt(c, pre_stmts[i], ind);
    if (pl->scalar_acc) {
        sb_indent(c->out, ind);
        if (pl->dp4a_loop_kind == RV_QDOT_LOOP_FLAT)
            sb_printf(c->out, "int32_t s%d = 0;\n", pl->acc_syms[0]);
        else
            sb_printf(c->out, "float s%d = 0.0f;\n", pl->acc_syms[0]);
    } else {
        for (i = 0; i < pl->nacc; i++) {
            sb_indent(c->out, ind);
            sb_printf(c->out, "float s%d[%d] = {0.0f};\n", pl->acc_syms[i], pl->vec_len);
        }
    }
    {
        int biv = pl->main_for->sinit->sym;
        sb_indent(c->out, ind);
        sb_printf(c->out, "for (int32_t s%d = 0; s%d < (int32_t)(", biv, biv);
        rv_emit_expr(c, b_lim_expr);
        sb_printf(c->out, "); s%d++) {\n", biv);
        rv_emit_stmt(c, pl->main_for->sbody, ind + 1);
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
    }
    if (!pl->scalar_acc) {
        sb_indent(c->out, ind);
        sb_printf(c->out, "float s%d = 0.0f;\n", acc_sym);
        for (i = 0; i < pl->nacc; i++) {
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (int32_t _rl = 0; _rl < %d; _rl++) s%d += s%d[_rl];\n",
                      pl->vec_len, acc_sym, pl->acc_syms[i]);
        }
    }
    sb_indent(c->out, ind);
    if (epilogue_expr) {
        sb_printf(c->out, "s%d[_r] = (", out_sym);
        rv_emit_expr(c, epilogue_expr);
        sb_printf(c->out, ");\n");
    } else {
        sb_printf(c->out, "s%d[_r] = s%d;\n", out_sym, acc_sym);
    }
    (void)fn; (void)callee; (void)p;
}

int rv_try_emit_grid_unroll_jam(kfe_program *prog, kfe_function *fn,
                                const rv_fn_facts *facts, const scan_res *sr,
                                sbuf *out, struct rvk_kernel_record *rec,
                                rv_trace_buf *tb)
{
    const kfe_stmt *b = fn->body;
    const kfe_expr *call = NULL, *out_idx = NULL, *n_lim = NULL, *b_lim_expr = NULL;
    const kfe_expr *epilogue_expr = NULL;
    const kfe_function *callee = NULL;
    const kfe_stmt *k_pre_stmts[16];
    int n_k_pre = 0, n_k_pre_before = 0;
    const kfe_stmt *raw_body[64];
    int n_raw_body = 0;
    const kfe_stmt *cb_stmts[64];
    int cb_n = 0;
    const kfe_stmt *pre_stmts[16];
    int n_pre = 0;
    uj_plan pl;
    uj_row_map_t row_map = UJ_MAP_GRID_STRIDE;
    int i, j, p, i_sym = -1, out_sym = -1, b_idx = -1, found_vec = 0;
    int warp_mode = 0, lane_sym = -1, tid_sym = -1, warp_sym = -1, nw_sym = -1, wid_sym = -1, tw_sym = -1;
    uint8_t k_uniform[KFE_MAX_SYMS];

    if (sr->has_barrier || sr->has_shared || sr->has_atomic) return 0;
    if (sr->has_shuffle && rv_strict_fp32()) return 0;
    if (rv_is_cvar_yz_stmt(b) || !b || b->kind != S_BLOCK || b->nbody < 1) return 0;

    memset(k_uniform, 0, sizeof(k_uniform));
    for (p = 0; p < fn->nparams; p++) k_uniform[p] = 1;

    /* ---- 1. Thread-to-Loop Canonicalization (3 standard CUDA row mappings) ---- */
    if (!sr->has_shuffle) {
        /* Try Mapping A: [k_pre decls...] + grid-stride `for (int i = gid; i < N; i += gdim*bdim)` */
        const kfe_stmt *last_s = b->body[b->nbody - 1];
        if (last_s && last_s->kind == S_FOR && last_s->sinit && last_s->sinit->kind == S_DECL &&
            !last_s->sinit->is_array && rv_is_gid1d_expr(last_s->sinit->init)) {
            int ok_pre = 1;
            for (i = 0; i < b->nbody - 1; i++) {
                const kfe_stmt *s = b->body[i];
                if (s && s->kind == S_IF && s->cond && !s->elseb && s->thenb &&
                    rv_expr_only_syms(s->cond, k_uniform) && n_k_pre < 16) {
                    const kfe_stmt *tb_s = s->thenb;
                    while (tb_s && tb_s->kind == S_BLOCK && tb_s->nbody == 1)
                        tb_s = tb_s->body[0];
                    if (tb_s && tb_s->kind == S_RETURN && !tb_s->expr) {
                        k_pre_stmts[n_k_pre++] = s;
                        continue;
                    }
                }
                if (!s || s->kind != S_DECL || s->is_array || !s->init ||
                    !rv_expr_only_syms(s->init, k_uniform) || n_k_pre >= 16) {
                    ok_pre = 0; break;
                }
                k_pre_stmts[n_k_pre++] = s;
                k_uniform[s->sym] = 1;
            }
            i_sym = last_s->sinit->sym;
            if (ok_pre && last_s->scond && last_s->scond->kind == E_BINOP && last_s->scond->op == OP_LT &&
                rv_is_var_sym(last_s->scond->a, i_sym) && rv_expr_only_syms(last_s->scond->b, k_uniform) &&
                last_s->sinc && last_s->sinc->kind == E_ASSIGN && last_s->sinc->op == OP_ADD_ASG &&
                rv_is_var_sym(last_s->sinc->a, i_sym) && last_s->sinc->b &&
                last_s->sinc->b->kind == E_BINOP && last_s->sinc->b->op == OP_MUL &&
                ((rv_is_cvar_x(last_s->sinc->b->a, KFE_CVAR_GRID_DIM) && rv_is_cvar_x(last_s->sinc->b->b, KFE_CVAR_BLOCK_DIM)) ||
                 (rv_is_cvar_x(last_s->sinc->b->b, KFE_CVAR_GRID_DIM) && rv_is_cvar_x(last_s->sinc->b->a, KFE_CVAR_BLOCK_DIM)))) {
                row_map = UJ_MAP_GRID_STRIDE;
                n_lim = last_s->scond->b;
                const kfe_stmt *gb = last_s->sbody;
                while (gb && gb->kind == S_BLOCK && gb->nbody == 1) gb = gb->body[0];
                if (!gb) return 0;
                if (gb->kind == S_BLOCK) {
                    if (gb->nbody > 64) return 0;
                    for (i = 0; i < gb->nbody; i++) raw_body[n_raw_body++] = gb->body[i];
                } else {
                    raw_body[n_raw_body++] = gb;
                }
            } else {
                n_k_pre = 0; i_sym = -1;
            }
        }
        /* Try Mapping B: 1-thread-per-row:
         *   [k_pre...] int i = gid; if (i >= N) return; <body...>
         *   OR [k_pre...] int i = gid; if (i < N) { <body...> } */
        if (i_sym < 0) {
            memset(k_uniform, 0, sizeof(k_uniform));
            for (p = 0; p < fn->nparams; p++) k_uniform[p] = 1;
            n_k_pre = 0;
            int idx = 0;
            while (idx < b->nbody) {
                const kfe_stmt *s = b->body[idx];
                if (s && s->kind == S_DECL && !s->is_array && s->init) {
                    if (i_sym < 0 && rv_is_gid1d_expr(s->init)) {
                        i_sym = s->sym;
                        idx++;
                        continue;
                    }
                    if (rv_expr_only_syms(s->init, k_uniform) && n_k_pre < 16) {
                        k_pre_stmts[n_k_pre++] = s;
                        k_uniform[s->sym] = 1;
                        idx++;
                        continue;
                    }
                }
                break;
            }
            if (i_sym < 0 || idx >= b->nbody) return 0;
            const kfe_stmt *g_if = b->body[idx];
            if (!g_if || g_if->kind != S_IF || g_if->elseb || !g_if->cond || g_if->cond->kind != E_BINOP)
                return 0;
            const kfe_stmt *tb = g_if->thenb;
            while (tb && tb->kind == S_BLOCK && tb->nbody == 1) tb = tb->body[0];
            if (g_if->cond->op == OP_GE && rv_is_var_sym(g_if->cond->a, i_sym) &&
                rv_expr_only_syms(g_if->cond->b, k_uniform) &&
                tb && tb->kind == S_RETURN && !tb->expr) {
                row_map = UJ_MAP_ONE_THR_ROW;
                n_lim = g_if->cond->b;
                for (i = idx + 1; i < b->nbody && n_raw_body < 64; i++)
                    raw_body[n_raw_body++] = b->body[i];
                if (b->nbody - (idx + 1) > 64) return 0;
            } else if (g_if->cond->op == OP_LT && rv_is_var_sym(g_if->cond->a, i_sym) &&
                       rv_expr_only_syms(g_if->cond->b, k_uniform) && idx == b->nbody - 1 && tb) {
                row_map = UJ_MAP_ONE_THR_ROW;
                n_lim = g_if->cond->b;
                if (tb->kind == S_BLOCK) {
                    if (tb->nbody > 64) return 0;
                    for (i = 0; i < tb->nbody; i++) raw_body[n_raw_body++] = tb->body[i];
                } else {
                    raw_body[n_raw_body++] = tb;
                }
            } else {
                return 0;
            }
        }
    } else {
        /* Mapping C: Warp-per-row with __shfl_{down,xor}_sync reduction (non-strict mode):
         *   Recognizes tid, warp, lane, nw, wid, total_warps + uniform k_pre decls,
         *   followed by EITHER `for (i = wid; i < N; i += total_warps)` OR `if (wid >= N) return;` */
        int idx = 0;
        warp_mode = 1;
        while (idx < b->nbody) {
            const kfe_stmt *s = b->body[idx];
            if (!s || s->kind != S_DECL || s->is_array || !s->init) break;
            if (tid_sym < 0 && rv_is_cvar_x(s->init, KFE_CVAR_THREAD_IDX)) {
                tid_sym = s->sym; idx++; continue;
            }
            if (warp_sym < 0 && tid_sym >= 0 && rv_is_shr5_or_div32(s->init, tid_sym)) {
                warp_sym = s->sym; idx++; continue;
            }
            if (lane_sym < 0 && (rv_is_and31_or_mod32(s->init, tid_sym) || rv_is_and31_or_mod32(s->init, -1))) {
                lane_sym = s->sym; idx++; continue;
            }
            if (nw_sym < 0 && uj_expr_bdim_div32(s->init)) {
                nw_sym = s->sym; idx++; continue;
            }
            if (wid_sym < 0 &&
                (rv_is_shr5_or_div32(s->init, -2) ||
                 (s->init->kind == E_BINOP && s->init->op == OP_ADD &&
                  ((warp_sym >= 0 && rv_is_var_sym(s->init->b, warp_sym) && s->init->a->kind == E_BINOP && s->init->a->op == OP_MUL &&
                    ((rv_is_cvar_x(s->init->a->a, KFE_CVAR_BLOCK_IDX) && nw_sym >= 0 && rv_is_var_sym(s->init->a->b, nw_sym)) ||
                     (rv_is_cvar_x(s->init->a->b, KFE_CVAR_BLOCK_IDX) && nw_sym >= 0 && rv_is_var_sym(s->init->a->a, nw_sym)))) ||
                   (warp_sym >= 0 && rv_is_var_sym(s->init->a, warp_sym) && s->init->b->kind == E_BINOP && s->init->b->op == OP_MUL &&
                    ((rv_is_cvar_x(s->init->b->a, KFE_CVAR_BLOCK_IDX) && nw_sym >= 0 && rv_is_var_sym(s->init->b->b, nw_sym)) ||
                     (rv_is_cvar_x(s->init->b->b, KFE_CVAR_BLOCK_IDX) && nw_sym >= 0 && rv_is_var_sym(s->init->b->a, nw_sym)))))))) {
                wid_sym = s->sym; idx++; continue;
            }
            if (tw_sym < 0 && s->init->kind == E_BINOP &&
                ((s->init->op == OP_MUL && nw_sym >= 0 &&
                  ((rv_is_cvar_x(s->init->a, KFE_CVAR_GRID_DIM) && rv_is_var_sym(s->init->b, nw_sym)) ||
                   (rv_is_cvar_x(s->init->b, KFE_CVAR_GRID_DIM) && rv_is_var_sym(s->init->a, nw_sym)))) ||
                 ((s->init->op == OP_SHR && s->init->b && s->init->b->kind == E_CONST_INT && s->init->b->li == 5) &&
                  s->init->a && s->init->a->kind == E_BINOP && s->init->a->op == OP_MUL &&
                  ((rv_is_cvar_x(s->init->a->a, KFE_CVAR_GRID_DIM) && rv_is_cvar_x(s->init->a->b, KFE_CVAR_BLOCK_DIM)) ||
                   (rv_is_cvar_x(s->init->a->b, KFE_CVAR_GRID_DIM) && rv_is_cvar_x(s->init->a->a, KFE_CVAR_BLOCK_DIM)))))) {
                tw_sym = s->sym; idx++; continue;
            }
            if (rv_expr_only_syms(s->init, k_uniform) && n_k_pre < 16) {
                k_pre_stmts[n_k_pre++] = s;
                k_uniform[s->sym] = 1;
                idx++; continue;
            }
            break;
        }
        if (lane_sym < 0 || wid_sym < 0 || idx >= b->nbody) return 0;
        const kfe_stmt *cur = b->body[idx];
        if (cur->kind == S_FOR && idx == b->nbody - 1 && cur->sinit && cur->sinit->kind == S_DECL &&
            cur->sinit->init && rv_is_var_sym(cur->sinit->init, wid_sym) &&
            cur->scond && cur->scond->kind == E_BINOP && cur->scond->op == OP_LT &&
            rv_is_var_sym(cur->scond->a, cur->sinit->sym) && rv_expr_only_syms(cur->scond->b, k_uniform) &&
            cur->sinc && cur->sinc->kind == E_ASSIGN && cur->sinc->op == OP_ADD_ASG &&
            rv_is_var_sym(cur->sinc->a, cur->sinit->sym) && tw_sym >= 0 && rv_is_var_sym(cur->sinc->b, tw_sym)) {
            row_map = UJ_MAP_GRID_STRIDE;
            i_sym = cur->sinit->sym;
            n_lim = cur->scond->b;
            const kfe_stmt *gb = cur->sbody;
            if (gb && gb->kind == S_BLOCK && gb->nbody <= 64) {
                for (i = 0; i < gb->nbody; i++) raw_body[n_raw_body++] = gb->body[i];
            } else return 0;
        } else if (cur->kind == S_IF && !cur->elseb && cur->cond && cur->cond->kind == E_BINOP) {
            const kfe_stmt *tb = cur->thenb;
            while (tb && tb->kind == S_BLOCK && tb->nbody == 1) tb = tb->body[0];
            if (cur->cond->op == OP_GE && rv_is_var_sym(cur->cond->a, wid_sym) &&
                rv_expr_only_syms(cur->cond->b, k_uniform) &&
                tb && tb->kind == S_RETURN && !tb->expr) {
                row_map = UJ_MAP_ONE_WARP_ROW;
                i_sym = wid_sym;
                n_lim = cur->cond->b;
                if (b->nbody - (idx + 1) > 64) return 0;
                for (i = idx + 1; i < b->nbody; i++) raw_body[n_raw_body++] = b->body[i];
            } else if (cur->cond->op == OP_LT && rv_is_var_sym(cur->cond->a, wid_sym) &&
                       rv_expr_only_syms(cur->cond->b, k_uniform) && idx == b->nbody - 1 &&
                       tb && tb->kind == S_BLOCK && tb->nbody <= 64) {
                row_map = UJ_MAP_ONE_WARP_ROW;
                i_sym = wid_sym;
                n_lim = cur->cond->b;
                for (i = 0; i < tb->nbody; i++) raw_body[n_raw_body++] = tb->body[i];
            } else {
                return 0;
            }
        } else {
            return 0;
        }
    }
    if (i_sym < 0 || !n_lim || n_raw_body < 1) return 0;
    /* P0-6: Remember how many k_pre_stmts appeared BEFORE the row guard (if (row >= N) return;) */
    n_k_pre_before = n_k_pre;

    memset(&pl, 0, sizeof(pl));
    pl.dp4a_isum_sym = -1;

    /* ---- 2. Extract final store (with optional Epilogue + warp lane==0 unwrap) ---- */
    int final_acc_sym = -1;
    const kfe_stmt *last_st = raw_body[n_raw_body - 1];
    if (warp_mode) {
        if (!last_st || last_st->kind != S_IF || last_st->elseb ||
            !rv_is_lane_eq0(last_st->cond, lane_sym))
            return 0;
        last_st = last_st->thenb;
        while (last_st && last_st->kind == S_BLOCK && last_st->nbody == 1) last_st = last_st->body[0];
    }
    if (!last_st || last_st->kind != S_EXPR || !last_st->expr ||
        last_st->expr->kind != E_ASSIGN || last_st->expr->op != OP_ASSIGN)
        return 0;
    out_idx = last_st->expr->a;
    if (!out_idx || out_idx->kind != E_INDEX || !out_idx->a || out_idx->a->kind != E_VAR ||
        out_idx->a->is_global || out_idx->a->sym < 0 || out_idx->a->sym >= fn->nparams ||
        !rv_is_var_sym(out_idx->b, i_sym))
        return 0;
    out_sym = out_idx->a->sym;
    if (!fn->syms[out_sym].type.pointer || fn->syms[out_sym].type.base != KFE_FLOAT ||
        fn->syms[out_sym].type.vec != 1)
        return 0;

    if (n_raw_body == 1 && !warp_mode && last_st->expr->b && last_st->expr->b->kind == E_CALL &&
        !last_st->expr->b->is_builtin) {
        /* Form A: y[i] = helper_dot(args...) */
        call = last_st->expr->b;
        if (!call->callee || rv_func_needs_sm(prog, call->callee) ||
            call->callee->ret.base != KFE_FLOAT || call->callee->ret.pointer ||
            call->callee->ret.vec != 1 || call->nargs != call->callee->nparams)
            return 0;
        callee = call->callee;
        if (!callee->body || callee->body->kind != S_BLOCK || callee->body->nbody < 2 ||
            callee->body->nbody > 64)
            return 0;
        if (uj_stmt_has_cvar(callee->body) || uj_stmt_writes_ptr(callee, callee->body))
            return 0;
        pl.callee = callee;
        pl.inline_body = 0;
        for (p = 0; p < callee->nparams; p++) {
            if (!rv_expr_uses_sym(call->args[p], i_sym))
                pl.shared[p] = 1;
        }
        for (i = 0; i < callee->body->nbody; i++) cb_stmts[cb_n++] = callee->body->body[i];
    } else if (n_raw_body >= 3) {
        /* Form B: inline __global__ body { [pre...] float acc = 0.0f; for(b) ...; [warp-reduce;] [if(lane==0)] y[i] = epilogue(acc); } */
        int body_end = n_raw_body - 1;
        if (warp_mode) {
            /* Strip and verify the warp butterfly reduction right before `if (lane == 0) y[i] = ...;` */
            if (body_end < 2) return 0;
            const kfe_stmt *wred = raw_body[body_end - 1];
            /* Find scalar acc_sym from wred: `acc += __shfl_{down,xor}_sync(..., acc, o)` */
            const kfe_stmt *wsb = (wred && wred->kind == S_FOR) ? wred->sbody : NULL;
            while (wsb && wsb->kind == S_BLOCK && wsb->nbody == 1) wsb = wsb->body[0];
            if (!wsb || wsb->kind != S_EXPR || !wsb->expr || wsb->expr->kind != E_ASSIGN ||
                !wsb->expr->a || wsb->expr->a->kind != E_VAR || wsb->expr->a->is_global)
                return 0;
            int wacc = wsb->expr->a->sym;
            if (!rv_match_warp_sum_for(wred, wacc)) return 0;
            final_acc_sym = wacc;
            body_end--;
        }
        for (i = 0; i < body_end; i++) {
            if (uj_stmt_has_cvar(raw_body[i]) || uj_stmt_writes_ptr(fn, raw_body[i]))
                return 0;
            cb_stmts[cb_n++] = raw_body[i];
        }
        callee = fn;
        pl.callee = fn;
        pl.inline_body = 1;
        memcpy(pl.shared, k_uniform, sizeof(pl.shared));
        pl.shared[i_sym] = 0;
        /* Check final_acc_sym and optional epilogue on last_st->expr->b */
        const kfe_expr *rhs = last_st->expr->b;
        if (!rhs) return 0;
        if (rhs->kind == E_VAR && !rhs->is_global && rhs->cuda_builtin == KFE_CVAR_NONE) {
            if (warp_mode && rhs->sym != final_acc_sym) return 0;
            final_acc_sym = rhs->sym;
            epilogue_expr = NULL;
        } else {
            /* Epilogue expression: find acc_sym if not already fixed by warp_mode */
            if (final_acc_sym < 0) {
                for (i = 0; i < cb_n; i++) {
                    const kfe_stmt *cs = cb_stmts[i];
                    if (cs && cs->kind == S_DECL && !cs->is_array && !cs->type.pointer &&
                        ((cs->type.base == KFE_FLOAT && cs->init &&
                          cs->init->kind == E_CONST_FLOAT && cs->init->ld == 0.0) ||
                         (cs->type.base == KFE_INT && cs->init &&
                          cs->init->kind == E_CONST_INT && cs->init->li == 0)) &&
                        rv_expr_uses_sym(rhs, cs->sym)) {
                        final_acc_sym = cs->sym;
                    }
                }
            }
            if (final_acc_sym < 0) return 0;
            int saw_acc = 0;
            if (!uj_epilogue_expr_ok(fn, rhs, final_acc_sym, i_sym, out_sym, k_uniform, &saw_acc) || !saw_acc)
                return 0;
            epilogue_expr = rhs;
        }
    } else {
        return 0;
    }

    /* ---- 3. Analyze body: main_for (unit stride OR warp lane-stride) + accumulators ---- */
    for (i = 0; i < cb_n; i++) {
        const kfe_stmt *s = cb_stmts[i];
        if (!s) return 0;
        /* Track uniform local declarations inside the row body (e.g. `int nb = K >> 5;`
         * written AFTER `if (row >= N) return;`) BEFORE checking `main_for` bounds!
         * P0-6: Only hoist if NEVER modified in any subsequent statement in cb_stmts! */
        if (b_idx < 0 && s->kind == S_DECL && !s->is_array && s->init &&
            rv_expr_only_syms(s->init, pl.shared) &&
            !uj_stmts_modify_sym(cb_stmts, i + 1, cb_n, s->sym) &&
            !(s->type.base == KFE_FLOAT && !s->type.pointer &&
              s->init->kind == E_CONST_FLOAT && s->init->ld == 0.0) &&
            !(pl.inline_body && s->sym == final_acc_sym &&
              s->type.base == KFE_INT && !s->type.pointer &&
              s->init->kind == E_CONST_INT && s->init->li == 0)) {
            pl.shared[s->sym] = 1;
            if (pl.inline_body && rv_expr_only_syms(s->init, k_uniform) && n_k_pre < 16) {
                k_pre_stmts[n_k_pre++] = s;
                k_uniform[s->sym] = 1;
            }
        }
        if (s->kind == S_FOR && s->sinit && s->sinit->kind == S_DECL && !s->sinit->is_array &&
            s->sinit->init && s->scond && s->scond->kind == E_BINOP && s->scond->op == OP_LT &&
            rv_is_var_sym(s->scond->a, s->sinit->sym) && s->scond->b &&
            rv_expr_only_syms(s->scond->b, pl.shared)) {
            /* P0-1: In warp_mode, NEVER match unit-stride `for(b=0; b<nb; b++)` (which has 32x semantics!) */
            int b_unit = (!warp_mode &&
                          s->sinit->init->kind == E_CONST_INT && s->sinit->init->li == 0 &&
                          s->sinc && ((s->sinc->kind == E_POSTOP && s->sinc->op == OP_POST_INC && rv_is_var_sym(s->sinc->a, s->sinit->sym)) ||
                                      (s->sinc->kind == E_UNOP && s->sinc->op == OP_PRE_INC && rv_is_var_sym(s->sinc->a, s->sinit->sym))));
            int b_warp = (warp_mode && rv_is_var_sym(s->sinit->init, lane_sym) &&
                          s->sinc && s->sinc->kind == E_ASSIGN && s->sinc->op == OP_ADD_ASG &&
                          rv_is_var_sym(s->sinc->a, s->sinit->sym) && s->sinc->b &&
                          s->sinc->b->kind == E_CONST_INT && s->sinc->b->li == 32);
            if (b_unit || b_warp) {
                int dummy_iv; int64_t dummy_lim;
                if (b_warp || !uj_is_unit_for(s, &dummy_iv, &dummy_lim) ||
                    (pl.vec_len > 0 && dummy_lim != pl.vec_len) || pl.vec_len == 0) {
                    if (b_idx >= 0) return 0;
                    b_idx = i;
                    b_lim_expr = s->scond->b;
                }
            }
        } else if (b_idx < 0 && s->kind == S_DECL && s->is_array &&
                   s->type.base == KFE_FLOAT && s->type.vec == 1 && !s->type.pointer &&
                   (s->array_len == 16 || s->array_len == 32)) {
            if (pl.scalar_acc || pl.nacc >= 2) return 0;
            if (pl.vec_len == 0) pl.vec_len = s->array_len;
            else if (pl.vec_len != s->array_len) return 0;
            pl.acc_syms[pl.nacc++] = s->sym;
        } else if (b_idx < 0 && s->kind == S_BLOCK && rv_is_decl_block(s)) {
            for (j = 0; j < s->nbody; j++) {
                const kfe_stmt *d = s->body[j];
                if (d && d->kind == S_DECL && d->is_array &&
                    d->type.base == KFE_FLOAT && d->type.vec == 1 && !d->type.pointer &&
                    (d->array_len == 16 || d->array_len == 32)) {
                    if (pl.scalar_acc || pl.nacc >= 2) return 0;
                    if (pl.vec_len == 0) pl.vec_len = d->array_len;
                    else if (pl.vec_len != d->array_len) return 0;
                    pl.acc_syms[pl.nacc++] = d->sym;
                }
            }
        } else if (b_idx < 0 && pl.nacc == 0 && s->kind == S_DECL && !s->is_array &&
                   s->type.base == KFE_FLOAT && s->type.vec == 1 && !s->type.pointer &&
                   s->init && s->init->kind == E_CONST_FLOAT && s->init->ld == 0.0) {
            pl.scalar_acc = 1;
            pl.acc_syms[0] = s->sym;
            pl.nacc = 1;
        } else if (b_idx < 0 && pl.nacc == 0 && pl.inline_body && s->sym == final_acc_sym &&
                   s->kind == S_DECL && !s->is_array &&
                   s->type.base == KFE_INT && s->type.vec == 1 && !s->type.pointer &&
                   s->init && s->init->kind == E_CONST_INT && s->init->li == 0) {
            pl.scalar_acc     = 1;
            pl.dp4a_loop_kind = RV_QDOT_LOOP_FLAT;
            pl.is_dp4a        = 1;
            pl.dp4a_isum_sym  = s->sym;
            pl.acc_syms[0]    = s->sym;
            pl.nacc           = 1;
        }
    }
    if (pl.nacc == 0 || b_idx < 0 || !b_lim_expr) return 0;
    pl.main_for = cb_stmts[b_idx];

    /* In warp_mode, verify lane/tid/warp/nw are NEVER referenced inside pre_stmts or main_for->sbody */
    if (warp_mode) {
        int bad_w = 0;
        int wsyms[5] = { lane_sym, tid_sym, warp_sym, nw_sym, tw_sym };
        for (int wi = 0; wi < 5; wi++) {
            if (wsyms[wi] < 0) continue;
            if (rv_stmt_uses_sym(pl.main_for->sbody, wsyms[wi])) bad_w = 1;
            for (i = 0; i < b_idx; i++)
                if (rv_stmt_uses_sym(cb_stmts[i], wsyms[wi])) bad_w = 1;
            if (epilogue_expr && rv_expr_uses_sym(epilogue_expr, wsyms[wi])) bad_w = 1;
        }
        if (bad_w) return 0;
    }

    /* Verify pre-loop statements (zero-inits for array acc, or helper decls like row ptrs) */
    for (i = 0; i < b_idx; i++) {
        const kfe_stmt *s = cb_stmts[i];
        if (s->kind == S_DECL) {
            if (uj_find_acc(&pl, s->sym) >= 0) continue;
            if (pl.inline_body && k_uniform[s->sym]) continue; /* already hoisted into k_pre_stmts */
            if (s->is_array || uj_expr_uses_any_acc(&pl, s->init) || n_pre >= 16) return 0;
            if (s->init && rv_expr_only_syms(s->init, pl.shared) &&
                !uj_stmts_modify_sym(cb_stmts, i + 1, cb_n, s->sym))
                pl.shared[s->sym] = 1;
            pre_stmts[n_pre++] = s;
            continue;
        }
        if (s->kind == S_BLOCK && rv_is_decl_block(s)) continue;
        if (pl.scalar_acc) return 0;
        int z_iv; int64_t z_lim;
        if (!uj_is_unit_for(s, &z_iv, &z_lim) || z_lim != pl.vec_len) return 0;
        const kfe_stmt *zb = s->sbody;
        const kfe_stmt *zf[8]; int nzf = 0;
        if (zb->kind == S_BLOCK) { for (j = 0; j < zb->nbody && nzf < 8; j++) zf[nzf++] = zb->body[j]; }
        else zf[nzf++] = zb;
        for (j = 0; j < nzf; j++) {
            const kfe_stmt *zs = zf[j];
            if (!zs || zs->kind != S_EXPR || !zs->expr || zs->expr->kind != E_ASSIGN ||
                zs->expr->op != OP_ASSIGN || !zs->expr->a || zs->expr->a->kind != E_INDEX ||
                !zs->expr->a->a || zs->expr->a->a->kind != E_VAR ||
                uj_find_acc(&pl, zs->expr->a->a->sym) < 0 || !rv_is_var_sym(zs->expr->a->b, z_iv) ||
                !zs->expr->b || zs->expr->b->kind != E_CONST_FLOAT || zs->expr->b->ld != 0.0)
                return 0;
        }
    }

    /* Verify post-loop epilogue */
    if (pl.scalar_acc) {
        if (pl.inline_body) {
            if (b_idx != cb_n - 1 || final_acc_sym != pl.acc_syms[0]) return 0;
        } else {
            if (b_idx != cb_n - 2) return 0;
            const kfe_stmt *ret = cb_stmts[cb_n - 1];
            if (!ret || ret->kind != S_RETURN || !ret->expr || !rv_is_var_sym(ret->expr, pl.acc_syms[0]))
                return 0;
        }
    } else {
        int acc_s = -1, saw_ret = 0;
        uint8_t summed[4] = {0, 0, 0, 0};
        for (i = b_idx + 1; i < cb_n; i++) {
            const kfe_stmt *s = cb_stmts[i];
            if (s->kind == S_DECL && !s->is_array && s->type.base == KFE_FLOAT &&
                s->init && s->init->kind == E_CONST_FLOAT && s->init->ld == 0.0) {
                acc_s = s->sym;
            } else if (s->kind == S_FOR && acc_s >= 0) {
                int r_iv; int64_t r_lim;
                if (!uj_is_unit_for(s, &r_iv, &r_lim) || r_lim != pl.vec_len) return 0;
                const kfe_stmt *rb = s->sbody;
                while (rb && rb->kind == S_BLOCK && rb->nbody == 1) rb = rb->body[0];
                if (!rb || rb->kind != S_EXPR || !rb->expr || rb->expr->kind != E_ASSIGN ||
                    rb->expr->op != OP_ADD_ASG || !rv_is_var_sym(rb->expr->a, acc_s))
                    return 0;
                const kfe_expr *re = rb->expr->b;
                if (re->kind == E_INDEX && re->a && re->a->kind == E_VAR &&
                    rv_is_var_sym(re->b, r_iv) && uj_find_acc(&pl, re->a->sym) >= 0) {
                    summed[uj_find_acc(&pl, re->a->sym)] = 1;
                } else if (re->kind == E_BINOP && re->op == OP_ADD &&
                           re->a->kind == E_INDEX && re->a->a && re->a->a->kind == E_VAR &&
                           rv_is_var_sym(re->a->b, r_iv) && uj_find_acc(&pl, re->a->a->sym) >= 0 &&
                           re->b->kind == E_INDEX && re->b->a && re->b->a->kind == E_VAR &&
                           rv_is_var_sym(re->b->b, r_iv) && uj_find_acc(&pl, re->b->a->sym) >= 0) {
                    summed[uj_find_acc(&pl, re->a->a->sym)] = 1;
                    summed[uj_find_acc(&pl, re->b->a->sym)] = 1;
                } else return 0;
            } else if (!pl.inline_body && s->kind == S_RETURN && s->expr && rv_is_var_sym(s->expr, acc_s)) {
                saw_ret = 1;
            } else return 0;
        }
        if (pl.inline_body) {
            if (acc_s < 0 || final_acc_sym != acc_s) return 0;
        } else {
            if (!saw_ret) return 0;
        }
        for (i = 0; i < pl.nacc; i++) if (!summed[i]) return 0;
    }

    /* Verify main_for body recursively (normal float vectorizable OR INT8/__dp4a dot) */
    pl.shared[pl.main_for->sinit->sym] = 1;
    if (pl.dp4a_loop_kind == RV_QDOT_LOOP_FLAT) {
        if (!uj_check_flat_i8_body(&pl, pl.main_for)) return 0;
        found_vec = 1;
    } else {
        if (!uj_check_outer_body(&pl, pl.main_for->sbody, &found_vec) || !found_vec || pl.vec_len == 0)
            return 0;
        for (i = 0; i < pl.n_bsums; i++)
            if (!pl.bsum_add_st[i]) return 0;
        if (pl.is_dp4a && !pl.dp4a_add_st) return 0;
        if (pl.dp4a_n_unrolled > 0 && pl.dp4a_n_unrolled != 4 && pl.dp4a_n_unrolled != 8)
            return 0;
    }

    /* ---- 4. Emit normalized Layer-2 RVV + Layer-3 target matrix-ISA kernel ---- */
    uint32_t kflags = (row_map == UJ_MAP_GRID_STRIDE) ? RVK_FLAG_GRID_STRIDE : RVK_FLAG_LINEAR_1D;
    if (rv_init_kernel_record(fn, rec, 0, kflags, NULL, 0) != 0)
        return 0;

    sbuf kbuf;
    rvctx c;
    memset(&kbuf, 0, sizeof(kbuf));
    memset(&c, 0, sizeof(c));
    c.prog = prog; c.fn = fn; c.out = &kbuf; c.in_kernel = 1;

    const rv_target_desc *tgt = rv_cur_target();
    rv_qdot_desc qd;
    const char *tgt_rej = NULL;
    int has_qdot = uj_match_quant_dot(&pl, fn, pre_stmts, n_pre, k_uniform, out_sym, &qd);
    if (has_qdot) {
        qd.m_batch = 1;
        qd.all_keys_const = 1;
        for (int ki = 0; ki < qd.nkeys; ki++) {
            int kp = qd.key_p[ki];
            int kconst = 0;
            if (pl.inline_body) {
                kconst = (kp >= 0 && kp < fn->nparams && fn->syms[kp].type.is_const) ? 1 : 0;
            } else if (call && kp >= 0 && kp < call->nargs) {
                int kr = rv_facts_expr_ptr_root(facts, call->args[kp]);
                kconst = (kr >= 0 && kr < fn->nparams && fn->syms[kr].type.is_const) ? 1 : 0;
            }
            qd.key_const[ki] = kconst;
            if (!kconst) qd.all_keys_const = 0;
        }
    }
    int use_target_qdot = (has_qdot && tgt->qdot.can_lower &&
                           tgt->qdot.can_lower(&qd, rv_strict_fp32(), &tgt_rej));
    if (has_qdot && !use_target_qdot && tgt_rej)
        RV_REJECT(tb, "target_qdot", "%s", tgt_rej);
    /* For is_dp4a without target IME2 (e.g. --target riscv64 or --strict-fp32), let normal
     * portable M0/SPMD emit it unless warp_mode needs our normalized loop or IME2 is active. */
    if (pl.is_dp4a && !use_target_qdot && !warp_mode) {
        RV_REJECT(tb, "grid_unroll_jam", "dp4a without target matrix ISA");
        free(kbuf.buf);
        return 0;
    }

    rv_qdot_emit_ctx qctx;
    memset(&qctx, 0, sizeof(qctx));
    qctx.c                = &c;
    qctx.fn               = fn;
    qctx.callee           = callee;
    qctx.fn_facts         = facts;
    qctx.body             = b;
    qctx.k_pre_stmts      = k_pre_stmts;
    qctx.n_k_pre          = n_k_pre;
    qctx.call             = call;
    qctx.pre_stmts        = pre_stmts;
    qctx.n_pre            = n_pre;
    qctx.pl               = &pl;
    qctx.rec              = rec;
    qctx.i_sym            = i_sym;
    qctx.out_sym          = out_sym;
    qctx.row_map          = row_map;
    qctx.epilogue_expr       = epilogue_expr;
    qctx.epilogue_acc_sym    = final_acc_sym;
    qctx.epilogue_acc_is_int = (pl.dp4a_loop_kind == RV_QDOT_LOOP_FLAT);
    qctx.b_lim_expr          = b_lim_expr;

    if (use_target_qdot && tgt->qdot.emit_helpers) {
        if (tgt->qdot.emit_helpers(&qctx, &qd) != 0) {
            RV_REJECT(tb, "grid_unroll_jam", "target helper emission failed");
            free(kbuf.buf);
            return 0;
        }
    }

    rv_emit_entry_open(&kbuf, fn->name, 1);
    sb_printf(&kbuf,
        "    const uint32_t _bdimx = _dim->block[0], _bdimy = _dim->block[1], _bdimz = _dim->block[2];\n"
        "    const uint32_t _tx = 0u, _ty = 0u, _tz = 0u;\n"
        "    (void)_pb; (void)_dim; (void)_bx; (void)_by; (void)_bz; (void)_smem; (void)_rt;\n"
        "    (void)_bdimx; (void)_bdimy; (void)_bdimz; (void)_tx; (void)_ty; (void)_tz;\n");

    if (rv_emit_param_unpack(&c, fn, rec, "s", 1, 0, NULL, 0) != 0) {
        free(kbuf.buf); return 0;
    }
    /* P0-6: Emit pre-guard k_pre_stmts BEFORE _lim check; defer post-guard k_pre_stmts
     * until AFTER `_lim <= 0` and `_i0 >= _i1` so N==0 launches never deref or div-by-0! */
    for (i = 0; i < n_k_pre_before; i++) {
        if (k_pre_stmts[i]->kind == S_IF) {
            sb_printf(&kbuf, "    if (");
            rv_emit_expr(&c, k_pre_stmts[i]->cond);
            sb_printf(&kbuf, ") return;\n");
        } else {
            rv_emit_stmt(&c, k_pre_stmts[i], 1);
        }
    }

    sb_printf(&kbuf, "    int32_t _lim = (int32_t)("); rv_emit_expr(&c, n_lim); sb_printf(&kbuf, ");\n");
    sb_printf(&kbuf, "    uint32_t _gx = _dim->grid[0];\n");
    sb_printf(&kbuf, "    if (_lim <= 0 || _gx == 0u) return;\n");
    if (use_target_qdot && tgt->qdot.emit_row_partition) {
        tgt->qdot.emit_row_partition(&qctx, &qd);
    } else if (row_map == UJ_MAP_ONE_THR_ROW) {
        sb_printf(&kbuf,
            "    uint64_t _r0_u = (uint64_t)_bx * (uint64_t)_bdimx;\n"
            "    uint64_t _r1_u = (uint64_t)(_bx + 1u) * (uint64_t)_bdimx;\n"
            "    int32_t _i0 = (_r0_u < (uint64_t)(uint32_t)_lim) ? (int32_t)_r0_u : _lim;\n"
            "    int32_t _i1 = (_r1_u < (uint64_t)(uint32_t)_lim) ? (int32_t)_r1_u : _lim;\n");
    } else if (row_map == UJ_MAP_ONE_WARP_ROW) {
        sb_printf(&kbuf,
            "    uint64_t _w0_u = ((uint64_t)_bx * (uint64_t)_bdimx + 31u) >> 5;\n"
            "    uint64_t _w1_u = ((uint64_t)(_bx + 1u) * (uint64_t)_bdimx + 31u) >> 5;\n"
            "    int32_t _i0 = (_w0_u < (uint64_t)(uint32_t)_lim) ? (int32_t)_w0_u : _lim;\n"
            "    int32_t _i1 = (_w1_u < (uint64_t)(uint32_t)_lim) ? (int32_t)_w1_u : _lim;\n");
    } else {
        sb_printf(&kbuf, "    int32_t _i0 = (int32_t)(((uint64_t)(uint32_t)_lim * _bx) / _gx);\n");
        sb_printf(&kbuf, "    int32_t _i1 = (int32_t)(((uint64_t)(uint32_t)_lim * (_bx + 1u)) / _gx);\n");
    }
    sb_printf(&kbuf, "    if (_i0 >= _i1) return;\n");
    for (i = n_k_pre_before; i < n_k_pre; i++)
        rv_emit_stmt(&c, k_pre_stmts[i], 1);

    if (!pl.inline_body) {
        for (p = 0; p < callee->nparams; p++) {
            if (pl.shared[p]) {
                char ty[80];
                if (rv_emit_type_c(&c, &callee->syms[p].type, ty, sizeof(ty)) != 0) { free(kbuf.buf); return 0; }
                if (callee->syms[p].type.pointer)
                    sb_printf(&kbuf, "    %s __restrict__ us_s%d = ", ty, p);
                else
                    sb_printf(&kbuf, "    %s us_s%d = ", ty, p);
                rv_emit_expr(&c, call->args[p]);
                sb_printf(&kbuf, "; (void)us_s%d;\n", p);
            }
        }
    } else {
        for (p = 0; p < fn->nparams; p++) {
            char ty[80];
            if (rv_emit_type_c(&c, &fn->syms[p].type, ty, sizeof(ty)) != 0) { free(kbuf.buf); return 0; }
            sb_printf(&kbuf, "    %s us_s%d = s%d; (void)us_s%d;\n", ty, p, p, p);
        }
        for (i = 0; i < n_k_pre; i++) {
            const kfe_stmt *ps = k_pre_stmts[i];
            char ty[80];
            if (ps->kind != S_DECL) continue;
            if (rv_emit_type_c(&c, &ps->type, ty, sizeof(ty)) != 0) { free(kbuf.buf); return 0; }
            sb_printf(&kbuf, "    %s us_s%d = s%d; (void)us_s%d;\n", ty, ps->sym, ps->sym, ps->sym);
        }
    }

    if (pl.is_dp4a) {
        /* Explicit __dp4a path: Layer-3 target IME2 fastpath + clean portable kfe_dp4a tail */
        sb_printf(&kbuf, "    int32_t _r = _i0;\n");
        if (use_target_qdot && tgt->qdot.emit_fastpath)
            tgt->qdot.emit_fastpath(&qctx, &qd);
        sb_printf(&kbuf, "    for (; _r < _i1; _r++) {\n");
        uj_emit_scalar_row_body(&c, fn, callee, &pl, call, pre_stmts, n_pre,
                                i_sym, out_sym, final_acc_sym, epilogue_expr, b_lim_expr, 2);
        sb_printf(&kbuf, "    }\n}\n\n");
    } else {
        sb_printf(&kbuf, "#ifdef __riscv_vector\n");
        /* Layer 2: Generic VLA RVV unroll-and-jam (optionally dual-specialized for wide-VLEN targets
         * and hooked by Layer 3 target matrix ISA fast paths). */
        int has_wide = (tgt->wide_vlenb > 0u);
        int n_vpaths = has_wide ? 2 : 1;
        for (int vpath = 0; vpath < n_vpaths; vpath++) {
            int is_wide = (has_wide && vpath == 0);
            int eff_nacc = pl.nacc;
            int eff_vlen = pl.vec_len;
            int use_m4_vla = (!is_wide && eff_nacc == 1 && eff_vlen == 32);
            const char *lm = is_wide ? (tgt->uj_wide_lmul ? tgt->uj_wide_lmul : "m1")
                                     : (use_m4_vla ? (tgt->uj_vla_m4_lmul ? tgt->uj_vla_m4_lmul : "m4")
                                                   : (tgt->uj_vla_lmul ? tgt->uj_vla_lmul : "m2"));
            const char *qm = is_wide ? (tgt->uj_wide_qmul ? tgt->uj_wide_qmul : "mf4")
                                     : (use_m4_vla ? (tgt->uj_vla_m4_qmul ? tgt->uj_vla_m4_qmul : "m1")
                                                   : (tgt->uj_vla_qmul ? tgt->uj_vla_qmul : "mf2"));
            int vla_uf = (tgt->uj_vla_uf > 1) ? tgt->uj_vla_uf : 4;
            int wide_uf = (tgt->uj_wide_uf > vla_uf) ? tgt->uj_wide_uf : vla_uf;
            const int ufs[3] = { wide_uf, vla_uf, 1 };
            int use_uf_wide = (is_wide && eff_nacc == 1 && !pl.has_nested_for && wide_uf > vla_uf);
            int p0 = use_uf_wide ? 0 : 1;
            if (has_wide)
                sb_printf(&kbuf, vpath == 0 ? "    if (_dim->vlenb >= %uu) {\n" : "    } else {\n",
                          tgt->wide_vlenb);
            else
                sb_printf(&kbuf, "    {\n");
            sb_printf(&kbuf, "        const vfloat32m1_t _vz = __riscv_vfmv_s_f_f32m1(0.0f, 1);\n");
            sb_printf(&kbuf, "        int32_t _r = _i0;\n");

            if (is_wide && use_target_qdot && tgt->qdot.emit_fastpath)
                tgt->qdot.emit_fastpath(&qctx, &qd);

            for (int pass = p0; pass < 3; pass++) {
                int uf = ufs[pass];
                if (uf > 1)
                    sb_printf(&kbuf, "        for (; _r + %d <= _i1; _r += %d) {\n", uf, uf);
                else
                    sb_printf(&kbuf, "        for (; _r < _i1; _r++) {\n");
                if (!pl.inline_body) {
                    sb_printf(&kbuf, "            int32_t s%d; (void)s%d;\n", i_sym, i_sym);
                    for (int ln = 0; ln < uf; ln++) {
                        sb_printf(&kbuf, "            s%d = _r + %d;\n", i_sym, ln);
                        for (p = 0; p < callee->nparams; p++) {
                            if (!pl.shared[p]) {
                                char ty[80];
                                if (rv_emit_type_c(&c, &callee->syms[p].type, ty, sizeof(ty)) != 0) { free(kbuf.buf); return 0; }
                                if (callee->syms[p].type.pointer)
                                    sb_printf(&kbuf, "            %s __restrict__ ur%d_s%d = ", ty, ln, p);
                                else
                                    sb_printf(&kbuf, "            %s ur%d_s%d = ", ty, ln, p);
                                rv_emit_expr(&c, call->args[p]);
                                sb_printf(&kbuf, ";\n");
                            }
                        }
                        sb_printf(&kbuf, "            float _sum_%d = 0.0f;\n", ln);
                    }
                } else {
                    for (int ln = 0; ln < uf; ln++) {
                        sb_printf(&kbuf, "            int32_t ur%d_s%d = _r + %d; (void)ur%d_s%d;\n",
                                  ln, i_sym, ln, ln, i_sym);
                        sb_printf(&kbuf, "            float _sum_%d = 0.0f;\n", ln);
                    }
                }
                if (n_pre > 0) {
                    for (i = 0; i < n_pre; i++)
                        uj_emit_jammed_stmt(&c, &pl, pre_stmts[i], uf, lm, qm, 3);
                }
                sb_printf(&kbuf, "            for (size_t _vl0 = 0; _vl0 < %du; ) {\n", (unsigned)eff_vlen);
                sb_printf(&kbuf, "                size_t _vl = __riscv_vsetvl_e32%s(%du - _vl0);\n", lm, (unsigned)eff_vlen);
                for (int ln = 0; ln < uf; ln++)
                    for (int ai = 0; ai < eff_nacc; ai++)
                        sb_printf(&kbuf, "                vfloat32%s_t _va_%d_%d = __riscv_vfmv_v_f_f32%s(0.0f, _vl);\n",
                                  lm, ln, ai, lm);
                {
                    int biv = pl.main_for->sinit->sym;
                    rv_emit_env benv = { callee, RV_BIND_UJ, 0, pl.shared, pl.fp16_sym, 0 };
                    sb_printf(&kbuf, "                for (int32_t us_s%d = 0; us_s%d < (int32_t)(", biv, biv);
                    rv_emit_expr_env(&c, &benv, b_lim_expr);
                    sb_printf(&kbuf, "); us_s%d++) {\n", biv);
                    uj_emit_jammed_stmt(&c, &pl, pl.main_for->sbody, uf, lm, qm, 5);
                    sb_printf(&kbuf, "                }\n");
                }
                for (int ln = 0; ln < uf; ln++) {
                    if (eff_nacc == 2) {
                        sb_printf(&kbuf, "                vfloat32%s_t _vs_%d = __riscv_vfadd_vv_f32%s(_va_%d_0, _va_%d_1, _vl);\n",
                                  lm, ln, lm, ln, ln);
                        sb_printf(&kbuf, "                _sum_%d += __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32%s_f32m1(_vs_%d, _vz, _vl));\n",
                                  ln, lm, ln);
                    } else {
                        sb_printf(&kbuf, "                _sum_%d += __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32%s_f32m1(_va_%d_0, _vz, _vl));\n",
                                  ln, lm, ln);
                    }
                }
                sb_printf(&kbuf, "                _vl0 += _vl;\n");
                sb_printf(&kbuf, "            }\n");
                for (int ln = 0; ln < uf; ln++) {
                    if (epilogue_expr) {
                        sb_printf(&kbuf,
                            "            { int32_t s%d = _r + %d; float s%d = _sum_%d; (void)s%d; (void)s%d; s%d[_r + %d] = (",
                            i_sym, ln, final_acc_sym, ln, i_sym, final_acc_sym, out_sym, ln);
                        rv_emit_expr(&c, epilogue_expr);
                        sb_printf(&kbuf, "); }\n");
                    } else {
                        sb_printf(&kbuf, "            s%d[_r + %d] = _sum_%d;\n", out_sym, ln, ln);
                    }
                }
                sb_printf(&kbuf, "        }\n");
            }
        }
        sb_printf(&kbuf, "    }\n#else\n");
        sb_printf(&kbuf, "    for (int32_t _r = _i0; _r < _i1; _r++) {\n");
        uj_emit_scalar_row_body(&c, fn, callee, &pl, call, pre_stmts, n_pre,
                                i_sym, out_sym, final_acc_sym, epilogue_expr, b_lim_expr, 2);
        sb_printf(&kbuf, "    }\n#endif\n}\n\n");
    }

    if (kbuf.failed) { free(kbuf.buf); RV_REJECT(tb, "grid_unroll_jam", "codegen error"); return 0; }
    sb_printf(out, "%s", kbuf.buf);
    free(kbuf.buf);
    {
        const char *mstr = (row_map == UJ_MAP_ONE_THR_ROW) ? "ONE_THR_ROW" :
                           (row_map == UJ_MAP_ONE_WARP_ROW) ? "ONE_WARP_ROW" : "GRID_STRIDE";
        const char *qstr = !has_qdot ? "NONE" :
                           (qd.mode == RV_QDOT_I4) ? "I4" :
                           (qd.mode == RV_QDOT_I8) ? "I8" :
                           (qd.mode == RV_QDOT_DP4A_I8) ? "DP4A_I8" : "NONE";
        const char *lstr = !has_qdot ? "RVV" :
                           (qd.loop_kind == RV_QDOT_LOOP_FLAT) ? "FLAT" :
                           (qd.loop_kind == RV_QDOT_LOOP_UNROLLED) ? "UNROLLED" : "BLOCK";
        rv_trace_commit(fn->name, tb, "grid_unroll_jam (map=%s, qdot=%s, loop=%s, target=%s%s)",
                        mstr, qstr, lstr, tgt->name, use_target_qdot ? "/IME2" : "/RVV");
    }
    return 1;
}


/* ---- Generic Warp-Per-Row FP32 Dot Collapse (RVK_FLAG_GRID_STRIDE) ------- *
 * Matches warp-per-row grid-stride FP32 dot kernels (e.g. gemv.cu):
 *   tid = bx*bdimx + tx; warp = tid >> 5; lane = tid & 31; nw = (gdimx*bdimx) >> 5;
 *   for (int i = warp; i < N; i += nw) {
 *       const float *w = <row_ptr(i)>;
 *       float acc = 0.0f;
 *       [if (vec) { float4 dot } else] for (int k = lane; k < K; k += 32) acc += w[k] * x[k];
 *       for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(..., acc, o);
 *       if (lane == 0) <out_stmt(i, acc)>;
 *   }
 * Lowers directly to contiguous [i0, i1) row-partitioned 4-row unroll-and-jam
 * RVV FP32 FMA + Zicbop prefetch with ZERO _soa, ZERO _smem, 1 call/core! */
static int wd_match_scalar_dot_for(const kfe_stmt *st, int lane_sym, int acc_sym,
                                   int *a_sym, uj_idx_l *a_idx,
                                   int *b_sym, uj_idx_l *b_idx, const kfe_expr **k_lim)
{
    const kfe_stmt *sb;
    const kfe_expr *mul, *ea, *eb;
    int k_sym;
    while (st && st->kind == S_BLOCK && st->nbody == 1) st = st->body[0];
    if (!st || st->kind != S_FOR || !st->sinit || st->sinit->kind != S_DECL ||
        st->sinit->is_array || !rv_is_var_sym(st->sinit->init, lane_sym))
        return 0;
    k_sym = st->sinit->sym;
    if (!st->scond || st->scond->kind != E_BINOP || st->scond->op != OP_LT ||
        !rv_is_var_sym(st->scond->a, k_sym) || !st->scond->b)
        return 0;
    if (!st->sinc || st->sinc->kind != E_ASSIGN || st->sinc->op != OP_ADD_ASG ||
        !rv_is_var_sym(st->sinc->a, k_sym) || !st->sinc->b ||
        st->sinc->b->kind != E_CONST_INT || st->sinc->b->li != 32)
        return 0;
    sb = st->sbody;
    while (sb && sb->kind == S_BLOCK && sb->nbody == 1) sb = sb->body[0];
    if (!sb || sb->kind != S_EXPR || !sb->expr || sb->expr->kind != E_ASSIGN ||
        sb->expr->op != OP_ADD_ASG || !rv_is_var_sym(sb->expr->a, acc_sym))
        return 0;
    mul = sb->expr->b;
    if (!mul || mul->kind != E_BINOP || mul->op != OP_MUL) return 0;
    ea = mul->a; eb = mul->b;
    memset(a_idx, 0, sizeof(*a_idx));
    memset(b_idx, 0, sizeof(*b_idx));
    if (!ea || ea->kind != E_INDEX || !ea->a || ea->a->kind != E_VAR ||
        ea->a->is_global || ea->a->cuda_builtin != KFE_CVAR_NONE ||
        !uj_match_index_l_gen(ea->b, k_sym, NULL, a_idx))
        return 0;
    if (!eb || eb->kind != E_INDEX || !eb->a || eb->a->kind != E_VAR ||
        eb->a->is_global || eb->a->cuda_builtin != KFE_CVAR_NONE ||
        !uj_match_index_l_gen(eb->b, k_sym, NULL, b_idx))
        return 0;
    *a_sym = ea->a->sym;
    *b_sym = eb->a->sym;
    *k_lim = st->scond->b;
    return 1;
}

static int wd_is_f4_lane_var(const kfe_expr *e, int v_sym, int lane)
{
    static const char lch[4] = { 'x', 'y', 'z', 'w' };
    if (!e || lane < 0 || lane > 3) return 0;
    if (e->kind == E_SWIZZLE && e->nswiz == 1 && rv_is_var_sym(e->a, v_sym))
        return rv_swiz_field(e->swizzle[0]) == lch[lane];
    if (e->kind == E_FIELD && rv_is_var_sym(e->a, v_sym) && e->name)
        return e->name[0] == lch[lane] && e->name[1] == '\0';
    return 0;
}

static int wd_is_f4_dot_body(const kfe_stmt *st, int j_sym, int w4_sym, int x4_sym,
                             int acc_sym, int *va_sym, int *vb_sym, int *has_acc)
{
    int j;
    if (!st) return 1;
    if (st->kind == S_BLOCK) {
        for (j = 0; j < st->nbody; j++)
            if (!wd_is_f4_dot_body(st->body[j], j_sym, w4_sym, x4_sym, acc_sym, va_sym, vb_sym, has_acc))
                return 0;
        return 1;
    }
    if (st->kind == S_EXPR && !st->expr) return 1;
    if (st->kind == S_DECL && !st->is_array && st->type.base == KFE_FLOAT && st->type.vec == 4 &&
        st->init && st->init->kind == E_INDEX && rv_is_var_sym(st->init->b, j_sym)) {
        if (*va_sym < 0 && rv_is_var_sym(st->init->a, w4_sym)) { *va_sym = st->sym; return 1; }
        if (*vb_sym < 0 && rv_is_var_sym(st->init->a, x4_sym)) { *vb_sym = st->sym; return 1; }
        return 0;
    }
    if (st->kind == S_EXPR && st->expr && st->expr->kind == E_ASSIGN &&
        st->expr->op == OP_ADD_ASG && rv_is_var_sym(st->expr->a, acc_sym) &&
        *va_sym >= 0 && *vb_sym >= 0 && !(*has_acc)) {
        const kfe_expr *parts[4];
        int mask = 0, k, lane;
        if (!rv_f4_split_4sum(st->expr->b, parts)) return 0;
        for (k = 0; k < 4; k++) {
            const kfe_expr *t = parts[k];
            int matched_lane = -1;
            if (!t || t->kind != E_BINOP || t->op != OP_MUL) return 0;
            for (lane = 0; lane < 4; lane++) {
                if ((wd_is_f4_lane_var(t->a, *va_sym, lane) && wd_is_f4_lane_var(t->b, *vb_sym, lane)) ||
                    (wd_is_f4_lane_var(t->a, *vb_sym, lane) && wd_is_f4_lane_var(t->b, *va_sym, lane))) {
                    matched_lane = lane;
                    break;
                }
            }
            if (matched_lane < 0 || (mask & (1 << matched_lane))) return 0;
            mask |= (1 << matched_lane);
        }
        if (mask != 0xF) return 0;
        *has_acc = 1;
        return 1;
    }
    return 0;
}

static int wd_is_f4_dot_branch(const kfe_stmt *st, int lane_sym, int acc_sym,
                               int w_sym, int x_sym, const kfe_expr *k_lim)
{
    int i, found_for = 0, w4_sym = -1, x4_sym = -1;
    if (!st || st->kind != S_BLOCK) return 0;
    for (i = 0; i < st->nbody; i++) {
        const kfe_stmt *s = st->body[i];
        if (s->kind == S_EXPR && !s->expr) continue;
        if (s->kind == S_BLOCK && s->nbody == 0) continue;
        if (s->kind == S_DECL && !s->is_array && s->type.pointer &&
            s->type.base == KFE_FLOAT && s->type.vec == 4) {
            const kfe_expr *in = s->init;
            if (in && in->kind == E_CAST) in = in->a;
            if (w4_sym < 0 && rv_is_var_sym(in, w_sym)) { w4_sym = s->sym; continue; }
            if (x4_sym < 0 && rv_is_var_sym(in, x_sym)) { x4_sym = s->sym; continue; }
            return 0;
        } else if (!found_for && w4_sym >= 0 && x4_sym >= 0 &&
                   s->kind == S_FOR && s->sinit && s->sinit->kind == S_DECL && !s->sinit->is_array &&
                   rv_is_var_sym(s->sinit->init, lane_sym) &&
                   s->scond && s->scond->kind == E_BINOP && s->scond->op == OP_LT &&
                   rv_is_var_sym(s->scond->a, s->sinit->sym) && s->scond->b &&
                   ((s->scond->b->kind == E_BINOP && s->scond->b->op == OP_SHR &&
                     rv_expr_same_simple(s->scond->b->a, k_lim) &&
                     s->scond->b->b && s->scond->b->b->kind == E_CONST_INT && s->scond->b->b->li == 2) ||
                    (s->scond->b->kind == E_BINOP && s->scond->b->op == OP_DIV &&
                     rv_expr_same_simple(s->scond->b->a, k_lim) &&
                     s->scond->b->b && s->scond->b->b->kind == E_CONST_INT && s->scond->b->b->li == 4)) &&
                   s->sinc && s->sinc->kind == E_ASSIGN && s->sinc->op == OP_ADD_ASG &&
                   rv_is_var_sym(s->sinc->a, s->sinit->sym) &&
                   s->sinc->b && s->sinc->b->kind == E_CONST_INT && s->sinc->b->li == 32 &&
                   s->sbody) {
            int va_sym = -1, vb_sym = -1, has_acc = 0;
            if (!wd_is_f4_dot_body(s->sbody, s->sinit->sym, w4_sym, x4_sym, acc_sym,
                                   &va_sym, &vb_sym, &has_acc) || !has_acc)
                return 0;
            found_for = 1;
        } else {
            return 0;
        }
    }
    return found_for;
}

static int wd_stmt_only_syms(const kfe_stmt *st, const uint8_t *allowed)
{
    int i;
    if (!st) return 1;
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            if (!wd_stmt_only_syms(st->body[i], allowed)) return 0;
        return 1;
    case S_EXPR:
        return rv_expr_only_syms(st->expr, allowed);
    case S_IF:
        return rv_expr_only_syms(st->cond, allowed) &&
               wd_stmt_only_syms(st->thenb, allowed) &&
               wd_stmt_only_syms(st->elseb, allowed);
    default:
        return 0;
    }
}

/* Verify that every scalar mutation (assignment / ++ / --) in e targets ONLY a
 * simple local variable marked in `writable` (acc_sym or post_shfl-declared locals). */
static int wd_expr_writes_only_syms(const kfe_expr *e, const uint8_t *writable)
{
    int i;
    if (!e) return 1;
    if (e->kind == E_ASSIGN || e->kind == E_POSTOP ||
        (e->kind == E_UNOP && (e->op == OP_PRE_INC || e->op == OP_PRE_DEC))) {
        const kfe_expr *lhs = e->a;
        if (!lhs || lhs->kind != E_VAR || lhs->is_global || lhs->cuda_builtin != KFE_CVAR_NONE ||
            lhs->sym < 0 || lhs->sym >= KFE_MAX_SYMS || !writable[lhs->sym])
            return 0;
    }
    if (!wd_expr_writes_only_syms(e->a, writable) ||
        !wd_expr_writes_only_syms(e->b, writable) ||
        !wd_expr_writes_only_syms(e->c, writable))
        return 0;
    for (i = 0; i < e->nargs; i++)
        if (!wd_expr_writes_only_syms(e->args[i], writable)) return 0;
    for (i = 0; i < e->ninit; i++)
        if (!wd_expr_writes_only_syms(e->init[i], writable)) return 0;
    return 1;
}

int rv_try_emit_warp_row_dot(kfe_program *prog, kfe_function *fn,
                             const rv_fn_facts *facts, const scan_res *sr,
                             sbuf *out, struct rvk_kernel_record *rec,
                             rv_trace_buf *tb)
{
    const kfe_stmt *b = fn->body;
    const kfe_stmt *gfor, *gb, *acc_decl = NULL, *dot_st = NULL, *shfl_st = NULL, *out_if = NULL;
    const kfe_stmt *pre_u[16], *row_decls[16], *post_shfl[8];
    int n_pre_u = 0, n_row_decls = 0, n_post_shfl = 0;
    int tid_sym = -1, warp_sym = -1, lane_sym = -1, nw_sym = -1;
    int i_sym, w_sym = -1, x_sym = -1, acc_sym = -1, a_sym = -1, b_sym = -1;
    uj_idx_l a_idx, b_idx, w_idx, x_idx;
    const kfe_expr *n_lim = NULL, *k_lim = NULL, *w_init = NULL, *acc_lane0_init = NULL;
    int w_direct = 0;
    uint8_t u_allowed[KFE_MAX_SYMS], r_allowed[KFE_MAX_SYMS];
    int i, idx;
    memset(&a_idx, 0, sizeof(a_idx)); memset(&b_idx, 0, sizeof(b_idx));
    memset(&w_idx, 0, sizeof(w_idx)); memset(&x_idx, 0, sizeof(x_idx));

    if (!sr->has_shuffle || sr->has_barrier || sr->has_shared || sr->has_atomic) return 0;
    if (!b || b->kind != S_BLOCK || b->nbody < 5 || rv_is_cvar_yz_stmt(b)) return 0;

    memset(u_allowed, 0, sizeof(u_allowed));
    for (i = 0; i < fn->nparams && i < KFE_MAX_SYMS; i++) u_allowed[i] = 1;

    /* Scan prefix decls for tid, warp, lane, nw (+ arbitrary uniform decls like x_ptr = x + off) */
    gfor = b->body[b->nbody - 1];
    if (!gfor || gfor->kind != S_FOR) return 0;
    for (i = 0; i < b->nbody - 1; i++) {
        const kfe_stmt *s = b->body[i];
        if (!s || (s->kind == S_EXPR && !s->expr) || (s->kind == S_BLOCK && s->nbody == 0))
            continue;
        if (s->kind != S_DECL || s->is_array || !s->init) return 0;
        if (tid_sym < 0 &&
            ((facts && s->sym >= 0 && s->sym < KFE_MAX_SYMS &&
              facts->tid_role[s->sym] == RV_TID_GID1D && !facts->is_mutated[s->sym]) ||
             rv_is_gid1d_expr(s->init))) {
            if (facts && s->sym >= 0 && s->sym < KFE_MAX_SYMS && facts->is_mutated[s->sym])
                return 0;
            tid_sym = s->sym;
        } else if (warp_sym < 0 && tid_sym >= 0 &&
                   ((facts && s->sym >= 0 && s->sym < KFE_MAX_SYMS &&
                     facts->tid_role[s->sym] == RV_TID_GWARP_ID && !facts->is_mutated[s->sym]) ||
                    rv_is_shr5_or_div32(s->init, tid_sym))) {
            if (facts && s->sym >= 0 && s->sym < KFE_MAX_SYMS && facts->is_mutated[s->sym])
                return 0;
            warp_sym = s->sym;
        } else if (lane_sym < 0 && tid_sym >= 0 &&
                   ((facts && s->sym >= 0 && s->sym < KFE_MAX_SYMS &&
                     facts->tid_role[s->sym] == RV_TID_GLANE_ID && !facts->is_mutated[s->sym]) ||
                    rv_is_and31_or_mod32(s->init, tid_sym))) {
            if (facts && s->sym >= 0 && s->sym < KFE_MAX_SYMS && facts->is_mutated[s->sym])
                return 0;
            lane_sym = s->sym;
        } else if (nw_sym < 0 && rv_is_shr5_or_div32(s->init, -1) &&
                   rv_is_gdim_bdim_mul(s->init->kind == E_CAST ? s->init->a->a : s->init->a)) {
            if (facts && s->sym >= 0 && s->sym < KFE_MAX_SYMS && facts->is_mutated[s->sym])
                return 0;
            nw_sym = s->sym;
        } else if (rv_expr_only_syms(s->init, u_allowed) && n_pre_u < 16) {
            pre_u[n_pre_u++] = s;
            if (s->sym >= 0 && s->sym < KFE_MAX_SYMS) u_allowed[s->sym] = 1;
        } else {
            return 0;
        }
    }
    if (tid_sym < 0 || warp_sym < 0 || lane_sym < 0 || nw_sym < 0) return 0;

    /* Match outer grid-stride warp loop: for (int i = warp; i < N; i += nw) */
    if (!gfor->sinit || gfor->sinit->kind != S_DECL || gfor->sinit->is_array ||
        !rv_is_var_sym(gfor->sinit->init, warp_sym))
        return 0;
    i_sym = gfor->sinit->sym;
    if (!gfor->scond || gfor->scond->kind != E_BINOP || gfor->scond->op != OP_LT ||
        !rv_is_var_sym(gfor->scond->a, i_sym) || !gfor->scond->b ||
        !rv_expr_only_syms(gfor->scond->b, u_allowed))
        return 0;
    n_lim = gfor->scond->b;
    if (!gfor->sinc || gfor->sinc->kind != E_ASSIGN || gfor->sinc->op != OP_ADD_ASG ||
        !rv_is_var_sym(gfor->sinc->a, i_sym) || !rv_is_var_sym(gfor->sinc->b, nw_sym))
        return 0;

    gb = gfor->sbody;
    if (!gb || gb->kind != S_BLOCK || gb->nbody < 4) return 0;
    memcpy(r_allowed, u_allowed, sizeof(r_allowed));
    if (i_sym >= 0 && i_sym < KFE_MAX_SYMS) r_allowed[i_sym] = 1;

    /* Locate shfl_st (warp shuffle sum) and out_if (trailing lane==0 store),
     * allowing arbitrary post-shuffle row statements (e.g. acc *= scale;) in between! */
    int shfl_idx = -1, dot_idx = -1, acc_idx = -1;
    out_if = gb->body[gb->nbody - 1];
    for (idx = gb->nbody - 2; idx >= 2; idx--) {
        const kfe_stmt *s = gb->body[idx];
        if (!s || (s->kind == S_EXPR && !s->expr)) continue;
        if (s->kind == S_FOR && s->sbody) {
            /* Peek for a warp shuffle sum loop */
            const kfe_stmt *sb0 = s->sbody;
            while (sb0 && sb0->kind == S_BLOCK && sb0->nbody == 1) sb0 = sb0->body[0];
            if (sb0 && sb0->kind == S_EXPR && sb0->expr && sb0->expr->kind == E_ASSIGN &&
                sb0->expr->op == OP_ADD_ASG && sb0->expr->a && sb0->expr->a->kind == E_VAR &&
                rv_match_warp_sum_for(s, sb0->expr->a->sym)) {
                shfl_idx = idx;
                shfl_st = s;
                break;
            }
        }
    }
    if (shfl_idx < 2) return 0;
    dot_idx = shfl_idx - 1;
    while (dot_idx > 0 && gb->body[dot_idx] && gb->body[dot_idx]->kind == S_EXPR && !gb->body[dot_idx]->expr)
        dot_idx--;
    acc_idx = dot_idx - 1;
    while (acc_idx > 0 && gb->body[acc_idx] && gb->body[acc_idx]->kind == S_EXPR && !gb->body[acc_idx]->expr)
        acc_idx--;
    if (acc_idx < 0) return 0;
    dot_st = gb->body[dot_idx];
    acc_decl = gb->body[acc_idx];
    for (idx = 0; idx < acc_idx; idx++) {
        const kfe_stmt *s = gb->body[idx];
        if (!s || (s->kind == S_EXPR && !s->expr)) continue;
        if (s->kind != S_DECL || s->is_array || !s->init ||
            !rv_expr_only_syms(s->init, r_allowed) || n_row_decls >= 16)
            return 0;
        row_decls[n_row_decls++] = s;
        if (s->sym >= 0 && s->sym < KFE_MAX_SYMS) r_allowed[s->sym] = 1;
    }

    /* float acc = 0.0f;  OR  float acc = (lane == 0 / 0 == lane) ? init_expr : 0.0f; */
    if (!acc_decl || acc_decl->kind != S_DECL || acc_decl->is_array || acc_decl->type.pointer ||
        acc_decl->type.base != KFE_FLOAT || acc_decl->type.vec != 1 || !acc_decl->init)
        return 0;
    if (acc_decl->init->kind == E_CONST_FLOAT && acc_decl->init->ld == 0.0) {
        acc_lane0_init = NULL;
    } else if (acc_decl->init->kind == E_TERNARY && rv_is_lane_eq0(acc_decl->init->a, lane_sym) &&
               acc_decl->init->c && acc_decl->init->c->kind == E_CONST_FLOAT &&
               acc_decl->init->c->ld == 0.0 && rv_expr_only_syms(acc_decl->init->b, r_allowed)) {
        acc_lane0_init = acc_decl->init->b;
    } else {
        return 0;
    }
    acc_sym = acc_decl->sym;

    /* Match dot loop (plain scalar for, or if(vec){f4}else{scalar for}) */
    if (dot_st->kind == S_FOR) {
        if (!wd_match_scalar_dot_for(dot_st, lane_sym, acc_sym, &a_sym, &a_idx, &b_sym, &b_idx, &k_lim))
            return 0;
    } else if (dot_st->kind == S_IF && dot_st->cond && dot_st->thenb && dot_st->elseb) {
        if (rv_expr_has_side_effect(dot_st->cond) || !rv_expr_only_syms(dot_st->cond, r_allowed))
            return 0;
        if (!wd_match_scalar_dot_for(dot_st->elseb, lane_sym, acc_sym, &a_sym, &a_idx, &b_sym, &b_idx, &k_lim))
            return 0;
        if (!wd_is_f4_dot_branch(dot_st->thenb, lane_sym, acc_sym, a_sym, b_sym, k_lim))
            return 0;
    } else {
        return 0;
    }
    if (!rv_expr_only_syms(k_lim, u_allowed)) return 0;

    /* Check index base expressions are allowed in r_allowed / u_allowed */
    int a_idx_u = 1, a_idx_r = 1, b_idx_u = 1, b_idx_r = 1;
    for (i = 0; i < a_idx.nbase; i++) {
        if (!rv_expr_only_syms(a_idx.base[i], u_allowed)) a_idx_u = 0;
        if (!rv_expr_only_syms(a_idx.base[i], r_allowed)) a_idx_r = 0;
    }
    for (i = 0; i < b_idx.nbase; i++) {
        if (!rv_expr_only_syms(b_idx.base[i], u_allowed)) b_idx_u = 0;
        if (!rv_expr_only_syms(b_idx.base[i], r_allowed)) b_idx_r = 0;
    }

    /* Identify row-varying float* (either local row_decl OR direct W[row_off + k])
     * and row-invariant float* (in u_allowed with uniform base offset) */
    for (idx = 0; idx < n_row_decls; idx++) {
        if (row_decls[idx]->type.pointer && row_decls[idx]->type.base == KFE_FLOAT &&
            row_decls[idx]->type.vec == 1) {
            if (row_decls[idx]->sym == a_sym && a_idx_r && b_idx_u &&
                b_sym >= 0 && b_sym < KFE_MAX_SYMS && u_allowed[b_sym] &&
                fn->syms[b_sym].type.pointer && fn->syms[b_sym].type.base == KFE_FLOAT &&
                fn->syms[b_sym].type.vec == 1) {
                w_sym = a_sym; x_sym = b_sym; w_init = row_decls[idx]->init;
                w_idx = a_idx; x_idx = b_idx; break;
            }
            if (row_decls[idx]->sym == b_sym && b_idx_r && a_idx_u &&
                a_sym >= 0 && a_sym < KFE_MAX_SYMS && u_allowed[a_sym] &&
                fn->syms[a_sym].type.pointer && fn->syms[a_sym].type.base == KFE_FLOAT &&
                fn->syms[a_sym].type.vec == 1) {
                w_sym = b_sym; x_sym = a_sym; w_init = row_decls[idx]->init;
                w_idx = b_idx; x_idx = a_idx; break;
            }
        }
    }
    if (w_sym < 0) {
        /* Direct indexed form without local row pointer: W[i * K + k] * x[k] */
        if (a_sym >= 0 && a_sym < KFE_MAX_SYMS && u_allowed[a_sym] &&
            fn->syms[a_sym].type.pointer && fn->syms[a_sym].type.base == KFE_FLOAT &&
            b_sym >= 0 && b_sym < KFE_MAX_SYMS && u_allowed[b_sym] &&
            fn->syms[b_sym].type.pointer && fn->syms[b_sym].type.base == KFE_FLOAT) {
            if (!a_idx_u && a_idx_r && b_idx_u) {
                w_sym = a_sym; x_sym = b_sym; w_idx = a_idx; x_idx = b_idx; w_direct = 1;
            } else if (!b_idx_u && b_idx_r && a_idx_u) {
                w_sym = b_sym; x_sym = a_sym; w_idx = b_idx; x_idx = a_idx; w_direct = 1;
            }
        }
    }
    if (w_sym < 0 || x_sym < 0 || (!w_direct && !w_init)) return 0;
    if (acc_sym >= 0 && acc_sym < KFE_MAX_SYMS) r_allowed[acc_sym] = 1;

    /* Match warp shuffle sum reduction */
    if (!rv_match_warp_sum_for(shfl_st, acc_sym)) return 0;

    /* Collect optional pure post-shuffle statements (e.g. acc *= scale; float z = acc + b;).
     * Confine scalar writes strictly to acc_sym or newly declared post_shfl locals so
     * pre_u uniform scalars, params, row_decls, and i_sym can never be mutated across rows. */
    {
        uint8_t post_writable[KFE_MAX_SYMS];
        memset(post_writable, 0, sizeof(post_writable));
        if (acc_sym >= 0 && acc_sym < KFE_MAX_SYMS) post_writable[acc_sym] = 1;
        for (idx = shfl_idx + 1; idx < gb->nbody - 1; idx++) {
            const kfe_stmt *s = gb->body[idx];
            if (!s || (s->kind == S_EXPR && !s->expr)) continue;
            if (n_post_shfl >= 8 || uj_stmt_writes_ptr(fn, s)) return 0;
            if (s->kind == S_DECL && !s->is_array && s->init &&
                rv_expr_only_syms(s->init, r_allowed) &&
                wd_expr_writes_only_syms(s->init, post_writable)) {
                post_shfl[n_post_shfl++] = s;
                if (s->sym >= 0 && s->sym < KFE_MAX_SYMS) {
                    r_allowed[s->sym] = 1;
                    post_writable[s->sym] = 1;
                }
            } else if (s->kind == S_EXPR && rv_expr_only_syms(s->expr, r_allowed) &&
                       wd_expr_writes_only_syms(s->expr, post_writable)) {
                post_shfl[n_post_shfl++] = s;
            } else {
                return 0;
            }
        }
    }

    /* Match lane == 0 (or 0 == lane) output store, and verify no writes alias W or x (S5) */
    if (out_if->kind != S_IF || out_if->elseb || !rv_is_lane_eq0(out_if->cond, lane_sym))
        return 0;
    if (!wd_stmt_only_syms(out_if->thenb, r_allowed))
        return 0;
    /* Disallow mutating uniform pre_u/param scalars or i_sym inside out_if->thenb */
    if (rv_stmt_modifies_sym(out_if->thenb, i_sym)) return 0;
    for (int us = 0; us < fn->nsyms && us < KFE_MAX_SYMS; us++)
        if (u_allowed[us] && rv_stmt_modifies_sym(out_if->thenb, us)) return 0;
    {
        uint8_t dot_read_ptrs[KFE_MAX_SYMS];
        int ch;
        memset(dot_read_ptrs, 0, sizeof(dot_read_ptrs));
        if (w_sym >= 0 && w_sym < KFE_MAX_SYMS) dot_read_ptrs[w_sym] = 1;
        if (x_sym >= 0 && x_sym < KFE_MAX_SYMS) dot_read_ptrs[x_sym] = 1;
        rv_collect_ptr_syms(fn, w_init, dot_read_ptrs);
        /* Bidirectional fixed-point alias closure across pre_u, row_decls, post_shfl, and out_if->thenb */
        do {
            ch = 0;
            for (i = 0; i < n_pre_u; i++)
                ch |= rv_alias_step_stmt(fn, pre_u[i], dot_read_ptrs);
            for (idx = 0; idx < n_row_decls; idx++)
                ch |= rv_alias_step_stmt(fn, row_decls[idx], dot_read_ptrs);
            for (idx = 0; idx < n_post_shfl; idx++)
                ch |= rv_alias_step_stmt(fn, post_shfl[idx], dot_read_ptrs);
            ch |= rv_alias_step_stmt(fn, out_if->thenb, dot_read_ptrs);
        } while (ch);
        if (rv_stmt_writes_any_ptr(out_if->thenb, dot_read_ptrs))
            return 0;
    }

    /* Emit contiguous row-partitioned unroll-and-jam RVV FP32 GEMV! */
    if (rv_init_kernel_record(fn, rec, 0, RVK_FLAG_GRID_STRIDE, NULL, 0) != 0)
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

    sb_printf(&kbuf, "    int32_t _N = (int32_t)("); rv_emit_expr(&c, n_lim); sb_printf(&kbuf, ");\n");
    sb_printf(&kbuf, "    int32_t _K = (int32_t)("); rv_emit_expr(&c, k_lim); sb_printf(&kbuf, ");\n");
    sb_printf(&kbuf, "    uint32_t _gx = _dim->grid[0];\n");
    sb_printf(&kbuf, "    if (_N <= 0 || _gx == 0u) return;\n");
    sb_printf(&kbuf, "    int32_t _i0 = (int32_t)(((uint64_t)(uint32_t)_N * _bx) / _gx);\n");
    sb_printf(&kbuf, "    int32_t _i1 = (int32_t)(((uint64_t)(uint32_t)_N * (_bx + 1u)) / _gx);\n");
    sb_printf(&kbuf, "    const float * __restrict__ _xp = s%d", x_sym);
    for (i = 0; i < x_idx.nbase; i++) { sb_printf(&kbuf, " + (ptrdiff_t)("); rv_emit_expr(&c, x_idx.base[i]); sb_printf(&kbuf, ")"); }
    if (x_idx.off != 0) sb_printf(&kbuf, " + %lld", (long long)x_idx.off);
    sb_printf(&kbuf, ";\n");
    sb_printf(&kbuf, "    int32_t s%d; float s%d; (void)s%d; (void)s%d;\n", i_sym, acc_sym, i_sym, acc_sym);

    {
        const rv_target_desc *tgt = rv_cur_target();
        const char *lm = tgt->warp_dot_lmul ? tgt->warp_dot_lmul : "m2";
        if (strcmp(lm, "m1") != 0 && strcmp(lm, "m2") != 0 && strcmp(lm, "m4") != 0) lm = "m2";
        int uf = tgt->warp_dot_unroll;
        int pdist = (tgt->has_zicbop && tgt->prefetch_dist_f32 > 0) ? tgt->prefetch_dist_f32 : 0;

        sb_printf(&kbuf, "#ifdef __riscv_vector\n");
        sb_printf(&kbuf, "    int32_t _r = _i0;\n");
        if (uf >= 4) {
            sb_printf(&kbuf, "    for (; _r + 4 <= _i1; _r += 4) {\n");
            sb_printf(&kbuf, "        const float * __restrict__ _w0, * __restrict__ _w1, * __restrict__ _w2, * __restrict__ _w3;\n");
            for (int ln = 0; ln < 4; ln++) {
                sb_printf(&kbuf, "        { s%d = _r + %d;\n", i_sym, ln);
                for (idx = 0; idx < n_row_decls; idx++) {
                    if (!w_direct && row_decls[idx]->sym == w_sym) break;
                    rv_emit_stmt(&c, row_decls[idx], 3);
                }
                if (w_direct)
                    sb_printf(&kbuf, "          _w%d = (s%d)", ln, w_sym);
                else {
                    sb_printf(&kbuf, "          _w%d = (", ln); rv_emit_expr(&c, w_init); sb_printf(&kbuf, ")");
                }
                for (i = 0; i < w_idx.nbase; i++) { sb_printf(&kbuf, " + (ptrdiff_t)("); rv_emit_expr(&c, w_idx.base[i]); sb_printf(&kbuf, ")"); }
                if (w_idx.off != 0) sb_printf(&kbuf, " + %lld", (long long)w_idx.off);
                sb_printf(&kbuf, "; }\n");
            }
            sb_printf(&kbuf,
                "        float _d0, _d1, _d2, _d3;\n"
                "        kfe_rvv_dot4_f32_%s(_w0, _w1, _w2, _w3, _xp, _K, %d, &_d0, &_d1, &_d2, &_d3);\n",
                lm, pdist);
            for (int ln = 0; ln < 4; ln++) {
                sb_printf(&kbuf, "        { s%d = _r + %d;\n", i_sym, ln);
                for (idx = 0; idx < n_row_decls; idx++) rv_emit_stmt(&c, row_decls[idx], 3);
                sb_printf(&kbuf, "          s%d = _d%d", acc_sym, ln);
                if (acc_lane0_init) { sb_printf(&kbuf, " + ("); rv_emit_expr(&c, acc_lane0_init); sb_printf(&kbuf, ")"); }
                sb_printf(&kbuf, ";\n");
                for (idx = 0; idx < n_post_shfl; idx++) rv_emit_stmt(&c, post_shfl[idx], 3);
                rv_emit_stmt(&c, out_if->thenb, 3);
                sb_printf(&kbuf, "        }\n");
            }
            sb_printf(&kbuf, "    }\n");
        }
        /* 1-row tail loop */
        sb_printf(&kbuf, "    for (; _r < _i1; _r++) {\n");
        sb_printf(&kbuf, "        s%d = _r;\n", i_sym);
        for (idx = 0; idx < n_row_decls; idx++) rv_emit_stmt(&c, row_decls[idx], 2);
        sb_printf(&kbuf, "        const float * __restrict__ _w0 = (s%d)", w_sym);
        for (i = 0; i < w_idx.nbase; i++) { sb_printf(&kbuf, " + (ptrdiff_t)("); rv_emit_expr(&c, w_idx.base[i]); sb_printf(&kbuf, ")"); }
        if (w_idx.off != 0) sb_printf(&kbuf, " + %lld", (long long)w_idx.off);
        sb_printf(&kbuf, ";\n");
        sb_printf(&kbuf, "        s%d = kfe_rvv_dot1_f32_%s(_w0, _xp, _K)", acc_sym, lm);
        if (acc_lane0_init) { sb_printf(&kbuf, " + ("); rv_emit_expr(&c, acc_lane0_init); sb_printf(&kbuf, ")"); }
        sb_printf(&kbuf, ";\n");
        for (idx = 0; idx < n_post_shfl; idx++) rv_emit_stmt(&c, post_shfl[idx], 2);
        rv_emit_stmt(&c, out_if->thenb, 2);
        sb_printf(&kbuf, "    }\n#else\n");
    }
    sb_printf(&kbuf, "    for (int32_t _r = _i0; _r < _i1; _r++) {\n");
    sb_printf(&kbuf, "        s%d = _r;\n", i_sym);
    for (idx = 0; idx < n_row_decls; idx++) rv_emit_stmt(&c, row_decls[idx], 2);
    sb_printf(&kbuf, "        const float * __restrict__ _w0 = (s%d)", w_sym);
    for (i = 0; i < w_idx.nbase; i++) { sb_printf(&kbuf, " + (ptrdiff_t)("); rv_emit_expr(&c, w_idx.base[i]); sb_printf(&kbuf, ")"); }
    if (w_idx.off != 0) sb_printf(&kbuf, " + %lld", (long long)w_idx.off);
    sb_printf(&kbuf, ";\n");
    sb_printf(&kbuf, "        float _acc = 0.0f; for (int32_t _k = 0; _k < _K; _k++) _acc += _w0[_k] * _xp[_k];\n");
    sb_printf(&kbuf, "        s%d = _acc", acc_sym);
    if (acc_lane0_init) { sb_printf(&kbuf, " + ("); rv_emit_expr(&c, acc_lane0_init); sb_printf(&kbuf, ")"); }
    sb_printf(&kbuf, ";\n");
    for (idx = 0; idx < n_post_shfl; idx++) rv_emit_stmt(&c, post_shfl[idx], 2);
    rv_emit_stmt(&c, out_if->thenb, 2);
    sb_printf(&kbuf, "    }\n#endif\n}\n\n");

    if (kbuf.failed) { free(kbuf.buf); RV_REJECT(tb, "warp_row_dot", "codegen error"); return 0; }
    sb_printf(out, "%s", kbuf.buf);
    free(kbuf.buf);
    rv_trace_commit(fn->name, tb, "warp_row_dot (lmul=%s, unroll=%d, prefetch=%d)",
                    rv_cur_target()->warp_dot_lmul ? rv_cur_target()->warp_dot_lmul : "m2",
                    rv_cur_target()->warp_dot_unroll > 0 ? rv_cur_target()->warp_dot_unroll : 4,
                    rv_cur_target()->has_zicbop ? rv_cur_target()->prefetch_dist_f32 : 0);
    return 1;
}


/* ============================================================================
 * Layer-1 AST-Independent Target Services (narrow Layer 1 <-> Layer 3 boundary)
 *
 * Layer-3 target backends (e.g. targets/spacemit_ime2.c) NEVER traverse raw
 * kfe_stmt AST nodes and NEVER mutate rvctx fields.  Instead, they describe
 * their tile layout (rv_qdot_tile_layout) and call these services.
 * ============================================================================ */

static int qdot_is_bsum_st(const uj_plan *pl, const kfe_stmt *st)
{
    for (int bi = 0; bi < pl->n_bsums; bi++)
        if (st == pl->bsum_decl_st[bi] || st == pl->bsum_add_st[bi])
            return 1;
    return 0;
}

static int qdot_find_unrolled_idx(const rv_qdot_desc *qd, const kfe_stmt *st)
{
    if (qd->loop_kind != RV_QDOT_LOOP_UNROLLED) return -1;
    for (int k = 0; k < qd->vec_len; k++)
        if (qd->unrolled_st[k] == st) return k;
    return -1;
}

/* ---- Real inline_body _tspans[ki] probing (pure pointer arithmetic, 0 derefs) ---- */

static int qdot_expr_has_mem_read(const kfe_expr *e)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_INDEX || (e->kind == E_UNOP && e->op == OP_DEREF) || e->kind == E_CALL)
        return 1;
    if (qdot_expr_has_mem_read(e->a) || qdot_expr_has_mem_read(e->b) || qdot_expr_has_mem_read(e->c))
        return 1;
    for (i = 0; i < e->nargs; i++)
        if (qdot_expr_has_mem_read(e->args[i])) return 1;
    for (i = 0; i < e->ninit; i++)
        if (qdot_expr_has_mem_read(e->init[i])) return 1;
    return 0;
}

static int qdot_expr_probeable(const rv_fn_facts *facts, const kfe_expr *e,
                               const uint8_t *avail, int depth)
{
    int i;
    if (!e) return 1;
    if (depth > 6) return 0;
    if (e->kind == E_INDEX || (e->kind == E_UNOP && e->op == OP_DEREF) ||
        e->kind == E_CALL || e->kind == E_ASSIGN || e->kind == E_POSTOP)
        return 0;
    if (e->kind == E_VAR) {
        if (e->cuda_builtin != KFE_CVAR_NONE) return 0;
        if (e->is_global) return 1;
        if (e->sym < 0 || e->sym >= KFE_MAX_SYMS) return 0;
        if (avail[e->sym]) return 1;
        if (facts && facts->is_single_assign[e->sym] && facts->decl_init[e->sym] &&
            !qdot_expr_has_mem_read(facts->decl_init[e->sym]))
            return qdot_expr_probeable(facts, facts->decl_init[e->sym], avail, depth + 1);
        return 0;
    }
    if (!qdot_expr_probeable(facts, e->a, avail, depth) ||
        !qdot_expr_probeable(facts, e->b, avail, depth) ||
        !qdot_expr_probeable(facts, e->c, avail, depth))
        return 0;
    for (i = 0; i < e->ninit; i++)
        if (!qdot_expr_probeable(facts, e->init[i], avail, depth)) return 0;
    return 1;
}

static void qdot_emit_probe_expr(rvctx *c, const rv_emit_env *env,
                                 const rv_fn_facts *facts, const uint8_t *avail,
                                 const kfe_expr *e, int depth)
{
    if (!e || depth > 8) return;
    if (e->kind == E_VAR && !e->is_global && e->cuda_builtin == KFE_CVAR_NONE &&
        e->sym >= 0 && e->sym < KFE_MAX_SYMS && !avail[e->sym] &&
        facts && facts->is_single_assign[e->sym] && facts->decl_init[e->sym]) {
        sb_printf(c->out, "(");
        qdot_emit_probe_expr(c, env, facts, avail, facts->decl_init[e->sym], depth + 1);
        sb_printf(c->out, ")");
        return;
    }
    if (e->kind == E_BINOP) {
        sb_printf(c->out, "(");
        qdot_emit_probe_expr(c, env, facts, avail, e->a, depth);
        sb_printf(c->out, " %s ", rv_op_str(e->op));
        qdot_emit_probe_expr(c, env, facts, avail, e->b, depth);
        sb_printf(c->out, ")");
        return;
    }
    if (e->kind == E_UNOP) {
        sb_printf(c->out, "(%s", rv_op_str(e->op));
        qdot_emit_probe_expr(c, env, facts, avail, e->a, depth);
        sb_printf(c->out, ")");
        return;
    }
    if (e->kind == E_CAST) {
        char ty[80];
        if (rv_emit_type_c(c, &e->type, ty, sizeof(ty)) != 0) return;
        sb_printf(c->out, "((%s)(", ty);
        qdot_emit_probe_expr(c, env, facts, avail, e->a, depth);
        sb_printf(c->out, "))");
        return;
    }
    if (e->kind == E_TERNARY) {
        sb_printf(c->out, "((");
        qdot_emit_probe_expr(c, env, facts, avail, e->a, depth);
        sb_printf(c->out, ") ? (");
        qdot_emit_probe_expr(c, env, facts, avail, e->b, depth);
        sb_printf(c->out, ") : (");
        qdot_emit_probe_expr(c, env, facts, avail, e->c, depth);
        sb_printf(c->out, "))");
        return;
    }
    rv_emit_expr_env(c, env, e);
}

static const kfe_expr *qdot_find_key_index_expr(const rv_fn_facts *facts, const kfe_expr *e,
                                                int kp, const uint8_t *avail)
{
    int i;
    const kfe_expr *r;
    if (!e) return NULL;
    if (e->kind == E_INDEX && e->a && e->b &&
        rv_facts_expr_ptr_root(facts, e->a) == kp &&
        qdot_expr_probeable(facts, e->a, avail, 0) &&
        qdot_expr_probeable(facts, e->b, avail, 0))
        return e;
    if ((r = qdot_find_key_index_expr(facts, e->a, kp, avail)) != NULL) return r;
    if ((r = qdot_find_key_index_expr(facts, e->b, kp, avail)) != NULL) return r;
    if ((r = qdot_find_key_index_expr(facts, e->c, kp, avail)) != NULL) return r;
    for (i = 0; i < e->nargs; i++)
        if ((r = qdot_find_key_index_expr(facts, e->args[i], kp, avail)) != NULL) return r;
    for (i = 0; i < e->ninit; i++)
        if ((r = qdot_find_key_index_expr(facts, e->init[i], kp, avail)) != NULL) return r;
    return NULL;
}

static const kfe_expr *qdot_find_key_index_stmt(const rv_fn_facts *facts, const kfe_stmt *st,
                                                int kp, const uint8_t *avail)
{
    int i;
    const kfe_expr *r;
    if (!st) return NULL;
    if ((r = qdot_find_key_index_expr(facts, st->init, kp, avail)) != NULL) return r;
    if ((r = qdot_find_key_index_expr(facts, st->expr, kp, avail)) != NULL) return r;
    if ((r = qdot_find_key_index_stmt(facts, st->sbody, kp, avail)) != NULL) return r;
    if ((r = qdot_find_key_index_stmt(facts, st->thenb, kp, avail)) != NULL) return r;
    if ((r = qdot_find_key_index_stmt(facts, st->elseb, kp, avail)) != NULL) return r;
    for (i = 0; i < st->nbody; i++)
        if ((r = qdot_find_key_index_stmt(facts, st->body[i], kp, avail)) != NULL) return r;
    return NULL;
}

void rv_qdot_emit_key_spans(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd, int ind)
{
    rvctx *c = e->c;
    const uj_plan *pl = e->pl;
    int ki;

    if (!pl->inline_body) {
        rv_emit_env nenv = { e->fn, RV_BIND_NORMAL, 0, NULL, NULL, 0 };
        for (ki = 0; ki < qd->nkeys; ki++) {
            int kp = qd->key_p[ki];
            sb_indent(c->out, ind);
            sb_printf(c->out, "{ int32_t s%d = 0; const uint8_t *_kb0 = (const uint8_t *)(", e->i_sym);
            rv_emit_expr_env(c, &nenv, e->call->args[kp]);
            sb_printf(c->out, "); s%d = 1; const uint8_t *_kb1 = (const uint8_t *)(", e->i_sym);
            rv_emit_expr_env(c, &nenv, e->call->args[kp]);
            sb_printf(c->out,
                "); ptrdiff_t _ks = _kb1 - _kb0; _tkeys[%d] = _kb0; "
                "_tspans[%d] = (_ks > 0) ? ((size_t)_lim * (size_t)_ks) : 0u; "
                "if (!_kb0) _k_ok = 0; }\n", ki, ki);
        }
        return;
    }

    /* inline_body: compute real byte span via pure pointer-arithmetic probe
     * at (row=0 vs row=1) and (biv=0 vs biv=_nb), eliminating stale tspan=0! */
    int biv = pl->main_for->sinit->sym;
    int lsym = (qd->loop_kind == RV_QDOT_LOOP_BLOCK && qd->vec_for && qd->vec_for != pl->main_for)
               ? qd->l_sym : -1;
    uint8_t avail[KFE_MAX_SYMS];
    memset(avail, 0, sizeof(avail));
    for (int p = 0; p < e->fn->nparams && p < KFE_MAX_SYMS; p++) avail[p] = 1;
    for (int i = 0; i < e->n_k_pre; i++)
        if (e->k_pre_stmts[i]->kind == S_DECL &&
            e->k_pre_stmts[i]->sym >= 0 && e->k_pre_stmts[i]->sym < KFE_MAX_SYMS)
            avail[e->k_pre_stmts[i]->sym] = 1;
    if (e->i_sym >= 0 && e->i_sym < KFE_MAX_SYMS) avail[e->i_sym] = 1;
    if (biv >= 0 && biv < KFE_MAX_SYMS) avail[biv] = 1;
    if (lsym >= 0 && lsym < KFE_MAX_SYMS) avail[lsym] = 1;

    uint8_t probe_sh[KFE_MAX_SYMS];
    memcpy(probe_sh, pl->shared, sizeof(probe_sh));
    if (biv >= 0 && biv < KFE_MAX_SYMS) probe_sh[biv] = 1;
    if (lsym >= 0 && lsym < KFE_MAX_SYMS) probe_sh[lsym] = 1;
    rv_emit_env penv = { e->callee, RV_BIND_UJ, 0, probe_sh, NULL, 0 };

    for (ki = 0; ki < qd->nkeys; ki++) {
        int kp = qd->key_p[ki];
        const kfe_expr *ptr_decl_init = NULL;
        const kfe_expr *idx_expr = NULL;
        if (e->fn_facts) {
            /* Prefer an E_INDEX inside main_for->sbody so BOTH row stride (_ks)
             * and block stride (_cs) are captured (handles both row-major and
             * column-major W[b*N + row] layouts!). Fall back to pre_stmts ptr decl. */
            idx_expr = qdot_find_key_index_stmt(e->fn_facts, pl->main_for->sbody, kp, avail);
            if (!idx_expr) {
                for (int i = 0; i < e->n_pre; i++) {
                    const kfe_stmt *ps = e->pre_stmts[i];
                    if (ps->kind == S_DECL && ps->sym >= 0 && ps->sym < KFE_MAX_SYMS &&
                        e->fn_facts->ptr_root[ps->sym] == kp && ps->init &&
                        qdot_expr_probeable(e->fn_facts, ps->init, avail, 0)) {
                        ptr_decl_init = ps->init;
                        break;
                    }
                }
            }
        }

        sb_indent(c->out, ind);
        if (ptr_decl_init || idx_expr) {
            sb_printf(c->out, "{ _tkeys[%d] = (const void *)s%d; if (!s%d) _k_ok = 0; ", ki, kp, kp);
            sb_printf(c->out, "int32_t ur0_s%d = 0, us_s%d = 0; (void)ur0_s%d; (void)us_s%d; ",
                      e->i_sym, biv, e->i_sym, biv);
            if (lsym >= 0 && lsym != biv)
                sb_printf(c->out, "int32_t us_s%d = 0; (void)us_s%d; ", lsym, lsym);
            sb_printf(c->out, "const uint8_t *_kb0 = (const uint8_t *)(");
            if (idx_expr) {
                sb_printf(c->out, "&((");
                qdot_emit_probe_expr(c, &penv, e->fn_facts, avail, idx_expr->a, 0);
                sb_printf(c->out, ")[");
                qdot_emit_probe_expr(c, &penv, e->fn_facts, avail, idx_expr->b, 0);
                sb_printf(c->out, "])");
            } else {
                qdot_emit_probe_expr(c, &penv, e->fn_facts, avail, ptr_decl_init, 0);
            }
            sb_printf(c->out, "); ur0_s%d = 1; const uint8_t *_kb1 = (const uint8_t *)(", e->i_sym);
            if (idx_expr) {
                sb_printf(c->out, "&((");
                qdot_emit_probe_expr(c, &penv, e->fn_facts, avail, idx_expr->a, 0);
                sb_printf(c->out, ")[");
                qdot_emit_probe_expr(c, &penv, e->fn_facts, avail, idx_expr->b, 0);
                sb_printf(c->out, "])");
            } else {
                qdot_emit_probe_expr(c, &penv, e->fn_facts, avail, ptr_decl_init, 0);
            }
            sb_printf(c->out, "); ur0_s%d = 0; us_s%d = _nb; const uint8_t *_kc1 = (const uint8_t *)(", e->i_sym, biv);
            if (idx_expr) {
                sb_printf(c->out, "&((");
                qdot_emit_probe_expr(c, &penv, e->fn_facts, avail, idx_expr->a, 0);
                sb_printf(c->out, ")[");
                qdot_emit_probe_expr(c, &penv, e->fn_facts, avail, idx_expr->b, 0);
                sb_printf(c->out, "])");
            } else {
                qdot_emit_probe_expr(c, &penv, e->fn_facts, avail, ptr_decl_init, 0);
            }
            sb_printf(c->out,
                "); ptrdiff_t _ks = _kb1 - _kb0, _cs = _kc1 - _kb0, _bo = _kb0 - (const uint8_t *)s%d; "
                "size_t _re = (_ks > 0) ? (size_t)(_lim - 1) * (size_t)_ks : 0u; "
                "size_t _be = (_cs > 0) ? (size_t)_cs : ((_ks > 0) ? (size_t)_ks : 0u); "
                "_tspans[%d] = (_re + _be > 0u) ? ((_bo > 0 ? (size_t)_bo : 0u) + _re + _be) : 0u; }\n",
                kp, ki);
        } else {
            sb_printf(c->out,
                "_tkeys[%d] = (const void *)s%d; _tspans[%d] = 0u; if (!s%d) _k_ok = 0;\n",
                ki, kp, ki, kp);
        }
    }
}

void rv_qdot_emit_b_lim(rv_qdot_emit_ctx *e)
{
    rv_emit_env env = { e->callee, RV_BIND_UJ, 0, e->pl->shared, NULL, 0 };
    rv_emit_expr_env(e->c, &env, e->b_lim_expr ? e->b_lim_expr : e->pl->main_for->scond->b);
}

void rv_qdot_emit_x_scale(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd)
{
    rv_emit_env env = { e->callee, RV_BIND_UJ, 0, e->pl->shared, NULL, 0 };
    if (qd->n_x_scale_f <= 0) {
        sb_printf(e->c->out, "1.0f");
        return;
    }
    for (int i = 0; i < qd->n_x_scale_f; i++) {
        if (i > 0) sb_printf(e->c->out, " * ");
        sb_printf(e->c->out, "(float)(");
        rv_emit_expr_env(e->c, &env, qd->x_scale_f[i]);
        sb_printf(e->c->out, ")");
    }
}

void rv_qdot_emit_epilogue_rhs(rv_qdot_emit_ctx *e)
{
    rv_emit_env nenv = { e->fn, RV_BIND_NORMAL, 0, NULL, NULL, 0 };
    rv_emit_expr_env(e->c, &nenv, e->epilogue_expr);
}

void rv_qdot_emit_epilogue_alias_guards(rv_qdot_emit_ctx *e, int ind)
{
    if (!e->epilogue_expr) return;
    for (int p = 0; p < e->fn->nparams; p++) {
        if (p != e->out_sym && e->fn->syms[p].type.pointer &&
            rv_expr_uses_sym(e->epilogue_expr, p)) {
            sb_indent(e->c->out, ind);
            sb_printf(e->c->out, "if ((const void *)s%d == (const void *)s%d) _k_ok = 0;\n",
                      p, e->out_sym);
        }
    }
}

void rv_qdot_emit_scalar_tag_mix(rv_qdot_emit_ctx *e, int ind)
{
    const struct rvk_kernel_record *rec = e->rec;
    for (int p = 0; p < e->fn->nparams; p++) {
        const kfe_type *pt = &e->fn->syms[p].type;
        if (!pt->pointer) {
            uint16_t psz = rec->params[p].size;
            uint16_t poff = rec->params[p].offset;
            sb_indent(e->c->out, ind);
            if (psz == 4u) {
                sb_printf(e->c->out,
                    "{ uint32_t _sv; __builtin_memcpy(&_sv, _pb + %u, 4); "
                    "_ttag = (_ttag ^ (uint64_t)_sv) * 1099511628211ULL; }\n", poff);
            } else if (psz == 8u) {
                sb_printf(e->c->out,
                    "{ uint64_t _sv; __builtin_memcpy(&_sv, _pb + %u, 8); "
                    "_ttag = (_ttag ^ _sv) * 1099511628211ULL; }\n", poff);
            } else {
                sb_printf(e->c->out,
                    "for (uint16_t _bi = 0; _bi < %uu; _bi++) "
                    "_ttag = (_ttag ^ (uint64_t)_pb[%u + _bi]) * 1099511628211ULL;\n", psz, poff);
            }
        }
    }
}

/* ---- Layer-1 activation alignment / contiguity probe ---- */

static void qdot_emit_dp4a_probe(rvctx *c, const rv_emit_env *env,
                                 const rv_qdot_desc *qd, int ind)
{
    int eb = qd->elem_bytes ? qd->elem_bytes : 4;
    int step = (qd->vec_len * eb) / 16;
    const rv_emit_env *prev = c->env;
    c->env = env;
    sb_indent(c->out, ind);
    sb_printf(c->out, "{ ptrdiff_t _xd = (const uint8_t *)(");
    uj_emit_ptr_plus_idx(c, qd->terms[0].x_ptr_e, &qd->terms[0].x_idx);
    sb_printf(c->out,
        ") - _xbase; if (_xd < 0 || (_xd & 15)) _g_ok = 0; "
        "else { int32_t _g0 = (int32_t)(_xd >> 4); "
        "if (_g0 < _gmin) _gmin = _g0; "
        "if (_g0 + %d > _gmax) _gmax = _g0 + %d; "
        "_gcnt += %d; } }\n",
        step - 1, step - 1, step);
    c->env = prev;
}

static void qdot_emit_probe_stmt(rvctx *c, const rv_emit_env *env,
                                 const uj_plan *pl, const rv_qdot_desc *qd,
                                 const kfe_stmt *st, uint32_t group_elems, int ind)
{
    int i, uidx;
    if (!st) return;
    if (qdot_is_bsum_st(pl, st) || st == pl->dp4a_decl_st || st == pl->dp4a_add_st)
        return;
    uidx = qdot_find_unrolled_idx(qd, st);
    if (uidx > 0) return;
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            qdot_emit_probe_stmt(c, env, pl, qd, st->body[i], group_elems, ind);
        break;
    case S_DECL:
        if (pl->shared[st->sym]) {
            char ty[80];
            if (rv_emit_type_c(c, &st->type, ty, sizeof(ty)) != 0) return;
            sb_indent(c->out, ind);
            sb_printf(c->out, "%s us_s%d", ty, st->sym);
            if (st->init) { sb_printf(c->out, " = "); rv_emit_expr_env(c, env, st->init); }
            sb_printf(c->out, "; (void)us_s%d;\n", st->sym);
        }
        break;
    case S_EXPR:
        if (uidx == 0)
            qdot_emit_dp4a_probe(c, env, qd, ind);
        break;
    case S_FOR:
        if (st == qd->vec_for) {
            const rv_emit_env *prev = c->env;
            c->env = env;
            if (qd->mode == RV_QDOT_DP4A_I8) {
                qdot_emit_dp4a_probe(c, env, qd, ind);
            } else if (qd->mode == RV_QDOT_I4) {
                if (qd->vec_len == 16 && qd->nterms == 2) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "{ ptrdiff_t _xd0 = ");
                    uj_emit_ptr_plus_idx(c, qd->terms[0].x_ptr_e, &qd->terms[0].x_idx);
                    sb_printf(c->out, " - _xbase; ptrdiff_t _xd1 = ");
                    uj_emit_ptr_plus_idx(c, qd->terms[1].x_ptr_e, &qd->terms[1].x_idx);
                    sb_printf(c->out,
                        " - _xbase; if (_xd0 < 0 || (_xd0 & 31) || _xd1 != _xd0 + 16) _g_ok = 0; "
                        "else { int32_t _g0 = (int32_t)(_xd0 >> 5); "
                        "if (_g0 < _gmin) _gmin = _g0; if (_g0 > _gmax) _gmax = _g0; _gcnt += 1; } }\n");
                } else {
                    for (i = 0; i < qd->nterms; i++) {
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "{ ptrdiff_t _xd0 = ");
                        uj_emit_ptr_plus_idx(c, qd->terms[i].x_ptr_e, &qd->terms[i].x_idx);
                        sb_printf(c->out,
                            " - _xbase; if (_xd0 < 0 || (_xd0 & 31)) _g_ok = 0; "
                            "else { int32_t _g0 = (int32_t)(_xd0 >> 5); "
                            "if (_g0 < _gmin) _gmin = _g0; if (_g0 > _gmax) _gmax = _g0; _gcnt += 1; } }\n");
                    }
                }
            } else {
                int step = qd->vec_len / (int)(group_elems ? group_elems : 16u);
                if (step < 1) step = 1;
                for (i = 0; i < qd->nterms; i++) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "{ ptrdiff_t _xd = ");
                    uj_emit_ptr_plus_idx(c, qd->terms[i].x_ptr_e, &qd->terms[i].x_idx);
                    sb_printf(c->out,
                        " - _xbase; if (_xd < 0 || (_xd & 15)) _g_ok = 0; "
                        "else { int32_t _g0 = (int32_t)(_xd >> 4); "
                        "if (_g0 < _gmin) _gmin = _g0; "
                        "if (_g0 + %d > _gmax) _gmax = _g0 + %d; "
                        "_gcnt += %d; } }\n",
                        step - 1, step - 1, step);
                }
            }
            c->env = prev;
        } else {
            char ty[80];
            int iv = st->sinit->sym;
            if (rv_emit_type_c(c, &st->sinit->type, ty, sizeof(ty)) != 0) return;
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (%s us_s%d = ", ty, iv);
            rv_emit_expr_env(c, env, st->sinit->init);
            sb_printf(c->out, "; ");
            rv_emit_expr_env(c, env, st->scond);
            sb_printf(c->out, "; ");
            rv_emit_expr_env(c, env, st->sinc);
            sb_printf(c->out, ") {\n");
            qdot_emit_probe_stmt(c, env, pl, qd, st->sbody, group_elems, ind + 1);
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
        }
        break;
    default: break;
    }
}

void rv_qdot_emit_x_probe(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd,
                          uint32_t group_elems, int ind)
{
    rvctx *c = e->c;
    const uj_plan *pl = e->pl;
    int biv = pl->main_for->sinit->sym;
    rv_emit_env env = { e->callee, RV_BIND_UJ, 0, pl->shared, NULL, 0 };
    int i;

    if (qd->loop_kind == RV_QDOT_LOOP_FLAT) {
        int eb = qd->elem_bytes ? qd->elem_bytes : 1;
        int chunk = 16 / eb;
        int shift = (eb == 4) ? 2 : 4;
        sb_indent(c->out, ind);
        sb_printf(c->out, "const uint8_t *_xbase = (const uint8_t *)us_s%d;\n", qd->x_p);
        sb_indent(c->out, ind);
        sb_printf(c->out, "int32_t _g_ok = _k_ok && ((_nb & %d) == 0), _g_blk = 1; (void)_g_blk;\n", chunk - 1);
        sb_indent(c->out, ind);
        sb_printf(c->out, "if (_g_ok) {\n");
        for (i = 0; i < e->n_pre; i++)
            qdot_emit_probe_stmt(c, &env, pl, qd, e->pre_stmts[i], group_elems, ind + 1);
        {
            const rv_emit_env *prev = c->env;
            c->env = &env;
            sb_indent(c->out, ind + 1);
            sb_printf(c->out, "if ((const uint8_t *)(");
            uj_emit_ptr_plus_idx(c, qd->terms[0].x_ptr_e, &qd->terms[0].x_idx);
            sb_printf(c->out, ") != _xbase) _g_ok = 0;\n");
            c->env = prev;
        }
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
        sb_indent(c->out, ind);
        sb_printf(c->out, "int32_t _tot_t = _g_ok ? (_nb >> %d) : 0;\n", shift);
        return;
    }

    sb_indent(c->out, ind);
    if (qd->mode == RV_QDOT_DP4A_I8)
        sb_printf(c->out, "const uint8_t *_xbase = (const uint8_t *)us_s%d;\n", qd->x_p);
    else
        sb_printf(c->out, "const float *_xbase = us_s%d;\n", qd->x_p);
    sb_indent(c->out, ind);
    sb_printf(c->out, "int32_t _g_ok = _k_ok, _g_blk = 0;\n");
    sb_indent(c->out, ind);
    sb_printf(c->out, "if (_g_ok) {\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "int32_t _gmin = 0x7fffffff, _gmax = -1, _gcnt = 0;\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "int32_t us_s%d = 0; (void)us_s%d;\n", biv, biv);
    for (i = 0; i < e->n_pre; i++)
        qdot_emit_probe_stmt(c, &env, pl, qd, e->pre_stmts[i], group_elems, ind + 1);
    qdot_emit_probe_stmt(c, &env, pl, qd, pl->main_for->sbody, group_elems, ind + 1);
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "if (!_g_ok || _gmin != 0 || _gcnt <= 0 || _gcnt != _gmax + 1) _g_ok = 0;\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "else _g_blk = _gcnt;\n");
    sb_indent(c->out, ind);
    sb_printf(c->out, "}\n");
    sb_indent(c->out, ind);
    sb_printf(c->out, "if (_g_ok && _nb > 1) {\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "int32_t _gmin = 0x7fffffff, _gmax = -1, _gcnt = 0;\n");
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "int32_t us_s%d = 1; (void)us_s%d;\n", biv, biv);
    for (i = 0; i < e->n_pre; i++)
        qdot_emit_probe_stmt(c, &env, pl, qd, e->pre_stmts[i], group_elems, ind + 1);
    qdot_emit_probe_stmt(c, &env, pl, qd, pl->main_for->sbody, group_elems, ind + 1);
    sb_indent(c->out, ind + 1);
    sb_printf(c->out, "if (!_g_ok || _gmin != _g_blk || _gmax != 2 * _g_blk - 1 || _gcnt != _g_blk) _g_ok = 0;\n");
    sb_indent(c->out, ind);
    sb_printf(c->out, "}\n");
    sb_indent(c->out, ind);
    sb_printf(c->out, "int32_t _tot_t = _g_ok ? (_nb * _g_blk) : 0;\n");
}

/* ---- Layer-1 generic 32-row strip extractor driven by rv_qdot_tile_layout ---- */

static void qdot_emit_extract_stmt(rvctx *c, const rv_emit_env *env,
                                   const uj_plan *pl, const rv_qdot_desc *qd,
                                   const rv_qdot_tile_layout *L,
                                   const kfe_stmt *st, int ind)
{
    int i, j, uidx;
    if (!st) return;
    if (qdot_is_bsum_st(pl, st)) return;
    if (st == pl->dp4a_decl_st) {
        if (qd->loop_kind == RV_QDOT_LOOP_UNROLLED) {
            sb_indent(c->out, ind);
            sb_printf(c->out,
                "uint8_t *_et0 = NULL, *_et0_1 = NULL, *_edq0_0 = NULL, *_edq0_1 = NULL; "
                "(void)_et0_1; (void)_edq0_1;\n");
        }
        return;
    }
    if (st == pl->dp4a_add_st) {
        if (qd->loop_kind == RV_QDOT_LOOP_UNROLLED && L->emit_fp16_hdr) {
            int nchunks = (qd->vec_len * 4) / 16;
            const rv_emit_env *prev = c->env;
            c->env = env;
            sb_indent(c->out, ind);
            sb_printf(c->out, "_Float16 _esc0 = (_Float16)(");
            uj_emit_term_scale(c, &qd->terms[0]);
            sb_printf(c->out, "); ((_Float16 *)(_et0 + %uu))[_j] = _esc0;\n", L->scale_off);
            if (nchunks == 2) {
                sb_indent(c->out, ind);
                sb_printf(c->out, "((_Float16 *)(_et0_1 + %uu))[_j] = _esc0;\n", L->scale_off);
            }
            c->env = prev;
        }
        return;
    }
    uidx = qdot_find_unrolled_idx(qd, st);
    switch (st->kind) {
    case S_BLOCK:
        for (i = 0; i < st->nbody; i++)
            qdot_emit_extract_stmt(c, env, pl, qd, L, st->body[i], ind);
        break;
    case S_DECL: {
        char ty[80];
        if (rv_emit_type_c(c, &st->type, ty, sizeof(ty)) != 0) return;
        sb_indent(c->out, ind);
        if (pl->shared[st->sym]) {
            sb_printf(c->out, "%s us_s%d", ty, st->sym);
            if (st->init) { sb_printf(c->out, " = "); rv_emit_expr_env(c, env, st->init); }
            sb_printf(c->out, "; (void)us_s%d;\n", st->sym);
        } else {
            sb_printf(c->out, "%s ur0_s%d", ty, st->sym);
            if (st->init) { sb_printf(c->out, " = "); rv_emit_expr_env(c, env, st->init); }
            sb_printf(c->out, "; (void)ur0_s%d;\n", st->sym);
        }
        break;
    }
    case S_EXPR:
        if (uidx >= 0) {
            int nchunks = (qd->vec_len * 4) / 16;
            if (uidx == 0) {
                const rv_emit_env *prev = c->env;
                c->env = env;
                sb_indent(c->out, ind);
                sb_printf(c->out, "size_t _eg0 = (size_t)((const uint8_t *)(");
                uj_emit_ptr_plus_idx(c, qd->terms[0].x_ptr_e, &qd->terms[0].x_idx);
                sb_printf(c->out, ") - _xbase) >> 4;\n");
                c->env = prev;
                sb_indent(c->out, ind);
                sb_printf(c->out, "_et0 = _dst + _eg0 * %uu; _edq0_0 = (_et0 + %uu) + (size_t)_j * 16u;\n",
                          L->tile_bytes, L->weight_off);
                if (nchunks == 2) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "_et0_1 = _et0 + %uu; _edq0_1 = (_et0_1 + %uu) + (size_t)_j * 16u;\n",
                              L->tile_bytes, L->weight_off);
                }
            }
            sb_indent(c->out, ind);
            sb_printf(c->out, "{ uint32_t _ww = (uint32_t)(");
            rv_emit_expr_env(c, env, qd->unrolled_q[uidx]);
            if (uidx < 4)
                sb_printf(c->out, "); __builtin_memcpy(_edq0_0 + %uu, &_ww, 4); }\n",
                          (unsigned)(uidx * 4));
            else
                sb_printf(c->out, "); __builtin_memcpy(_edq0_1 + %uu, &_ww, 4); }\n",
                          (unsigned)((uidx - 4) * 4));
            break;
        }
        if (st->expr) {
            sb_indent(c->out, ind);
            rv_emit_expr_env(c, env, st->expr);
            sb_printf(c->out, ";\n");
        }
        break;
    case S_FOR:
        if (st == qd->vec_for) {
            const kfe_stmt *flat[32]; int nf = 0;
            const kfe_stmt *body = st->sbody;
            if (body->kind == S_BLOCK) {
                for (i = 0; i < body->nbody && nf < 32; i++) {
                    const kfe_stmt *s = body->body[i];
                    if (s && s->kind == S_BLOCK && rv_is_decl_block(s)) {
                        for (j = 0; j < s->nbody && nf < 32; j++) flat[nf++] = s->body[j];
                    } else if (s) flat[nf++] = s;
                }
            } else flat[nf++] = body;

            uint8_t ext_sh[KFE_MAX_SYMS];
            memcpy(ext_sh, pl->shared, sizeof(ext_sh));
            ext_sh[qd->l_sym] = 1;
            for (i = 0; i < nf; i++)
                if (flat[i]->kind == S_DECL && flat[i]->sym >= 0 && flat[i]->sym < KFE_MAX_SYMS)
                    ext_sh[flat[i]->sym] = 1;
            rv_emit_env ext_env = *env;
            ext_env.uj_shared = ext_sh;

            const rv_emit_env *prev = c->env;
            c->env = env;

            if (qd->mode == RV_QDOT_DP4A_I8) {
                int eb = qd->elem_bytes ? qd->elem_bytes : 4;
                int nchunks = (qd->vec_len * eb) / 16;
                int clen = 16 / eb;
                sb_indent(c->out, ind);
                sb_printf(c->out, "size_t _eg0 = (size_t)((const uint8_t *)(");
                uj_emit_ptr_plus_idx(c, qd->terms[0].x_ptr_e, &qd->terms[0].x_idx);
                sb_printf(c->out, ") - _xbase) >> 4;\n");
                sb_indent(c->out, ind);
                sb_printf(c->out, "uint8_t *_et0 = _dst + _eg0 * %uu;\n", L->tile_bytes);
                if (L->emit_fp16_hdr) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "_Float16 _esc0 = (_Float16)(");
                    uj_emit_term_scale(c, &qd->terms[0]);
                    sb_printf(c->out, ");\n");
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "((_Float16 *)(_et0 + %uu))[_j] = _esc0;\n", L->scale_off);
                }
                sb_indent(c->out, ind);
                sb_printf(c->out, "uint8_t *_edq0_0 = (_et0 + %uu) + (size_t)_j * 16u;\n", L->weight_off);
                if (nchunks == 2) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "uint8_t *_et0_1 = _et0 + %uu;\n", L->tile_bytes);
                    if (L->emit_fp16_hdr) {
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "((_Float16 *)(_et0_1 + %uu))[_j] = _esc0;\n", L->scale_off);
                    }
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "uint8_t *_edq0_1 = (_et0_1 + %uu) + (size_t)_j * 16u;\n", L->weight_off);
                }
                for (int ch = 0; ch < nchunks; ch++) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "for (int32_t us_s%d = %d; us_s%d < %d; us_s%d++) {\n",
                              qd->l_sym, ch * clen, qd->l_sym, (ch + 1) * clen, qd->l_sym);
                    for (i = 0; i < nf; i++) {
                        if (flat[i]->kind == S_DECL && flat[i]->type.base != KFE_FLOAT) {
                            char ty[80];
                            if (rv_emit_type_c(c, &flat[i]->type, ty, sizeof(ty)) != 0) { c->env = prev; return; }
                            sb_indent(c->out, ind + 1);
                            sb_printf(c->out, "%s us_s%d = ", ty, flat[i]->sym);
                            rv_emit_expr_env(c, &ext_env, flat[i]->init);
                            sb_printf(c->out, "; (void)us_s%d;\n", flat[i]->sym);
                        }
                    }
                    sb_indent(c->out, ind + 1);
                    if (eb == 4) {
                        sb_printf(c->out, "{ uint32_t _ww = (uint32_t)(");
                        rv_emit_expr_env(c, &ext_env, qd->terms[0].q_e);
                        if (ch == 0)
                            sb_printf(c->out, "); __builtin_memcpy(_edq0_0 + (size_t)us_s%d * 4u, &_ww, 4); }\n", qd->l_sym);
                        else
                            sb_printf(c->out, "); __builtin_memcpy(_edq0_1 + (size_t)(us_s%d - 4) * 4u, &_ww, 4); }\n", qd->l_sym);
                    } else {
                        if (ch == 0)
                            sb_printf(c->out, "_edq0_0[us_s%d] = (uint8_t)(int8_t)(", qd->l_sym);
                        else
                            sb_printf(c->out, "_edq0_1[us_s%d - 16] = (uint8_t)(int8_t)(", qd->l_sym);
                        rv_emit_expr_env(c, &ext_env, qd->terms[0].q_e);
                        sb_printf(c->out, ");\n");
                    }
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "}\n");
                }
            } else if (qd->mode == RV_QDOT_I4) {
                if (qd->vec_len == 16 && qd->nterms == 2) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "size_t _et0 = (size_t)(");
                    uj_emit_ptr_plus_idx(c, qd->terms[0].x_ptr_e, &qd->terms[0].x_idx);
                    sb_printf(c->out, " - _xbase) >> 5;\n");
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "uint8_t *_tile = _dst + _et0 * %uu;\n", L->tile_bytes);
                    if (L->emit_fp16_hdr) {
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "((_Float16 *)(_tile + %uu))[_j] = (_Float16)(", L->scale_off);
                        uj_emit_term_scale(c, &qd->terms[0]);
                        sb_printf(c->out, ");\n");
                        if (qd->has_bias) {
                            sb_indent(c->out, ind);
                            sb_printf(c->out, "((_Float16 *)(_tile + %uu))[_j] = (_Float16)(", L->bias_off);
                            uj_emit_term_bias_eff(c, &qd->terms[0]);
                            sb_printf(c->out, ");\n");
                        }
                    }
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "uint8_t *_edq = (_tile + %uu) + (size_t)_j * 16u;\n", L->weight_off);
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "for (int32_t us_s%d = 0; us_s%d < 16; us_s%d++) {\n",
                              qd->l_sym, qd->l_sym, qd->l_sym);
                    for (i = 0; i < nf; i++) {
                        if (flat[i]->kind == S_DECL && flat[i]->type.base != KFE_FLOAT) {
                            char ty[80];
                            if (rv_emit_type_c(c, &flat[i]->type, ty, sizeof(ty)) != 0) { c->env = prev; return; }
                            sb_indent(c->out, ind + 1);
                            sb_printf(c->out, "%s us_s%d = ", ty, flat[i]->sym);
                            rv_emit_expr_env(c, &ext_env, flat[i]->init);
                            sb_printf(c->out, "; (void)us_s%d;\n", flat[i]->sym);
                        }
                    }
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "uint32_t _qlo4 = (uint32_t)((int32_t)(");
                    rv_emit_expr_env(c, &ext_env, qd->terms[0].q_e);
                    sb_printf(c->out, ") - (%d)) & 0xFu;\n", qd->terms[0].q_shift);
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "uint32_t _qhi4 = (uint32_t)((int32_t)(");
                    rv_emit_expr_env(c, &ext_env, qd->terms[1].q_e);
                    sb_printf(c->out, ") - (%d)) & 0xFu;\n", qd->terms[1].q_shift);
                    sb_indent(c->out, ind + 1);
                    sb_printf(c->out, "_edq[us_s%d] = (uint8_t)(_qlo4 | (_qhi4 << 4));\n", qd->l_sym);
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "}\n");
                } else {
                    for (i = 0; i < qd->nterms; i++) {
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "size_t _et%d = (size_t)(", i);
                        uj_emit_ptr_plus_idx(c, qd->terms[i].x_ptr_e, &qd->terms[i].x_idx);
                        sb_printf(c->out, " - _xbase) >> 5;\n");
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "uint8_t *_tile%d = _dst + _et%d * %uu;\n", i, i, L->tile_bytes);
                        if (L->emit_fp16_hdr) {
                            sb_indent(c->out, ind);
                            sb_printf(c->out, "((_Float16 *)(_tile%d + %uu))[_j] = (_Float16)(", i, L->scale_off);
                            uj_emit_term_scale(c, &qd->terms[i]);
                            sb_printf(c->out, ");\n");
                            if (qd->has_bias) {
                                sb_indent(c->out, ind);
                                sb_printf(c->out, "((_Float16 *)(_tile%d + %uu))[_j] = (_Float16)(", i, L->bias_off);
                                uj_emit_term_bias_eff(c, &qd->terms[i]);
                                sb_printf(c->out, ");\n");
                            }
                        }
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "uint8_t *_edq%d = (_tile%d + %uu) + (size_t)_j * 16u;\n", i, i, L->weight_off);
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "uint8_t _qtmp%d[32];\n", i);
                    }
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "for (int32_t us_s%d = 0; us_s%d < 32; us_s%d++) {\n",
                              qd->l_sym, qd->l_sym, qd->l_sym);
                    for (i = 0; i < nf; i++) {
                        if (flat[i]->kind == S_DECL && flat[i]->type.base != KFE_FLOAT) {
                            char ty[80];
                            if (rv_emit_type_c(c, &flat[i]->type, ty, sizeof(ty)) != 0) { c->env = prev; return; }
                            sb_indent(c->out, ind + 1);
                            sb_printf(c->out, "%s us_s%d = ", ty, flat[i]->sym);
                            rv_emit_expr_env(c, &ext_env, flat[i]->init);
                            sb_printf(c->out, "; (void)us_s%d;\n", flat[i]->sym);
                        }
                    }
                    for (i = 0; i < qd->nterms; i++) {
                        sb_indent(c->out, ind + 1);
                        sb_printf(c->out, "_qtmp%d[us_s%d] = (uint8_t)((uint32_t)((int32_t)(", i, qd->l_sym);
                        rv_emit_expr_env(c, &ext_env, qd->terms[i].q_e);
                        sb_printf(c->out, ") - (%d)) & 0xFu);\n", qd->terms[i].q_shift);
                    }
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "}\n");
                    for (i = 0; i < qd->nterms; i++) {
                        sb_indent(c->out, ind);
                        if (L->pack_i4_split16)
                            sb_printf(c->out, "for (int32_t _k = 0; _k < 16; _k++) _edq%d[_k] = (uint8_t)(_qtmp%d[_k] | (_qtmp%d[_k + 16] << 4));\n",
                                      i, i, i);
                        else
                            sb_printf(c->out, "for (int32_t _k = 0; _k < 16; _k++) _edq%d[_k] = (uint8_t)(_qtmp%d[2*_k] | (_qtmp%d[2*_k + 1] << 4));\n",
                                      i, i, i);
                    }
                }
            } else {
                for (i = 0; i < qd->nterms; i++) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "size_t _eg%d = (size_t)(", i);
                    uj_emit_ptr_plus_idx(c, qd->terms[i].x_ptr_e, &qd->terms[i].x_idx);
                    sb_printf(c->out, " - _xbase) >> 4;\n");
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "uint8_t *_et%d = _dst + _eg%d * %uu;\n", i, i, L->tile_bytes);
                    if (L->emit_fp16_hdr) {
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "_Float16 _esc%d = (_Float16)(", i);
                        uj_emit_term_scale(c, &qd->terms[i]);
                        sb_printf(c->out, ");\n");
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "((_Float16 *)(_et%d + %uu))[_j] = _esc%d;\n", i, L->scale_off, i);
                        if (qd->has_bias) {
                            sb_indent(c->out, ind);
                            sb_printf(c->out, "_Float16 _ebs%d = (_Float16)(", i);
                            uj_emit_term_bias_eff(c, &qd->terms[i]);
                            sb_printf(c->out, ");\n");
                            sb_indent(c->out, ind);
                            sb_printf(c->out, "((_Float16 *)(_et%d + %uu))[_j] = _ebs%d;\n", i, L->bias_off, i);
                        }
                    }
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "int8_t *_edq%d_0 = (int8_t *)(_et%d + %uu) + (size_t)_j * 16u;\n", i, i, L->weight_off);
                    if (qd->vec_len == 32) {
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "uint8_t *_et%d_1 = _et%d + %uu;\n", i, i, L->tile_bytes);
                        if (L->emit_fp16_hdr) {
                            sb_indent(c->out, ind);
                            sb_printf(c->out, "((_Float16 *)(_et%d_1 + %uu))[_j] = _esc%d;\n", i, L->scale_off, i);
                            if (qd->has_bias) {
                                sb_indent(c->out, ind);
                                sb_printf(c->out, "((_Float16 *)(_et%d_1 + %uu))[_j] = _ebs%d;\n", i, L->bias_off, i);
                            }
                        }
                        sb_indent(c->out, ind);
                        sb_printf(c->out, "int8_t *_edq%d_1 = (int8_t *)(_et%d_1 + %uu) + (size_t)_j * 16u;\n", i, i, L->weight_off);
                    }
                }
                int nchunks = qd->vec_len / 16;
                for (int ch = 0; ch < nchunks; ch++) {
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "for (int32_t us_s%d = %d; us_s%d < %d; us_s%d++) {\n",
                              qd->l_sym, ch * 16, qd->l_sym, (ch + 1) * 16, qd->l_sym);
                    for (i = 0; i < nf; i++) {
                        if (flat[i]->kind == S_DECL && flat[i]->type.base != KFE_FLOAT) {
                            char ty[80];
                            if (rv_emit_type_c(c, &flat[i]->type, ty, sizeof(ty)) != 0) { c->env = prev; return; }
                            sb_indent(c->out, ind + 1);
                            sb_printf(c->out, "%s us_s%d = ", ty, flat[i]->sym);
                            rv_emit_expr_env(c, &ext_env, flat[i]->init);
                            sb_printf(c->out, "; (void)us_s%d;\n", flat[i]->sym);
                        }
                    }
                    for (i = 0; i < qd->nterms; i++) {
                        sb_indent(c->out, ind + 1);
                        if (ch == 0)
                            sb_printf(c->out, "_edq%d_0[us_s%d] = (int8_t)((int32_t)(", i, qd->l_sym);
                        else
                            sb_printf(c->out, "_edq%d_1[us_s%d - 16] = (int8_t)((int32_t)(", i, qd->l_sym);
                        rv_emit_expr_env(c, &ext_env, qd->terms[i].q_e);
                        sb_printf(c->out, ") - (%d));\n", qd->terms[i].q_shift);
                    }
                    sb_indent(c->out, ind);
                    sb_printf(c->out, "}\n");
                }
            }
            c->env = prev;
        } else {
            char ty[80];
            int iv = st->sinit->sym;
            if (rv_emit_type_c(c, &st->sinit->type, ty, sizeof(ty)) != 0) return;
            sb_indent(c->out, ind);
            sb_printf(c->out, "for (%s us_s%d = ", ty, iv);
            rv_emit_expr_env(c, env, st->sinit->init);
            sb_printf(c->out, "; ");
            rv_emit_expr_env(c, env, st->scond);
            sb_printf(c->out, "; ");
            rv_emit_expr_env(c, env, st->sinc);
            sb_printf(c->out, ") {\n");
            qdot_emit_extract_stmt(c, env, pl, qd, L, st->sbody, ind + 1);
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
        }
        break;
    default: break;
    }
}

int rv_qdot_emit_strip_extractor(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd,
                                 const char *helper_name,
                                 const rv_qdot_tile_layout *L)
{
    rvctx *c = e->c;
    sbuf *kbuf = c->out;
    kfe_function *fn = e->fn;
    const kfe_function *callee = e->callee;
    const uj_plan *pl = e->pl;
    rv_emit_env nenv = { fn, RV_BIND_NORMAL, 0, NULL, NULL, 0 };
    rv_emit_env uenv = { callee, RV_BIND_UJ, 0, pl->shared, NULL, 0 };
    int i, p;

    sb_printf(kbuf,
        "#if defined(__riscv_vector) && defined(__riscv_zfh)\n"
        "static void %s(const void * __restrict__ _params,\n"
        "               int32_t _row0, uint8_t * __restrict__ _dst)\n"
        "{\n"
        "    const uint8_t *_pb = (const uint8_t *)__builtin_assume_aligned(_params, 8);\n"
        "    const kuda_rv_dim_t *_dim = NULL; const kuda_rv_rt_t *_rt = NULL;\n"
        "    const uint32_t _bx = 0u, _by = 0u, _bz = 0u, _tx = 0u, _ty = 0u, _tz = 0u;\n"
        "    (void)_dim; (void)_rt; (void)_bx; (void)_by; (void)_bz; (void)_tx; (void)_ty; (void)_tz;\n",
        helper_name);

    uint16_t eoff = 0;
    for (p = 0; p < fn->nparams; p++) {
        const kfe_type *pt = &fn->syms[p].type;
        char ty[80];
        uint16_t sz = rv_param_size(pt);
        eoff = rv_align_up(eoff, sz);
        if (rv_emit_type_c(c, pt, ty, sizeof(ty)) != 0) return -1;
        if (pt->pointer)
            sb_printf(kbuf, "    %s __restrict__ s%d; __builtin_memcpy((void *)&s%d, _pb + %u, %u); (void)s%d;\n",
                      ty, p, p, eoff, sz, p);
        else
            sb_printf(kbuf, "    %s s%d; __builtin_memcpy(&s%d, _pb + %u, %u); (void)s%d;\n",
                      ty, p, p, eoff, sz, p);
        eoff = (uint16_t)(eoff + sz);
    }
    for (i = 0; i < e->n_k_pre; i++) {
        if (e->k_pre_stmts[i]->kind == S_IF) {
            sb_printf(kbuf, "    if (");
            rv_emit_expr_env(c, &nenv, e->k_pre_stmts[i]->cond);
            sb_printf(kbuf, ") return;\n");
        } else {
            rv_emit_stmt_env(c, &nenv, e->k_pre_stmts[i], 1);
        }
    }

    if (!pl->inline_body) {
        for (p = 0; p < callee->nparams; p++) {
            if (pl->shared[p]) {
                char ty[80];
                if (rv_emit_type_c(c, &callee->syms[p].type, ty, sizeof(ty)) != 0) return -1;
                sb_printf(kbuf, "    %s us_s%d = ", ty, p);
                rv_emit_expr_env(c, &nenv, e->call->args[p]);
                sb_printf(kbuf, "; (void)us_s%d;\n", p);
            }
        }
    } else {
        for (p = 0; p < fn->nparams; p++) {
            char ty[80];
            if (rv_emit_type_c(c, &fn->syms[p].type, ty, sizeof(ty)) != 0) return -1;
            sb_printf(kbuf, "    %s us_s%d = s%d; (void)us_s%d;\n", ty, p, p, p);
        }
        for (i = 0; i < e->n_k_pre; i++) {
            const kfe_stmt *ps = e->k_pre_stmts[i];
            char ty[80];
            if (ps->kind != S_DECL) continue;
            if (rv_emit_type_c(c, &ps->type, ty, sizeof(ty)) != 0) return -1;
            sb_printf(kbuf, "    %s us_s%d = s%d; (void)us_s%d;\n", ty, ps->sym, ps->sym, ps->sym);
        }
    }

    if (qd->mode == RV_QDOT_DP4A_I8)
        sb_printf(kbuf, "    const uint8_t *_xbase = (const uint8_t *)us_s%d; (void)_xbase;\n", qd->x_p);
    else
        sb_printf(kbuf, "    const float *_xbase = us_s%d; (void)_xbase;\n", qd->x_p);
    sb_printf(kbuf, "    for (int32_t _j = 0; _j < 32; _j++) {\n");
    if (!pl->inline_body) {
        sb_printf(kbuf, "        int32_t s%d = _row0 + _j; (void)s%d;\n", e->i_sym, e->i_sym);
        for (p = 0; p < callee->nparams; p++) {
            if (!pl->shared[p]) {
                char rty[80];
                if (rv_emit_type_c(c, &callee->syms[p].type, rty, sizeof(rty)) != 0) return -1;
                sb_printf(kbuf, "        %s __restrict__ ur0_s%d = ", rty, p);
                rv_emit_expr_env(c, &nenv, e->call->args[p]);
                sb_printf(kbuf, "; (void)ur0_s%d;\n", p);
            }
        }
    } else {
        sb_printf(kbuf, "        int32_t ur0_s%d = _row0 + _j; (void)ur0_s%d;\n", e->i_sym, e->i_sym);
    }

    for (i = 0; i < e->n_pre; i++)
        qdot_emit_extract_stmt(c, &uenv, pl, qd, L, e->pre_stmts[i], 2);

    if (qd->loop_kind == RV_QDOT_LOOP_FLAT) {
        int eb = qd->elem_bytes ? qd->elem_bytes : 1;
        int chunk = 16 / eb;
        int shift = (eb == 4) ? 2 : 4;
        int biv = pl->main_for->sinit->sym;
        const kfe_stmt *flat[16]; int nf = 0, j;
        const kfe_stmt *vbody = pl->main_for->sbody;
        if (vbody->kind == S_BLOCK) {
            for (i = 0; i < vbody->nbody && nf < 16; i++) {
                const kfe_stmt *s = vbody->body[i];
                if (s && s->kind == S_BLOCK && rv_is_decl_block(s)) {
                    for (j = 0; j < s->nbody && nf < 16; j++) flat[nf++] = s->body[j];
                } else if (s) flat[nf++] = s;
            }
        } else flat[nf++] = vbody;
        uint8_t ext_sh[KFE_MAX_SYMS];
        memcpy(ext_sh, pl->shared, sizeof(ext_sh));
        ext_sh[biv] = 1;
        for (i = 0; i < nf; i++)
            if (flat[i]->kind == S_DECL && flat[i]->sym >= 0 && flat[i]->sym < KFE_MAX_SYMS)
                ext_sh[flat[i]->sym] = 1;
        rv_emit_env ext_env = uenv;
        ext_env.uj_shared = ext_sh;

        sb_printf(kbuf, "        int32_t _fng = (int32_t)(");
        rv_emit_expr_env(c, &uenv, e->b_lim_expr ? e->b_lim_expr : pl->main_for->scond->b);
        sb_printf(kbuf, ") >> %d;\n", shift);
        sb_printf(kbuf,
            "        for (int32_t _fg = 0; _fg < _fng; _fg++) {\n"
            "            uint8_t *_edq0 = (_dst + (size_t)_fg * %uu + %uu) + (size_t)_j * 16u;\n"
            "            for (int32_t _fl = 0; _fl < %d; _fl++) {\n"
            "                int32_t us_s%d = _fg * %d + _fl; (void)us_s%d;\n",
            L->tile_bytes, L->weight_off, chunk, biv, chunk, biv);
        for (i = 0; i < nf; i++) {
            if (flat[i]->kind == S_DECL && flat[i]->type.base != KFE_FLOAT) {
                char ty[80];
                if (rv_emit_type_c(c, &flat[i]->type, ty, sizeof(ty)) != 0) return -1;
                sb_indent(kbuf, 4);
                sb_printf(kbuf, "%s us_s%d = ", ty, flat[i]->sym);
                rv_emit_expr_env(c, &ext_env, flat[i]->init);
                sb_printf(kbuf, "; (void)us_s%d;\n", flat[i]->sym);
            }
        }
        sb_indent(kbuf, 4);
        if (eb == 4) {
            sb_printf(kbuf, "{ uint32_t _ww = (uint32_t)(");
            rv_emit_expr_env(c, &ext_env, qd->terms[0].q_e);
            sb_printf(kbuf, "); __builtin_memcpy(_edq0 + (size_t)_fl * 4u, &_ww, 4); }\n");
        } else {
            sb_printf(kbuf, "_edq0[_fl] = (uint8_t)(int8_t)(");
            rv_emit_expr_env(c, &ext_env, qd->terms[0].q_e);
            sb_printf(kbuf, ");\n");
        }
        sb_printf(kbuf, "            }\n        }\n");
    } else {
        int biv = pl->main_for->sinit->sym;
        sb_printf(kbuf, "        for (int32_t us_s%d = 0; us_s%d < (int32_t)(", biv, biv);
        rv_emit_expr_env(c, &uenv, e->b_lim_expr ? e->b_lim_expr : pl->main_for->scond->b);
        sb_printf(kbuf, "); us_s%d++) {\n", biv);
        qdot_emit_extract_stmt(c, &uenv, pl, qd, L, pl->main_for->sbody, 3);
        sb_printf(kbuf, "        }\n");
    }
    sb_printf(kbuf, "    }\n}\n#endif\n\n");
    return 0;
}
