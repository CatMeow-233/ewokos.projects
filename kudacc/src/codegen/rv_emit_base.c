/*
 * rv_emit_base.c - Base C99/RVV type, expression, statement, prologue, and
 *                  kernel-entry emitter driven by explicit read-only rv_emit_env.
 *
 * SPDX-License-Identifier: MIT
 */
#include "rv_c_internal.h"
#include "../kfe/kfe_builtins.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint16_t rv_param_kind(const kfe_type *pt)
{
    if (!pt || !pt->pointer) return RVK_ARG_SCALAR;
    return pt->is_const ? (uint16_t)RVK_ARG_POINTER
                        : (uint16_t)(RVK_ARG_POINTER | RVK_ARG_WRITABLE);
}

/* ---- dynamic string builder (sbuf defined in rv_c_internal.h) ------------ */

void sb_fail(sbuf *s, const char *fmt, ...)
{
    va_list ap;
    if (s->failed) return;
    s->failed = 1;
    va_start(ap, fmt);
    vsnprintf(s->err, sizeof(s->err), fmt, ap);
    va_end(ap);
}

void sb_printf(sbuf *s, const char *fmt, ...)
{
    va_list ap;
    int need;
    if (s->failed) return;
    va_start(ap, fmt);
    need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { sb_fail(s, "format error"); return; }
    if (s->len + (size_t)need + 1 > s->cap) {
        size_t nc = s->cap ? s->cap : 4096;
        char *np;
        while (nc < s->len + (size_t)need + 1) nc *= 2;
        np = (char *)realloc(s->buf, nc);
        if (!np) { sb_fail(s, "out of memory"); return; }
        s->buf = np;
        s->cap = nc;
    }
    va_start(ap, fmt);
    vsnprintf(s->buf + s->len, s->cap - s->len, fmt, ap);
    va_end(ap);
    s->len += (size_t)need;
}

void sb_indent(sbuf *s, int ind)
{
    int i;
    for (i = 0; i < ind; i++) sb_printf(s, "    ");
}


/* ---- type spelling ------------------------------------------------------- */
static int scalar_base_c(kfe_base b, char *out, size_t n)
{
    switch (b) {
    case KFE_VOID:      snprintf(out, n, "void"); return 0;
    case KFE_BOOL:      snprintf(out, n, "bool"); return 0;
    case KFE_CHAR:      snprintf(out, n, "int8_t"); return 0;
    case KFE_UCHAR:     snprintf(out, n, "uint8_t"); return 0;
    case KFE_SHORT:     snprintf(out, n, "int16_t"); return 0;
    case KFE_USHORT:    snprintf(out, n, "uint16_t"); return 0;
    case KFE_HALF:      snprintf(out, n, "uint16_t"); return 0;
    case KFE_INT:       snprintf(out, n, "int32_t"); return 0;
    case KFE_UINT:      snprintf(out, n, "uint32_t"); return 0;
    case KFE_LONG:      snprintf(out, n, "int64_t"); return 0;
    case KFE_ULONG:     snprintf(out, n, "uint64_t"); return 0;
    case KFE_SIZE_T:    snprintf(out, n, "size_t"); return 0;
    case KFE_PTRDIFF_T: snprintf(out, n, "ptrdiff_t"); return 0;
    case KFE_FLOAT:     snprintf(out, n, "float"); return 0;
    case KFE_DOUBLE:    snprintf(out, n, "double"); return 0;
    default:            return -1;
    }
}

static int vec_type_c(kfe_base b, int vec, char *out, size_t n)
{
    const char *pfx = NULL;
    if (vec != 2 && vec != 3 && vec != 4) return -1;
    switch (b) {
    case KFE_FLOAT:  pfx = "kfe_float"; break;
    case KFE_DOUBLE: pfx = "kfe_double"; break;
    case KFE_INT:    pfx = "kfe_int"; break;
    case KFE_UINT:   pfx = "kfe_uint"; break;
    case KFE_SHORT:  pfx = "kfe_short"; break;
    case KFE_USHORT: pfx = "kfe_ushort"; break;
    case KFE_HALF:   pfx = "kfe_half"; break;
    case KFE_CHAR:   pfx = "kfe_char"; break;
    case KFE_UCHAR:  pfx = "kfe_uchar"; break;
    default: return -1;
    }
    snprintf(out, n, "%s%d", pfx, vec);
    return 0;
}

int rv_emit_type_c(rvctx *c, const kfe_type *t, char *out, size_t n)
{
    char base[48];
    if (t->base == KFE_STRUCT) {
        int si = rv_find_struct_idx(c->prog, t->str);
        if (si < 0) {
            sb_fail(c->out, "unresolved struct type");
            return -1;
        }
        snprintf(base, sizeof(base), "kfe_st_%d", si);
    } else if (t->vec > 1) {
        if (vec_type_c(t->base, t->vec, base, sizeof(base)) != 0) {
            sb_fail(c->out, "unsupported vector type (base=%d vec=%d)",
                    (int)t->base, t->vec);
            return -1;
        }
    } else {
        if (scalar_base_c(t->base, base, sizeof(base)) != 0) {
            sb_fail(c->out, "unsupported scalar type %d", (int)t->base);
            return -1;
        }
    }
    if (t->pointer) {
        if (t->is_const)
            snprintf(out, n, "const %s *", base);
        else
            snprintf(out, n, "%s *", base);
    } else {
        snprintf(out, n, "%s", base);
    }
    return 0;
}

/* ---- RV64 param layout (matches libkuda pack_params / natural alignment) - */
uint16_t rv_param_size(const kfe_type *t)
{
    if (t->pointer) return 8;
    if (t->base == KFE_STRUCT && t->str) return (uint16_t)t->str->size;
    return (uint16_t)kfe_type_size(t);
}

uint16_t rv_align_up(uint16_t off, uint16_t al)
{
    if (al <= 1) return off;
    return (uint16_t)((off + al - 1u) & ~(al - 1u));
}

/* ---- unified kernel record & entry header helpers ------------------------ */
int rv_init_kernel_record(const kfe_function *fn, struct rvk_kernel_record *rec,
                                 uint32_t shared_size, uint32_t flags,
                                 char *why, size_t whysz)
{
    int p;
    uint16_t off = 0;
    memset(rec, 0, sizeof(*rec));
    strncpy(rec->name, fn->name, RVK_NAME_MAX - 1);
    rec->nparams     = (uint16_t)fn->nparams;
    rec->shared_size = shared_size;
    rec->flags       = flags;
    for (p = 0; p < fn->nparams; p++) {
        const kfe_type *pt = &fn->syms[p].type;
        uint16_t sz = rv_param_size(pt);
        uint16_t al = sz > 16 ? 16 : sz;
        if (al == 0) {
            if (why && whysz) snprintf(why, whysz, "zero-sized parameter %d", p);
            return -1;
        }
        off = rv_align_up(off, al);
        rec->params[p].ordinal = (uint16_t)p;
        rec->params[p].offset  = off;
        rec->params[p].size    = sz;
        rec->params[p].kind    = rv_param_kind(pt);
        off = (uint16_t)(off + sz);
    }
    rec->param_total = rv_align_up(off, 4);
    return 0;
}

void rv_emit_entry_open(sbuf *out, const char *name, int restrict_abi)
{
    const char *r = restrict_abi ? " __restrict__" : "";
    sb_printf(out,
        "__attribute__((visibility(\"default\"), used))\n"
        "void __kuda_rv_entry_%s(\n"
        "    const void *%s _params, const kuda_rv_dim_t *%s _dim,\n"
        "    uint32_t _bx, uint32_t _by, uint32_t _bz,\n"
        "    void *%s _smem, const kuda_rv_rt_t *%s _rt)\n"
        "{\n"
        "    const uint8_t *_pb = (const uint8_t *)__builtin_assume_aligned(_params, 8);\n",
        name, r, r, r, r);
}

int rv_emit_param_unpack(rvctx *c, const kfe_function *fn,
                                const struct rvk_kernel_record *rec,
                                const char *prefix, int restrict_const_ptrs,
                                int strip_scalar_const,
                                char *why, size_t whysz)
{
    int p;
    for (p = 0; p < fn->nparams; p++) {
        const kfe_type *pt = &fn->syms[p].type;
        kfe_type ut = *pt;
        char ty[80];
        uint16_t off = rec->params[p].offset;
        uint16_t sz  = rec->params[p].size;
        if (strip_scalar_const && !ut.pointer) ut.is_const = 0;
        if (rv_emit_type_c(c, &ut, ty, sizeof(ty)) != 0) {
            if (why && whysz) snprintf(why, whysz, "%s", c->out->err);
            return -1;
        }
        if (restrict_const_ptrs && pt->pointer && pt->is_const) {
            sb_printf(c->out,
                "    %s __restrict__ %s%d; __builtin_memcpy((void *)&%s%d, _pb + %u, %u);\n",
                ty, prefix, p, prefix, p, (unsigned)off, (unsigned)sz);
        } else if (pt->pointer) {
            sb_printf(c->out,
                "    %s %s%d; __builtin_memcpy((void *)&%s%d, _pb + %u, %u);\n",
                ty, prefix, p, prefix, p, (unsigned)off, (unsigned)sz);
        } else {
            sb_printf(c->out,
                "    %s %s%d; __builtin_memcpy(&%s%d, _pb + %u, %u);\n",
                ty, prefix, p, prefix, p, (unsigned)off, (unsigned)sz);
        }
    }
    return 0;
}

/* ---- prologue emission --------------------------------------------------- */
void rv_emit_prologue(sbuf *out)
{
    const rv_target_desc *tgt = rv_cur_target();
    sb_printf(out,
        "/* Generated by kudacc (rv_c) for target %s */\n"
        "#include \"kudacc_rv_rt.h\"\n",
        tgt->name ? tgt->name : "riscv64");
    if (tgt->id == RV_TARGET_SPACEMIT_K3 && !rv_strict_fp32()) {
        sb_printf(out, "#include \"kudacc_spacemit_ime2.h\"\n");
    }
    sb_printf(out, "\n");
}

/* ---- expression emission ------------------------------------------------- */
void rv_emit_float_lit(sbuf *out, double d, int is_double)
{
    if (is_double) {
        if (isnan(d))       sb_printf(out, "((double)NAN)");
        else if (isinf(d))  sb_printf(out, "(%s(double)INFINITY)", d < 0 ? "-" : "");
        else                sb_printf(out, "(%a)", d);
    } else {
        float f = (float)d;
        if (isnan(f))       sb_printf(out, "NAN");
        else if (isinf(f))  sb_printf(out, "(%sINFINITY)", f < 0 ? "-" : "");
        else                sb_printf(out, "(%af)", f);
    }
}

void rv_emit_expr(rvctx *c, const kfe_expr *e);

const char *rv_op_str(kfe_op op)
{
    switch (op) {
    case OP_ADD: return "+";   case OP_SUB: return "-";
    case OP_MUL: return "*";   case OP_DIV: return "/";   case OP_MOD: return "%";
    case OP_EQ:  return "==";  case OP_NE:  return "!=";
    case OP_LT:  return "<";   case OP_LE:  return "<=";
    case OP_GT:  return ">";   case OP_GE:  return ">=";
    case OP_LAND: return "&&"; case OP_LOR: return "||";
    case OP_BAND: return "&";  case OP_BOR: return "|";   case OP_BXOR: return "^";
    case OP_SHL: return "<<";  case OP_SHR: return ">>";
    case OP_ASSIGN:   return "=";   case OP_ADD_ASG: return "+=";
    case OP_SUB_ASG:  return "-=";  case OP_MUL_ASG: return "*=";
    case OP_DIV_ASG:  return "/=";  case OP_MOD_ASG: return "%=";
    case OP_BAND_ASG: return "&=";  case OP_BOR_ASG: return "|=";
    case OP_BXOR_ASG: return "^=";  case OP_SHL_ASG: return "<<=";
    case OP_SHR_ASG:  return ">>=";
    default: return NULL;
    }
}

char rv_swiz_field(char ch)
{
    if (ch == 'x' || ch == 'r' || ch == 0) return 'x';
    if (ch == 'y' || ch == 'g' || ch == 1) return 'y';
    if (ch == 'z' || ch == 'b' || ch == 2) return 'z';
    return 'w';
}

static void emit_cvar_comp(rvctx *c, int cvar, char comp)
{
    int idx = (comp == 'x' || comp == 0) ? 0 : (comp == 'y' || comp == 1) ? 1 : 2;
    switch (cvar) {
    case KFE_CVAR_THREAD_IDX:
        if (c->spmd_mode) {
            if (c->spmd_uses_yz)
                sb_printf(c->out, "%s", idx == 0 ? "_tx" : idx == 1 ? "_ty" : "_tz");
            else
                sb_printf(c->out, "%s", idx == 0 ? "_t" : "0u");
        } else {
            sb_printf(c->out, "%s", idx == 0 ? "_tx" : idx == 1 ? "_ty" : "_tz");
        }
        break;
    case KFE_CVAR_BLOCK_IDX:
        sb_printf(c->out, "%s", idx == 0 ? "_bx" : idx == 1 ? "_by" : "_bz");
        break;
    case KFE_CVAR_BLOCK_DIM:
        sb_printf(c->out, "%s", idx == 0 ? "_bdimx" : idx == 1 ? "_bdimy" : "_bdimz");
        break;
    case KFE_CVAR_GRID_DIM:
        sb_printf(c->out, "_dim->grid[%d]", idx);
        break;
    default:
        sb_fail(c->out, "unknown CUDA builtin variable %d", cvar);
        break;
    }
}

const sm_hoist_ent *rv_sm_find_hoist(const sm_state *sm, int cid, const kfe_expr *e)
{
    int i;
    if (!sm) return NULL;
    for (i = 0; i < sm->nhoist; i++)
        if (sm->hoist[i].cid == cid && sm->hoist[i].expr == e)
            return &sm->hoist[i];
    return NULL;
}

static void emit_builtin_call(rvctx *c, const kfe_expr *e)
{
    int id = e->builtin_id;
    int i;
    switch (id) {
    case BI_SQRT:
        sb_printf(c->out, "kfe_sqrtf((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_RSQRT:
        sb_printf(c->out, "kfe_rsqrtf((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_FABS:
        sb_printf(c->out, "__builtin_fabsf((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_FMAX:
        sb_printf(c->out, "kfe_fmaxf((float)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (float)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_FMIN:
        sb_printf(c->out, "kfe_fminf((float)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (float)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_FMA:
    case BI_MAD:
        sb_printf(c->out, "__builtin_fmaf((float)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (float)("); rv_emit_expr(c, e->args[1]);
        sb_printf(c->out, "), (float)("); rv_emit_expr(c, e->args[2]); sb_printf(c->out, "))");
        return;
    case BI_EXP:
        sb_printf(c->out, "%s((float)(", rv_strict_fp32() ? "_rt->expf_fn" : "kfe_fast_expf");
        rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_EXP2:
        sb_printf(c->out, "%s((float)(", rv_strict_fp32() ? "_rt->exp2f_fn" : "kfe_fast_exp2f");
        rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_EXP10:
        sb_printf(c->out, "_rt->powf_fn(10.0f, (float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_LOG:
        sb_printf(c->out, "%s((float)(", rv_strict_fp32() ? "_rt->logf_fn" : "kfe_fast_logf");
        rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_LOG2:
        sb_printf(c->out, "%s((float)(", rv_strict_fp32() ? "_rt->log2f_fn" : "kfe_fast_log2f");
        rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_LOG10:
        sb_printf(c->out, "_rt->log10f_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_SIN:
        sb_printf(c->out, "%s((float)(", rv_strict_fp32() ? "_rt->sinf_fn" : "kfe_fast_sinf");
        rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_COS:
        sb_printf(c->out, "%s((float)(", rv_strict_fp32() ? "_rt->cosf_fn" : "kfe_fast_cosf");
        rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_TAN:
        sb_printf(c->out, "_rt->tanf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_ASIN:
        sb_printf(c->out, "_rt->asinf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_ACOS:
        sb_printf(c->out, "_rt->acosf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_ATAN:
        sb_printf(c->out, "_rt->atanf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_ATAN2:
        sb_printf(c->out, "_rt->atan2f_fn((float)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (float)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_SINH:
        sb_printf(c->out, "_rt->sinhf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_COSH:
        sb_printf(c->out, "_rt->coshf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_TANH:
        sb_printf(c->out, "%s((float)(", rv_strict_fp32() ? "_rt->tanhf_fn" : "kfe_fast_tanhf");
        rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_POW:
    case BI_POWR:
    case BI_POWN:
        sb_printf(c->out, "%s((float)(", rv_strict_fp32() ? "_rt->powf_fn" : "kfe_fast_powf");
        rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (float)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_FLOOR:
        sb_printf(c->out, "_rt->floorf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_CEIL:
        sb_printf(c->out, "_rt->ceilf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_ROUND:
        sb_printf(c->out, "_rt->roundf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_TRUNC:
        sb_printf(c->out, "_rt->truncf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_RINT:
        sb_printf(c->out, "_rt->rintf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_CBRT:
        sb_printf(c->out, "_rt->cbrtf_fn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_HYPOT:
        sb_printf(c->out, "_rt->hypotf_fn((float)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (float)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_COPYSIGN:
        sb_printf(c->out, "__builtin_copysignf((float)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (float)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_FDIV:
        sb_printf(c->out, "((float)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ") / (float)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_FRCP:
        sb_printf(c->out, "(1.0f / (float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_F2I_RN:
        sb_printf(c->out, "kfe_f2i_rn((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_BYTE_PERM:
        sb_printf(c->out, "kfe_byte_perm((uint32_t)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (uint32_t)("); rv_emit_expr(c, e->args[1]);
        sb_printf(c->out, "), (uint32_t)("); rv_emit_expr(c, e->args[2]); sb_printf(c->out, "))");
        return;
    case BI_DP4A: {
        int a_u = (e->args[0]->type.base == KFE_UINT || e->args[0]->type.base == KFE_UCHAR);
        int b_u = (e->args[1]->type.base == KFE_UINT || e->args[1]->type.base == KFE_UCHAR);
        int a_v4 = (e->args[0]->type.vec == 4);
        int b_v4 = (e->args[1]->type.vec == 4);
        const char *fn_nm = (a_u && b_u) ? "kfe_dp4a_uu" :
                            (!a_u && b_u) ? "kfe_dp4a_su" :
                            (a_u && !b_u) ? "kfe_dp4a_us" : "kfe_dp4a_ss";
        sb_printf(c->out, "%s(", fn_nm);
        if (a_v4) {
            sb_printf(c->out, "%s(", a_u ? "kfe_pack_uc4" : "kfe_pack_c4");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, ")");
        } else {
            sb_printf(c->out, "(uint32_t)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ")");
        }
        sb_printf(c->out, ", ");
        if (b_v4) {
            sb_printf(c->out, "%s(", b_u ? "kfe_pack_uc4" : "kfe_pack_c4");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, ")");
        } else {
            sb_printf(c->out, "(uint32_t)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, ")");
        }
        sb_printf(c->out, ", (%s)(", (a_u && b_u) ? "uint32_t" : "int32_t");
        rv_emit_expr(c, e->args[2]);
        sb_printf(c->out, "))");
        return;
    }
    case BI_H2F:
        sb_printf(c->out, "kfe_h2f((uint16_t)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_F2H:
        sb_printf(c->out, "kfe_f2h((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_USHORT_AS_HALF:
    case BI_HALF_AS_USHORT:
        sb_printf(c->out, "((uint16_t)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_ABS:
        sb_printf(c->out, "((("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ") < 0) ? -(");
        rv_emit_expr(c, e->args[0]); sb_printf(c->out, ") : ("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_MIN:
        sb_printf(c->out, "((("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ") < (");
        rv_emit_expr(c, e->args[1]); sb_printf(c->out, ")) ? ("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ") : ("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_MAX:
        sb_printf(c->out, "((("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ") > (");
        rv_emit_expr(c, e->args[1]); sb_printf(c->out, ")) ? ("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ") : ("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_CLZ:
        sb_printf(c->out, "((uint32_t)(("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ") ? __builtin_clz((uint32_t)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ")) : 32))");
        return;
    case BI_POPCOUNT:
        sb_printf(c->out, "((uint32_t)__builtin_popcount((uint32_t)(");
        rv_emit_expr(c, e->args[0]); sb_printf(c->out, ")))");
        return;
    case BI_MAKE_VEC: {
        char ty[80];
        if (rv_emit_type_c(c, &e->type, ty, sizeof(ty)) != 0) return;
        sb_printf(c->out, "((%s){", ty);
        for (i = 0; i < e->nargs; i++) {
            if (i > 0) sb_printf(c->out, ", ");
            rv_emit_expr(c, e->args[i]);
        }
        sb_printf(c->out, "})");
        return;
    }
    case BI_CONVERT: {
        char ty[80];
        if (rv_emit_type_c(c, &e->type, ty, sizeof(ty)) != 0) return;
        sb_printf(c->out, "((%s)(", ty);
        rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "))");
        return;
    }
    case BI_AS: {
        char dst_ty[80], src_ty[80];
        if (rv_emit_type_c(c, &e->type, dst_ty, sizeof(dst_ty)) != 0) return;
        if (rv_emit_type_c(c, &e->args[0]->type, src_ty, sizeof(src_ty)) != 0) return;
        sb_printf(c->out, "({ %s _as_s = (", src_ty);
        rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "); %s _as_d; __builtin_memcpy(&_as_d, &_as_s, sizeof(_as_d)); _as_d; })",
                  dst_ty);
        return;
    }
    case BI_ATOMIC_ADD:
        if (e->nargs >= 2 && e->type.base == KFE_FLOAT) {
            sb_printf(c->out, "kfe_atomic_add_f32((float *)(");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (float)(");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "))");
        } else if (e->nargs >= 2 && e->type.base == KFE_DOUBLE) {
            sb_printf(c->out, "kfe_atomic_add_f64((double *)(");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (double)(");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "))");
        } else if (e->nargs >= 2) {
            sb_printf(c->out, "__atomic_fetch_add((");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "), __ATOMIC_RELAXED)");
        }
        return;
    case BI_ATOMIC_SUB:
        if (e->nargs >= 2) {
            sb_printf(c->out, "__atomic_fetch_sub((");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "), __ATOMIC_RELAXED)");
        }
        return;
    case BI_ATOMIC_EXCH:
        if (e->nargs >= 2 && e->type.base == KFE_FLOAT) {
            sb_printf(c->out, "kfe_atomic_exch_f32((float *)(");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (float)(");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "))");
        } else if (e->nargs >= 2) {
            sb_printf(c->out, "__atomic_exchange_n((");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "), __ATOMIC_RELAXED)");
        }
        return;
    case BI_ATOMIC_MIN:
        if (e->nargs >= 2) {
            sb_printf(c->out, "__atomic_fetch_min((");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "), __ATOMIC_RELAXED)");
        }
        return;
    case BI_ATOMIC_MAX:
        if (e->nargs >= 2) {
            sb_printf(c->out, "__atomic_fetch_max((");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "), __ATOMIC_RELAXED)");
        }
        return;
    case BI_ATOMIC_AND:
        if (e->nargs >= 2) {
            sb_printf(c->out, "__atomic_fetch_and((");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "), __ATOMIC_RELAXED)");
        }
        return;
    case BI_ATOMIC_OR:
        if (e->nargs >= 2) {
            sb_printf(c->out, "__atomic_fetch_or((");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "), __ATOMIC_RELAXED)");
        }
        return;
    case BI_ATOMIC_XOR:
        if (e->nargs >= 2) {
            sb_printf(c->out, "__atomic_fetch_xor((");
            rv_emit_expr(c, e->args[0]);
            sb_printf(c->out, "), (");
            rv_emit_expr(c, e->args[1]);
            sb_printf(c->out, "), __ATOMIC_RELAXED)");
        }
        return;
    case BI_ATOMIC_CAS:
        if (e->nargs >= 3) {
            if (e->type.base == KFE_ULONG || e->type.base == KFE_LONG || e->type.base == KFE_SIZE_T) {
                sb_printf(c->out, "kfe_atomic_cas_u64((uint64_t *)(");
                rv_emit_expr(c, e->args[0]);
                sb_printf(c->out, "), (uint64_t)("); rv_emit_expr(c, e->args[1]);
                sb_printf(c->out, "), (uint64_t)("); rv_emit_expr(c, e->args[2]);
                sb_printf(c->out, "))");
            } else if (e->type.base == KFE_INT) {
                sb_printf(c->out, "kfe_atomic_cas_i32((int32_t *)(");
                rv_emit_expr(c, e->args[0]);
                sb_printf(c->out, "), (int32_t)("); rv_emit_expr(c, e->args[1]);
                sb_printf(c->out, "), (int32_t)("); rv_emit_expr(c, e->args[2]);
                sb_printf(c->out, "))");
            } else {
                sb_printf(c->out, "kfe_atomic_cas_u32((uint32_t *)(");
                rv_emit_expr(c, e->args[0]);
                sb_printf(c->out, "), (uint32_t)("); rv_emit_expr(c, e->args[1]);
                sb_printf(c->out, "), (uint32_t)("); rv_emit_expr(c, e->args[2]);
                sb_printf(c->out, "))");
            }
        }
        return;
    case BI_ACTIVEMASK:
        if (c->sm && !c->spmd_mode) {
            sb_printf(c->out, "_wmask");
        } else if (c->spmd_mode) {
            sb_printf(c->out, "((((_t & ~31u) + 32u) <= _nt) ? 0xffffffffu : ((1u << (_nt - (_t & ~31u))) - 1u))");
        } else {
            sb_printf(c->out, "({ uint32_t _am_nt = _bdimx * _bdimy * _bdimz; "
                              "uint32_t _am_wb = (((_tz * _bdimy + _ty) * _bdimx + _tx) & ~31u); "
                              "(_am_wb + 32u <= _am_nt) ? 0xffffffffu : ((1u << (_am_nt - _am_wb)) - 1u); })");
        }
        return;
    case BI_FLOAT_AS_INT:
        sb_printf(c->out, "kfe_float_as_int((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_INT_AS_FLOAT:
        sb_printf(c->out, "kfe_int_as_float((int32_t)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_FLOAT_AS_UINT:
        sb_printf(c->out, "kfe_float_as_uint((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_UINT_AS_FLOAT:
        sb_printf(c->out, "kfe_uint_as_float((uint32_t)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_BREV:
        sb_printf(c->out, "kfe_brev32((uint32_t)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_FFS:
        sb_printf(c->out, "__builtin_ffs((int32_t)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_POPCLL:
        sb_printf(c->out, "__builtin_popcountll((unsigned long long)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_CLZLL:
        sb_printf(c->out, "(("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ") ? __builtin_clzll((unsigned long long)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ")) : 64)");
        return;
    case BI_HADD:
        sb_printf(c->out, "kfe_hadd((uint16_t)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (uint16_t)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_HSUB:
        sb_printf(c->out, "kfe_hsub((uint16_t)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (uint16_t)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_HMUL:
        sb_printf(c->out, "kfe_hmul((uint16_t)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (uint16_t)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_HFMA:
        sb_printf(c->out, "kfe_hfma((uint16_t)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (uint16_t)("); rv_emit_expr(c, e->args[1]);
        sb_printf(c->out, "), (uint16_t)("); rv_emit_expr(c, e->args[2]); sb_printf(c->out, "))");
        return;
    case BI_HALVES2HALF2:
        sb_printf(c->out, "kfe_halves2half2((uint16_t)("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, "), (uint16_t)("); rv_emit_expr(c, e->args[1]); sb_printf(c->out, "))");
        return;
    case BI_LOW2FLOAT:
        sb_printf(c->out, "kfe_low2float("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ")");
        return;
    case BI_HIGH2FLOAT:
        sb_printf(c->out, "kfe_high2float("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ")");
        return;
    case BI_LOW2HALF:
        sb_printf(c->out, "(("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ").x)");
        return;
    case BI_HIGH2HALF:
        sb_printf(c->out, "(("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ").y)");
        return;
    case BI_FLOAT22HALF2:
        sb_printf(c->out, "kfe_float22half2("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ")");
        return;
    case BI_FLOAT2HALF2:
        sb_printf(c->out, "kfe_float2half2((float)("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, "))");
        return;
    case BI_HALF22FLOAT2:
        sb_printf(c->out, "kfe_half22float2("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ")");
        return;
    case BI_HADD2:
        sb_printf(c->out, "kfe_hadd2("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ", "); rv_emit_expr(c, e->args[1]); sb_printf(c->out, ")");
        return;
    case BI_HSUB2:
        sb_printf(c->out, "kfe_hsub2("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ", "); rv_emit_expr(c, e->args[1]); sb_printf(c->out, ")");
        return;
    case BI_HMUL2:
        sb_printf(c->out, "kfe_hmul2("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ", "); rv_emit_expr(c, e->args[1]); sb_printf(c->out, ")");
        return;
    case BI_HFMA2:
        sb_printf(c->out, "kfe_hfma2("); rv_emit_expr(c, e->args[0]);
        sb_printf(c->out, ", "); rv_emit_expr(c, e->args[1]);
        sb_printf(c->out, ", "); rv_emit_expr(c, e->args[2]); sb_printf(c->out, ")");
        return;
    case BI_HNEG2:
        sb_printf(c->out, "kfe_hneg2("); rv_emit_expr(c, e->args[0]); sb_printf(c->out, ")");
        return;
    default:
        sb_fail(c->out, "unsupported builtin id %d (%s)", id, e->name ? e->name : "?");
        return;
    }
}

void rv_emit_expr(rvctx *c, const kfe_expr *e)
{
    int i;
    if (!e || c->out->failed) return;
    switch (e->kind) {
    case E_CONST_INT:
        if (e->type.base == KFE_ULONG || e->type.base == KFE_SIZE_T)
            sb_printf(c->out, "%lluULL", (unsigned long long)e->li);
        else if (e->type.base == KFE_LONG || e->type.base == KFE_PTRDIFF_T)
            sb_printf(c->out, "%lldLL", (long long)e->li);
        else if (e->type.base == KFE_UINT)
            sb_printf(c->out, "%uU", (unsigned int)(uint32_t)e->li);
        else if (e->li == (-2147483647LL - 1LL))
            sb_printf(c->out, "(-2147483647-1)");
        else
            sb_printf(c->out, "%lld", (long long)e->li);
        break;
    case E_CONST_FLOAT:
        rv_emit_float_lit(c->out, e->ld, e->type.base == KFE_DOUBLE);
        break;
    case E_VAR:
        if (e->cuda_builtin != KFE_CVAR_NONE) {
            sb_printf(c->out, "((kfe_uint3){");
            emit_cvar_comp(c, e->cuda_builtin, 'x'); sb_printf(c->out, ", ");
            emit_cvar_comp(c, e->cuda_builtin, 'y'); sb_printf(c->out, ", ");
            emit_cvar_comp(c, e->cuda_builtin, 'z'); sb_printf(c->out, ", 0})");
        } else if (e->is_global) {
            if (e->gindex >= 0 && e->gindex < c->prog->nglobals &&
                c->prog->globals[e->gindex].is_extern_shared) {
                char ty[80];
                kfe_type et = c->prog->globals[e->gindex].type;
                et.pointer = 0;
                if (rv_emit_type_c(c, &et, ty, sizeof(ty)) != 0) return;
                sb_printf(c->out, "((%s *)_dyn_smem)", ty);
            } else {
                sb_printf(c->out, "kfe_g_%d", e->gindex);
            }
        } else if (c->spmd_mode && c->sm) {
            const sm_scope *sc = &c->sm->scopes[c->sm->cur_cid];
            if (e->sym >= 0 && e->sym < KFE_MAX_SYMS && sc->sym_is_shared[e->sym]) {
                if (sc->sym_sh_id[e->sym] < 0) {
                    char ty[80];
                    kfe_type et = sc->fn->syms[e->sym].type;
                    et.pointer = 0;
                    if (rv_emit_type_c(c, &et, ty, sizeof(ty)) != 0) return;
                    sb_printf(c->out, "((%s *)_dyn_smem)", ty);
                } else {
                    sb_printf(c->out, "(_sh->sh%d)", sc->sym_sh_id[e->sym]);
                }
            } else if (c->spmd_grp_g_sym >= 0 && e->sym == c->spmd_grp_g_sym)
                sb_printf(c->out, "_g");
            else if (c->spmd_grp_d_sym >= 0 && e->sym == c->spmd_grp_d_sym)
                sb_printf(c->out, "_d");
            else if (c->spmd_local && e->sym >= 0 && e->sym < KFE_MAX_SYMS && c->spmd_local[e->sym])
                sb_printf(c->out, "l_s%d", e->sym);
            else if (e->sym >= 0 && e->sym < KFE_MAX_SYMS && sc->sym_wave_local[e->sym])
                sb_printf(c->out, "l_s%d", e->sym);
            else if (e->sym >= 0 && e->sym < KFE_MAX_SYMS && sc->sym_virtual[e->sym]) {
                uint8_t vk = sc->sym_virtual[e->sym];
                if (vk == 1) sb_printf(c->out, "((int32_t)_t)");
                else if (vk == 2) sb_printf(c->out, "((int32_t)(_t & 31u))");
                else if (vk == 3) sb_printf(c->out, "((int32_t)(_t >> 5))");
                else if (vk == 4) sb_printf(c->out, "%s", c->spmd_m0_ret ? "((int32_t)(_t % _bdimx))" : "((int32_t)_tx)");
                else if (vk == 5) sb_printf(c->out, "%s", c->spmd_m0_ret ? "((int32_t)((_t / _bdimx) % _bdimy))" : "((int32_t)_ty)");
                else if (vk == 6) sb_printf(c->out, "%s", c->spmd_m0_ret ? "((int32_t)(_t / (_bdimx * _bdimy)))" : "((int32_t)_tz)");
                else {
                    sb_printf(c->out, "(");
                    rv_emit_expr(c, sc->sym_vexpr[e->sym]);
                    sb_printf(c->out, ")");
                }
            } else if (e->sym >= 0 && e->sym < KFE_MAX_SYMS && !sc->sym_varying[e->sym])
                sb_printf(c->out, "u_c%d_s%d", c->sm->cur_cid, e->sym);
            else
                sb_printf(c->out, "(_soa_c%d_s%d[_t])", c->sm->cur_cid, e->sym);
        } else if (c->sm) {
            const sm_scope *sc = &c->sm->scopes[c->sm->cur_cid];
            if (e->sym >= 0 && e->sym < KFE_MAX_SYMS && sc->sym_is_shared[e->sym]) {
                if (sc->sym_sh_id[e->sym] < 0) {
                    char ty[80];
                    kfe_type et = sc->fn->syms[e->sym].type;
                    et.pointer = 0;
                    if (rv_emit_type_c(c, &et, ty, sizeof(ty)) != 0) return;
                    sb_printf(c->out, "((%s *)_dyn_smem)", ty);
                } else {
                    sb_printf(c->out, "(_sh->sh%d)", sc->sym_sh_id[e->sym]);
                }
            } else
                sb_printf(c->out, "(_f->c%d_s%d)", c->sm->cur_cid, e->sym);
        } else if (c->env && c->env->bind == RV_BIND_UJ) {
            if (c->env->uj_shared && e->sym >= 0 && e->sym < KFE_MAX_SYMS && c->env->uj_shared[e->sym])
                sb_printf(c->out, "us_s%d", e->sym);
            else
                sb_printf(c->out, "ur%d_s%d", c->env->uj_lane, e->sym);
        } else {
            if (c->env && c->env->m0_acc_sym_p1 > 0 && e->sym == c->env->m0_acc_sym_p1 - 1)
                sb_printf(c->out, "_acc_buf[_d]");
            else
                sb_printf(c->out, "s%d", e->sym);
        }
        break;
    case E_ASSIGN:
        sb_printf(c->out, "(");
        rv_emit_expr(c, e->a);
        sb_printf(c->out, " %s ", rv_op_str(e->op));
        rv_emit_expr(c, e->b);
        sb_printf(c->out, ")");
        break;
    case E_BINOP:
        sb_printf(c->out, "(");
        rv_emit_expr(c, e->a);
        sb_printf(c->out, " %s ", rv_op_str(e->op));
        rv_emit_expr(c, e->b);
        sb_printf(c->out, ")");
        break;
    case E_UNOP:
        switch (e->op) {
        case OP_NEG:     sb_printf(c->out, "(-("); rv_emit_expr(c, e->a); sb_printf(c->out, "))"); break;
        case OP_LNOT:    sb_printf(c->out, "(!("); rv_emit_expr(c, e->a); sb_printf(c->out, "))"); break;
        case OP_BNOT:    sb_printf(c->out, "(~("); rv_emit_expr(c, e->a); sb_printf(c->out, "))"); break;
        case OP_DEREF:   sb_printf(c->out, "(*("); rv_emit_expr(c, e->a); sb_printf(c->out, "))"); break;
        case OP_ADDR:    sb_printf(c->out, "(&("); rv_emit_expr(c, e->a); sb_printf(c->out, "))"); break;
        case OP_PRE_INC: sb_printf(c->out, "(++("); rv_emit_expr(c, e->a); sb_printf(c->out, "))"); break;
        case OP_PRE_DEC: sb_printf(c->out, "(--("); rv_emit_expr(c, e->a); sb_printf(c->out, "))"); break;
        default: sb_fail(c->out, "unsupported unary op %d", (int)e->op); break;
        }
        break;
    case E_POSTOP:
        sb_printf(c->out, "((");
        rv_emit_expr(c, e->a);
        sb_printf(c->out, ")%s)", e->op == OP_POST_INC ? "++" : "--");
        break;
    case E_INDEX:
        if (c->spmd_mode && c->sm && e->a && e->a->kind == E_VAR &&
            !e->a->is_global && e->a->cuda_builtin == KFE_CVAR_NONE) {
            const sm_scope *sc = &c->sm->scopes[c->sm->cur_cid];
            if (e->a->sym >= 0 && e->a->sym < KFE_MAX_SYMS && sc->sym_soa_arr[e->a->sym]) {
                sb_printf(c->out, "(_soa_c%d_s%d[", c->sm->cur_cid, e->a->sym);
                rv_emit_expr(c, e->b);
                sb_printf(c->out, "][_t])");
                break;
            }
        }
        sb_printf(c->out, "((");
        rv_emit_expr(c, e->a);
        sb_printf(c->out, ")[");
        rv_emit_expr(c, e->b);
        sb_printf(c->out, "])");
        break;
    case E_FIELD:
        sb_printf(c->out, "((");
        rv_emit_expr(c, e->a);
        sb_printf(c->out, ").f%d)", e->field_index);
        break;
    case E_SWIZZLE:
        if (e->a && e->a->kind == E_VAR && e->a->cuda_builtin != KFE_CVAR_NONE && e->nswiz == 1) {
            emit_cvar_comp(c, e->a->cuda_builtin, rv_swiz_field(e->swizzle[0]));
        } else if (e->nswiz == 1) {
            sb_printf(c->out, "((");
            rv_emit_expr(c, e->a);
            sb_printf(c->out, ").%c)", rv_swiz_field(e->swizzle[0]));
        } else {
            char ty[80];
            if (rv_emit_type_c(c, &e->type, ty, sizeof(ty)) != 0) return;
            sb_printf(c->out, "((%s){", ty);
            for (i = 0; i < e->nswiz; i++) {
                if (i > 0) sb_printf(c->out, ", ");
                sb_printf(c->out, "(");
                rv_emit_expr(c, e->a);
                sb_printf(c->out, ").%c", rv_swiz_field(e->swizzle[i]));
            }
            sb_printf(c->out, "})");
        }
        break;
    case E_CAST: {
        char ty[80];
        if (rv_emit_type_c(c, &e->type, ty, sizeof(ty)) != 0) return;
        sb_printf(c->out, "((%s)(", ty);
        rv_emit_expr(c, e->a);
        sb_printf(c->out, "))");
        break;
    }
    case E_TERNARY:
        sb_printf(c->out, "((");
        rv_emit_expr(c, e->a);
        sb_printf(c->out, ") ? (");
        rv_emit_expr(c, e->b);
        sb_printf(c->out, ") : (");
        rv_emit_expr(c, e->c);
        sb_printf(c->out, "))");
        break;
    case E_COMPOUND: {
        char ty[80];
        if (rv_emit_type_c(c, &e->type, ty, sizeof(ty)) != 0) return;
        /* kfe_parse parses `(const float4 *)(expr)` as E_COMPOUND with pointer=1 */
        if (e->type.pointer && e->ninit == 1) {
            sb_printf(c->out, "((%s)(", ty);
            rv_emit_expr(c, e->init[0]);
            sb_printf(c->out, "))");
            break;
        }
        sb_printf(c->out, "((%s){", ty);
        for (i = 0; i < e->ninit; i++) {
            if (i > 0) sb_printf(c->out, ", ");
            rv_emit_expr(c, e->init[i]);
        }
        if (e->ninit == 0) sb_printf(c->out, "0");
        sb_printf(c->out, "})");
        break;
    }
    case E_CALL:
        if (c->sm) {
            const sm_hoist_ent *he = rv_sm_find_hoist(c->sm, c->sm->cur_cid, e);
            if (he) {
                if (he->is_call) {
                    if (he->type.base == KFE_VOID && !he->type.pointer)
                        sb_printf(c->out, "((void)0)");
                    else if (c->spmd_mode) {
                        if (!c->sm->scopes[he->target_id].ret_varying)
                            sb_printf(c->out, "u_c%d_ret", he->target_id);
                        else
                            sb_printf(c->out, "(_soa_c%d_ret[_t])", he->target_id);
                    } else
                        sb_printf(c->out, "(_f->c%d_ret)", he->target_id);
                } else {
                    if (c->spmd_mode)
                        sb_printf(c->out, "(_soa_t%d[_t])", he->target_id);
                    else
                        sb_printf(c->out, "(_f->t%d)", he->target_id);
                }
                break;
            }
        }
        if (e->is_builtin) {
            emit_builtin_call(c, e);
        } else if (e->callee) {
            int fi = rv_find_func_idx(c->prog, e->callee);
            if (fi < 0) {
                sb_fail(c->out, "unresolved callee '%s'", e->name ? e->name : "?");
                return;
            }
            sb_printf(c->out, "kfe_fn_%d(", fi);
            for (i = 0; i < e->nargs; i++) {
                if (i > 0) sb_printf(c->out, ", ");
                rv_emit_expr(c, e->args[i]);
            }
            if (e->nargs > 0) sb_printf(c->out, ", ");
            if (c->spmd_mode) {
                if (!c->spmd_wave_open) {
                    if (c->spmd_in_warp)
                        sb_printf(c->out, "_dim, _bx, _by, _bz, _t0, 0u, 0u, _rt)");
                    else
                        sb_printf(c->out, "_dim, _bx, _by, _bz, 0u, 0u, 0u, _rt)");
                } else if (c->spmd_uses_yz)
                    sb_printf(c->out, "_dim, _bx, _by, _bz, _tx, _ty, _tz, _rt)");
                else
                    sb_printf(c->out, "_dim, _bx, _by, _bz, _t, 0u, 0u, _rt)");
            } else
                sb_printf(c->out, "_dim, _bx, _by, _bz, _tx, _ty, _tz, _rt)");
        } else {
            sb_fail(c->out, "unknown call '%s'", e->name ? e->name : "?");
        }
        break;
    }
}

/* ---- M0 barrier-free statement emission ---------------------------------- */
int rv_is_decl_block(const kfe_stmt *st)
{
    int i;
    if (!st || st->kind != S_BLOCK || st->nbody == 0) return 0;
    for (i = 0; i < st->nbody; i++)
        if (!st->body[i] || st->body[i]->kind != S_DECL) return 0;
    return 1;
}

int rv_expr_has_user_call(const kfe_expr *e)
{
    int i;
    if (!e) return 0;
    if (e->kind == E_CALL && !e->is_builtin && e->callee) return 1;
    if (rv_expr_has_user_call(e->a) || rv_expr_has_user_call(e->b) || rv_expr_has_user_call(e->c)) return 1;
    for (i = 0; i < e->nargs; i++) if (rv_expr_has_user_call(e->args[i])) return 1;
    for (i = 0; i < e->ninit; i++) if (rv_expr_has_user_call(e->init[i])) return 1;
    return 0;
}

int rv_stmt_has_user_call(const kfe_stmt *st)
{
    int i;
    if (!st) return 0;
    if (rv_expr_has_user_call(st->expr) || rv_expr_has_user_call(st->init) ||
        rv_expr_has_user_call(st->cond) || rv_expr_has_user_call(st->scond) ||
        rv_expr_has_user_call(st->sinc)) return 1;
    if (rv_stmt_has_user_call(st->thenb) || rv_stmt_has_user_call(st->elseb) ||
        rv_stmt_has_user_call(st->sinit) || rv_stmt_has_user_call(st->sbody)) return 1;
    for (i = 0; i < st->nbody; i++)
        if (rv_stmt_has_user_call(st->body[i])) return 1;
    return 0;
}

int rv_stmt_has_for_loop(const kfe_stmt *st)
{
    int i;
    if (!st) return 0;
    if (st->kind == S_FOR || st->kind == S_WHILE || st->kind == S_DOWHILE) return 1;
    if (rv_stmt_has_for_loop(st->thenb) || rv_stmt_has_for_loop(st->elseb)) return 1;
    for (i = 0; i < st->nbody; i++)
        if (rv_stmt_has_for_loop(st->body[i])) return 1;
    return 0;
}

void rv_emit_stmt(rvctx *c, const kfe_stmt *st, int ind);

int rv_is_bare_return(const kfe_stmt *st)
{
    if (!st) return 0;
    if (st->kind == S_RETURN) return 1;
    if (st->kind == S_BLOCK && st->nbody == 1 && st->body[0] &&
        st->body[0]->kind == S_RETURN) return 1;
    return 0;
}

void rv_emit_stmt_list(rvctx *c, kfe_stmt *const *stmts, int start, int n, int ind)
{
    int i;
    for (i = start; i < n; i++) {
        const kfe_stmt *s = stmts[i];
        /* Structured early-return elimination for M0 kernels:
         * `if (cond) return; rest...` -> `if (!(cond)) { rest... }`
         * avoids `goto _kfe_next_thread` CFG exits that block RVV vectorization. */
        if (c->in_kernel && !c->sm && s && s->kind == S_IF &&
            !s->elseb && rv_is_bare_return(s->thenb) && i + 1 < n) {
            sb_indent(c->out, ind);
            sb_printf(c->out, "if (!(");
            rv_emit_expr(c, s->cond);
            sb_printf(c->out, ")) {\n");
            rv_emit_stmt_list(c, stmts, i + 1, n, ind + 1);
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
            return;
        }
        rv_emit_stmt(c, s, ind);
    }
}

void rv_emit_stmt(rvctx *c, const kfe_stmt *st, int ind)
{
    int i;
    if (!st || c->out->failed) return;
    switch (st->kind) {
    case S_BLOCK:
        if (rv_is_decl_block(st)) {
            for (i = 0; i < st->nbody; i++)
                rv_emit_stmt(c, st->body[i], ind);
        } else {
            sb_indent(c->out, ind);
            sb_printf(c->out, "{\n");
            rv_emit_stmt_list(c, st->body, 0, st->nbody, ind + 1);
            sb_indent(c->out, ind);
            sb_printf(c->out, "}\n");
        }
        break;
    case S_DECL: {
        char ty[80];
        if (rv_emit_type_c(c, &st->type, ty, sizeof(ty)) != 0) return;
        sb_indent(c->out, ind);
        if (st->is_array) {
            sb_printf(c->out, "%s s%d[%d]", ty, st->sym, st->array_len);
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
            sb_printf(c->out, "%s s%d", ty, st->sym);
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
        break;
    }
    case S_EXPR:
        sb_indent(c->out, ind);
        if (st->expr) rv_emit_expr(c, st->expr);
        sb_printf(c->out, ";\n");
        break;
    case S_IF:
        sb_indent(c->out, ind);
        sb_printf(c->out, "if (");
        rv_emit_expr(c, st->cond);
        sb_printf(c->out, ")\n");
        if (st->thenb && st->thenb->kind == S_BLOCK)
            rv_emit_stmt(c, st->thenb, ind);
        else
            rv_emit_stmt(c, st->thenb, ind + 1);
        if (st->elseb) {
            sb_indent(c->out, ind);
            sb_printf(c->out, "else\n");
            if (st->elseb->kind == S_BLOCK)
                rv_emit_stmt(c, st->elseb, ind);
            else
                rv_emit_stmt(c, st->elseb, ind + 1);
        }
        break;
    case S_WHILE:
        sb_indent(c->out, ind);
        sb_printf(c->out, "while (");
        rv_emit_expr(c, st->cond);
        sb_printf(c->out, ")\n");
        rv_emit_stmt(c, st->thenb, st->thenb && st->thenb->kind == S_BLOCK ? ind : ind + 1);
        break;
    case S_DOWHILE:
        sb_indent(c->out, ind);
        sb_printf(c->out, "do\n");
        rv_emit_stmt(c, st->thenb, st->thenb && st->thenb->kind == S_BLOCK ? ind : ind + 1);
        sb_indent(c->out, ind);
        sb_printf(c->out, "while (");
        rv_emit_expr(c, st->cond);
        sb_printf(c->out, ");\n");
        break;
    case S_FOR:
        sb_indent(c->out, ind);
        sb_printf(c->out, "{\n");
        if (st->sinit) rv_emit_stmt(c, st->sinit, ind + 1);
        if (!c->in_kernel && rv_stmt_has_for_loop(st->sbody)) {
            sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(disable)\n#endif\n");
        } else if (!c->in_kernel && st->scond && st->scond->kind == E_BINOP && st->scond->op == OP_LT &&
                   st->scond->b && st->scond->b->kind == E_CONST_INT &&
                   (st->scond->b->li == 16 || st->scond->b->li == 32)) {
            sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(assume_safety) unroll(disable)\n#endif\n");
        } else {
            sb_printf(c->out, "#if defined(__clang__)\n#pragma clang loop vectorize(enable)\n#endif\n");
        }
        sb_indent(c->out, ind + 1);
        sb_printf(c->out, "for (; ");
        if (st->scond) rv_emit_expr(c, st->scond);
        sb_printf(c->out, "; ");
        if (st->sinc) rv_emit_expr(c, st->sinc);
        sb_printf(c->out, ")\n");
        rv_emit_stmt(c, st->sbody, st->sbody && st->sbody->kind == S_BLOCK ? ind + 1 : ind + 2);
        sb_indent(c->out, ind);
        sb_printf(c->out, "}\n");
        break;
    case S_RETURN:
        sb_indent(c->out, ind);
        if (c->in_kernel) {
            c->used_ret_lbl = 1;
            sb_printf(c->out, "goto _kfe_next_thread;\n");
        } else if (st->expr) {
            sb_printf(c->out, "return ");
            rv_emit_expr(c, st->expr);
            sb_printf(c->out, ";\n");
        } else {
            sb_printf(c->out, "return;\n");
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
        sb_indent(c->out, ind);
        sb_printf(c->out, "switch (");
        rv_emit_expr(c, st->cond);
        sb_printf(c->out, ")\n");
        rv_emit_stmt(c, st->thenb, ind);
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


/* ---- structs, globals, device helpers ------------------------------------ */
int rv_emit_structs(kfe_program *prog, sbuf *out)
{
    rvctx c = { prog, NULL, out, 0, 0, NULL };
    int i, f;
    for (i = 0; i < prog->nstructs; i++) {
        kfe_struct *st = prog->structs[i];
        sb_printf(out, "typedef %s {\n", st->is_union ? "union" : "struct");
        for (f = 0; f < st->nfields; f++) {
            char ty[80];
            if (rv_emit_type_c(&c, &st->fields[f].type, ty, sizeof(ty)) != 0)
                return -1;
            sb_printf(out, "    %s f%d;\n", ty, f);
        }
        sb_printf(out, "} kfe_st_%d;\n\n", i);
    }
    return 0;
}

static void emit_global_elem(sbuf *out, const kfe_type *t, const uint8_t *raw)
{
    if (t->vec > 1 || t->base == KFE_STRUCT) {
        if (!raw) {
            sb_printf(out, "{0}");
        } else if (t->vec > 1 && t->base == KFE_FLOAT) {
            int j;
            sb_printf(out, "{");
            for (j = 0; j < t->vec; j++) {
                float v; memcpy(&v, raw + j * 4, 4);
                if (j > 0) sb_printf(out, ", ");
                rv_emit_float_lit(out, (double)v, 0);
            }
            sb_printf(out, "}");
        } else {
            sb_printf(out, "{0}");
        }
        return;
    }
    if (!raw) {
        sb_printf(out, "0");
    } else if (t->base == KFE_FLOAT) {
        float v; memcpy(&v, raw, 4);
        rv_emit_float_lit(out, (double)v, 0);
    } else if (t->base == KFE_DOUBLE) {
        double v; memcpy(&v, raw, 8);
        rv_emit_float_lit(out, v, 1);
    } else if (t->base == KFE_UCHAR) {
        sb_printf(out, "%uU", (unsigned)raw[0]);
    } else if (t->base == KFE_CHAR) {
        sb_printf(out, "%d", (int)(int8_t)raw[0]);
    } else if (t->base == KFE_USHORT || t->base == KFE_HALF) {
        uint16_t v; memcpy(&v, raw, 2);
        sb_printf(out, "%uU", (unsigned)v);
    } else if (t->base == KFE_SHORT) {
        int16_t v; memcpy(&v, raw, 2);
        sb_printf(out, "%d", (int)v);
    } else if (t->base == KFE_UINT) {
        uint32_t v; memcpy(&v, raw, 4);
        sb_printf(out, "%uU", v);
    } else if (t->base == KFE_INT) {
        int32_t v; memcpy(&v, raw, 4);
        sb_printf(out, "%d", v);
    } else if (t->base == KFE_ULONG) {
        uint64_t v; memcpy(&v, raw, 8);
        sb_printf(out, "%lluULL", (unsigned long long)v);
    } else if (t->base == KFE_LONG) {
        int64_t v; memcpy(&v, raw, 8);
        sb_printf(out, "%lldLL", (long long)v);
    } else {
        sb_printf(out, "0");
    }
}

int rv_emit_globals(kfe_program *prog, sbuf *out)
{
    rvctx c = { prog, NULL, out, 0, 0, NULL };
    int i;
    for (i = 0; i < prog->nglobals; i++) {
        const kfe_global *g = &prog->globals[i];
        char ty[80];
        int elem_sz = kfe_type_size(&g->type);
        int count;
        if (g->is_extern_shared) continue;
        if (elem_sz <= 0) elem_sz = 1;
        if (rv_emit_type_c(&c, &g->type, ty, sizeof(ty)) != 0) return -1;
        count = g->size / elem_sz;
        if (g->is_array || count > 1) {
            const uint8_t *raw = (const uint8_t *)g->data;
            int k;
            sb_printf(out, "static const %s kfe_g_%d[%d] = {", ty, i, count);
            for (k = 0; k < count; k++) {
                if (k > 0) sb_printf(out, ",");
                if ((k & 15) == 0) sb_printf(out, "\n    ");
                emit_global_elem(out, &g->type, raw ? raw + k * elem_sz : NULL);
            }
            sb_printf(out, "\n};\n\n");
        } else {
            const uint8_t *raw = (const uint8_t *)g->data;
            sb_printf(out, "static const %s kfe_g_%d = ", ty, i);
            emit_global_elem(out, &g->type, raw);
            sb_printf(out, ";\n\n");
        }
    }
    return 0;
}

void rv_emit_device_helpers(kfe_program *prog, sbuf *out)
{
    int i, p;
    for (i = 0; i < prog->nfuncs; i++) {
        kfe_function *fn = prog->funcs[i];
        char rty[80];
        rvctx c = { prog, fn, out, 0, 0, NULL };
        if (fn->is_kernel || !fn->body || rv_func_needs_sm(prog, fn)) continue;
        if (rv_emit_type_c(&c, &fn->ret, rty, sizeof(rty)) != 0) continue;
        sb_printf(out, "static inline %s kfe_fn_%d(", rty, i);
        for (p = 0; p < fn->nparams; p++) {
            char pty[80];
            if (rv_emit_type_c(&c, &fn->syms[p].type, pty, sizeof(pty)) != 0) break;
            if (p > 0) sb_printf(out, ", ");
            sb_printf(out, "%s s%d", pty, p);
        }
        if (fn->nparams > 0) sb_printf(out, ", ");
        sb_printf(out, "const kuda_rv_dim_t *_dim, uint32_t _bx, uint32_t _by, "
                       "uint32_t _bz, uint32_t _tx, uint32_t _ty, uint32_t _tz, "
                       "const kuda_rv_rt_t *_rt);\n");
    }
    sb_printf(out, "\n");
    for (i = 0; i < prog->nfuncs; i++) {
        kfe_function *fn = prog->funcs[i];
        char rty[80];
        sbuf tmp;
        rvctx c;
        if (fn->is_kernel || !fn->body || rv_func_needs_sm(prog, fn)) continue;
        memset(&tmp, 0, sizeof(tmp));
        memset(&c, 0, sizeof(c));
        c.prog = prog; c.fn = fn; c.out = &tmp;
        if (rv_emit_type_c(&c, &fn->ret, rty, sizeof(rty)) != 0) { free(tmp.buf); continue; }
        sb_printf(&tmp, "static inline %s kfe_fn_%d(", rty, i);
        for (p = 0; p < fn->nparams; p++) {
            char pty[80];
            if (rv_emit_type_c(&c, &fn->syms[p].type, pty, sizeof(pty)) != 0) break;
            if (p > 0) sb_printf(&tmp, ", ");
            sb_printf(&tmp, "%s s%d", pty, p);
        }
        if (fn->nparams > 0) sb_printf(&tmp, ", ");
        sb_printf(&tmp, "const kuda_rv_dim_t *_dim, uint32_t _bx, uint32_t _by, "
                        "uint32_t _bz, uint32_t _tx, uint32_t _ty, uint32_t _tz, "
                        "const kuda_rv_rt_t *_rt)\n");
        sb_printf(&tmp, "{\n");
        sb_printf(&tmp, "    const uint32_t _bdimx = _dim->block[0], "
                        "_bdimy = _dim->block[1], _bdimz = _dim->block[2];\n");
        sb_printf(&tmp, "    (void)_dim; (void)_bx; (void)_by; (void)_bz; "
                        "(void)_tx; (void)_ty; (void)_tz; (void)_bdimx; "
                        "(void)_bdimy; (void)_bdimz; (void)_rt;\n");
        rv_emit_stmt(&c, fn->body, 1);
        sb_printf(&tmp, "}\n\n");
        if (!tmp.failed && tmp.buf)
            sb_printf(out, "%s", tmp.buf);
        free(tmp.buf);
    }
}


void rv_emit_expr_env(rvctx *c, const rv_emit_env *env, const kfe_expr *e)
{
    const rv_emit_env *prev = c->env;
    c->env = env;
    rv_emit_expr(c, e);
    c->env = prev;
}

void rv_emit_stmt_env(rvctx *c, const rv_emit_env *env, const kfe_stmt *st, int ind)
{
    const rv_emit_env *prev = c->env;
    c->env = env;
    rv_emit_stmt(c, st, ind);
    c->env = prev;
}

void rv_sb_printf(sbuf *s, const char *fmt, ...)
{
    va_list ap;
    int need;
    if (s->failed) return;
    va_start(ap, fmt);
    need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { sb_fail(s, "format error"); return; }
    if (s->len + (size_t)need + 1 > s->cap) {
        size_t nc = s->cap ? s->cap : 4096;
        char *np;
        while (nc < s->len + (size_t)need + 1) nc *= 2;
        np = (char *)realloc(s->buf, nc);
        if (!np) { sb_fail(s, "out of memory"); return; }
        s->buf = np;
        s->cap = nc;
    }
    va_start(ap, fmt);
    vsnprintf(s->buf + s->len, s->cap - s->len, fmt, ap);
    va_end(ap);
    s->len += (size_t)need;
}

void rv_sb_indent(sbuf *s, int ind)
{
    sb_indent(s, ind);
}
