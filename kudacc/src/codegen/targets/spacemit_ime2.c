/*
 * spacemit_ime2.c - Pure Layer-3 SpacemiT K3 A100 IME2 target lowering &
 *                   RISC-V target registry.
 *
 * Strictly adheres to the Layer 1 <-> Layer 3 boundary:
 *   - NEVER traverses raw kfe_stmt AST nodes.
 *   - NEVER mutates rvctx symbol-binding state.
 *   - Describes only SpacemiT IME2 tile geometry (512B / 576B / 640B),
 *     32-row strip partitioning, runtime hw_caps gating (RVK_CAP_IME2),
 *     and calls to static inline microkernels in kudacc_spacemit_ime2.h.
 *
 * SPDX-License-Identifier: MIT
 */
#include "../rv_c_internal.h"
#include "../rv_target.h"

#include <stdio.h>
#include <string.h>

/* Runtime IME2 capability predicate using explicit v5 kuda_rv_rt_t.hw_caps
 * (keeping kuda_rv_dim_t.vlenb as a pure byte count). */
#define IME2_RT_CAP_EXPR \
    "(_rt && _rt->version >= 5u && (_rt->hw_caps & 8ULL))"

static rv_qdot_tile_layout spacemit_ime2_tile_layout(const rv_qdot_desc *qd)
{
    rv_qdot_tile_layout L;
    memset(&L, 0, sizeof(L));
    L.group_elems     = (qd->mode == RV_QDOT_I4) ? 32u : 16u;
    L.pack_i4_split16 = 1;
    if (qd->loop_kind == RV_QDOT_LOOP_FLAT) {
        /* 512B pure-int8 tile: 32 rows x 16B weights, no FP16 header */
        L.tile_bytes    = 512u;
        L.scale_off     = 0u;
        L.bias_off      = 0u;
        L.weight_off    = 0u;
        L.emit_fp16_hdr = 0;
    } else if (qd->has_bias) {
        /* 640B tile: [64B FP16 scale | 64B FP16 bias | 512B weights] */
        L.tile_bytes    = 640u;
        L.scale_off     = 0u;
        L.bias_off      = 64u;
        L.weight_off    = 128u;
        L.emit_fp16_hdr = 1;
    } else {
        /* 576B tile: [64B FP16 scale | 512B weights] */
        L.tile_bytes    = 576u;
        L.scale_off     = 0u;
        L.bias_off      = 0u;
        L.weight_off    = 64u;
        L.emit_fp16_hdr = 1;
    }
    return L;
}

/* ---- Layer 3 Hook 0: Eligibility check ----------------------------------- */

static int spacemit_ime2_can_lower(const rv_qdot_desc *qd, int strict_fp32,
                                   const char **reject_why)
{
    if (!qd) {
        if (reject_why) *reject_why = "no qdot descriptor";
        return 0;
    }
    if (strict_fp32) {
        if (reject_why) *reject_why = "--strict-fp32 disables IME2";
        return 0;
    }
    if (!qd->all_keys_const) {
        if (reject_why) *reject_why = "non-const weight pointer (tile cache unsafe)";
        return 0;
    }
    if (qd->mode != RV_QDOT_I4 && qd->mode != RV_QDOT_I8 &&
        qd->mode != RV_QDOT_DP4A_I8) {
        if (reject_why) *reject_why = "unsupported qdot mode";
        return 0;
    }
    return 1;
}

/* ---- Layer 3 Hook 1: Emit 32-row strip extractor helper ------------------ */

static int spacemit_ime2_emit_helpers(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd)
{
    char hname[160];
    rv_qdot_tile_layout L = spacemit_ime2_tile_layout(qd);
    snprintf(hname, sizeof(hname), "__kuda_rv_extract_%s", e->fn->name);
    return rv_qdot_emit_strip_extractor(e, qd, hname, &L);
}

/* ---- Layer 3 Hook 2: Emit 32-row aligned work partition ------------------ */

static void spacemit_ime2_emit_row_partition(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd)
{
    (void)qd;
    if (e->row_map == UJ_MAP_ONE_THR_ROW) {
        rv_sb_printf(e->c->out,
            "    uint64_t _launched = (uint64_t)_gx * (uint64_t)_bdimx;\n"
            "    int32_t _eff = (_launched < (uint64_t)(uint32_t)_lim) ? (int32_t)_launched : _lim;\n"
            "    int32_t _i0, _i1;\n"
            "    if (" IME2_RT_CAP_EXPR " && (uint32_t)(_eff / 32) >= _gx) {\n"
            "        int32_t _nfull = _eff / 32;\n"
            "        int32_t _s0 = (int32_t)(((uint64_t)(uint32_t)_nfull * _bx) / _gx);\n"
            "        int32_t _s1 = (int32_t)(((uint64_t)(uint32_t)_nfull * (_bx + 1u)) / _gx);\n"
            "        _i0 = _s0 * 32;\n"
            "        _i1 = (_bx + 1u == _gx) ? _eff : (_s1 * 32);\n"
            "    } else {\n"
            "        uint64_t _r0_u = (uint64_t)_bx * (uint64_t)_bdimx;\n"
            "        uint64_t _r1_u = (uint64_t)(_bx + 1u) * (uint64_t)_bdimx;\n"
            "        _i0 = (_r0_u < (uint64_t)(uint32_t)_eff) ? (int32_t)_r0_u : _eff;\n"
            "        _i1 = (_r1_u < (uint64_t)(uint32_t)_eff) ? (int32_t)_r1_u : _eff;\n"
            "    }\n");
    } else if (e->row_map == UJ_MAP_ONE_WARP_ROW) {
        rv_sb_printf(e->c->out,
            "    uint64_t _launched = ((uint64_t)_gx * (uint64_t)_bdimx + 31u) >> 5;\n"
            "    int32_t _eff = (_launched < (uint64_t)(uint32_t)_lim) ? (int32_t)_launched : _lim;\n"
            "    int32_t _i0, _i1;\n"
            "    if (" IME2_RT_CAP_EXPR " && (uint32_t)(_eff / 32) >= _gx) {\n"
            "        int32_t _nfull = _eff / 32;\n"
            "        int32_t _s0 = (int32_t)(((uint64_t)(uint32_t)_nfull * _bx) / _gx);\n"
            "        int32_t _s1 = (int32_t)(((uint64_t)(uint32_t)_nfull * (_bx + 1u)) / _gx);\n"
            "        _i0 = _s0 * 32;\n"
            "        _i1 = (_bx + 1u == _gx) ? _eff : (_s1 * 32);\n"
            "    } else {\n"
            "        uint64_t _w0_u = ((uint64_t)_bx * (uint64_t)_bdimx + 31u) >> 5;\n"
            "        uint64_t _w1_u = ((uint64_t)(_bx + 1u) * (uint64_t)_bdimx + 31u) >> 5;\n"
            "        _i0 = (_w0_u < (uint64_t)(uint32_t)_eff) ? (int32_t)_w0_u : _eff;\n"
            "        _i1 = (_w1_u < (uint64_t)(uint32_t)_eff) ? (int32_t)_w1_u : _eff;\n"
            "    }\n");
    } else {
        rv_sb_printf(e->c->out,
            "    int32_t _i0, _i1;\n"
            "    if (" IME2_RT_CAP_EXPR " && (uint32_t)(_lim / 32) >= _gx) {\n"
            "        int32_t _nfull = _lim / 32;\n"
            "        int32_t _s0 = (int32_t)(((uint64_t)(uint32_t)_nfull * _bx) / _gx);\n"
            "        int32_t _s1 = (int32_t)(((uint64_t)(uint32_t)_nfull * (_bx + 1u)) / _gx);\n"
            "        _i0 = _s0 * 32;\n"
            "        _i1 = (_bx + 1u == _gx) ? _lim : (_s1 * 32);\n"
            "    } else {\n"
            "        _i0 = (int32_t)(((uint64_t)(uint32_t)_lim * _bx) / _gx);\n"
            "        _i1 = (int32_t)(((uint64_t)(uint32_t)_lim * (_bx + 1u)) / _gx);\n"
            "    }\n");
    }
}

/* ---- Layer 3 Hook 3: Emit runtime-gated IME2 microkernel fast path ------- */

static void spacemit_ime2_emit_fastpath(rv_qdot_emit_ctx *e, const rv_qdot_desc *qd)
{
    sbuf *kbuf = e->c->out;
    rv_qdot_tile_layout L = spacemit_ime2_tile_layout(qd);
    int biv = e->pl->main_for->sinit->sym;
    int max_tiles = (qd->mode == RV_QDOT_I4) ? 512 : 1024;

    rv_sb_printf(kbuf,
        "#if defined(__riscv_vector) && defined(__riscv_zfh)\n"
        "        if (" IME2_RT_CAP_EXPR " && (_r + 32 <= _i1) && ((_r & 31) == 0) &&\n"
        "            _rt->get_tile_fn) {\n"
        "            int32_t _nb = (int32_t)(");
    rv_qdot_emit_b_lim(e);
    rv_sb_printf(kbuf,
        ");\n"
        "            if (_nb > 0) {\n"
        "                const void *_tkeys[%d];\n"
        "                size_t _tspans[%d];\n"
        "                int32_t _k_ok = 1;\n",
        qd->nkeys, qd->nkeys);

    rv_qdot_emit_epilogue_alias_guards(e, 4);
    rv_qdot_emit_key_spans(e, qd, 4);
    rv_qdot_emit_x_probe(e, qd, L.group_elems, 4);

    rv_sb_printf(kbuf,
        "                if (_tot_t > 0 && _tot_t <= %d) {\n"
        "                    uint64_t _ttag = (uint64_t)(uintptr_t)&__kuda_rv_extract_%s;\n",
        max_tiles, e->fn->name);
    rv_qdot_emit_scalar_tag_mix(e, 5);

    rv_sb_printf(kbuf,
        "                    const uint8_t *_tbase = (const uint8_t *)_rt->get_tile_fn(\n"
        "                        _rt->rt_ctx, _tkeys, _tspans, %du,\n"
        "                        _lim, _tot_t, %uu, _ttag,\n"
        "                        &__kuda_rv_extract_%s, _params, _r, _i1);\n"
        "                    if (_tbase) {\n",
        (unsigned)qd->nkeys, L.tile_bytes, e->fn->name);

    if (qd->mode == RV_QDOT_DP4A_I8 && qd->loop_kind == RV_QDOT_LOOP_FLAT) {
        rv_sb_printf(kbuf,
            "                        for (; _r + 32 <= _i1; _r += 32) {\n"
            "                            int32_t _i32_buf[32] __attribute__((aligned(64)));\n"
            "                            kfe_spacemit_ime2_i8_q8x_i32_strip(_tbase, (const int8_t *)_xbase, _i32_buf, _r, _tot_t);\n"
            "                            for (int32_t _ej = 0; _ej < 32; _ej++) {\n"
            "                                int32_t s%d = _r + _ej; int32_t s%d = _i32_buf[_ej]; (void)s%d; (void)s%d;\n",
            e->i_sym, e->epilogue_acc_sym, e->i_sym, e->epilogue_acc_sym);
        if (e->epilogue_expr) {
            rv_sb_printf(kbuf, "                                s%d[_r + _ej] = (", e->out_sym);
            rv_qdot_emit_epilogue_rhs(e);
            rv_sb_printf(kbuf, ");\n");
        } else {
            rv_sb_printf(kbuf, "                                s%d[_r + _ej] = (float)s%d;\n",
                         e->out_sym, e->epilogue_acc_sym);
        }
        rv_sb_printf(kbuf, "                            }\n                        }\n");
    } else {
        if (e->epilogue_expr)
            rv_sb_printf(kbuf, "                        int32_t _r_ime0 = _r;\n");
        if (qd->mode == RV_QDOT_DP4A_I8) {
            rv_sb_printf(kbuf,
                "                        float _xd[1024] __attribute__((aligned(64)));\n"
                "                        for (int32_t us_s%d = 0; us_s%d < _nb; us_s%d++) {\n"
                "                            float _xsb = ",
                biv, biv, biv);
            rv_qdot_emit_x_scale(e, qd);
            rv_sb_printf(kbuf,
                ";\n"
                "                            for (int32_t _gi = 0; _gi < _g_blk; _gi++) _xd[us_s%d * _g_blk + _gi] = _xsb;\n"
                "                        }\n"
                "                        kfe_spacemit_ime2_i8_q8x(_tbase, (const int8_t *)_xbase, _xd, s%d, &_r, _i1, _tot_t);\n",
                biv, e->out_sym);
        } else {
            const char *mk = (qd->mode == RV_QDOT_I4)
                ? (qd->has_bias ? "kfe_spacemit_ime2_i4_bias" : "kfe_spacemit_ime2_i4_nobias")
                : (qd->has_bias ? "kfe_spacemit_ime2_i8_bias" : "kfe_spacemit_ime2_i8_nobias");
            rv_sb_printf(kbuf,
                "                        %s(_tbase, _xbase, s%d, &_r, _i1, _tot_t);\n",
                mk, e->out_sym);
        }
        if (e->epilogue_expr) {
            rv_sb_printf(kbuf,
                "                        for (int32_t _ei = _r_ime0; _ei < _r; _ei++) {\n"
                "                            int32_t s%d = _ei; float s%d = s%d[_ei]; (void)s%d; (void)s%d;\n"
                "                            s%d[_ei] = (",
                e->i_sym, e->epilogue_acc_sym, e->out_sym, e->i_sym, e->epilogue_acc_sym, e->out_sym);
            rv_qdot_emit_epilogue_rhs(e);
            rv_sb_printf(kbuf, ");\n                        }\n");
        }
    }

    rv_sb_printf(kbuf,
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "#endif\n");
}

/* ---- RISC-V Target Registry ---------------------------------------------- */

static const rv_target_desc g_rv_targets[] = {
    {
        /* RV_TARGET_GENERIC_RV64GCV: 100% portable standard RV64GCV */
        RV_TARGET_GENERIC_RV64GCV,
        "riscv64",
        "rv64gcv_zfh_zvfh_zba_zbb_zbs_zicond",
        0,     /* has_zicbop */
        0,     /* prefetch_dist_f32 */
        0u,    /* wide_vlenb (0 = single VLA path) */
        NULL,  /* uj_wide_lmul */
        NULL,  /* uj_wide_qmul */
        0,     /* uj_wide_uf */
        "m2",  /* uj_vla_lmul */
        "mf2", /* uj_vla_qmul */
        "m4",  /* uj_vla_m4_lmul */
        "m1",  /* uj_vla_m4_qmul */
        4,     /* uj_vla_uf */
        "m2",  /* warp_dot_lmul */
        4,     /* warp_dot_unroll */
        "m2",  /* argmax_lmul */
        64u,   /* cacheline_bytes */
        32,    /* rowchunk_width */
        0,     /* has_matrix_isa */
        { NULL, NULL, NULL, NULL }, /* qdot */
        { NULL, NULL, NULL },       /* qgemm (reserved for Prefill M>1) */
        { NULL, NULL }              /* attn  (reserved for FP16 Attention) */
    },
    {
        /* RV_TARGET_SPACEMIT_K3: SpacemiT K3 A100 (VLEN=1024 + Zvfh + Zicbop + IME2) */
        RV_TARGET_SPACEMIT_K3,
        "spacemit.k3",
        "rv64gcv_zfh_zvfh_zba_zbb_zbs_zicbop_zicond",
        1,     /* has_zicbop */
        256,   /* prefetch_dist_f32 */
        128u,  /* wide_vlenb (VLEN=1024 = 128B) */
        "m1",  /* uj_wide_lmul */
        "mf4", /* uj_wide_qmul */
        8,     /* uj_wide_uf */
        "m2",  /* uj_vla_lmul */
        "mf2", /* uj_vla_qmul */
        "m4",  /* uj_vla_m4_lmul */
        "m1",  /* uj_vla_m4_qmul */
        4,     /* uj_vla_uf */
        "m2",  /* warp_dot_lmul */
        4,     /* warp_dot_unroll */
        "m4",  /* argmax_lmul */
        64u,   /* cacheline_bytes */
        64,    /* rowchunk_width */
        1,     /* has_matrix_isa */
        {
            spacemit_ime2_can_lower,
            spacemit_ime2_emit_helpers,
            spacemit_ime2_emit_row_partition,
            spacemit_ime2_emit_fastpath
        },
        { NULL, NULL, NULL }, /* qgemm (future Prefill M=4/8 IME2 tile-reuse hook) */
        { NULL, NULL }        /* attn  (future FP16/Zvfh Attention hook) */
    }
};

const rv_target_desc *rv_target_get(rv_target_id id)
{
    if (id == RV_TARGET_SPACEMIT_K3)
        return &g_rv_targets[1];
    return &g_rv_targets[0];
}

const rv_target_desc *rv_target_by_name(const char *name)
{
    if (name && (!strcmp(name, "spacemit.k3") || !strcmp(name, "k3")))
        return &g_rv_targets[1];
    return &g_rv_targets[0];
}
