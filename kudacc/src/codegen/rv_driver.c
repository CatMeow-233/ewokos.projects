/*
 * rv_driver.c - kudacc RISC-V codegen driver, pass pipeline & trace logger.
 *
 * Orchestrates:
 *   1. Single-pass AST Symbol Facts analysis (rv_analyze_func)
 *   2. Interprocedural feature scan (rv_scan_stmt)
 *   3. Priority pass dispatch:
 *        - Barrier/Shuffle/Shared kernels:
 *            warp_row_dot -> grid_unroll_jam -> block_argmax_red -> SPMD -> M1_SM
 *        - Barrier-free kernels:
 *            grid_unroll_jam -> SPMD (M3 + M4 f4) -> M0 (with m0_rowchunk)
 *   4. Structured per-kernel pass trace (--trace-passes / KUDACC_TRACE=1)
 *
 * SPDX-License-Identifier: MIT
 */
#include "rv_c_internal.h"
#include "../rvmeta_contract.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_rv_strict_fp32 = 0;
static int g_rv_trace = 0;
static int g_rv_trace_env_checked = 0;
static const rv_target_desc *g_rv_target = NULL;

const rv_target_desc *rv_cur_target(void)
{
    if (!g_rv_target)
        g_rv_target = rv_target_get(RV_TARGET_GENERIC_RV64GCV);
    return g_rv_target;
}

int rv_strict_fp32(void)
{
    return g_rv_strict_fp32;
}

int rv_trace_enabled(void)
{
    if (!g_rv_trace_env_checked) {
        const char *env = getenv("KUDACC_TRACE");
        if (env && env[0] && strcmp(env, "0") != 0)
            g_rv_trace = 1;
        g_rv_trace_env_checked = 1;
    }
    return g_rv_trace;
}

void kudacc_rv_set_target(const char *target_name)
{
    g_rv_target = rv_target_by_name(target_name);
}

const char *kudacc_rv_default_march(void)
{
    return rv_cur_target()->default_march;
}

void kudacc_rv_set_strict_fp32(int enable)
{
    g_rv_strict_fp32 = enable ? 1 : 0;
}

void kudacc_rv_set_trace(int enable)
{
    g_rv_trace = enable ? 1 : 0;
    g_rv_trace_env_checked = 1;
}

/* ---- Structured pass trace formatting ------------------------------------ */

void rv_trace_reject(rv_trace_buf *tb, const char *pass, const char *fmt, ...)
{
    va_list ap;
    char msg[160];
    int w;
    if (!tb || !rv_trace_enabled()) return;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    if (tb->len + 4 >= sizeof(tb->rejects)) return;
    w = snprintf(tb->rejects + tb->len, sizeof(tb->rejects) - tb->len,
                 "%s%s rejected (%s)", tb->len ? ", " : "", pass, msg);
    if (w > 0) {
        size_t nw = (size_t)w;
        if (tb->len + nw >= sizeof(tb->rejects))
            tb->len = sizeof(tb->rejects) - 1;
        else
            tb->len += nw;
    }
}

void rv_trace_commit(const char *kname, const rv_trace_buf *tb, const char *matched_fmt, ...)
{
    va_list ap;
    char mbuf[256];
    if (!rv_trace_enabled()) return;
    va_start(ap, matched_fmt);
    vsnprintf(mbuf, sizeof(mbuf), matched_fmt, ap);
    va_end(ap);
    if (tb && tb->len > 0)
        fprintf(stderr, "[rv_c] %s: %s -> matched %s\n", kname, tb->rejects, mbuf);
    else
        fprintf(stderr, "[rv_c] %s: matched %s\n", kname, mbuf);
}

/* ---- Per-kernel pass dispatch pipeline ----------------------------------- */

static int emit_kernel(kfe_program *prog, kfe_function *fn, sbuf *out,
                       struct rvk_kernel_record *rec, char *why, size_t whysz)
{
    scan_res sr;
    rv_fn_facts facts;
    rv_trace_buf tb;
    sbuf kbuf;
    rvctx c;

    if (fn->nparams > (int)RVK_MAX_PARAMS) {
        snprintf(why, whysz, "too many parameters (%d > %u)", fn->nparams, RVK_MAX_PARAMS);
        return -1;
    }

    memset(&sr, 0, sizeof(sr));
    memset(&tb, 0, sizeof(tb));
    rv_scan_stmt(prog, fn->body, &sr);
    rv_analyze_func(fn, &facts);

    if (sr.has_barrier || sr.has_shuffle || sr.has_shared) {
        if (rv_try_emit_warp_row_dot(prog, fn, &facts, &sr, out, rec, &tb))
            return 0;
        if (rv_try_emit_grid_unroll_jam(prog, fn, &facts, &sr, out, rec, &tb))
            return 0;
        if (rv_try_emit_block_argmax_red(prog, fn, &facts, &sr, out, rec, &tb))
            return 0;
        return rv_emit_kernel_sm(prog, fn, &sr, out, rec, why, whysz, &tb);
    }

    if (rv_try_emit_grid_unroll_jam(prog, fn, &facts, &sr, out, rec, &tb))
        return 0;

    /* Try M3 SPMD grid-stride interchange (+ M4 float4 linearizer) for barrier-free kernels */
    {
        sm_state *m0sm = (sm_state *)calloc(1, sizeof(*m0sm));
        if (m0sm) {
            m0sm->nscopes = 1;
            m0sm->scopes[0].fn = fn;
            m0sm->scopes[0].cid = 0;
            if (rv_sm_collect_stmt(prog, m0sm, 0, fn->body, 0, why, whysz) == 0) {
                int r = rv_emit_kernel_spmd(prog, fn, &sr, m0sm, out, rec, why, whysz, &tb);
                free(m0sm);
                if (r == 0) return 0;
                if (r < 0)  return -1;
            } else {
                free(m0sm);
            }
        }
    }

    if (rv_init_kernel_record(fn, rec, (uint32_t)fn->local_mem_size,
            (!sr.has_atomic && rv_m0_stmt_pure_linear_1d(fn->body)) ? RVK_FLAG_LINEAR_1D : 0u,
            why, whysz) != 0)
        return -1;

    memset(&kbuf, 0, sizeof(kbuf));
    memset(&c, 0, sizeof(c));
    c.prog = prog; c.fn = fn; c.out = &kbuf; c.in_kernel = 1;

    rv_emit_entry_open(&kbuf, fn->name, 0);
    sb_printf(&kbuf,
        "    const uint32_t _bdimx = _dim->block[0];\n"
        "    const uint32_t _bdimy = _dim->block[1];\n"
        "    const uint32_t _bdimz = _dim->block[2];\n"
        "    (void)_pb; (void)_dim; (void)_bx; (void)_by; (void)_bz;\n"
        "    (void)_bdimx; (void)_bdimy; (void)_bdimz; (void)_smem; (void)_rt;\n");

    if (rv_emit_param_unpack(&c, fn, rec, "s", 0, 0, why, whysz) != 0) {
        free(kbuf.buf);
        return -1;
    }

    int hit_rc = rv_try_emit_m0_rowchunk(&c, fn, &facts, &sr, &tb);

    sb_printf(&kbuf,
        "    for (uint32_t _tz = 0; _tz < _bdimz; _tz++) {\n"
        "        for (uint32_t _ty = 0; _ty < _bdimy; _ty++) {\n"
        "#if defined(__clang__)\n"
        "#pragma clang loop vectorize(%s)\n"
        "#endif\n"
        "            for (uint32_t _tx = 0; _tx < _bdimx; _tx++) {\n",
        sr.has_atomic ? "enable" : "assume_safety");

    rv_emit_stmt(&c, fn->body, 4);

    if (c.used_ret_lbl)
        sb_printf(&kbuf, "                _kfe_next_thread:;\n");
    sb_printf(&kbuf,
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n\n");

    if (kbuf.failed) {
        snprintf(why, whysz, "%s", kbuf.err);
        free(kbuf.buf);
        return -1;
    }
    sb_printf(out, "%s", kbuf.buf);
    free(kbuf.buf);
    rv_trace_commit(fn->name, &tb, "%s (flags=0x%x)",
                    hit_rc ? "M0_ROWCHUNK" : "M0_LOOP",
                    (unsigned)(rec->flags & 0xFFFFu));
    return 0;
}

uint8_t *kudacc_rv_sidecar(kfe_program *prog, size_t *out_size,
                           char *errbuf, size_t errsz,
                           char *warnbuf, size_t warnsz)
{
    sbuf src;
    struct rvk_kernel_record *recs;
    uint32_t nrecs = 0;
    size_t warn_len = 0;
    int i;

    if (warnbuf && warnsz) warnbuf[0] = 0;
    memset(&src, 0, sizeof(src));
    recs = (struct rvk_kernel_record *)calloc(RVK_MAX_KERNELS, sizeof(*recs));
    if (!recs) {
        snprintf(errbuf, errsz, "out of memory");
        return NULL;
    }

    rv_emit_prologue(&src);
    if (rv_emit_structs(prog, &src) != 0 || rv_emit_globals(prog, &src) != 0) {
        snprintf(errbuf, errsz, "rv_c: %s", src.err);
        free(src.buf); free(recs);
        return NULL;
    }
    rv_emit_device_helpers(prog, &src);

    for (i = 0; i < prog->nfuncs; i++) {
        kfe_function *fn = prog->funcs[i];
        char why[256];
        if (!fn->is_kernel || !fn->body) continue;
        if (nrecs >= RVK_MAX_KERNELS) {
            snprintf(errbuf, errsz, "too many kernels (>%u)", RVK_MAX_KERNELS);
            free(src.buf); free(recs);
            return NULL;
        }
        why[0] = 0;
        if (emit_kernel(prog, fn, &src, &recs[nrecs], why, sizeof(why)) == 0) {
            nrecs++;
        } else if (warnbuf && warnsz > warn_len + 1) {
            int w = snprintf(warnbuf + warn_len, warnsz - warn_len,
                             "  rv_c: skipping kernel '%s': %s\n",
                             fn->name, why);
            if (w > 0) warn_len += (size_t)w < warnsz - warn_len ? (size_t)w : warnsz - warn_len - 1;
        }
    }

    if (src.failed) {
        snprintf(errbuf, errsz, "rv_c: %s", src.err);
        free(src.buf); free(recs);
        return NULL;
    }
    if (nrecs == 0) {
        snprintf(errbuf, errsz, "rv_c: no compilable kernels for RV64");
        free(src.buf); free(recs);
        return NULL;
    }

    {
        struct rvmeta_header hdr;
        uint32_t rec_bytes = nrecs * (uint32_t)sizeof(*recs);
        uint32_t c_off = (uint32_t)sizeof(hdr) + rec_bytes;
        uint32_t total = c_off + (uint32_t)src.len;
        uint8_t *buf = (uint8_t *)malloc(total);
        if (!buf) {
            snprintf(errbuf, errsz, "out of memory");
            free(src.buf); free(recs);
            return NULL;
        }
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic        = RVMETA_MAGIC;
        hdr.version      = RVMETA_VERSION;
        hdr.header_bytes = (uint32_t)sizeof(hdr);
        hdr.kernel_count = nrecs;
        hdr.c_offset     = c_off;
        hdr.c_bytes      = (uint32_t)src.len;
        hdr.total_bytes  = total;
        hdr.flags        = g_rv_strict_fp32 ? RVMETA_FLAG_STRICT_FP32 : 0u;
        memcpy(buf, &hdr, sizeof(hdr));
        memcpy(buf + sizeof(hdr), recs, rec_bytes);
        memcpy(buf + c_off, src.buf, src.len);
        /* Fail-closed producer gate: the RV sidecar must satisfy the same
         * contract discipline as the GPU kmeta waist (R01..R12) before the
         * driver writes it; kudacc-rv re-checks the received bytes. */
        {
            struct rvmeta_contract_report rep;
            if (rvmeta_contract_check(buf, total, &rep) != 0) {
                char det[256];
                rvmeta_contract_format(&rep, det, sizeof det);
                snprintf(errbuf, errsz, "rvmeta contract violation: %s", det);
                free(buf); free(src.buf); free(recs);
                return NULL;
            }
        }
        *out_size = total;
        free(src.buf);
        free(recs);
        return buf;
    }
}
