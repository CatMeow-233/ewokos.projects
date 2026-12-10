/*
 * test_ext.c - EXPERIMENTAL: sim test of the engine extension surface
 * (llm/experimental/include/llm_ext.h) against the stable engine.
 *
 * Binary = this file + llm_ext_unit.c (engine + accessors) + cli_unit.c
 * (synthetic GGUF writers, syn_models.h) + tok/gguf/kuda sim sources.  This
 * TU sees only llm.h, llm_ext.h, kuda.h and syn_models.h.
 *
 * Usage:  test_ext <ops.cubin | dir holding ops.cubin>
 * Writes temporary GGUF files (ext_<arch>_<f32|quant>[_ref].gguf) into the
 * CURRENT directory and deletes them: run it from a scratch directory.
 *
 * For every synthetic family (by architecture name, F32 and quantised), on
 * freshly loaded engines:
 *   (a) llm_ext_head describes the head (name, tied, rows/cols, type, arch,
 *       softcap);
 *   (b) head rows (llm_ext_head_rows_f32) x hidden state (llm_ext_hidden,
 *       read back from the device), accumulated in double, then the final
 *       softcap, equal the llm_step logits for every position of the context;
 *   (c) refusals: bad token / position / range / NULL / stale engine,
 *       LLM_Q4F active, architectures outside the allowlist (gemma4);
 *   (d) llm_ext_hidden calls do not disturb the KV bookkeeping: generations
 *       after them give the same ids as on a fresh engine without them;
 *   (e) after a greedy generation llm_step leaves the logits buffer untouched
 *       (sticky greedy state); after llm_ext_reset_decode_state it writes
 *       them again;
 *   (f) llm_ext_device handles are usable (alloc / memset / sync / read back
 *       / free) and the engine still works afterwards;
 *   (g) head types the synthetic writers do not produce (F16, BF16, Q8_0):
 *       the untied output.weight of an F32 model is re-encoded by hand and
 *       patched into the file (syn_patch_tensor); llm_ext_head reports the
 *       type and llm_ext_head_rows_f32 equals this file's own reference
 *       dequantisation of the same bytes exactly, for all rows and for a
 *       ragged sub-range.  A head with a malformed shape (dims not
 *       [n_embd, n_vocab]) and one of a type outside the list (Q5_0) are
 *       refused, and the engine still runs its trunk.  Only llm_ext_hidden
 *       (llm_step without logits) is used on these files: the stable engine
 *       does not compute logits for such heads.
 * Prints one line per check and "ext: N passed, M failed"; exit 1 on any
 * failure, 2 on a setup error.
 */
#include <llm.h>
#include <kuda.h>
#include <llm_ext.h>
#include "syn_models.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* GGUF tensor types used by the synthetic models (values of gguf.h, which
 * this TU does not include). */
enum { T_F32 = 0, T_F16 = 1, T_Q5_0 = 6, T_Q8_0 = 8, T_Q4_K = 12, T_Q6_K = 14, T_BF16 = 30 };

/* (b) per-logit tolerances, DESIGN 3.6(a): quantised heads 1e-3 absolute,
 * F32 heads tighter. */
#define TOL_F32 1e-4
#define TOL_QUANT 1e-3

#define CTX SYN_DEFAULT_CTX
#define N_PROMPT 3
#define N_GEN 4

static int n_pass, n_fail;
static const char *cubin;

static void check(int ok, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

static void check(int ok, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    printf("%s ", ok ? "PASS" : "FAIL");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    if (ok)
        n_pass++;
    else
        n_fail++;
}

static int tok_at(int p, int n_vocab)
{
    return (p * 37 + 11) % n_vocab;
}

static llm_engine *load(const char *path)
{
    llm_engine *e = llm_load(path, cubin, CTX);
    if (!e)
        printf("load failed: %s\n", path);
    return e;
}

/* Greedy then sampled generation from the same prompt; ids appended to out
 * (N_GEN each, the rest stays -1).  Returns 0 when both runs succeeded. */
static int gen_pair(llm_engine *e, int *out, int with_ext, int n_vocab)
{
    static const int prompt[N_PROMPT] = { 1, 7, 42 };
    for (int run = 0; run < 2; run++) {
        if (with_ext) {
            /* garbage KV at every position, as a training loop would leave */
            for (int p = 0; p < CTX; p++) {
                CUdeviceptr h = 0;
                if (llm_ext_hidden(e, tok_at(p + 5, n_vocab), p, &h) != 0)
                    return -1;
            }
        }
        llm_params pr;
        memset(&pr, 0, sizeof(pr));
        pr.max_tokens = N_GEN;
        pr.temperature = run == 0 ? 0.0f : 0.9f;
        pr.seed = 1234;
        int n = 0;
        pr.out_ids = out + run * N_GEN;
        pr.n_out_ids = &n;
        pr.out_ids_cap = N_GEN;
        llm_stats st;
        if (llm_generate_ids(e, prompt, N_PROMPT, &pr, &st) != 0)
            return -1;
        if (n != N_GEN)
            return -1;
    }
    return 0;
}

static void test_dense(int fi, int q)
{
    const char *arch = syn_arch(fi);
    const char *qs = q ? "quant" : "f32";
    char path[128], ref_path[128];
    snprintf(path, sizeof(path), "ext_%s_%s.gguf", arch, qs);
    snprintf(ref_path, sizeof(ref_path), "ext_%s_%s_ref.gguf", arch, qs);
    if (syn_write_model(fi, path, q, CTX) != 0) {
        check(0, "%s %s: write synthetic model", arch, qs);
        return;
    }
    llm_engine *e = load(path);
    if (!e) {
        check(0, "%s %s: load", arch, qs);
        remove(path);
        return;
    }
    const llm_cfg *c = llm_config(e);
    int nv = c->n_vocab, ne = c->n_embd, untied = syn_untied(fi);
    int ctx = llm_ctx(e);

    /* (a) head info */
    llm_ext_head_info hi;
    memset(&hi, 0, sizeof(hi));
    int rc = llm_ext_head(e, &hi);
    uint32_t want_type = !q ? T_F32 : untied ? T_Q4_K : T_Q6_K;
    float want_cap = (!strcmp(arch, "gemma") || !strcmp(arch, "gemma2")) ?
                     30.0f : 0.0f;
    int ok_a = rc == 0 && hi.name &&
               !strcmp(hi.name, untied ? "output.weight" : "token_embd.weight") &&
               hi.arch && !strcmp(hi.arch, arch) &&
               hi.tied == !untied && hi.rows == (uint64_t)nv &&
               hi.cols == (uint64_t)ne && hi.ggml_type == want_type &&
               hi.final_softcap == want_cap;
    check(ok_a, "%s %s (a) head: rc=%d name=%s tied=%d rows=%llu cols=%llu "
          "type=%u softcap=%g", arch, qs, rc, hi.name ? hi.name : "(null)",
          hi.tied, (unsigned long long)hi.rows, (unsigned long long)hi.cols,
          hi.ggml_type, hi.final_softcap);
    if (rc != 0) {
        llm_free(e);
        remove(path);
        return;
    }

    /* (b) head rows . hidden == llm_step logits, all positions in sequence */
    float *W = malloc((size_t)nv * ne * sizeof(float));
    float *Wp = malloc((size_t)nv * ne * sizeof(float));
    float *lg = malloc((size_t)nv * sizeof(float));
    float *lg0 = malloc((size_t)nv * sizeof(float));
    float *hv = malloc((size_t)ne * sizeof(float));
    float *hv0 = malloc((size_t)ne * sizeof(float));
    if (!W || !Wp || !lg || !lg0 || !hv || !hv0) {
        printf("out of memory\n");
        exit(2);
    }
    rc = llm_ext_head_rows_f32(e, 0, (uint64_t)nv, W);
    check(rc == 0, "%s %s (b) head rows [0,%d) read: rc=%d", arch, qs, nv, rc);
    /* the same rows read piecewise (odd offsets / lengths) are identical */
    int piece_ok = rc == 0;
    for (int r0 = 0; r0 < nv && piece_ok; ) {
        int n = 1 + (r0 * 7 + 3) % 61;
        if (r0 + n > nv)
            n = nv - r0;
        if (llm_ext_head_rows_f32(e, (uint64_t)r0, (uint64_t)n,
                                  Wp + (size_t)r0 * ne) != 0)
            piece_ok = 0;
        r0 += n;
    }
    piece_ok = piece_ok && !memcmp(W, Wp, (size_t)nv * ne * sizeof(float));
    check(piece_ok, "%s %s (b) head rows read piecewise == one read", arch, qs);

    double worst = 0;
    int argmax_ok = 1, steps_ok = 1;
    for (int p = 0; p < ctx && rc == 0; p++) {
        int tok = tok_at(p, nv);
        CUdeviceptr h = 0;
        if (llm_ext_hidden(e, tok, p, &h) != 0 || !h ||
            kuMemcpyDtoH(hv, h, (size_t)ne * sizeof(float)) != KUDA_SUCCESS) {
            steps_ok = 0;
            break;
        }
        /* same (tok, pos) again: the KV row is rewritten identically */
        if (llm_step(e, tok, p, lg) != 0) {
            steps_ok = 0;
            break;
        }
        if (p == 0) {
            memcpy(lg0, lg, (size_t)nv * sizeof(float));
            memcpy(hv0, hv, (size_t)ne * sizeof(float));
        }
        int am_ref = 0, am_step = 0;
        double zbest = -INFINITY;
        for (int v = 0; v < nv; v++) {
            double z = 0;
            const float *row = W + (size_t)v * ne;
            for (int j = 0; j < ne; j++)
                z += (double)row[j] * (double)hv[j];
            if (hi.final_softcap > 0)
                z = hi.final_softcap * tanh(z / hi.final_softcap);
            double d = fabs(z - (double)lg[v]);
            if (!(d <= worst))   /* also catches NaN */
                worst = isnan(d) ? INFINITY : d;
            if (z > zbest) {
                zbest = z;
                am_ref = v;
            }
            if (lg[v] > lg[am_step])
                am_step = v;
        }
        /* argmax must agree unless the top two are within the tolerance */
        if (am_ref != am_step) {
            double zs = 0;
            for (int j = 0; j < ne; j++)
                zs += (double)W[(size_t)am_step * ne + j] * (double)hv[j];
            if (hi.final_softcap > 0)
                zs = hi.final_softcap * tanh(zs / hi.final_softcap);
            if (zbest - zs > (q ? TOL_QUANT : TOL_F32))
                argmax_ok = 0;
        }
    }
    double tol = hi.ggml_type == T_F32 ? TOL_F32 : TOL_QUANT;
    check(steps_ok && worst <= tol && argmax_ok,
          "%s %s (b) head.hidden vs llm_step over %d positions: "
          "max|dz| = %.3e (tol %.0e), argmax %s", arch, qs, ctx, worst, tol,
          argmax_ok ? "equal" : "DIFFERS");

    /* (c) refusals */
    CUdeviceptr h = 0;
    int r_tok = llm_ext_hidden(e, -1, 0, &h) == -1 &&
                llm_ext_hidden(e, nv, 0, &h) == -1 &&
                llm_ext_hidden(e, nv + 1000, 0, &h) == -1;
    check(r_tok, "%s %s (c) hidden refuses tok -1 / n_vocab / n_vocab+1000",
          arch, qs);
    int r_pos = llm_ext_hidden(e, 0, -1, &h) == -1 &&
                llm_ext_hidden(e, 0, ctx, &h) == -1 &&
                llm_ext_hidden(e, 0, 1 << 30, &h) == -1;
    check(r_pos, "%s %s (c) hidden refuses pos -1 / ctx (%d) / 2^30", arch, qs,
          ctx);
    int r_null = llm_ext_hidden(e, 0, 0, NULL) == -1 &&
                 llm_ext_hidden(NULL, 0, 0, &h) == -1 &&
                 llm_ext_hidden((llm_engine *)hv, 0, 0, &h) == -1 &&
                 llm_ext_head(e, NULL) == -1 &&
                 llm_ext_head(NULL, &hi) == -1 &&
                 llm_ext_head_rows_f32(e, 0, 1, NULL) == -1 &&
                 llm_ext_head_rows_f32(NULL, 0, 1, Wp) == -1 &&
                 llm_ext_head_rows_f32((llm_engine *)hv, 0, 1, Wp) == -1;
    CUcontext cx = NULL;
    CUstream sx = NULL;
    r_null = r_null && llm_ext_device(e, NULL, &sx) == -1 &&
             llm_ext_device(e, &cx, NULL) == -1 &&
             llm_ext_device(NULL, &cx, &sx) == -1;
    check(r_null, "%s %s (c) NULL / foreign engine / NULL outputs refused",
          arch, qs);
    uint64_t R = (uint64_t)nv;
    /* a refused range is detected before anything is read or written */
    for (size_t i = 0; i < 2 * (size_t)ne; i++)
        Wp[i] = 12345.0f;
    int r_rng = llm_ext_head_rows_f32(e, R + 1, 0, Wp) == -1 &&
                llm_ext_head_rows_f32(e, 0, R + 1, Wp) == -1 &&
                llm_ext_head_rows_f32(e, R - 1, 2, Wp) == -1 &&
                llm_ext_head_rows_f32(e, R, 1, Wp) == -1 &&
                llm_ext_head_rows_f32(e, 1, UINT64_MAX, Wp) == -1 &&
                llm_ext_head_rows_f32(e, UINT64_MAX, 2, Wp) == -1;
    for (size_t i = 0; i < 2 * (size_t)ne; i++)
        r_rng = r_rng && Wp[i] == 12345.0f;
    /* empty ranges inside the table are fine and touch nothing */
    Wp[0] = 12345.0f;
    int r_empty = llm_ext_head_rows_f32(e, R, 0, Wp) == 0 &&
                  llm_ext_head_rows_f32(e, 0, 0, Wp) == 0 && Wp[0] == 12345.0f;
    int r_last = llm_ext_head_rows_f32(e, R - 1, 1, Wp) == 0 &&
                 !memcmp(Wp, W + (size_t)(R - 1) * ne, (size_t)ne * sizeof(float));
    check(r_rng && r_empty && r_last, "%s %s (c) head rows: out-of-range "
          "refused (%d), empty ranges ok (%d), last row ok (%d)", arch, qs,
          r_rng, r_empty, r_last);
    setenv("LLM_Q4F", "1", 1);
    int r_q4f = llm_ext_head(e, &hi) == -1 &&
                llm_ext_head_rows_f32(e, 0, 1, Wp) == -1;
    unsetenv("LLM_Q4F");
    r_q4f = r_q4f && llm_ext_head(e, &hi) == 0;
    check(r_q4f, "%s %s (c) head / head rows refused while LLM_Q4F is set",
          arch, qs);
    /* the refused calls left the engine alone: pos 0 recomputes identically */
    int same0 = llm_step(e, tok_at(0, nv), 0, lg) == 0 &&
                !memcmp(lg, lg0, (size_t)nv * sizeof(float));
    check(same0, "%s %s (c) engine unchanged after the refusals", arch, qs);

    /* (f) borrowed device handles */
    {
        CUcontext dc = NULL;
        CUstream ds = NULL;
        int ok_f = llm_ext_device(e, &dc, &ds) == 0 && dc != NULL;
        enum { NW = 1000 };   /* deliberately not a multiple of 256 */
        static uint32_t back[NW];
        CUdeviceptr buf = 0;
        ok_f = ok_f && kuMemAlloc(&buf, NW * 4) == KUDA_SUCCESS && buf;
        ok_f = ok_f && kuMemsetD32(buf, 0xA5C3E1F0u, NW) == KUDA_SUCCESS;
        ok_f = ok_f && kuStreamSynchronize(ds) == KUDA_SUCCESS;
        memset(back, 0, sizeof(back));
        ok_f = ok_f && kuMemcpyDtoH(back, buf, NW * 4) == KUDA_SUCCESS;
        for (int i = 0; ok_f && i < NW; i++)
            ok_f = back[i] == 0xA5C3E1F0u;
        if (buf)
            ok_f = kuMemFree(buf) == KUDA_SUCCESS && ok_f;
        int after = llm_step(e, tok_at(0, nv), 0, lg) == 0 &&
                    !memcmp(lg, lg0, (size_t)nv * sizeof(float));
        check(ok_f && after, "%s %s (f) llm_ext_device: alloc/memset/sync/"
              "read back/free %s, engine still works %s", arch, qs,
              ok_f ? "ok" : "FAILED", after ? "yes" : "NO");
    }

    /* (e) sticky greedy decode state */
    {
        int ids[2 * N_GEN];
        int g = gen_pair(e, ids, 0, nv);   /* greedy then sampled */
        /* finish with a greedy run so the state is sticky */
        llm_params pr;
        memset(&pr, 0, sizeof(pr));
        pr.max_tokens = 1;
        llm_stats st;
        static const int one[1] = { 3 };
        g = g == 0 && llm_generate_ids(e, one, 1, &pr, &st) == 0;
        for (int v = 0; v < nv; v++)
            lg[v] = 12345.0f;
        int st_rc = llm_step(e, tok_at(0, nv), 0, lg);
        int untouched = 1;
        for (int v = 0; v < nv; v++)
            untouched &= lg[v] == 12345.0f;
        check(g && st_rc == 0 && untouched, "%s %s (e) after a greedy "
              "generation llm_step leaves the logits untouched", arch, qs);
        /* the hidden path is not affected by the sticky state */
        int hid_ok = llm_ext_hidden(e, tok_at(0, nv), 0, &h) == 0 &&
                     kuMemcpyDtoH(hv, h, (size_t)ne * sizeof(float)) ==
                     KUDA_SUCCESS &&
                     !memcmp(hv, hv0, (size_t)ne * sizeof(float));
        check(hid_ok, "%s %s (e) llm_ext_hidden unaffected by the sticky "
              "greedy state", arch, qs);
        llm_ext_reset_decode_state(NULL);    /* must be a harmless no-op */
        llm_ext_reset_decode_state(e);
        for (int v = 0; v < nv; v++)
            lg[v] = 12345.0f;
        st_rc = llm_step(e, tok_at(0, nv), 0, lg);
        int written = st_rc == 0 &&
                      !memcmp(lg, lg0, (size_t)nv * sizeof(float));
        check(written, "%s %s (e) after llm_ext_reset_decode_state llm_step "
              "writes the logits again (== fresh-engine logits)", arch, qs);
    }

    free(W);
    free(Wp);
    free(lg);
    free(lg0);
    free(hv);
    free(hv0);
    llm_free(e);
    /* stale engine pointer after llm_free */
    CUcontext cx2 = NULL;
    CUstream sx2 = NULL;
    llm_ext_head_info hi2;
    int stale = llm_ext_hidden(e, 0, 0, &h) == -1 &&
                llm_ext_head(e, &hi2) == -1 &&
                llm_ext_device(e, &cx2, &sx2) == -1;
    llm_ext_reset_decode_state(e);
    check(stale, "%s %s (c) every call refused after llm_free", arch, qs);

    /* (d) KV bookkeeping: fresh engine without ext calls vs fresh engine
     * with llm_ext_hidden calls before each generation */
    {
        int ref[2 * N_GEN], got[2 * N_GEN];
        for (int i = 0; i < 2 * N_GEN; i++)
            ref[i] = got[i] = -1;
        int ok_d = syn_write_model(fi, ref_path, q, CTX) == 0;
        llm_engine *e2 = ok_d ? load(ref_path) : NULL;
        ok_d = e2 && gen_pair(e2, ref, 0, nv) == 0;
        if (e2)
            llm_free(e2);
        remove(ref_path);
        llm_engine *e3 = ok_d ? load(path) : NULL;
        ok_d = ok_d && e3 && gen_pair(e3, got, 1, nv) == 0;
        if (e3)
            llm_free(e3);
        ok_d = ok_d && !memcmp(ref, got, sizeof(ref));
        check(ok_d, "%s %s (d) generate after llm_ext_hidden == fresh engine: "
              "greedy %d %d %d %d / %d %d %d %d, sampled %d %d %d %d / "
              "%d %d %d %d", arch, qs,
              ref[0], ref[1], ref[2], ref[3], got[0], got[1], got[2], got[3],
              ref[4], ref[5], ref[6], ref[7], got[4], got[5], got[6], got[7]);
    }
    remove(path);
}

/* Architectures outside the allowlist (gemma4): info yes, rows/hidden no. */
static void test_unsupported(int fi, int q)
{
    const char *arch = syn_arch(fi);
    const char *qs = q ? "quant" : "f32";
    char path[128];
    snprintf(path, sizeof(path), "ext_%s_%s.gguf", arch, qs);
    if (syn_write_model(fi, path, q, CTX) != 0) {
        check(0, "%s %s: write synthetic model", arch, qs);
        return;
    }
    llm_engine *e = load(path);
    if (!e) {
        check(0, "%s %s: load", arch, qs);
        remove(path);
        return;
    }
    const llm_cfg *c = llm_config(e);
    llm_ext_head_info hi;
    memset(&hi, 0, sizeof(hi));
    int rc = llm_ext_head(e, &hi);
    check(rc == 0 && hi.name && !strcmp(hi.name, "token_embd.weight") &&
          hi.tied == 1 && hi.rows == (uint64_t)c->n_vocab &&
          hi.cols == (uint64_t)c->n_embd && hi.arch && !strcmp(hi.arch, arch),
          "%s %s (a) head info still reported: rc=%d name=%s type=%u",
          arch, qs, rc, hi.name ? hi.name : "(null)", hi.ggml_type);
    float *row = malloc((size_t)c->n_embd * sizeof(float));
    CUdeviceptr h = 0;
    int r = row && llm_ext_head_rows_f32(e, 0, 1, row) == -1 &&
            llm_ext_hidden(e, 0, 0, &h) == -1 && h == 0;
    check(r, "%s %s (c) head rows and hidden refused (not in the allowlist)",
          arch, qs);
    CUcontext dc = NULL;
    CUstream ds = NULL;
    float *lg = malloc((size_t)c->n_vocab * sizeof(float));
    int ok = llm_ext_device(e, &dc, &ds) == 0 && lg &&
             llm_step(e, 0, 0, lg) == 0;
    check(ok, "%s %s (f) device handles available, engine still steps",
          arch, qs);
    free(row);
    free(lg);
    llm_free(e);
    remove(path);
}

/* ---- (g) hand-encoded head types --------------------------------------- */

/* IEEE half <-> float, round to nearest even (reference codecs of this
 * test, independent of libs/gguf). */
static uint16_t enc_f16(float x)
{
    uint32_t u, sign, mant;
    int exp;
    memcpy(&u, &x, 4);
    sign = (u >> 16) & 0x8000u;
    exp = (int)((u >> 23) & 0xff) - 127 + 15;
    mant = u & 0x7fffffu;
    if (((u >> 23) & 0xff) == 0xff)
        return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));
    if (exp >= 31)
        return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10)
            return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t h = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1)))
            h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)exp << 10) | (mant >> 13), rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1)))
        h++;                                /* may carry into the exponent: fine */
    return (uint16_t)(sign | h);
}

static float dec_f16(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    float f;
    if (e == 0) {
        f = ldexpf((float)m, -24);
        return sign ? -f : f;
    }
    uint32_t u = sign | (e == 31 ? 0x7f800000u | (m << 13) : ((e - 15 + 127) << 23) | (m << 13));
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t enc_bf16(float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1);         /* finite inputs only */
    return (uint16_t)(u >> 16);
}

static float dec_bf16(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void put16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xff);
    p[1] = (uint8_t)(v >> 8);
}

static uint16_t get16(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

/* Encodes n floats (n % 32 == 0 for Q8_0) as type t; returns the byte
 * count, 0 on an unknown type.  Q8_0 block: f16 scale d = amax / 127,
 * then 32 int8 q = round(x / d). */
static size_t enc_type(int t, const float *x, size_t n, uint8_t *out)
{
    switch (t) {
    case T_F16:
        for (size_t i = 0; i < n; i++)
            put16(out + 2 * i, enc_f16(x[i]));
        return 2 * n;
    case T_BF16:
        for (size_t i = 0; i < n; i++)
            put16(out + 2 * i, enc_bf16(x[i]));
        return 2 * n;
    case T_Q8_0:
        for (size_t b = 0; b < n / 32; b++) {
            const float *xb = x + 32 * b;
            uint8_t *ob = out + 34 * b;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++)
                if (fabsf(xb[j]) > amax)
                    amax = fabsf(xb[j]);
            float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
            put16(ob, enc_f16(d));
            for (int j = 0; j < 32; j++) {
                long q = lroundf(xb[j] * id);
                if (q > 127)
                    q = 127;
                if (q < -127)
                    q = -127;
                ob[2 + j] = (uint8_t)(int8_t)q;
            }
        }
        return n / 32 * 34;
    default:
        return 0;
    }
}

/* Reference dequantisation of element i of an encoded type-t array. */
static float dec_elem(int t, const uint8_t *p, size_t i)
{
    switch (t) {
    case T_F16:
        return dec_f16(get16(p + 2 * i));
    case T_BF16:
        return dec_bf16(get16(p + 2 * i));
    case T_Q8_0: {
        const uint8_t *b = p + 34 * (i / 32);
        return dec_f16(get16(b)) * (float)(int8_t)b[2 + i % 32];
    }
    default:
        return NAN;
    }
}

static const char *tname(int t)
{
    return t == T_F16 ? "F16" : t == T_BF16 ? "BF16" : t == T_Q8_0 ? "Q8_0" :
           t == T_Q5_0 ? "Q5_0" : "?";
}

/* Writes family fi (F32) to path; with a patch, retypes output.weight.
 * Returns the loaded engine or NULL (check printed). */
static llm_engine *head_model(int fi, const char *path, int type, const uint64_t *dims,
                              const void *bytes, size_t nbytes, const char *what)
{
    if (syn_write_model(fi, path, 0, CTX) != 0) {
        check(0, "(g) %s: write synthetic model", what);
        return NULL;
    }
    if (type >= 0 &&
        syn_patch_tensor(path, "output.weight", (uint32_t)type, dims, bytes, nbytes) != 0) {
        check(0, "(g) %s: patch output.weight", what);
        remove(path);
        return NULL;
    }
    llm_engine *e = load(path);
    if (!e) {
        check(0, "(g) %s: load", what);
        remove(path);
    }
    return e;
}

static void test_head_types(void)
{
    static const int types[] = { T_F16, T_BF16, T_Q8_0 };
    const char *path = "ext_head_types.gguf";
    int fi = -1;
    for (int i = 0; i < syn_count() && fi < 0; i++)
        if (syn_untied(i) == 1 && !strcmp(syn_arch(i), "qwen2"))
            fi = i;
    if (fi < 0) {
        check(0, "(g) synthetic family qwen2 (untied head) exists");
        return;
    }

    /* the F32 head values to encode */
    llm_engine *e = head_model(fi, path, -1, NULL, NULL, 0, "qwen2 f32");
    if (!e)
        return;
    llm_ext_head_info hi;
    if (llm_ext_head(e, &hi) != 0 || hi.tied || hi.ggml_type != T_F32 || hi.cols % 32 != 0) {
        check(0, "(g) qwen2 f32: untied F32 head of a width divisible by 32");
        llm_free(e);
        remove(path);
        return;
    }
    size_t V = (size_t)hi.rows, E = (size_t)hi.cols, n = V * E;
    float *src = malloc(n * sizeof(float)), *got = malloc(n * sizeof(float));
    uint8_t *enc = malloc(n * 4);
    float *before = malloc(E * sizeof(float));
    int ok = src && got && enc && before && llm_ext_head_rows_f32(e, 0, V, src) == 0;
    llm_free(e);
    remove(path);
    if (!ok) {
        check(0, "(g) qwen2 f32: read the F32 head");
        goto out;
    }

    for (size_t ti = 0; ti < sizeof(types) / sizeof(types[0]); ti++) {
        int t = types[ti];
        size_t nb = enc_type(t, src, n, enc);
        e = head_model(fi, path, t, NULL, enc, nb, tname(t));
        if (!e)
            continue;
        int hr = llm_ext_head(e, &hi);
        check(hr == 0 && hi.ggml_type == (uint32_t)t && hi.rows == V && hi.cols == E && !hi.tied,
              "(g) %s head: llm_ext_head reports type %u, %llu x %llu", tname(t),
              hr == 0 ? hi.ggml_type : 0u, hr == 0 ? (unsigned long long)hi.rows : 0ull,
              hr == 0 ? (unsigned long long)hi.cols : 0ull);
        int rr = llm_ext_head_rows_f32(e, 0, V, got);
        size_t bad = 0;
        double dq = 0.0;
        for (size_t i = 0; rr == 0 && i < n; i++) {
            float r = dec_elem(t, enc, i);
            if (memcmp(&r, &got[i], sizeof(float)) != 0)
                bad++;
            if (fabs((double)got[i] - src[i]) > dq)
                dq = fabs((double)got[i] - src[i]);
        }
        check(rr == 0 && bad == 0, "(g) %s head: all %zu rows equal the reference dequantisation "
              "bit for bit (%zu differ; max |value - F32 original| = %.2e)", tname(t), V, bad, dq);
        /* a ragged sub-range at the end of the head */
        rr = llm_ext_head_rows_f32(e, V - 3, 3, got);
        bad = 0;
        for (size_t i = 0; rr == 0 && i < 3 * E; i++) {
            float r = dec_elem(t, enc, (V - 3) * E + i);
            if (memcmp(&r, &got[i], sizeof(float)) != 0)
                bad++;
        }
        check(rr == 0 && bad == 0, "(g) %s head: rows %zu..%zu equal the reference (%zu differ)",
              tname(t), V - 3, V - 1, bad);
        CUdeviceptr h = 0;
        check(llm_ext_hidden(e, 1, 0, &h) == 0 && h != 0,
              "(g) %s head: llm_ext_hidden still runs the trunk", tname(t));
        llm_free(e);
        remove(path);
    }

    /* refusals: malformed shape (same element count, dims not
     * [n_embd, n_vocab]) and a type outside the list */
    for (int k = 0; k < 2; k++) {
        uint64_t dims[2] = { E / 2, V * 2 };
        const char *what = k == 0 ? "malformed shape [n_embd/2, 2*n_vocab]" : "type Q5_0";
        e = head_model(fi, path, k == 0 ? T_F32 : T_Q5_0, k == 0 ? dims : NULL, NULL, 0, what);
        if (!e)
            continue;
        for (size_t j = 0; j < E; j++)
            before[j] = got[j] = -7.0f;
        int hr = llm_ext_head(e, &hi);
        int rr = llm_ext_head_rows_f32(e, 0, 1, got);
        int rz = llm_ext_head_rows_f32(e, 0, 0, got);
        check(hr == -1 && rr == -1 && rz == -1 && memcmp(before, got, E * sizeof(float)) == 0,
              "(g) %s head refused (head %d, rows %d, empty read %d), dst untouched", what, hr,
              rr, rz);
        CUdeviceptr h = 0;
        check(llm_ext_hidden(e, 1, 0, &h) == 0 && h != 0,
              "(g) %s head: llm_ext_hidden still runs the trunk", what);
        llm_free(e);
        remove(path);
    }
out:
    free(src);
    free(got);
    free(enc);
    free(before);
}

int main(int argc, char **argv)
{
    static char cubin_buf[1024];
    if (argc < 2) {
        printf("usage: %s <ops.cubin | dir holding ops.cubin>\n", argv[0]);
        return 2;
    }
    size_t al = strlen(argv[1]);
    if ((al > 6 && !strcmp(argv[1] + al - 6, ".cubin")) ||
        (al > 7 && !strcmp(argv[1] + al - 7, ".fatbin")))
        snprintf(cubin_buf, sizeof(cubin_buf), "%s", argv[1]);
    else
        snprintf(cubin_buf, sizeof(cubin_buf), "%s/ops.cubin", argv[1]);
    cubin = cubin_buf;

    check(llm_ext_api_version() == LLM_EXT_API_VERSION &&
          LLM_EXT_API_VERSION == 1, "api version %d", llm_ext_api_version());
    {
        /* nothing loaded yet */
        CUcontext dc;
        CUstream ds;
        CUdeviceptr h;
        float f;
        llm_ext_head_info hi;
        int r = llm_ext_device(NULL, &dc, &ds) == -1 &&
                llm_ext_hidden(NULL, 0, 0, &h) == -1 &&
                llm_ext_head(NULL, &hi) == -1 &&
                llm_ext_head_rows_f32(NULL, 0, 1, &f) == -1;
        llm_ext_reset_decode_state(NULL);
        check(r, "no engine loaded: every call refused");
    }
    static const char *const allow[] = {
        "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "phi3",
    };
    int n_dense = 0, n_unsup = 0, saw_untied = 0;
    for (int fi = 0; fi < syn_count(); fi++) {
        const char *arch = syn_arch(fi);
        int allowed = 0;
        for (size_t k = 0; k < sizeof(allow) / sizeof(allow[0]); k++)
            allowed |= !strcmp(arch, allow[k]);
        for (int q = 0; q < 2; q++) {
            if (allowed) {
                test_dense(fi, q);
                n_dense++;
            } else {
                test_unsupported(fi, q);
                n_unsup++;
            }
        }
        if (allowed && syn_untied(fi) == 1)
            saw_untied = 1;
    }
    test_head_types();
    int all_found = syn_find("gemma4") >= 0;
    for (size_t k = 0; k < sizeof(allow) / sizeof(allow[0]); k++)
        all_found &= syn_find(allow[k]) >= 0;
    check(all_found && n_dense == 2 * (int)(sizeof(allow) / sizeof(allow[0])) &&
          saw_untied && n_unsup >= 2, "coverage: %d allowlisted family runs "
          "(untied head covered: %s), %d refused-architecture runs",
          n_dense, saw_untied ? "yes" : "no", n_unsup);
    printf("ext: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
