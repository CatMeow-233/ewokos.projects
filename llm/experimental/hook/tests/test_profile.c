/*
 * test_profile.c - EXPERIMENTAL: tests of the launch profile
 * (llm_ext_profile, llm/experimental/engine/llm_ext.inc) on the CPU sim.
 *
 * argv[1]: the kuda/cubin directory (the engine's cubin path; LLM_SIM_OPS=1).
 *
 *   state     with no profile the statics read back the engine defaults;
 *             refusals change nothing; DEFAULT restores everything;
 *   sm120     8B-shaped model (Q4_K-v and Q6_K-v layer): SM120 with the rope
 *             split against no profile over 64 greedy steps: same ids, max
 *             |dlogit| / max |logit| <= 1e-5, and the census shows the split
 *             (no q4k_gemv3r_rope, more rope_qk) and the 2048-warp cap;
 *   env       LLM_EXT_PROFILE=sm120 (+ LLM_EXT_ROPE=split) applied by llm_load
 *             gives the same bits as the API call; an unknown value of the
 *             profile or of a companion (LLM_EXT_ROPE, _GQA3, _FFN_AN,
 *             _SPEC) applies nothing;
 *   ab        NO_FFN_AN and NO_GQA3 switch kernels (census) within 1e-5;
 *   spec      SPEC (LLM_EXT_PROFILE_SPEC): refused without SM120; aliases visible in the state;
 *             the draft gate opens (spec_drafts > 0) and LLM_SPEC_K=2 runs the
 *             three-column verify kernels; the greedy agreement with plain
 *             greedy decoding is REPORTED (rate, first divergence and the top-2
 *             margin there), not required to be 100 %; DEFAULT closes the gate.
 *
 * Last line: "profile: N passed, M failed".
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <kuda.h>
#include <llm.h>
#include <llm_ext.h>
#include "hook_syn.h"

static int n_pass, n_fail;
static char cubin[1024];
static const char *MODEL = "profile_model.gguf";

static void ck(int ok, const char *what)
{
    if (ok) {
        n_pass++;
    } else {
        n_fail++;
        printf("失敗 %s\n", what);
    }
}

static llm_engine *load(const hs_spec *s, int ctx)
{
    if (hs_write(s, MODEL) != 0) {
        printf("寫不出測試模型 %s\n", MODEL);
        return NULL;
    }
    return llm_load(MODEL, cubin, ctx);
}

static int argmax(const float *x, int n)
{
    int bi = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[bi])
            bi = i;
    return bi;
}

/* greedy chain on the host: n steps from token t0, logits of every step */
static int chain(llm_engine *e, int V, int t0, int n, int *ids, float *lg)
{
    int t = t0;
    for (int i = 0; i < n; i++) {
        if (llm_step(e, t, i, lg + (size_t)i * V) != 0)
            return -1;
        t = argmax(lg + (size_t)i * V, V);
        ids[i] = t;
    }
    return 0;
}

static double rel_diff(const float *a, const float *b, size_t n)
{
    double mx = 0, d = 0;
    for (size_t i = 0; i < n; i++) {
        if (fabs((double)a[i]) > mx)
            mx = fabs((double)a[i]);
        if (fabs((double)a[i] - (double)b[i]) > d)
            d = fabs((double)a[i] - (double)b[i]);
    }
    return mx > 0 ? d / mx : d;
}

/* census of one step at position 2: count of launches named `name`, and the
 * grid of the first one */
typedef struct {
    unsigned long n;
    unsigned grid0, block0;
} kcount;
static kcount count_in_step(llm_engine *e, int V, const char *name)
{
    kcount c = { 0, 0, 0 };
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!lg)
        return c;
    llm_step(e, 1, 0, lg);
    llm_step(e, 2, 1, lg);
    llm_ext_census_start(4096, 0);
    llm_step(e, 3, 2, lg);
    llm_ext_census_stop();
    for (size_t i = 0; i < llm_ext_census_count(); i++) {
        llm_ext_census_rec r;
        llm_ext_census_get(i, &r);
        if (strcmp(r.name, name) == 0) {
            if (c.n == 0) {
                c.grid0 = r.grid[0];
                c.block0 = r.block[0];
            }
            c.n++;
        }
    }
    free(lg);
    return c;
}

static int same_state(const llm_ext_profile_state *a, const llm_ext_profile_state *b)
{
    return a->gemv_warp_cap == b->gemv_warp_cap && a->gemv_mx_warp_cap == b->gemv_mx_warp_cap &&
           a->q4k_gemv3r_rope == b->q4k_gemv3r_rope && a->ffn_an == b->ffn_an &&
           a->ffn_an_2560 == b->ffn_an_2560 && a->gqa3 == b->gqa3 &&
           a->gqa3_hd64 == b->gqa3_hd64 && a->q4k_gemv2 == b->q4k_gemv2 &&
           a->q6k_gemv2 == b->q6k_gemv2 && a->q4k_gemvc3 == b->q4k_gemvc3 &&
           a->q6k_gemvc3 == b->q6k_gemvc3 && a->flags == b->flags;
}

/* ---- state ------------------------------------------------------------- */
static void t_state(void)
{
    hs_spec s = hs_selftest(0, 1);
    llm_engine *e = load(&s, 16);
    ck(e != NULL, "state：載入");
    if (!e)
        return;
    llm_ext_profile_state d, t;
    ck(llm_ext_profile_get(e, &d) == 0, "state：讀得到狀態");
    ck(d.flags == LLM_EXT_PROFILE_DEFAULT && d.gemv_warp_cap == 512 && d.gemv_mx_warp_cap == 256,
       "state：沒有設定檔時 warp 上限是引擎預設的 512／256");
    ck(d.q4k_gemv3r_rope == 1 && d.ffn_an == 1 && d.ffn_an_2560 == 1 && d.gqa3 == 1,
       "state：沒有設定檔時合併核心都在");
    ck(d.q4k_gemv2 == 0 && d.q6k_gemv2 == 0 && d.q4k_gemvc3 == 0 && d.q6k_gemvc3 == 0,
       "state：模擬版沒有 q4k_gemv2 等（推測解碼的閘門是關的）");
    ck(d.q4_packed == 1 && d.q6_packed == 1, "state：Q4_K 與 Q6_K 用封裝排列");
    printf("  state：多處理器 %d 個\n", d.sms);
    ck(d.sms >= 1 && d.sms < 64, "state：模擬器回報的多處理器少於 64 個");

    ck(llm_ext_profile(e, 0x8000u) == -1, "state：不認得的旗標被拒絕");
    ck(llm_ext_profile(e, LLM_EXT_PROFILE_ROPE_SPLIT | LLM_EXT_PROFILE_ROPE_FUSED) == -1,
       "state：rope 分開與合併不能同時要");
    ck(llm_ext_profile(e, LLM_EXT_PROFILE_SPEC) == -1, "state：沒有 SM120 的 SPEC 被拒絕");
    llm_ext_profile_get(e, &t);
    ck(same_state(&d, &t), "state：被拒絕的呼叫什麼都沒改");

    ck(llm_ext_profile(e, LLM_EXT_PROFILE_SM120) == 0, "state：SM120 套用");
    llm_ext_profile_get(e, &t);
    ck(t.gemv_warp_cap == 2048 && t.gemv_mx_warp_cap == 2048, "state：SM120 的 warp 上限是 2048");
    ck(t.q4k_gemv3r_rope == 1, "state：少於 64 個多處理器時 SM120 保留合併的 rope");
    ck(llm_ext_profile(e, LLM_EXT_PROFILE_SM120 | LLM_EXT_PROFILE_ROPE_SPLIT |
                              LLM_EXT_PROFILE_NO_FFN_AN | LLM_EXT_PROFILE_NO_GQA3) == 0,
       "state：SM120＋全部 A/B 旗標套用");
    llm_ext_profile_get(e, &t);
    ck(t.q4k_gemv3r_rope == 0 && t.ffn_an == 0 && t.ffn_an_2560 == 0 && t.gqa3 == 0 &&
       t.gqa3_hd64 == 0, "state：rope 分開、不用 ffn_an、不用 gqa3");
    ck(llm_ext_profile(e, LLM_EXT_PROFILE_SM120 | LLM_EXT_PROFILE_SPEC) == 0,
       "state：SM120＋SPEC 套用");
    llm_ext_profile_get(e, &t);
    ck(t.q4k_gemv2 == 2 && t.q6k_gemv2 == 2 && t.q4k_gemvc3 == 2 && t.q6k_gemvc3 == 2,
       "state：SPEC 把多欄核心指到封裝版的 r 核心");
    ck(t.q4k_gemv3r_rope == 1 && t.ffn_an == 1 && t.gqa3 == 1,
       "state：每次呼叫都從載入時的預設開始（前一次的 A/B 旗標不殘留）");
    ck(llm_ext_profile(e, LLM_EXT_PROFILE_DEFAULT) == 0, "state：DEFAULT 套用");
    llm_ext_profile_get(e, &t);
    ck(same_state(&d, &t), "state：DEFAULT 還原全部的靜態變數與核心指標");
    unsigned f = 99;
    ck(llm_ext_profile_parse("sm120", &f) == 0 && f == LLM_EXT_PROFILE_SM120 &&
       llm_ext_profile_parse("0", &f) == 0 && f == 0 && llm_ext_profile_parse("", &f) == 0 &&
       llm_ext_profile_parse("sm121", &f) == -1, "state：LLM_EXT_PROFILE 的值解析");
    llm_free(e);
    ck(llm_ext_profile(e, LLM_EXT_PROFILE_SM120) == -1, "state：釋放之後被拒絕");
}

/* ---- SM120 numerics ---------------------------------------------------- */
#define NG 64
static void t_sm120(void)
{
    static const int mix[2] = { 0, 1 };
    hs_spec s = hs_llama_mix(3072, 24, 6, 128, 512, 256, 2, mix, NG + 4);
    int ida[NG], idb[NG], idc[8];
    float *la = calloc((size_t)NG * s.V, sizeof(float));
    float *lb = calloc((size_t)NG * s.V, sizeof(float));
    float *lc = calloc((size_t)8 * s.V, sizeof(float));
    kcount ra, rb, qa, qb, ga, gb;
    int ok = la && lb && lc;
    llm_engine *e = ok ? load(&s, NG + 4) : NULL;
    ok = e && chain(e, s.V, 1, NG, ida, la) == 0;
    if (ok) {
        ra = count_in_step(e, s.V, "q4k_gemv3r_rope");
        qa = count_in_step(e, s.V, "rope_qk");
        ga = count_in_step(e, s.V, "q4k_gemv3r");
    }
    if (e)
        llm_free(e);
    e = ok ? load(&s, NG + 4) : NULL;
    ok = e && llm_ext_profile(e, LLM_EXT_PROFILE_SM120 | LLM_EXT_PROFILE_ROPE_SPLIT) == 0 &&
         chain(e, s.V, 1, NG, idb, lb) == 0;
    if (ok) {
        rb = count_in_step(e, s.V, "q4k_gemv3r_rope");
        qb = count_in_step(e, s.V, "rope_qk");
        gb = count_in_step(e, s.V, "q4k_gemv3r");
    }
    if (e)
        llm_free(e);
    ck(ok, "sm120：兩次 64 步都跑完");
    if (!ok)
        goto out;
    double r = rel_diff(la, lb, (size_t)NG * s.V);
    printf("  sm120：64 步的 max|Δlogit|/max|logit| = %.3g\n", r);
    ck(memcmp(ida, idb, sizeof(ida)) == 0, "sm120：64 步的貪婪 ids 相同");
    ck(r <= 1e-5, "sm120：logits 相對差 <= 1e-5（引擎 batch==incr 的容許）");
    ck(ra.n == 1 && rb.n == 0, "sm120：rope 分開後 Q4_K v 的層不再用 q4k_gemv3r_rope");
    ck(qb.n == qa.n + 1, "sm120：多一次 rope_qk");
    /* q/k/v of E 3072 (H 24, KV 6, hd 128): 192 + 2 * 48 = 288 groups; the
     * default fused launch is capped at 128 warps, the split one at 2048 */
    ck(ga.n + 1 == gb.n && gb.block0 == 256 && gb.grid0 == 288 * 32 / 256,
       "sm120：分開的 q4k_gemv3r 用 288 個 warp（上限 2048）");

    /* env path: same bits as the API for the first 8 steps */
    setenv("LLM_EXT_PROFILE", "sm120", 1);
    setenv("LLM_EXT_ROPE", "split", 1);
    e = load(&s, NG + 4);
    llm_ext_profile_state st;
    memset(&st, 0, sizeof(st));
    ok = e && llm_ext_profile_get(e, &st) == 0 && chain(e, s.V, 1, 8, idc, lc) == 0;
    if (e)
        llm_free(e);
    ck(ok && st.flags == (LLM_EXT_PROFILE_SM120 | LLM_EXT_PROFILE_ROPE_SPLIT) &&
       st.gemv_warp_cap == 2048, "env：LLM_EXT_PROFILE=sm120 LLM_EXT_ROPE=split 由 llm_load 套用");
    ck(ok && memcmp(lc, lb, (size_t)8 * s.V * sizeof(float)) == 0,
       "env：環境變數與 API 呼叫逐位元相同");
    setenv("LLM_EXT_PROFILE", "sm999", 1);
    hs_spec small = hs_selftest(0, 1);
    e = load(&small, 16);
    memset(&st, 0, sizeof(st));
    ok = e && llm_ext_profile_get(e, &st) == 0;
    if (e)
        llm_free(e);
    if (!(ok && st.flags == 0 && st.gemv_warp_cap == 512))
        printf("  env：ok %d flags 0x%x cap %d\n", ok, st.flags, st.gemv_warp_cap);
    ck(ok && st.flags == 0 && st.gemv_warp_cap == 512, "env：不認得的設定檔什麼都不套用");
    /* an unknown companion value applies nothing either (README 4.8) */
    setenv("LLM_EXT_PROFILE", "sm120", 1);
    static const char *const bad[4][2] = {
        { "LLM_EXT_ROPE", "Fused" }, { "LLM_EXT_GQA3", "off" },
        { "LLM_EXT_FFN_AN", "no" }, { "LLM_EXT_SPEC", "yes" } };
    for (int k = 0; k < 4; k++) {
        char m[160];
        unsetenv("LLM_EXT_ROPE");
        setenv(bad[k][0], bad[k][1], 1);
        e = load(&small, 16);
        memset(&st, 0, sizeof(st));
        ok = e && llm_ext_profile_get(e, &st) == 0;
        if (e)
            llm_free(e);
        unsetenv(bad[k][0]);
        snprintf(m, sizeof(m), "env：sm120 加上不認得的 %s=%s 什麼都不套用", bad[k][0], bad[k][1]);
        ck(ok && st.flags == 0 && st.gemv_warp_cap == 512, m);
    }
    /* the documented "off" values keep the profile */
    setenv("LLM_EXT_ROPE", "fused", 1);
    setenv("LLM_EXT_GQA3", "1", 1);
    e = load(&small, 16);
    memset(&st, 0, sizeof(st));
    ok = e && llm_ext_profile_get(e, &st) == 0;
    if (e)
        llm_free(e);
    unsetenv("LLM_EXT_GQA3");
    ck(ok && st.flags == (LLM_EXT_PROFILE_SM120 | LLM_EXT_PROFILE_ROPE_FUSED) && st.gemv_warp_cap == 2048,
       "env：sm120 LLM_EXT_ROPE=fused LLM_EXT_GQA3=1 套用 SM120|ROPE_FUSED");
    unsetenv("LLM_EXT_PROFILE");
    unsetenv("LLM_EXT_ROPE");
out:
    free(la);
    free(lb);
    free(lc);
}

/* ---- A/B flags --------------------------------------------------------- */
static void t_ab(void)
{
    static const int q4[1] = { 0 };
    hs_spec s = hs_llama_mix(2048, 32, 8, 64, 1024, 256, 1, q4, 24);
    static const unsigned fl[2] = { LLM_EXT_PROFILE_NO_FFN_AN, LLM_EXT_PROFILE_NO_GQA3 };
    static const char *const off[2] = { "q4k_ffn_an", "attention_decode_gqa3" };
    static const char *const on[2] = { "silu_mul", "attention_decode_gqa2" };
    int ida[16], idb[16];
    float *la = calloc((size_t)16 * s.V, sizeof(float));
    float *lb = calloc((size_t)16 * s.V, sizeof(float));
    llm_engine *e = la && lb ? load(&s, 24) : NULL;
    int ok = e && chain(e, s.V, 1, 16, ida, la) == 0;
    kcount a0 = { 0, 0, 0 }, a1 = { 0, 0, 0 };
    if (ok) {
        a0 = count_in_step(e, s.V, off[0]);
        a1 = count_in_step(e, s.V, off[1]);
    }
    if (e)
        llm_free(e);
    ck(ok && a0.n == 1 && a1.n == 1, "ab：1B 形狀預設用 q4k_ffn_an 與 gqa3");
    for (int k = 0; ok && k < 2; k++) {
        e = load(&s, 24);
        int ok2 = e && llm_ext_profile(e, fl[k]) == 0 && chain(e, s.V, 1, 16, idb, lb) == 0;
        kcount c_off = { 0, 0, 0 }, c_on = { 0, 0, 0 };
        if (ok2) {
            c_off = count_in_step(e, s.V, off[k]);
            c_on = count_in_step(e, s.V, on[k]);
        }
        if (e)
            llm_free(e);
        char m[200];
        double r = ok2 ? rel_diff(la, lb, (size_t)16 * s.V) : 1;
        printf("  ab：%s 的 16 步 max|Δlogit|/max|logit| = %.3g\n", k ? "NO_GQA3" : "NO_FFN_AN", r);
        snprintf(m, sizeof(m), "ab：%s 之後不用 %s、改用 %s", k ? "NO_GQA3" : "NO_FFN_AN", off[k], on[k]);
        ck(ok2 && c_off.n == 0 && c_on.n > 0, m);
        snprintf(m, sizeof(m), "ab：%s 的 ids 相同、logits 相對差 <= 1e-5",
                 k ? "NO_GQA3" : "NO_FFN_AN");
        ck(ok2 && memcmp(ida, idb, sizeof(ida)) == 0 && r <= 1e-5, m);
    }
    free(la);
    free(lb);
}

/* ---- speculative decoding (LLM_EXT_PROFILE_SPEC) ----------------------- */
#define NS 64
typedef struct {
    int ids[NS];
    int n;
    llm_stats st;
    unsigned long c3;   /* three-column verify launches */
} gen_out;

static const int sprompt[] = { 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6 };
#define NSP ((int)(sizeof(sprompt) / sizeof(sprompt[0])))

/* drafts from a known continuation (the plain greedy output): up to
 * max_toks next tokens, every third proposal with a wrong first token so
 * rejection is exercised too */
typedef struct {
    const int *ref;
    int nref, calls;
} oracle;
static int draft_oracle(void *user, const int *hist, int n, int *toks, int max_toks)
{
    oracle *o = (oracle *)user;
    (void)hist;
    int at = n - NSP, m = 0;
    o->calls++;
    while (m < max_toks && at + m >= 0 && at + m < o->nref) {
        toks[m] = o->ref[at + m];
        m++;
    }
    if (m > 0 && o->calls % 3 == 0)
        toks[0] = (toks[0] + 1) % 256;
    return m;
}

static int gen(llm_engine *e, const gen_out *ref, gen_out *o)
{
    llm_params p;
    oracle orc;
    memset(&p, 0, sizeof(p));
    memset(&orc, 0, sizeof(orc));
    memset(o, 0, sizeof(*o));
    p.max_tokens = NS;
    p.out_ids = o->ids;
    p.n_out_ids = &o->n;
    p.out_ids_cap = NS;
    if (ref) {
        orc.ref = ref->ids;
        orc.nref = ref->n;
        p.draft = draft_oracle;
        p.draft_user = &orc;
    }
    llm_set_ignore_eos(1);
    llm_ext_census_start(1 << 16, 0);
    int rc = llm_generate_ids(e, sprompt, NSP, &p, &o->st);
    llm_ext_census_stop();
    for (size_t i = 0; i < llm_ext_census_count(); i++) {
        llm_ext_census_rec r;
        llm_ext_census_get(i, &r);
        o->c3 += strcmp(r.name, "?") != 0 &&
                 (strstr(r.name, "gemvc3r") != NULL);
    }
    llm_ext_reset_decode_state(e);
    return rc;
}

static void t_spec(void)
{
    static const int mix[2] = { 0, 1 };
    hs_spec s = hs_llama_mix(512, 8, 2, 64, 1024, 256, 2, mix, NSP + NS + 8);
    gen_out plain, nodraft_gate, k1, k2, back;
    llm_engine *e = load(&s, NSP + NS + 8);
    int ok = e != NULL;
    ok = ok && gen(e, NULL, &plain) == 0;
    ok = ok && gen(e, &plain, &nodraft_gate) == 0;       /* draft given, gate closed */
    ck(ok && nodraft_gate.st.spec_drafts == 0 &&
       memcmp(plain.ids, nodraft_gate.ids, sizeof(plain.ids)) == 0,
       "spec：沒有 SPEC 時閘門是關的（有草稿也不驗證），結果與純貪婪相同");
    ok = ok && llm_ext_profile(e, LLM_EXT_PROFILE_SM120 | LLM_EXT_PROFILE_SPEC) == 0;
    unsetenv("LLM_SPEC_K");
    ok = ok && gen(e, &plain, &k1) == 0;
    setenv("LLM_SPEC_K", "2", 1);
    ok = ok && gen(e, &plain, &k2) == 0;
    unsetenv("LLM_SPEC_K");
    ck(ok, "spec：四次生成都跑完");
    if (!ok)
        goto out;
    ck(k1.st.spec_drafts > 0 && k1.n == NS, "spec：SPEC 打開閘門（有驗證的草稿）");
    ck(k1.c3 == 0 && k2.c3 > 0, "spec：LLM_SPEC_K=2 才用三欄驗證核心（gemvc3r）");
    for (int run = 0; run < 2; run++) {
        const gen_out *g = run ? &k2 : &k1;
        int agree = 0, first = -1;
        for (int i = 0; i < NS && i < g->n; i++) {
            if (g->ids[i] == plain.ids[i])
                agree++;
            else if (first < 0)
                first = i;
        }
        printf("  spec（LLM_SPEC_K=%d）：與純貪婪一致 %d/%d（%.1f%%），草稿 %d、接受 %d",
               run + 1, agree, NS, 100.0 * agree / NS, g->st.spec_drafts, g->st.spec_accepted);
        if (first < 0) {
            printf("，沒有分歧\n");
        } else {
            /* the reference top-2 margin at the first divergence */
            float *lg = malloc(sizeof(float) * (size_t)s.V);
            int pos = 0;
            if (lg) {
                for (int i = 0; i < NSP; i++)
                    llm_step(e, sprompt[i], pos++, lg);
                for (int i = 0; i < first; i++)
                    llm_step(e, plain.ids[i], pos++, lg);
                int a = argmax(lg, s.V);
                float b2 = -3.4e38f;
                for (int i = 0; i < s.V; i++)
                    if (i != a && lg[i] > b2)
                        b2 = lg[i];
                printf("，第一個分歧在第 %d 個 token，參考的前兩名差 %.3g\n", first, lg[a] - b2);
                free(lg);
            }
        }
    }
    ck(llm_ext_profile(e, LLM_EXT_PROFILE_DEFAULT) == 0 && gen(e, &plain, &back) == 0 &&
       back.st.spec_drafts == 0 && memcmp(back.ids, plain.ids, sizeof(plain.ids)) == 0,
       "spec：DEFAULT 關回閘門，結果回到純貪婪");
out:
    if (e)
        llm_free(e);
}

int main(int argc, char **argv)
{
    setenv("LLM_SIM_OPS", "1", 1);
    unsetenv("LLM_EXT_PROFILE");
    unsetenv("LLM_EXT_SUBST");
    unsetenv("LLM_EXT_CENSUS");
    unsetenv("LLM_SPEC_FORCE");
    unsetenv("LLM_SPEC_K");
    unsetenv("KUDA_GEMV_WARPS");
    snprintf(cubin, sizeof(cubin), "%s/ops.cubin", argc > 1 ? argv[1] : "kuda/cubin");
    t_state();
    t_sm120();
    t_ab();
    t_spec();
    remove(MODEL);
    printf("profile: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
