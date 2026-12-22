/*
 * test_x_attn_e2e.c - EXPERIMENTAL: the ops_x kernel x_attn_split installed
 * through the launch hook (llm/experimental/engine/llm_x_attn.inc) in place
 * of attention_decode_gqa3 / _gqa3_hd64 / _gqa2, end to end on the CPU sim.
 *
 * argv[1]: the kuda/cubin directory (the engine's cubin path; LLM_SIM_OPS=1).
 *
 *   selftest  the 14 selftest models (7 families, F32 and quantised; G 2,
 *             hd 64): greedy ids of 24 steps identical with and without
 *             LLM_EXT_SUBST, logits within 1e-4 of max |logit|;
 *   long      llama-shaped models with G = 1, 3, 4, 5, 6, 7, 8 and hd 64, 80,
 *             96, 128 over 100 to 128 positions, where the adapter uses several
 *             splits (census: grid > kv_heads): greedy agreement and the
 *             largest logit difference are reported; ids must agree on at
 *             least 95 % of the steps (fp32 attention in another order may
 *             flip a near tie, which then changes the rest of the chain);
 *   knobs     LLM_X_ATTN_SPLITS / _MINPOS / _WARPS change the launch shape
 *             (census) and keep the ids; an out-of-range value is refused
 *             with a notice and the default is used; with a GEMV adapter
 *             substituted too (split rope: q4k_gemv3r runs first) the
 *             knobs of one load do not stay in force for the next one.
 *
 * Last line: "x_attn_e2e: N passed, M failed".
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <kuda.h>
#include <llm.h>
#include <llm_ext.h>
#include "../../hook/tests/hook_syn.h"

static int n_pass, n_fail;
static char cubin[1024];
static const char *MODEL = "x_attn_e2e_model.gguf";
static const char *SUBST =
    "attention_decode_gqa3=x_attn_split,attention_decode_gqa3_hd64=x_attn_split,"
    "attention_decode_gqa2=x_attn_split";

static void ck(int ok, const char *what)
{
    if (ok) {
        n_pass++;
    } else {
        n_fail++;
        printf("失敗 %s\n", what);
    }
}

static int argmax(const float *x, int n)
{
    int bi = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[bi])
            bi = i;
    return bi;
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

typedef struct {
    unsigned long xlaunch;    /* launches of x_attn_split */
    unsigned max_grid;        /* largest grid among them */
    int ok;
} run_info;

/* load (with LLM_EXT_SUBST when subst), n greedy steps from token 1 */
static run_info chain_s(const hs_spec *s, int ctx, const char *subst, int n, int *ids, float *lg)
{
    run_info ri = { 0, 0, 0 };
    if (subst)
        setenv("LLM_EXT_SUBST", subst, 1);
    else
        unsetenv("LLM_EXT_SUBST");
    if (hs_write(s, MODEL) != 0) {
        printf("寫不出測試模型 %s\n", MODEL);
        return ri;
    }
    llm_engine *e = llm_load(MODEL, cubin, ctx);
    unsetenv("LLM_EXT_SUBST");
    if (!e)
        return ri;
    llm_ext_census_start(1u << 16, 0);
    int t = 1;
    ri.ok = 1;
    for (int i = 0; i < n && ri.ok; i++) {
        if (llm_step(e, t, i, lg + (size_t)i * s->V) != 0)
            ri.ok = 0;
        t = argmax(lg + (size_t)i * s->V, s->V);
        ids[i] = t;
    }
    llm_ext_census_stop();
    for (size_t i = 0; i < llm_ext_census_count(); i++) {
        llm_ext_census_rec r;
        llm_ext_census_get(i, &r);
        if (r.xname && strcmp(r.xname, "x_attn_split") == 0) {
            ri.xlaunch++;
            if (r.grid[0] > ri.max_grid)
                ri.max_grid = r.grid[0];
        }
    }
    llm_ext_census_clear();
    llm_free(e);
    return ri;
}

static run_info chain(const hs_spec *s, int ctx, int subst, int n, int *ids, float *lg)
{
    return chain_s(s, ctx, subst ? SUBST : NULL, n, ids, lg);
}

static void t_selftest(void)
{
    const int n = 24;
    int all_ids = 1, all_close = 1, all_used = 1, all_ok = 1;
    double worst = 0;
    for (int f = 0; f < HS_NFAM; f++) {
        for (int qz = 0; qz <= 1; qz++) {
            hs_spec s = hs_selftest(f, qz);
            int *i0 = malloc(sizeof(int) * n), *i1 = malloc(sizeof(int) * n);
            float *l0 = malloc(sizeof(float) * (size_t)n * s.V);
            float *l1 = malloc(sizeof(float) * (size_t)n * s.V);
            if (!i0 || !i1 || !l0 || !l1) {
                ck(0, "selftest：記憶體不足");
                return;
            }
            run_info a = chain(&s, s.ctx, 0, n, i0, l0);
            run_info b = chain(&s, s.ctx, 1, n, i1, l1);
            all_ok &= a.ok && b.ok;
            int same = a.ok && b.ok && memcmp(i0, i1, sizeof(int) * n) == 0;
            double d = rel_diff(l0, l1, (size_t)n * s.V);
            if (d > worst)
                worst = d;
            /* gemma families use the soft-cap kernel, not a substituted slot */
            int used = s.fam->softcap ? 1 : b.xlaunch > 0;
            if (!same || d > 1e-4 || !used)
                printf("      %s%s：ids %s，logit 差 %.2e，x_attn_split 發射 %lu 次\n", s.fam->arch,
                       qz ? "（量化）" : "（F32）", same ? "相同" : "不同", d, b.xlaunch);
            all_ids &= same;
            all_close &= d <= 1e-4;
            all_used &= used;
            free(i0);
            free(i1);
            free(l0);
            free(l1);
        }
    }
    printf("      selftest 14 個模型：最大 logit 差 / max|logit| = %.3e\n", worst);
    ck(all_ok, "selftest：14 個模型兩種跑法都載入、每步成功");
    ck(all_ids, "selftest：24 步貪婪 ids 與穩定版完全相同（14 個模型）");
    ck(all_close, "selftest：logit 差在 max|logit| 的 1e-4 以內");
    ck(all_used, "selftest：沒有軟上限的模型都真的跑了 x_attn_split");
}

typedef struct {
    int E, H, KV, HD, steps;
} lshape;

static void t_long(void)
{
    static const lshape sh[] = {
        /* H * HD and E are multiples of 256 (Q4_K rows) */
        { 512, 8, 2, 64, 128 },    /* G 4, hd 64: gqa3_hd64 / gqa3 slot */
        { 768, 6, 2, 128, 100 },   /* G 3, hd 128: gqa2 slot */
        { 512, 16, 2, 80, 100 },   /* G 8, hd 80 */
        { 512, 24, 4, 96, 100 },   /* G 6, hd 96 */
        { 512, 10, 2, 128, 100 },  /* G 5, hd 128 */
        { 512, 14, 2, 128, 100 },  /* G 7, hd 128 */
        { 512, 4, 4, 128, 100 },   /* G 1, hd 128 */
    };
    static const int q6[2] = { 1, 0 };
    long agree = 0, total = 0;
    int all_split = 1, all_ok = 1;
    double worst = 0;
    for (size_t k = 0; k < sizeof(sh) / sizeof(sh[0]); k++) {
        const lshape *z = &sh[k];
        hs_spec s = hs_llama_mix(z->E, z->H, z->KV, z->HD, 256, 256, 2, q6, z->steps + 8);
        int n = z->steps;
        int *i0 = malloc(sizeof(int) * n), *i1 = malloc(sizeof(int) * n);
        float *l0 = malloc(sizeof(float) * (size_t)n * s.V);
        float *l1 = malloc(sizeof(float) * (size_t)n * s.V);
        if (!i0 || !i1 || !l0 || !l1) {
            ck(0, "long：記憶體不足");
            return;
        }
        run_info a = chain(&s, s.ctx, 0, n, i0, l0);
        run_info b = chain(&s, s.ctx, 1, n, i1, l1);
        all_ok &= a.ok && b.ok && b.xlaunch > 0;
        int first = -1, ag = 0;
        for (int i = 0; i < n; i++) {
            ag += i0[i] == i1[i];
            if (first < 0 && i0[i] != i1[i])
                first = i;
        }
        /* logits compared up to the first divergence (same inputs) */
        int upto = first < 0 ? n : first + 1;
        double d = rel_diff(l0, l1, (size_t)upto * s.V);
        if (d > worst)
            worst = d;
        agree += ag;
        total += n;
        all_split &= b.max_grid > (unsigned)z->KV;
        printf("      long G %d hd %d（%d 步）：ids 一致 %d/%d（第一個不同：%d），logit 差 %.2e，"
               "x_attn_split %lu 次、最大 grid %u（kv %d）\n",
               z->H / z->KV, z->HD, n, ag, n, first, d, b.xlaunch, b.max_grid, z->KV);
        free(i0);
        free(i1);
        free(l0);
        free(l1);
    }
    ck(all_ok, "long：7 個模型都載入、每步成功、x_attn_split 有發射");
    ck(all_split, "long：長上下文時轉接函式用了多段（grid 大於 kv_heads）");
    printf("      long：貪婪 ids 一致率 %ld/%ld，分歧前最大 logit 差 / max|logit| = %.3e\n", agree,
           total, worst);
    ck(agree * 100 >= total * 95, "long：貪婪 ids 一致率至少 95%");
    ck(worst <= 1e-4, "long：分歧前的 logit 差在 max|logit| 的 1e-4 以內");
}

static void t_knobs(void)
{
    static const int q6[2] = { 0, 0 };
    hs_spec s = hs_llama_mix(512, 8, 2, 64, 256, 256, 2, q6, 80);
    const int n = 72;
    int *i0 = malloc(sizeof(int) * n), *i1 = malloc(sizeof(int) * n);
    float *l0 = malloc(sizeof(float) * (size_t)n * s.V);
    float *l1 = malloc(sizeof(float) * (size_t)n * s.V);
    if (!i0 || !i1 || !l0 || !l1) {
        ck(0, "knobs：記憶體不足");
        return;
    }
    run_info a = chain(&s, s.ctx, 1, n, i0, l0);
    setenv("LLM_X_ATTN_SPLITS", "64", 1);
    setenv("LLM_X_ATTN_MINPOS", "1", 1);
    setenv("LLM_X_ATTN_WARPS", "2", 1);
    run_info b = chain(&s, s.ctx, 1, n, i1, l1);
    ck(a.ok && b.ok && b.max_grid == 128 && a.max_grid < b.max_grid,
       "knobs：LLM_X_ATTN_SPLITS=64、MINPOS=1 讓 grid 到 2 × 64");
    int same = 0;
    for (int i = 0; i < n; i++)
        same += i0[i] == i1[i];
    printf("      knobs：64 段、2 warp 對預設：ids 一致 %d/%d，logit 差 %.2e\n", same, n,
           rel_diff(l0, l1, (size_t)n * s.V));
    ck(same * 100 >= n * 95, "knobs：換了發射形狀，貪婪 ids 一致率至少 95%");
    /* out of range: a notice, then the defaults (same shape as run a) */
    setenv("LLM_X_ATTN_SPLITS", "99", 1);
    setenv("LLM_X_ATTN_WARPS", "0", 1);
    setenv("LLM_X_ATTN_MINPOS", "x", 1);
    run_info c = chain(&s, s.ctx, 1, n, i1, l1);
    ck(c.ok && c.max_grid == a.max_grid && memcmp(i0, i1, sizeof(int) * n) == 0 &&
           memcmp(l0, l1, sizeof(float) * (size_t)n * s.V) == 0,
       "knobs：超出範圍的值（SPLITS=99、WARPS=0、MINPOS=x）不採用，結果與預設逐位元相同");
    unsetenv("LLM_X_ATTN_MINPOS");
    unsetenv("LLM_X_ATTN_SPLITS");
    unsetenv("LLM_X_ATTN_WARPS");
    /* knobs of one load do not survive into the next one when a GEMV
     * adapter runs before attention (split rope: q4k_gemv3r first) */
    static const char *MIXED =
        "attention_decode_gqa3=x_attn_split,attention_decode_gqa3_hd64=x_attn_split,"
        "attention_decode_gqa2=x_attn_split,q4k_gemvr=x_q4k_mv,q4k_gemv3r=x_q4k_mv";
    setenv("LLM_EXT_PROFILE", "sm120", 1);
    setenv("LLM_EXT_ROPE", "split", 1);
    run_info m0 = chain_s(&s, s.ctx, MIXED, n, i1, l1);
    setenv("LLM_X_ATTN_SPLITS", "64", 1);
    setenv("LLM_X_ATTN_MINPOS", "1", 1);
    run_info m1 = chain_s(&s, s.ctx, MIXED, n, i1, l1);
    unsetenv("LLM_X_ATTN_MINPOS");
    unsetenv("LLM_X_ATTN_SPLITS");
    run_info m2 = chain_s(&s, s.ctx, MIXED, n, i1, l1);
    unsetenv("LLM_EXT_PROFILE");
    unsetenv("LLM_EXT_ROPE");
    printf("      knobs（注意力與 GEMV 一起取代）：最大 grid 預設 %u、64 段 %u、下一次載入 %u\n", m0.max_grid,
           m1.max_grid, m2.max_grid);
    ck(m0.ok && m1.ok && m2.ok && m1.max_grid == 128 && m2.max_grid == m0.max_grid &&
           m0.max_grid < m1.max_grid,
       "knobs：與 GEMV 轉接一起用時，每次 llm_load 都重新讀旋鈕（上一次的 64 段不留下來）");
    free(i0);
    free(i1);
    free(l0);
    free(l1);
}

int main(int argc, char **argv)
{
    setenv("LLM_SIM_OPS", "1", 1);
    unsetenv("LLM_EXT_PROFILE");
    unsetenv("LLM_EXT_SUBST");
    unsetenv("LLM_EXT_CENSUS");
    unsetenv("LLM_X_ATTN_SPLITS");
    unsetenv("LLM_X_ATTN_MINPOS");
    unsetenv("LLM_X_ATTN_WARPS");
    snprintf(cubin, sizeof(cubin), "%s/ops.cubin", argc > 1 ? argv[1] : "kuda/cubin");
    t_selftest();
    t_long();
    t_knobs();
    remove(MODEL);
    printf("x_attn_e2e: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
