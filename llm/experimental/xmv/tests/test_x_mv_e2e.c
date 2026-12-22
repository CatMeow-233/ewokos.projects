/*
 * test_x_mv_e2e.c - EXPERIMENTAL: the ops_x kernels x_q4k_mv, x_q6k_mv and
 * x_argmax installed through the launch hook (llm/experimental/engine/
 * llm_x_mv.inc) in place of q4k_gemvr, q6k_gemvr, q4k_gemv3r, q6k_gemv3r,
 * q4q6k_gemv3r and argmax_f32, end to end on the CPU sim.
 *
 * argv[1]: the kuda/cubin directory (the engine's cubin path; LLM_SIM_OPS=1).
 *
 * On the sim the ops_x kernels run their C twins, which use the stable
 * twins' float order, so logits are expected to be identical; the test
 * requires greedy ids identical, |Δlogit| <= 1e-5 max|logit|, and that the
 * substituted kernels ran
 * (census).  It does not say anything about the GPU bodies (those are
 * checked in kuda/experimental/ops/tests/test_x_mv_emu.cpp).
 *
 *   selftest  the 14 selftest models (7 families, F32 and quantised):
 *             8 llm_step logits plus 12 greedy ids from llm_generate_ids
 *             (device argmax path) with and without LLM_EXT_SUBST;
 *   shapes    llama models that reach every adapter path: q4q6k_gemv3r
 *             (fixed geometry: the adapter's own launches plus an empty
 *             one), q6k_gemvr with 144..256 groups (2-D launch, same) and
 *             1-D Q6_K heads, q4k_gemv3r;
 *   options   LLM_EXT_MV_KS=1|2|4 and LLM_EXT_MV3=split keep the results
 *             and change the launches the census sees (with the sm120
 *             profile, split rope and no ffn_an, so that q4k_gemv3r runs).
 *
 * Last line: "x_mv_e2e: N passed, M failed".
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
static const char *MODEL = "x_mv_e2e_model.gguf";
static const char *SUBST =
    "q4k_gemvr=x_q4k_mv,q6k_gemvr=x_q6k_mv,q4k_gemv3r=x_q4k_mv,q6k_gemv3r=x_q6k_mv,"
    "q4q6k_gemv3r=x_q4k_mv,argmax_f32=x_argmax";

#define NSTEP 8
#define NGEN 12

static void ck(int ok, const char *what)
{
    if (ok) {
        n_pass++;
    } else {
        n_fail++;
        printf("失敗 %s\n", what);
    }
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
    int ok;
    float *lg;                /* NSTEP x V */
    int ids[64], nids;
    unsigned long x4, x6, xam;  /* census records of each ops_x kernel */
    unsigned long noop;       /* hook launches the adapter turned into N = 0 */
    unsigned long direct;     /* the adapter's own launches */
    unsigned long total;
} run_out;

static const int prompt[] = { 1, 7, 3, 12 };

static void run(const hs_spec *s, int subst, run_out *o)
{
    memset(o, 0, sizeof(*o));
    if (subst)
        setenv("LLM_EXT_SUBST", SUBST, 1);
    else
        unsetenv("LLM_EXT_SUBST");
    if (hs_write(s, MODEL) != 0) {
        printf("寫不出測試模型 %s\n", MODEL);
        return;
    }
    llm_engine *e = llm_load(MODEL, cubin, s->ctx);
    unsetenv("LLM_EXT_SUBST");
    if (!e)
        return;
    o->lg = calloc((size_t)NSTEP * s->V, sizeof(float));
    if (!o->lg) {
        llm_free(e);
        return;
    }
    llm_ext_census_start(1u << 16, 0);
    o->ok = 1;
    for (int i = 0; i < NSTEP && o->ok; i++)
        if (llm_step(e, prompt[i % 4], i, o->lg + (size_t)i * s->V) != 0)
            o->ok = 0;
    llm_params p;
    memset(&p, 0, sizeof(p));
    p.max_tokens = NGEN;
    p.out_ids = o->ids;
    p.n_out_ids = &o->nids;
    p.out_ids_cap = 64;
    llm_set_ignore_eos(1);
    llm_stats st;
    memset(&st, 0, sizeof(st));
    if (o->ok && llm_generate_ids(e, prompt, 4, &p, &st) != 0)
        o->ok = 0;
    llm_ext_census_stop();
    for (size_t i = 0; i < llm_ext_census_count(); i++) {
        llm_ext_census_rec r;
        llm_ext_census_get(i, &r);
        o->total++;
        if (!r.xname)
            continue;
        if (strcmp(r.xname, "x_q4k_mv") == 0)
            o->x4++;
        else if (strcmp(r.xname, "x_q6k_mv") == 0)
            o->x6++;
        else if (strcmp(r.xname, "x_argmax") == 0)
            o->xam++;
        /* the adapter's own launches carry no scalars; an empty hook launch
         * keeps the requested geometry (not block 128) */
        if (r.nscalar < 0)
            o->direct++;
        else if (strcmp(r.xname, "x_argmax") != 0 && r.block[0] != 128)
            o->noop++;
    }
    llm_ext_census_clear();
    llm_free(e);
}

static int same_ids(const run_out *a, const run_out *b)
{
    return a->nids == b->nids && a->nids == NGEN && memcmp(a->ids, b->ids, sizeof(a->ids)) == 0;
}

static void t_selftest(void)
{
    int all_ok = 1, all_ids = 1, all_used = 1, am_used = 1;
    double worst = 0;
    for (int f = 0; f < HS_NFAM; f++)
        for (int qz = 0; qz <= 1; qz++) {
            hs_spec s = hs_selftest(f, qz);
            run_out a, b;
            run(&s, 0, &a);
            run(&s, 1, &b);
            all_ok &= a.ok && b.ok;
            if (a.ok && b.ok) {
                all_ids &= same_ids(&a, &b);
                double d = rel_diff(a.lg, b.lg, (size_t)NSTEP * s.V);
                worst = d > worst ? d : worst;
                if (qz)
                    all_used &= b.x4 + b.x6 > 0;
                am_used &= b.xam > 0;
            }
            free(a.lg);
            free(b.lg);
        }
    ck(all_ok, "selftest：14 個模型（有無取代）都載入並跑完");
    ck(all_ids, "selftest：貪婪 ids（裝置 argmax 路徑）與穩定版相同");
    printf("      selftest：logit 最大差 / max|logit| = %.3e\n", worst);
    ck(worst <= 1e-5, "selftest：logits 在 max|logit| 的 1e-5 以內");
    ck(all_used, "selftest：量化模型都發射了 x_q4k_mv 或 x_q6k_mv");
    ck(am_used, "selftest：每個模型的 argmax_f32 都由 x_argmax 執行");
}

typedef struct {
    int E, H, KV, HD, FF, V, L;
    int q6[2];
    int fam;       /* hs_fams index */
    int split;     /* LLM_EXT_PROFILE=sm120, LLM_EXT_FFN_AN=0, LLM_EXT_ROPE=split */
    const char *what;
} shape;

/* the profile that routes q/k/v and gate/up of an all-Q4_K llama through
 * q4k_gemv3r (no fused rope, no ffn_an) */
static void profile_split(int on)
{
    if (on) {
        setenv("LLM_EXT_PROFILE", "sm120", 1);
        setenv("LLM_EXT_FFN_AN", "0", 1);
        setenv("LLM_EXT_ROPE", "split", 1);
    } else {
        unsetenv("LLM_EXT_PROFILE");
        unsetenv("LLM_EXT_FFN_AN");
        unsetenv("LLM_EXT_ROPE");
    }
}

static void t_shapes(void)
{
    static const shape sh[] = {
        /* qwen2 (q/k/v bias: no fused rope), v Q6_K: q/k/v through
         * q4q6k_gemv3r (fixed geometry) */
        { 512, 8, 2, 64, 512, 512, 2, { 1, 1 }, 2, 0, "q4q6k_gemv3r（固定幾何）" },
        /* all Q4_K layers, split rope and no ffn_an: q/k/v and gate/up
         * through q4k_gemv3r, Q6_K head */
        { 512, 8, 2, 64, 768, 1000, 2, { 0, 0 }, 0, 1, "q4k_gemv3r 與 Q6_K 輸出層" },
        /* Q6_K down with N = E = 2304 rows (144 groups): 2-D q6k_gemvr */
        { 2304, 18, 6, 128, 256, 256, 1, { 1, 0 }, 0, 0, "q6k_gemvr 2-D（144 群）" },
    };
    for (size_t k = 0; k < sizeof(sh) / sizeof(sh[0]); k++) {
        const shape *z = &sh[k];
        hs_spec s = hs_llama_mix(z->E, z->H, z->KV, z->HD, z->FF, z->V, z->L, z->q6, 40);
        s.fam = &hs_fams[z->fam];
        run_out a, b;
        profile_split(z->split);
        run(&s, 0, &a);
        run(&s, 1, &b);
        profile_split(0);
        char m[256];
        double d = a.ok && b.ok ? rel_diff(a.lg, b.lg, (size_t)NSTEP * s.V) : 1;
        printf("      %s：logit 差 %.2e，x_q4k_mv %lu、x_q6k_mv %lu、x_argmax %lu 筆，"
               "轉接函式自己發射 %lu、空發射 %lu，總共 %lu 筆（穩定版 %lu）\n",
               z->what, d, b.x4, b.x6, b.xam, b.direct, b.noop, b.total, a.total);
        snprintf(m, sizeof m, "%s：ids 相同、logits 在 1e-5 以內", z->what);
        ck(a.ok && b.ok && same_ids(&a, &b) && d <= 1e-5, m);
        snprintf(m, sizeof m, "%s：取代的核心有發射", z->what);
        ck(b.x4 > 0 && b.x6 > 0 && b.xam > 0, m);
        if (k != 1) {
            snprintf(m, sizeof m, "%s：固定幾何的發射由轉接函式自己做，hook 的那次是空發射", z->what);
            ck(b.direct > 0 && b.noop > 0 && b.noop <= b.direct &&
                   b.total == a.total + b.direct, m);
        }
        free(a.lg);
        free(b.lg);
    }
}

static void t_options(void)
{
    static const int q6[2] = { 0, 0 };
    hs_spec s = hs_llama_mix(512, 8, 2, 64, 768, 1000, 2, q6, 40);
    run_out a, b;
    profile_split(1);
    run(&s, 1, &a);
    static const char *ks[] = { "1", "2", "4" };
    for (int i = 0; i < 3; i++) {
        setenv("LLM_EXT_MV_KS", ks[i], 1);
        run(&s, 1, &b);
        char m[160];
        snprintf(m, sizeof m, "options：LLM_EXT_MV_KS=%s 結果與預設逐位元相同", ks[i]);
        ck(a.ok && b.ok && same_ids(&a, &b) &&
               memcmp(a.lg, b.lg, sizeof(float) * (size_t)NSTEP * s.V) == 0, m);
        free(b.lg);
    }
    unsetenv("LLM_EXT_MV_KS");
    setenv("LLM_EXT_MV3", "split", 1);
    run(&s, 1, &b);
    unsetenv("LLM_EXT_MV3");
    printf("      options：LLM_EXT_MV3=split：x_q4k_mv %lu 筆（fused %lu），其中轉接函式自己發射 %lu\n",
           b.x4, a.x4, b.direct);
    ck(a.ok && b.ok && same_ids(&a, &b) &&
           memcmp(a.lg, b.lg, sizeof(float) * (size_t)NSTEP * s.V) == 0 && b.x4 > a.x4 &&
           b.direct > 0,
       "options：LLM_EXT_MV3=split 結果相同，q4k_gemv3r 拆成每個矩陣一次發射");
    profile_split(0);
    free(a.lg);
    free(b.lg);
}

int main(int argc, char **argv)
{
    setenv("LLM_SIM_OPS", "1", 1);
    unsetenv("LLM_EXT_PROFILE");
    unsetenv("LLM_EXT_SUBST");
    unsetenv("LLM_EXT_CENSUS");
    unsetenv("LLM_EXT_MV_KS");
    unsetenv("LLM_EXT_MV3");
    profile_split(0);
    snprintf(cubin, sizeof(cubin), "%s/ops.cubin", argc > 1 ? argv[1] : "kuda/cubin");
    t_selftest();
    t_shapes();
    t_options();
    remove(MODEL);
    printf("x_mv_e2e: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
