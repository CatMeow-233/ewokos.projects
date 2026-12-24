/*
 * test_hook.c - EXPERIMENTAL: tests of the launch and lookup hook of the
 * unity engine (llm/experimental/engine/llm_hook.inc, llm_ext.h).
 *
 * Runs on the CPU sim (KUDA_SIM build).  argv[1]: the kuda/cubin directory
 * (only used as the engine's cubin path; LLM_SIM_OPS=1 makes the sim engine
 * load its C descriptor, as tests/run.sh does).  X_MOD_SRC: the
 * llm/experimental directory (for tune/kernels.geom).
 *
 *   registry    the slot table agrees with tune/kernels.geom and with the
 *               parameter sizes of the stable sim descriptor;
 *   api         llm_ext_subst refusals;
 *   passthru    on every selftest family (F32 and quantised): no table, a
 *               census, and every slot substituted by an adapter that always
 *               declines give byte-identical logits and greedy ids, and the
 *               census sees exactly llm_launches() launches;
 *   census      per-layer launch counts of an 8B-shaped model (Q4-v 8,
 *               Q6-v 10, see step() in llm.c) and of a 1B-shaped one (5);
 *   regrid      q4k_gemvr substituted by the stable q4k_gemvr itself from a
 *               second module with twice the grid: logits identical, launches
 *               counted, census shows both geometries;
 *   argmax      a dummy ops_x argmax (test module, with hook scratch) takes
 *               argmax_f32: same ids, census and scratch counter agree with
 *               the launches; an adapter declining every other call;
 *   faults      invalid geometry -> launch error -> stable fallback; a fixed
 *               kernel re-gridded and a 2-D q6k_gemvr launch re-gridded ->
 *               adapter error -> stable fallback; results unchanged;
 *   install     q4k_gemm / q6k_gemm, absent from the stable module, are
 *               installed during the load (no stable fallback); when the
 *               module lacks the experimental kernel, the load message of
 *               such a slot does not claim a stable fallback;
 *   symbols     nm: one llm_load, and it is the hooked engine's.
 *
 * Last line: "hook: N passed, M failed".  Checks that cannot run on this
 * host print a line starting with "略過 ".
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <kuda.h>
#include <kuda_sim.h>
#include <llm.h>
#include <llm_ext.h>
#include "hook_syn.h"

static int n_pass, n_fail;
static char cubin[1024];

static void ck(int ok, const char *what)
{
    if (ok) {
        n_pass++;
    } else {
        n_fail++;
        printf("失敗 %s\n", what);
    }
}

static const char *MODEL = "hook_model.gguf";

static llm_engine *load(const hs_spec *s, int ctx)
{
    if (hs_write(s, MODEL) != 0) {
        printf("寫不出測試模型 %s\n", MODEL);
        return NULL;
    }
    return llm_load(MODEL, cubin, ctx);
}

/* ---- test kernel module ------------------------------------------------ */
static uint64_t rd64(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

/* x_test_argmax(x@0, n@8, out@16, scratch@24): argmax_f32's rule (ties keep
 * the lowest index, NaN never wins), plus a launch counter in scratch[0] */
static void inv_test_argmax(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    const float *x = (const float *)(uintptr_t)rd64(b);
    int n;
    memcpy(&n, b + 8, 4);
    int *out = (int *)(uintptr_t)rd64(b + 16);
    uint32_t *cnt = (uint32_t *)(uintptr_t)rd64(b + 24);
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    for (int i = 0; i < n; i++)
        if (x[i] > bv || (x[i] == bv && i < bi)) {
            bv = x[i];
            bi = i;
        }
    *out = bi;
    cnt[0]++;
}

static void inv_never(const void *packed)
{
    (void)packed;
    printf("失敗 x_test_never 被執行了\n");
    n_fail++;
}

static const struct kuda_sim_kernel test_kernels[] = {
    { "x_test_argmax", 4, { 8, 4, 8, 8 }, inv_test_argmax, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "x_test_never", 1, { 8 }, inv_never, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
};
static const struct kuda_sim_module test_module = {
    KUDA_SIM_MODULE_MAGIC, sizeof(test_kernels) / sizeof(test_kernels[0]), test_kernels,
};

/* ---- adapters ---------------------------------------------------------- */
static int ad_decline(llm_ext_launch *L)
{
    (void)L;
    return LLM_EXT_ADAPT_STABLE;
}

typedef struct {
    unsigned long calls;
    int every_other;     /* decline odd calls */
    int bad_block;       /* invalid block size */
    CUdeviceptr scratch;
} argmax_ctl;

static int ad_argmax(llm_ext_launch *L)
{
    argmax_ctl *c = (argmax_ctl *)L->user;
    if (L->scratch_need == 0 && L->scratch_bytes < 64) {
        L->scratch_need = 64;
        return LLM_EXT_ADAPT_LAUNCH;   /* the hook grows scratch and calls again */
    }
    c->calls++;
    if (c->every_other && (c->calls & 1))
        return LLM_EXT_ADAPT_STABLE;
    c->scratch = L->scratch;
    for (int k = 0; k < 3; k++)
        L->pv[k] = L->params[k];
    L->pv[3] = &L->scratch;
    L->params = L->pv;
    L->grid[0] = 4;
    L->block[0] = c->bad_block ? 4096 : 256;
    return LLM_EXT_ADAPT_LAUNCH;
}

/* twice the grid, same kernel body (the stable twin from a second module) */
static int ad_double(llm_ext_launch *L)
{
    if (L->grid[1] != 1)
        return LLM_EXT_ADAPT_STABLE;
    L->grid[0] *= 2;
    return LLM_EXT_ADAPT_LAUNCH;
}

/* re-grids every launch (for fixed kernels and 2-D launches: an error) */
static int ad_regrid_all(llm_ext_launch *L)
{
    L->grid[0] += 1;
    return LLM_EXT_ADAPT_LAUNCH;
}

/* launches the same kernel name from the second module, geometry unchanged */
static int ad_same(llm_ext_launch *L)
{
    (void)L;
    return LLM_EXT_ADAPT_LAUNCH;
}

/* ---- helpers ----------------------------------------------------------- */
typedef struct {
    float *lg;       /* nsteps * V logits */
    int ids[64];
    int nids;
    unsigned long launches, census;
} run_out;

static const int prompt[] = { 1, 7, 3, 9, 1, 7 };
#define NPROMPT ((int)(sizeof(prompt) / sizeof(prompt[0])))
#define NSTEP 5

/* NSTEP logit steps, then greedy ids for `ngen` tokens */
static int run_model(llm_engine *e, int V, int ngen, run_out *o)
{
    memset(o->ids, 0, sizeof(o->ids));
    o->lg = calloc((size_t)NSTEP * V, sizeof(float));
    if (!o->lg)
        return -1;
    unsigned long l0 = llm_launches();
    unsigned long c0 = llm_ext_census_total();
    for (int i = 0; i < NSTEP; i++)
        if (llm_step(e, prompt[i % NPROMPT], i, o->lg + (size_t)i * V) != 0)
            return -1;
    llm_params p;
    memset(&p, 0, sizeof(p));
    p.max_tokens = ngen;
    p.out_ids = o->ids;
    o->nids = 0;
    p.n_out_ids = &o->nids;
    p.out_ids_cap = 64;
    llm_set_ignore_eos(1);
    llm_stats st;
    memset(&st, 0, sizeof(st));
    if (llm_generate_ids(e, prompt, NPROMPT, &p, &st) != 0)
        return -1;
    llm_ext_reset_decode_state(e);
    o->launches = llm_launches() - l0;
    o->census = llm_ext_census_total() - c0;
    return 0;
}

static int same_out(const run_out *a, const run_out *b, int V)
{
    return a->nids == b->nids && memcmp(a->ids, b->ids, sizeof(a->ids)) == 0 &&
           memcmp(a->lg, b->lg, (size_t)NSTEP * V * sizeof(float)) == 0;
}

/* ---- registry ---------------------------------------------------------- */
static void t_registry(void)
{
    static const char *const want[] = {
        "q4k_gemvr", "q6k_gemvr", "q4k_gemv3r", "q4q6k_gemv3r", "attention_decode_gqa3",
        "attention_decode_gqa3_hd64", "attention_decode_gqa2", "attention_decode_gqa2w",
        "argmax_f32", "q4k_gemm", "q6k_gemm",
    };
    for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); i++) {
        char m[160];
        snprintf(m, sizeof(m), "registry：槽位 %s 有登記", want[i]);
        ck(llm_ext_slot_info(want[i], NULL, NULL) == 0, m);
    }
    ck(llm_ext_slot_info("rmsnorm", NULL, NULL) == -1, "registry：沒登記的 rmsnorm 查不到");
    ck(llm_ext_slot_name(llm_ext_slot_count()) == NULL, "registry：超出範圍的索引是 NULL");

    /* abi against the stable sim descriptor's parameter sizes */
    int nsim = 0;
    for (int i = 0; i < llm_ext_slot_count(); i++) {
        const char *nm = llm_ext_slot_name(i), *abi = NULL, *geom = NULL;
        llm_ext_slot_info(nm, &abi, &geom);
        for (unsigned k = 0; k < kuda_sim_module_ops.nkernels; k++) {
            const struct kuda_sim_kernel *sk = &kuda_sim_module_ops.kernels[k];
            if (strcmp(sk->name, nm) != 0)
                continue;
            int ok = strlen(abi) == sk->nparams;
            for (unsigned j = 0; ok && j < sk->nparams; j++)
                ok = sk->param_size[j] == (abi[j] == 'p' ? 8 : 4);
            char m[200];
            snprintf(m, sizeof(m), "registry：%s 的參數表 %s 與模擬描述表的大小一致", nm, abi);
            ck(ok, m);
            nsim++;
        }
    }
    ck(nsim >= 12, "registry：至少 12 個槽位在模擬描述表裡有對照");

    /* tune/kernels.geom */
    const char *src = getenv("X_MOD_SRC");
    if (!src || !*src) {
        printf("略過 registry：沒有 X_MOD_SRC，無法比對 tune/kernels.geom\n");
        return;
    }
    char path[1200];
    snprintf(path, sizeof(path), "%s/tune/kernels.geom", src);
    FILE *f = fopen(path, "r");
    ck(f != NULL, "registry：讀得到 tune/kernels.geom");
    if (!f)
        return;
    char line[512];
    int rows = 0, bad = 0;
    while (fgets(line, sizeof(line), f)) {
        char nm[128], abi[64], geom[32];
        if (line[0] == '#' || sscanf(line, "%127s %63s %31s", nm, abi, geom) != 3)
            continue;
        rows++;
        const char *a = NULL, *g = NULL;
        if (llm_ext_slot_info(nm, &a, &g) != 0 || strcmp(a, abi) != 0 || strcmp(g, geom) != 0) {
            printf("  kernels.geom：%s %s %s 與程式裡的登記不同\n", nm, abi, geom);
            bad++;
        }
    }
    fclose(f);
    ck(bad == 0 && rows == llm_ext_slot_count(),
       "registry：tune/kernels.geom 與 llm_hook.inc 的登記完全一致");
}

/* ---- api --------------------------------------------------------------- */
static void t_api(void)
{
    ck(llm_ext_api_version() == LLM_EXT_API_VERSION, "api：實作與標頭的版本一致");
    ck(llm_ext_subst("rmsnorm", "x", ad_decline, NULL) == -1, "api：不是槽位的名稱被拒絕");
    ck(llm_ext_subst("argmax_f32", "x", NULL, NULL) == -1, "api：沒有轉接函式被拒絕");
    ck(llm_ext_subst("argmax_f32", "", ad_decline, NULL) == -1, "api：空的實驗核心名稱被拒絕");
    llm_ext_subst_info inf;
    ck(llm_ext_subst_get("argmax_f32", &inf) == -1, "api：沒要求的槽位查不到");
    ck(llm_ext_census_start(0, 0) == -1, "api：容量 0 的統計被拒絕");
    hs_spec s = hs_selftest(0, 1);
    llm_engine *e = load(&s, 16);
    ck(e != NULL, "api：載入測試模型");
    if (!e)
        return;
    ck(llm_ext_subst("argmax_f32", "x", ad_decline, NULL) == -1, "api：載入後不能再要求取代");
    ck(llm_ext_subst_clear() == -1, "api：載入後不能清除取代表");
    ck(llm_ext_subst_module(NULL, &test_module) == -1, "api：載入後不能換實驗核心模組");
    llm_free(e);
    ck(llm_ext_subst_module("a.cubin", &test_module) == -1, "api：路徑與描述表不能同時給");
}

/* ---- pass-through ------------------------------------------------------ */
static void t_passthru(void)
{
    for (int f = 0; f < HS_NFAM; f++) {
        for (int q = 0; q < 2; q++) {
            hs_spec s = hs_selftest(f, q);
            char tag[96], m[200];
            snprintf(tag, sizeof(tag), "%s %s", hs_fams[f].arch, q ? "量化" : "F32");
            run_out a, b, c;
            memset(&a, 0, sizeof(a));
            memset(&b, 0, sizeof(b));
            memset(&c, 0, sizeof(c));
            int ok = 1;
            /* a: no table, no census */
            llm_engine *e = load(&s, 32);
            ok = e && run_model(e, s.V, 8, &a) == 0;
            if (e)
                llm_free(e);
            /* b: census (the hook's slow path) */
            ok = ok && llm_ext_census_start(1 << 16, 0) == 0;
            e = ok ? load(&s, 32) : NULL;
            ok = e && run_model(e, s.V, 8, &b) == 0;
            if (e)
                llm_free(e);
            llm_ext_census_stop();
            /* c: every slot substituted, every launch declined */
            llm_ext_subst_module(NULL, &test_module);
            /* not q4k_gemm / q6k_gemm: installing them changes the engine's
             * batch sizes, and without a stable kernel they cannot decline */
            for (int i = 0; ok && i < llm_ext_slot_count(); i++)
                if (strcmp(llm_ext_slot_name(i), "q4k_gemm") != 0 &&
                    strcmp(llm_ext_slot_name(i), "q6k_gemm") != 0)
                    ok = llm_ext_subst(llm_ext_slot_name(i), "x_test_never", ad_decline,
                                       NULL) == 0;
            e = ok ? load(&s, 32) : NULL;
            ok = e && run_model(e, s.V, 8, &c) == 0;
            unsigned long declined = 0, launched = 0;
            int resolved = 0;
            for (int i = 0; i < llm_ext_slot_count(); i++) {
                llm_ext_subst_info inf;
                if (llm_ext_subst_get(llm_ext_slot_name(i), &inf) == 0) {
                    declined += inf.declined;
                    launched += inf.launched;
                    resolved += inf.resolved;
                }
            }
            if (e)
                llm_free(e);
            llm_ext_subst_clear();
            llm_ext_subst_module(NULL, NULL);
            snprintf(m, sizeof(m), "passthru %s：三種執行都跑完", tag);
            ck(ok, m);
            if (!ok)
                goto next;
            snprintf(m, sizeof(m), "passthru %s：統計開著時 logits 與 ids 逐位元相同", tag);
            ck(same_out(&a, &b, s.V), m);
            snprintf(m, sizeof(m), "passthru %s：全部槽位取代但都退回時 logits 與 ids 逐位元相同", tag);
            ck(same_out(&a, &c, s.V), m);
            snprintf(m, sizeof(m), "passthru %s：統計次數＝llm_launches（%lu）", tag, b.launches);
            ck(b.census == b.launches && b.launches > 0, m);
            snprintf(m, sizeof(m), "passthru %s：取代後的發射次數不變（%lu）", tag, c.launches);
            ck(c.launches == a.launches, m);
            snprintf(m, sizeof(m), "passthru %s：有槽位接上、實驗核心一次都沒跑（退回 %lu 次）", tag,
                     declined);
            ck(resolved > 0 && launched == 0 && (q == 0 || declined > 0), m);
        next:
            free(a.lg);
            free(b.lg);
            free(c.lg);
        }
    }
}

/* ---- census ------------------------------------------------------------ */
/* launches of one llm_step at position 2 */
static long step_launches(const hs_spec *s, int dump)
{
    llm_engine *e = load(s, 16);
    if (!e)
        return -1;
    float *lg = malloc(sizeof(float) * (size_t)s->V);
    long n = -1;
    if (lg && llm_step(e, 1, 0, lg) == 0 && llm_step(e, 2, 1, lg) == 0 &&
        llm_ext_census_start(4096, 0) == 0) {
        if (llm_step(e, 3, 2, lg) == 0)
            n = (long)llm_ext_census_total();
        llm_ext_census_stop();
        for (size_t i = 0; dump && i < llm_ext_census_count(); i++) {
            llm_ext_census_rec r;
            llm_ext_census_get(i, &r);
            printf("    %-28s grid %u block %u\n", r.name, r.grid[0], r.block[0]);
        }
    }
    free(lg);
    llm_free(e);
    return n;
}

static void t_census(void)
{
    static const int q4[2] = { 0, 0 }, q6[2] = { 1, 1 };
    /* 8B-like: E > 2560 (no fused add+norm q/k/v), G = 4, hd 128 */
    hs_spec m1 = hs_llama_mix(3072, 24, 6, 128, 1024, 256, 1, q4, 16);
    hs_spec m2 = hs_llama_mix(3072, 24, 6, 128, 1024, 256, 2, q4, 16);
    hs_spec m3 = hs_llama_mix(3072, 24, 6, 128, 1024, 256, 2, q6, 16);
    printf("  census：8B 形狀，Q6_K v/down 的兩層：\n");
    long t1 = step_launches(&m1, 0), t2 = step_launches(&m2, 0), t3 = step_launches(&m3, 1);
    long a = t2 - t1, base = t1 - a, b = (t3 - base) / 2;
    printf("  census：8B 形狀每層 %ld 次（Q4_K v）、%ld 次（Q6_K v），層外 %ld 次\n", a, b, base);
    ck(t1 > 0 && t2 > 0 && t3 > 0, "census：三個 8B 形狀模型都跑完");
    ck(a == 8, "census：8B 形狀 Q4_K v 的層每層 8 次發射");
    ck(b == 10 && (t3 - base) % 2 == 0, "census：8B 形狀 Q6_K v 的層每層 10 次發射");
    ck(base == 3, "census：8B 形狀層外 3 次（嵌入、第一個 norm、lm_head）");
    /* 1B-like: E 2048, G 4, hd 64 */
    hs_spec n1 = hs_llama_mix(2048, 32, 8, 64, 1024, 256, 1, q4, 16);
    hs_spec n2 = hs_llama_mix(2048, 32, 8, 64, 1024, 256, 2, q4, 16);
    long u1 = step_launches(&n1, 0), u2 = step_launches(&n2, 0);
    printf("  census：1B 形狀每層 %ld 次\n", u2 - u1);
    ck(u1 > 0 && u2 - u1 == 5, "census：1B 形狀每層 5 次發射");

    /* scalars of known kernels are recorded, timing mode times */
    hs_spec s = hs_selftest(0, 1);
    llm_engine *e = load(&s, 16);
    int seen = 0, scal_ok = 1, timed = 0;
    if (e) {
        float lg[256];
        llm_ext_census_start(256, 1);
        llm_step(e, 1, 0, lg);
        llm_ext_census_stop();
        for (size_t i = 0; i < llm_ext_census_count(); i++) {
            llm_ext_census_rec r;
            llm_ext_census_get(i, &r);
            if (r.ms > 0)
                timed++;
            if (strcmp(r.name, "q4k_gemvr") == 0) {
                seen++;
                int N, K;
                memcpy(&N, &r.scalar[0], 4);
                memcpy(&K, &r.scalar[1], 4);
                scal_ok &= r.nscalar == 2 && r.stype[0] == 'i' && N > 0 && K > 0 && K % 256 == 0;
            }
        }
        llm_free(e);
    }
    ck(seen > 0 && scal_ok, "census：q4k_gemvr 記下 N 與 K");
    ck(timed > 0, "census：計時模式有記下時間");
    llm_ext_census_clear();
    ck(llm_ext_census_count() == 0 && llm_ext_census_total() == 0, "census：清除後是空的");
}

/* ---- regrid with the stable body --------------------------------------- */
static void t_regrid(void)
{
    hs_spec s = hs_selftest(0, 1);
    run_out a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    llm_engine *e = load(&s, 32);
    int ok = e && run_model(e, s.V, 8, &a) == 0;
    if (e)
        llm_free(e);
    /* the "ops_x" module is the stable descriptor itself */
    llm_ext_subst_module(NULL, &kuda_sim_module_ops);
    llm_ext_subst("q4k_gemvr", "q4k_gemvr", ad_double, NULL);
    llm_ext_census_start(1 << 16, 0);
    e = ok ? load(&s, 32) : NULL;
    ok = e && run_model(e, s.V, 8, &b) == 0;
    llm_ext_subst_info inf;
    memset(&inf, 0, sizeof(inf));
    llm_ext_subst_get("q4k_gemvr", &inf);
    int moved = 0, recs = 0;
    for (size_t i = 0; i < llm_ext_census_count(); i++) {
        llm_ext_census_rec r;
        llm_ext_census_get(i, &r);
        if (strcmp(r.name, "q4k_gemvr") != 0)
            continue;
        recs++;
        moved += r.xname && r.grid[0] == 2 * r.req_grid[0];
    }
    llm_ext_census_stop();
    if (e)
        llm_free(e);
    llm_ext_subst_clear();
    llm_ext_subst_module(NULL, NULL);
    ck(ok, "regrid：兩次執行都跑完");
    ck(ok && same_out(&a, &b, s.V), "regrid：grid 加倍的 q4k_gemvr 給出逐位元相同的 logits 與 ids");
    ck(inf.resolved && inf.has_stable && !inf.failed && inf.launched > 0,
       "regrid：取代生效、有穩定版退路、沒有失敗");
    ck(recs > 0 && (unsigned long)moved == inf.launched && b.launches == a.launches,
       "regrid：統計裡每一次取代的發射都是兩倍的 grid，總發射次數不變");
    free(a.lg);
    free(b.lg);
}

/* ---- dummy argmax ------------------------------------------------------ */
static void t_argmax(void)
{
    hs_spec s = hs_selftest(0, 1);
    run_out a, b, c, d;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    memset(&c, 0, sizeof(c));
    memset(&d, 0, sizeof(d));
    llm_engine *e = load(&s, 32);
    int ok = e && run_model(e, s.V, 12, &a) == 0;
    if (e)
        llm_free(e);

    for (int mode = 0; mode < 3; mode++) {
        argmax_ctl ctl;
        memset(&ctl, 0, sizeof(ctl));
        ctl.every_other = mode == 1;
        ctl.bad_block = mode == 2;
        run_out *o = mode == 0 ? &b : mode == 1 ? &c : &d;
        llm_ext_subst_module(NULL, &test_module);
        llm_ext_subst("argmax_f32", "x_test_argmax", ad_argmax, &ctl);
        llm_ext_census_start(1 << 16, 0);
        e = ok ? load(&s, 32) : NULL;
        int ok2 = e && run_model(e, s.V, 12, o) == 0;
        llm_ext_subst_info inf;
        memset(&inf, 0, sizeof(inf));
        llm_ext_subst_get("argmax_f32", &inf);
        uint32_t cnt = 0;
        if (ok2 && ctl.scratch)
            kuMemcpyDtoH_v2(&cnt, ctl.scratch, 4);
        unsigned long recs = 0, sub_recs = 0;
        int geom_ok = 1;
        for (size_t i = 0; i < llm_ext_census_count(); i++) {
            llm_ext_census_rec r;
            llm_ext_census_get(i, &r);
            if (strcmp(r.name, "argmax_f32") != 0)
                continue;
            recs++;
            if (r.xname) {
                sub_recs++;
                geom_ok &= r.grid[0] == 4 && r.block[0] == 256 && r.req_grid[0] == 1 &&
                           r.req_block[0] == 1024 && r.result == 0;
            } else {
                geom_ok &= r.grid[0] == 1 && r.block[0] == 1024;
            }
        }
        llm_ext_census_stop();
        if (e)
            llm_free(e);
        llm_ext_subst_clear();
        llm_ext_subst_module(NULL, NULL);
        static const char *const tag[] = { "取代", "隔次退回", "錯誤的區塊大小" };
        char m[200];
        snprintf(m, sizeof(m), "argmax（%s）：跑完", tag[mode]);
        ck(ok2, m);
        if (!ok2)
            continue;
        snprintf(m, sizeof(m), "argmax（%s）：ids 與穩定版相同", tag[mode]);
        ck(o->nids == a.nids && memcmp(o->ids, a.ids, sizeof(a.ids)) == 0 && a.nids == 12, m);
        if (mode == 0) {
            ck(inf.resolved && inf.has_stable && inf.launched > 0 && inf.declined == 0 &&
               !inf.failed, "argmax（取代）：每次都由實驗核心執行");
            ck(sub_recs == inf.launched && recs == inf.launched && geom_ok,
               "argmax（取代）：統計看到改過的 grid／block 與原本要求的 1×1024");
            ck(cnt == inf.launched, "argmax（取代）：hook 的暫存區計數＝發射次數（從零開始）");
        } else if (mode == 1) {
            ck(inf.launched > 0 && inf.declined > 0 && inf.launched + inf.declined == ctl.calls &&
               sub_recs == inf.launched && recs == ctl.calls && geom_ok,
               "argmax（隔次退回）：退回的那幾次跑穩定版，統計分得出來");
            ck(cnt == inf.launched, "argmax（隔次退回）：暫存區計數只算實驗核心");
        } else {
            ck(inf.failed && inf.last_error > 0 && inf.launched == 0 && sub_recs == 1 &&
               inf.fallbacks == recs - 1 && recs > 1,
               "argmax（錯誤的區塊大小）：發射失敗、記下錯誤、這次與之後全部退回穩定版");
            ck(cnt == 0, "argmax（錯誤的區塊大小）：實驗核心沒有執行");
        }
    }
    free(a.lg);
    free(b.lg);
    free(c.lg);
    free(d.lg);
}

/* ---- geometry rules ---------------------------------------------------- */
static void t_faults(void)
{
    /* a fixed kernel: q4k_ffn_an on a 1B-shaped layer */
    static const int q4[1] = { 0 };
    hs_spec s1 = hs_llama_mix(2048, 32, 8, 64, 1024, 256, 1, q4, 16);
    /* a 2-D q6k_gemvr: Q6_K head with 4096 rows (256 groups) */
    hs_spec s2 = hs_llama_mix(256, 4, 2, 64, 512, 4096, 1, q4, 16);
    static const char *const kn[2] = { "q4k_ffn_an", "q6k_gemvr" };
    for (int t = 0; t < 2; t++) {
        const hs_spec *s = t == 0 ? &s1 : &s2;
        float *ref = calloc((size_t)s->V * 3, sizeof(float));
        float *got = calloc((size_t)s->V * 3, sizeof(float));
        int ok = ref && got;
        llm_engine *e = ok ? load(s, 16) : NULL;
        for (int i = 0; e && i < 3; i++)
            ok &= llm_step(e, prompt[i], i, ref + (size_t)i * s->V) == 0;
        if (e)
            llm_free(e);
        for (int adapter = 0; adapter < 2; adapter++) {
            llm_ext_subst_module(NULL, &kuda_sim_module_ops);
            llm_ext_subst(kn[t], kn[t], adapter ? ad_same : ad_regrid_all, NULL);
            llm_ext_census_start(1 << 14, 0);
            e = ok ? load(s, 16) : NULL;
            int ok2 = e != NULL;
            for (int i = 0; e && i < 3; i++)
                ok2 &= llm_step(e, prompt[i], i, got + (size_t)i * s->V) == 0;
            unsigned long n2d = 0;
            for (size_t i = 0; i < llm_ext_census_count(); i++) {
                llm_ext_census_rec r;
                llm_ext_census_get(i, &r);
                n2d += strcmp(r.name, kn[t]) == 0 && r.req_grid[1] > 1;
            }
            llm_ext_census_stop();
            llm_ext_subst_info inf;
            memset(&inf, 0, sizeof(inf));
            llm_ext_subst_get(kn[t], &inf);
            if (e)
                llm_free(e);
            llm_ext_subst_clear();
            llm_ext_subst_module(NULL, NULL);
            char m[200];
            snprintf(m, sizeof(m), "faults %s（%s）：logits 與沒有取代時逐位元相同", kn[t],
                     adapter ? "同樣的幾何" : "改 grid");
            ck(ok2 && memcmp(ref, got, (size_t)s->V * 3 * sizeof(float)) == 0, m);
            if (adapter == 0) {
                snprintf(m, sizeof(m), "faults %s：改幾何被當成轉接錯誤，退回穩定版", kn[t]);
                ck(inf.resolved && inf.failed && inf.last_error == -1 && inf.launched == 0 &&
                   inf.fallbacks > 0, m);
            } else {
                snprintf(m, sizeof(m), "faults %s：幾何不變時照常取代", kn[t]);
                ck(inf.resolved && !inf.failed && inf.launched > 0, m);
            }
            if (t == 1) {
                snprintf(m, sizeof(m), "faults q6k_gemvr：模型真的走了二維的 split-K 發射（%lu 次）", n2d);
                ck(n2d > 0, m);
            }
        }
        free(ref);
        free(got);
    }
}

/* ---- early install ----------------------------------------------------- */
static void t_install(void)
{
    hs_spec s = hs_selftest(0, 1);
    llm_ext_subst_module(NULL, &test_module);
    llm_ext_subst("q4k_gemm", "x_test_never", ad_decline, NULL);
    llm_ext_subst("q6k_gemm", "x_test_never", ad_decline, NULL);
    llm_engine *e = load(&s, 16);
    llm_ext_subst_info a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    llm_ext_subst_get("q4k_gemm", &a);
    llm_ext_subst_get("q6k_gemm", &b);
    float lg[256];
    int ok = e && llm_step(e, 1, 0, lg) == 0;
    if (e)
        llm_free(e);
    llm_ext_subst_clear();
    llm_ext_subst_module(NULL, NULL);
    ck(ok, "install：裝上 q4k_gemm／q6k_gemm 之後單步照常");
    ck(a.resolved && !a.has_stable && b.resolved && !b.has_stable,
       "install：穩定版沒有的 q4k_gemm／q6k_gemm 在載入時就交給引擎");

    /* a missing ops_x kernel leaves the stable kernel in place */
    llm_ext_subst_module(NULL, &test_module);
    llm_ext_subst("argmax_f32", "x_no_such_kernel", ad_decline, NULL);
    e = load(&s, 16);
    memset(&a, 0, sizeof(a));
    llm_ext_subst_get("argmax_f32", &a);
    if (e)
        llm_free(e);
    llm_ext_subst_clear();
    llm_ext_subst_module(NULL, NULL);
    ck(e && !a.resolved, "install：模組裡沒有的實驗核心不會接上");

    /* the same for a slot with no stable kernel: the load message must not
     * promise a stable fallback (stdout of the load, through a temp file) */
    char out[8192] = "";
    FILE *tf = tmpfile();
    int sv = tf ? dup(1) : -1;
    llm_ext_subst_module(NULL, &test_module);
    llm_ext_subst("q4k_gemm", "x_no_such_kernel", ad_decline, NULL);
    fflush(stdout);
    if (sv >= 0)
        dup2(fileno(tf), 1);
    e = load(&s, 16);
    fflush(stdout);
    if (sv >= 0) {
        dup2(sv, 1);
        close(sv);
    }
    memset(&a, 0, sizeof(a));
    llm_ext_subst_get("q4k_gemm", &a);
    if (e)
        llm_free(e);
    llm_ext_subst_clear();
    llm_ext_subst_module(NULL, NULL);
    if (tf) {
        rewind(tf);
        size_t n = fread(out, 1, sizeof(out) - 1, tf);
        out[n] = 0;
        fclose(tf);
    }
    ck(e && !a.resolved && !a.has_stable &&
           strstr(out, "實驗核心模組沒有 x_no_such_kernel，穩定版模組也沒有 q4k_gemm") &&
           strstr(out, "實驗核心模組沒有這個核心，穩定版模組也沒有：槽位不用") &&
           !strstr(out, "q4k_gemm 照用穩定版"),
       "install：沒有穩定版核心的槽位找不到實驗核心時，載入訊息不說照用穩定版");

    /* environment: LLM_EXT_SUBST has no built-in adapters yet (every slot is
     * empty), LLM_EXT_CENSUS starts a census at load */
    setenv("LLM_EXT_SUBST", "argmax_f32=x_test_argmax,rmsnorm=x,noequals", 1);
    setenv("LLM_EXT_CENSUS", "1", 1);
    llm_ext_census_stop();
    e = load(&s, 16);
    int st_ok = e && llm_step(e, 1, 0, lg) == 0;
    unsigned long seen = llm_ext_census_total();
    ck(st_ok && llm_ext_subst_get("argmax_f32", &a) == -1,
       "install：LLM_EXT_SUBST 指到沒有轉接函式的槽位時不取代，照常執行");
    ck(st_ok && seen > 0, "install：LLM_EXT_CENSUS=1 讓 llm_load 開始記錄");
    if (e)
        llm_free(e);
    unsetenv("LLM_EXT_SUBST");
    unsetenv("LLM_EXT_CENSUS");
    llm_ext_census_stop();
    llm_ext_census_clear();
}

/* ---- symbols ----------------------------------------------------------- */
static void t_symbols(const char *self)
{
    char cmd[1400];
    snprintf(cmd, sizeof(cmd), "nm -g --defined-only '%s' 2>/dev/null", self);
    FILE *p = popen(cmd, "r");
    if (!p) {
        printf("略過 symbols：無法執行 nm\n");
        return;
    }
    char line[512];
    int n_load = 0, n_inner = 0, n_hook = 0, lines = 0;
    while (fgets(line, sizeof(line), p)) {
        char addr[64], ty[8], nm[400];
        if (sscanf(line, "%63s %7s %399s", addr, ty, nm) != 3)
            continue;
        lines++;
        n_load += strcmp(nm, "llm_load") == 0;
        n_inner += strcmp(nm, "llmx_engine_load") == 0;
        n_hook += strcmp(nm, "llmx_launch_hook") == 0;
    }
    int rc = pclose(p);
    if (lines == 0 || rc != 0) {
        printf("略過 symbols：這台主機沒有可用的 nm\n");
        return;
    }
    ck(n_load == 1 && n_inner == 1 && n_hook == 1,
       "symbols：llm_load、llmx_engine_load、llmx_launch_hook 各定義一次（只有掛鉤版引擎）");
}

int main(int argc, char **argv)
{
    setenv("LLM_SIM_OPS", "1", 1);
    unsetenv("LLM_EXT_SUBST");
    unsetenv("LLM_EXT_CENSUS");
    unsetenv("LLM_EXT_PROFILE");
    snprintf(cubin, sizeof(cubin), "%s/ops.cubin", argc > 1 ? argv[1] : "kuda/cubin");
    t_registry();
    t_api();
    t_passthru();
    t_census();
    t_regrid();
    t_argmax();
    t_faults();
    t_install();
    t_symbols(argv[0]);
    remove(MODEL);
    printf("hook: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
