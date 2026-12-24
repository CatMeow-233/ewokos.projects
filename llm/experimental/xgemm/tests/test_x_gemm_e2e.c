/*
 * test_x_gemm_e2e.c - EXPERIMENTAL: the ops_x kernels x_xquant +
 * x_q4k_gemm / x_q6k_gemm installed through the launch hook
 * (llm/experimental/engine/llm_x_mv.inc) in the engine's multi-column slots
 * q4k_gemm / q6k_gemm, which the stable module leaves empty, end to end on
 * the CPU sim.
 *
 * argv[1]: the kuda/cubin directory (the engine's cubin path; LLM_SIM_OPS=1).
 *
 * With both slots filled the engine raises its prefill column count from 8
 * to 128 (llm.c, n_embd > 512, not gemma4).  On the sim the twins run the
 * stable twins' order per column, so the only change is the chunking of
 * the prompt.  The test requires:
 *
 *   switch    LLM_EXT_X_GEMM=1 and LLM_EXT_SUBST=q4k_gemm=x_q4k_gemm,
 *             q6k_gemm=x_q6k_gemm both install the two kernels;
 *             LLM_X5090=1 alone does not (no stable kernel to fall back
 *             to); LLM_EXT_X_GEMM=0 keeps them off;
 *   prefill   a 200-token prompt on a llama model with n_embd 768 (Q4_K
 *             and Q6_K layers): the census sees x_q4k_gemm and x_q6k_gemm
 *             launches with T = 128 (the raised cap) and one with the rest
 *             of the prompt (more than 8 columns), each after one x_xquant
 *             launch; greedy ids of the next 8
 *             tokens identical to the stable engine; the logits of one
 *             llm_step after the prompt within 1e-5 max|logit| of the
 *             stable engine (whose prefill uses 8 columns), and not all
 *             zero (generate_ids runs with LLM_HOST_ARGMAX=1: with the
 *             device argmax it leaves gpu_greedy set and the later
 *             llm_step never reads its logits back);
 *   small     the 14 selftest models (n_embd 256: the cap stays 8), each
 *             with an 11-token prompt (prefill 8 + 2) and a 12-token one
 *             (8 + 3): the slots run for T = 2..8 and the results match as
 *             above; the launches with T = 2 or 3 run the stable packed
 *             kernel (q4k_gemv2r / q4k_gemvc3r, q6k_gemv2r / q6k_gemvc3r)
 *             from the adapter, one census record each, T = 3 launches
 *             occur and each runs gemvc3r, and x_xquant runs exactly once
 *             per launch the multi-column kernels take (T >= 4);
 *   nostable  an adapter error and a failed launch in q4k_gemm (no stable
 *             kernel behind it) print that the error goes back to the
 *             engine, not "改回穩定版" (in a child process: the engine
 *             stops on the error).
 *
 * On the sim the twins of x_q4k_gemm / x_q6k_gemm give NaN for a column
 * whose digit slots lack x_xquant's check tag for that x column
 * (kuda/experimental/ops/x_mv_ring.h), so the logits comparisons above
 * also cover the digit buffer and the x_xquant launch of the adapter.
 *
 * It says nothing about the GPU bodies (kuda/experimental/ops/tests/
 * test_x_gemm_emu.cpp checks those against x_q4k_mv / x_q6k_mv) and
 * nothing about speed (待 RTX 5090 實測).
 *
 * Last line: "x_gemm_e2e: N passed, M failed".
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include <kuda.h>
#include <llm.h>
#include <llm_ext.h>
#include "../../hook/tests/hook_syn.h"

static int n_pass, n_fail;
static char cubin[1024];
static const char *MODEL = "x_gemm_e2e_model.gguf";

#define NGEN 8
#define NPROMPT 200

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
        double e = fabs((double)a[i] - (double)b[i]);
        if (isnan(e))
            return INFINITY;   /* a NaN logit (e.g. a column without its digit tags) */
        if (e > d)
            d = e;
    }
    return mx > 0 ? d / mx : d;
}

typedef struct {
    int ok;
    float *lg;
    int ids[64], nids;
    unsigned long g4, g6, xq;   /* census records: x_q4k_gemm, x_q6k_gemm, x_xquant */
    unsigned long gsmall, gbig; /* multi-column slot records with T <= 3, T >= 4 */
    unsigned long g3;           /* multi-column slot records with T == 3 */
    unsigned long ssmall;       /* the adapter's stable gemv2r / gemvc3r records */
    unsigned long s3;           /* of those, gemvc3r (three columns) */
    double lgmax;               /* max |logit| of the step after the prompt */
    int tmax, trest;            /* largest T seen; largest T below 128 */
} run_out;

/* mode: 0 stable, 1 LLM_EXT_X_GEMM=1, 2 LLM_EXT_SUBST, 3 LLM_X5090=1 only,
 * 4 LLM_X5090=1 with LLM_EXT_X_GEMM=0 */
static void set_mode(int mode)
{
    unsetenv("LLM_EXT_X_GEMM");
    unsetenv("LLM_EXT_SUBST");
    unsetenv("LLM_X5090");
    if (mode == 1)
        setenv("LLM_EXT_X_GEMM", "1", 1);
    else if (mode == 2)
        setenv("LLM_EXT_SUBST", "q4k_gemm=x_q4k_gemm,q6k_gemm=x_q6k_gemm", 1);
    else if (mode == 3)
        setenv("LLM_X5090", "1", 1);
    else if (mode == 4) {
        setenv("LLM_X5090", "1", 1);
        setenv("LLM_EXT_X_GEMM", "0", 1);
    }
}

static void run(const hs_spec *s, int mode, const int *prompt, int np, run_out *o)
{
    memset(o, 0, sizeof(*o));
    if (hs_write(s, MODEL) != 0) {
        printf("寫不出測試模型 %s\n", MODEL);
        return;
    }
    set_mode(mode);
    llm_engine *e = llm_load(MODEL, cubin, s->ctx);
    set_mode(0);
    if (!e)
        return;
    o->lg = calloc((size_t)s->V, sizeof(float));
    if (!o->lg) {
        llm_free(e);
        return;
    }
    llm_ext_census_start(1u << 16, 0);
    llm_params p;
    memset(&p, 0, sizeof(p));
    p.max_tokens = NGEN;
    p.out_ids = o->ids;
    p.n_out_ids = &o->nids;
    p.out_ids_cap = 64;
    llm_set_ignore_eos(1);
    llm_stats st;
    memset(&st, 0, sizeof(st));
    /* host argmax: with the device argmax (gpu_greedy) generate_ids leaves
     * it set and the llm_step below would never read its logits back */
    setenv("LLM_HOST_ARGMAX", "1", 1);
    o->ok = llm_generate_ids(e, prompt, np, &p, &st) == 0 && o->nids == NGEN;
    unsetenv("LLM_HOST_ARGMAX");
    llm_ext_census_stop();
    for (size_t i = 0; i < llm_ext_census_count(); i++) {
        llm_ext_census_rec r;
        llm_ext_census_get(i, &r);
        if (!r.xname) {
            int c3 = strcmp(r.name, "q4k_gemvc3r") == 0 || strcmp(r.name, "q6k_gemvc3r") == 0;
            o->ssmall += c3 || strcmp(r.name, "q4k_gemv2r") == 0 || strcmp(r.name, "q6k_gemv2r") == 0;
            o->s3 += c3;
            continue;
        }
        if (strcmp(r.xname, "x_xquant") == 0) {
            o->xq++;
            continue;
        }
        int g4 = strcmp(r.xname, "x_q4k_gemm") == 0, g6 = strcmp(r.xname, "x_q6k_gemm") == 0;
        if (!g4 && !g6)
            continue;
        o->g4 += g4;
        o->g6 += g6;
        if (r.nscalar >= 1) {
            int T = (int)r.scalar[0];
            if (T <= 3)
                o->gsmall++;
            else
                o->gbig++;
            o->g3 += T == 3;
            o->tmax = T > o->tmax ? T : o->tmax;
            if (T < 128 && T > o->trest)
                o->trest = T;
        }
    }
    llm_ext_census_clear();
    /* one step after the prompt: its logits read the prefill's KV */
    if (o->ok && llm_step(e, prompt[np - 1], np, o->lg) != 0)
        o->ok = 0;
    for (int i = 0; o->ok && i < s->V; i++)
        o->lgmax = fabs((double)o->lg[i]) > o->lgmax ? fabs((double)o->lg[i]) : o->lgmax;
    llm_free(e);
}

static int same_ids(const run_out *a, const run_out *b)
{
    return a->nids == b->nids && memcmp(a->ids, b->ids, sizeof(a->ids)) == 0;
}

static void t_prefill(void)
{
    static const int q6[2] = { 1, 0 };
    hs_spec s = hs_llama_mix(768, 12, 4, 64, 1024, 512, 2, q6, 320);
    int prompt[NPROMPT];
    for (int i = 0; i < NPROMPT; i++)
        prompt[i] = 1 + (i * 37 + 11) % (s.V - 1);
    run_out a, b, c, d, f;
    run(&s, 0, prompt, NPROMPT, &a);
    run(&s, 1, prompt, NPROMPT, &b);
    run(&s, 2, prompt, NPROMPT, &c);
    run(&s, 3, prompt, NPROMPT, &d);
    run(&s, 4, prompt, NPROMPT, &f);
    ck(a.ok && b.ok && c.ok && d.ok && f.ok, "prefill：五種設定都載入並跑完");
    ck(a.g4 + a.g6 + a.xq == 0, "prefill：穩定版沒有發射多欄核心");
    printf("      prefill：LLM_EXT_X_GEMM=1：x_q4k_gemm %lu、x_q6k_gemm %lu、x_xquant %lu 筆，"
           "最大 T = %d，其次 %d\n", b.g4, b.g6, b.xq, b.tmax, b.trest);
    ck(b.g4 > 0 && b.g6 > 0 && b.xq == b.g4 + b.g6,
       "prefill：LLM_EXT_X_GEMM=1 發射 x_q4k_gemm 與 x_q6k_gemm，各帶一次 x_xquant");
    ck(b.tmax == 128 && b.trest > 8, "prefill：欄數上限提高到 128，剩下的一段也是多於 8 欄的一次發射");
    ck(c.g4 == b.g4 && c.g6 == b.g6 && c.tmax == 128,
       "prefill：LLM_EXT_SUBST 指定的效果與 LLM_EXT_X_GEMM=1 相同");
    ck(d.g4 + d.g6 + d.xq == 0, "prefill：只有 LLM_X5090=1 時不打開（沒有穩定版的退路）");
    ck(f.g4 + f.g6 + f.xq == 0, "prefill：LLM_X5090=1 加 LLM_EXT_X_GEMM=0 時不打開");
    double db = a.ok && b.ok ? rel_diff(a.lg, b.lg, (size_t)s.V) : 1;
    double dc = a.ok && c.ok ? rel_diff(a.lg, c.lg, (size_t)s.V) : 1;
    printf("      prefill：提示之後一步的 logit 差 / max|logit| = %.3e（LLM_EXT_SUBST %.3e）\n", db,
           dc);
    ck(a.ok && b.ok && same_ids(&a, &b) && same_ids(&a, &c),
       "prefill：接下來 8 個貪婪 ids 與穩定版相同");
    printf("      prefill：穩定版那一步的 max|logit| = %.3e\n", a.lgmax);
    ck(a.lgmax > 0, "prefill：提示之後那一步的 logits 真的讀回來了（max|logit| > 0）");
    ck(db <= 1e-5 && dc <= 1e-5, "prefill：提示之後一步的 logits 在 max|logit| 的 1e-5 以內");
    free(a.lg);
    free(b.lg);
    free(c.lg);
    free(d.lg);
    free(f.lg);
}

static void t_small(void)
{
    int all_ok = 1, all_ids = 1, used = 1, cap8 = 1, stable_small = 1, stable3 = 1, xq_once = 1;
    int lg_read = 1;
    unsigned long nsmall = 0, sstab = 0, n3 = 0;
    double worst = 0;
    /* the last prompt token is the first decode step: 11 tokens prefill as
     * 8 + 2, 12 tokens as 8 + 3 (the T = 3 launch of the spec verify step) */
    static const int prompt[] = { 1, 7, 3, 12, 5, 9, 2, 4, 11, 6, 8, 10 };
    for (int run_i = 0; run_i < 2 * HS_NFAM; run_i++) {
        int fm = run_i / 2, np = run_i % 2 ? 12 : 11;
        hs_spec s = hs_selftest(fm, 1);
        run_out a, b;
        run(&s, 0, prompt, np, &a);
        run(&s, 1, prompt, np, &b);
        all_ok &= a.ok && b.ok;
        if (a.ok && b.ok) {
            lg_read &= a.lgmax > 0;
            all_ids &= same_ids(&a, &b);
            double d = rel_diff(a.lg, b.lg, (size_t)s.V);
            worst = d > worst ? d : worst;
            used &= b.g4 + b.g6 > 0;
            cap8 &= b.tmax <= 8;
            /* (the stable engine's own gemv2r / gemvc3r launches are in
             * a's census as well: only b's count) */
            stable_small &= b.ssmall == b.gsmall;
            stable3 &= b.s3 == b.g3;
            n3 += b.g3;
            xq_once &= b.xq == b.gbig;
            nsmall += b.gsmall;
            sstab += b.ssmall;
        }
        free(a.lg);
        free(b.lg);
    }
    ck(all_ok, "small：7 個量化的 selftest 模型（有無多欄核心）都載入並跑完");
    ck(all_ids, "small：貪婪 ids 與穩定版相同");
    printf("      small：logit 最大差 / max|logit| = %.3e\n", worst);
    ck(lg_read, "small：提示之後那一步的 logits 真的讀回來了（每個模型 max|logit| > 0）");
    ck(worst <= 1e-5, "small：logits 在 max|logit| 的 1e-5 以內");
    ck(used, "small：每個模型都發射了多欄核心");
    ck(cap8, "small：n_embd 256 的模型欄數上限仍是 8");
    printf("      small：T = 2、3 的多欄槽位發射 %lu 次（其中 T = 3 %lu 次），"
           "轉接函式改跑穩定版 gemv2r／gemvc3r %lu 次\n", nsmall, n3, sstab);
    ck(stable_small && nsmall > 0,
       "small：T = 2、3 的發射由轉接函式改跑穩定版 packed 核心（每次一筆統計）");
    ck(stable3 && n3 > 0, "small：T = 3 的發射確實出現，每次跑的是 gemvc3r（三欄的穩定版核心）");
    ck(xq_once, "small：多欄核心接下的每次發射（T >= 4）前面剛好一次 x_xquant");
}

/* q4k_gemm through a test adapter that fails: mode 0 reports an error,
 * mode 1 asks for a block the sim refuses */
static int ad_fail(llm_ext_launch *L)
{
    if (*(int *)L->user == 0)
        return -1;
    L->block[0] = 4096;
    return LLM_EXT_ADAPT_LAUNCH;
}

/* runs the selftest model in a child with the failing adapter; out gets
 * the child's stdout */
static int run_failing(int mode, char *out, size_t cap)
{
    int fd[2];
    out[0] = 0;
    if (pipe(fd) != 0)
        return -1;
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) {
        close(fd[0]);
        close(fd[1]);
        return -1;
    }
    if (pid == 0) {
        close(fd[0]);
        dup2(fd[1], 1);
        setvbuf(stdout, NULL, _IONBF, 0);
        static int m;
        m = mode;
        llm_ext_subst("q4k_gemm", "x_q4k_gemm", ad_fail, &m);
        hs_spec s = hs_selftest(0, 1);
        static const int prompt[] = { 1, 7, 3, 12, 5, 9, 2, 4, 11, 6, 8 };
        run_out o;
        run(&s, 0, prompt, 11, &o);
        _exit(0);
    }
    close(fd[1]);
    size_t n = 0;
    ssize_t k;
    while (n < cap - 1 && (k = read(fd[0], out + n, cap - 1 - n)) > 0)
        n += (size_t)k;
    out[n] = 0;
    close(fd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128;
}

static void t_nostable(void)
{
    static char out[1 << 16];
    for (int mode = 0; mode < 2; mode++) {
        int rc = run_failing(mode, out, sizeof(out));
        const char *want = mode == 0
            ? "q4k_gemm 的轉接函式回報錯誤，q4k_gemm 沒有穩定版核心，錯誤交回引擎"
            : "，q4k_gemm 沒有穩定版核心，錯誤交回引擎";
        int has = strstr(out, want) != NULL;
        int fail_line = mode == 0 || strstr(out, "實驗核心 x_q4k_gemm 發射失敗") != NULL;
        int wrong = strstr(out, "改回穩定版") != NULL;
        ck(rc != 0 && has && fail_line && !wrong,
           mode == 0 ? "nostable：轉接函式回報錯誤時印「沒有穩定版核心，錯誤交回引擎」，引擎停下"
                     : "nostable：發射失敗時印「沒有穩定版核心，錯誤交回引擎」，引擎停下");
        if (!(rc != 0 && has && fail_line && !wrong))
            printf("      子行程結束碼 %d，輸出：\n%s\n", rc, out);
    }
}

int main(int argc, char **argv)
{
    setenv("LLM_SIM_OPS", "1", 1);
    unsetenv("LLM_EXT_PROFILE");
    unsetenv("LLM_EXT_CENSUS");
    unsetenv("LLM_EXT_MV_KS");
    unsetenv("LLM_PB");
    set_mode(0);
    snprintf(cubin, sizeof(cubin), "%s/ops.cubin", argc > 1 ? argv[1] : "kuda/cubin");
    t_prefill();
    t_small();
    t_nostable();
    remove(MODEL);
    printf("x_gemm_e2e: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
