/*
 * test_sampler_exact.c - x5090_sample_token() (engine/llm_x5090.inc) against
 * the stable engine's sample_token(), bit for bit.
 *
 * The reference is a VERBATIM copy of the sampling block of
 * libs/engine/src/llm.c (rng_state ... sample_token), between the BEGIN and
 * END markers below.  The test first checks that the copy still matches
 * llm.c line for line (so an upstream change of the sampler shows up as a
 * failure, not as a silently stale reference).  It then runs random cases:
 * vocabulary sizes 256 (the synthetic selftest models), 32000, 128256,
 * 151936 and random small sizes; forced ties, +-0.0, NaN, +-inf, values that
 * underflow or overflow when divided by the temperature; grids of
 * temperature, top_k and top_p (including disabled, boundary and NaN
 * settings) and random rng seeds.  For each case both samplers start from
 * the same logits and the same rng state; the case passes only if the token,
 * the rng state afterwards and every bit of the logits buffer afterwards are
 * equal.  There is no tolerance.
 *
 * A module test (llm/experimental/sampler/tests/): the gate builds and runs
 * it by convention in its own empty directory, with the kuda/cubin
 * directory as the only argument (ignored) and X_MOD_SRC set to
 * llm/experimental.  Stand-alone build (it needs only llm.h and libm):
 *   cc -std=gnu99 -O2 -ffp-contract=off -Wall -Wextra -Illm/include \
 *      llm/experimental/sampler/tests/test_sampler_exact.c -o <dir>/test_sampler_exact -lm
 *   <dir>/test_sampler_exact [--cases N] [--seed S] [--llm-c <path to llm.c>]
 *                            [--self <path to this file>]
 * The two sources the copy check reads: --llm-c / --self when given; else
 * $X_MOD_SRC/../libs/engine/src/llm.c and
 * $X_MOD_SRC/sampler/tests/test_sampler_exact.c when X_MOD_SRC is set; else
 * paths derived from __FILE__ (right when run from the projects root).
 * When either cannot be read the copy check prints a line starting with
 * "略過 " and is not counted as passed.
 *
 * Mutants: compiling with -DX5090_SAMPLER_MUTANT=<k>, k = 1..8, builds a
 * deliberately wrong sampler (see llm_x5090.inc: 1 no -0 canonicalization,
 * 2 NaN sorted by raw bits, 3 ties by descending index, 4 sum in reverse
 * order, 5 partial selection off by one bucket, 6 exp in float, 7 multiply
 * by 1/T, 8 radix sort drops its top pass).  Each of them must make this
 * test fail; with the default case count every one does.
 *
 * Last line: "sampler_exact: N passed, M failed"; exit 0 iff M == 0.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "llm.h"

/* ---- BEGIN VERBATIM llm.c sampling ---- */
static uint64_t rng_state;

static double rng_next(void)
{
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (double)(x * 0x2545F4914F6CDD1DULL >> 11) / 9007199254740992.0;
}

static int argmax(const float *x, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

static int logit_index_worse(const float *logits, int a, int b)
{
    return logits[a] < logits[b] || (logits[a] == logits[b] && a > b);
}

static void logit_sift_down(int *idx, int root, int n, const float *logits)
{
    while (root < n / 2) {
        int child = root * 2 + 1;
        if (child + 1 < n && logit_index_worse(logits, idx[child + 1], idx[child]))
            child++;
        if (!logit_index_worse(logits, idx[child], idx[root]))
            break;
        int tmp = idx[root];
        idx[root] = idx[child];
        idx[child] = tmp;
        root = child;
    }
}

/* Target libc sorting is quadratic; token-ID ties preserve reproducible sampling. */
static void sort_logit_indices(int *idx, int n, const float *logits)
{
    for (int root = n / 2; root > 0; root--)
        logit_sift_down(idx, root - 1, n, logits);
    for (int end = n - 1; end > 0; end--) {
        int tmp = idx[0];
        idx[0] = idx[end];
        idx[end] = tmp;
        logit_sift_down(idx, 0, end, logits);
    }
}

static int sample_token(float *logits, int n, const llm_params *p)
{
    if (p->temperature <= 0)
        return argmax(logits, n);
    float T = p->temperature;
    for (int i = 0; i < n; i++)
        logits[i] /= T;
    int *idx = NULL;
    int m = n;
    int need_sort = (p->top_k > 0 && p->top_k < n) ||
                    (p->top_p > 0 && p->top_p < 1.0f);
    if (need_sort) {
        idx = malloc((size_t)n * sizeof(int));
        for (int i = 0; i < n; i++)
            idx[i] = i;
        sort_logit_indices(idx, n, logits);
        if (p->top_k > 0 && p->top_k < m)
            m = p->top_k;
        if (p->top_p > 0 && p->top_p < 1.0f) {
            float mx = logits[idx[0]];
            double sum = 0;
            for (int i = 0; i < m; i++)
                sum += exp((double)(logits[idx[i]] - mx));
            double acc = 0;
            int keep = m;
            for (int i = 0; i < m; i++) {
                acc += exp((double)(logits[idx[i]] - mx)) / sum;
                if (acc >= (double)p->top_p) {
                    keep = i + 1;
                    break;
                }
            }
            m = keep;
        }
    }
    float mx = logits[idx ? idx[0] : argmax(logits, n)];
    double sum = 0;
    for (int i = 0; i < m; i++)
        sum += exp((double)(logits[idx ? idx[i] : i] - mx));
    double r = rng_next() * sum, acc = 0;
    int pick = idx ? idx[m - 1] : m - 1;
    for (int i = 0; i < m; i++) {
        int id = idx ? idx[i] : i;
        acc += exp((double)(logits[id] - mx));
        if (acc >= r) {
            pick = id;
            break;
        }
    }
    free(idx);
    return pick;
}
/* ---- END VERBATIM llm.c sampling ---- */

#include "../../engine/llm_x5090.inc"

static int n_pass, n_fail;

/* ---- copy check ------------------------------------------------------- */

/* Reads a whole file; NULL if it cannot be read. */
static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    size_t cap = 1 << 16, len = 0;
    char *b = malloc(cap + 1);
    size_t r;
    while (b && (r = fread(b + len, 1, cap - len, f)) > 0) {
        len += r;
        if (len == cap) {
            char *nb = realloc(b, cap * 2 + 1);
            if (!nb) {
                free(b);
                b = NULL;
                break;
            }
            b = nb;
            cap *= 2;
        }
    }
    fclose(f);
    if (b)
        b[len] = 0;
    return b;
}

/* Returns the text from the line starting with `from` up to (not including)
 * the line starting with `to`, trailing blank lines removed; NULL if absent.
 * The result points into `s` (which is modified). */
static char *cut(char *s, const char *from, const char *to)
{
    char *a = strstr(s, from);
    while (a && a != s && a[-1] != '\n')
        a = strstr(a + 1, from);
    if (!a)
        return NULL;
    char *b = strstr(a, to);
    while (b && b[-1] != '\n')
        b = strstr(b + 1, to);
    if (!b)
        return NULL;
    while (b > a && (b[-1] == '\n' || b[-1] == ' '))
        b--;
    *b = 0;
    return a;
}

static void check_copy(const char *llm_c, const char *self)
{
    char derived[4096], dself[4096];
    const char *xs = getenv("X_MOD_SRC");
    if (xs && *xs && strlen(xs) + 64 < sizeof(derived)) {
        if (!llm_c) {
            snprintf(derived, sizeof(derived), "%s/../libs/engine/src/llm.c", xs);
            llm_c = derived;
        }
        if (!self) {
            snprintf(dself, sizeof(dself), "%s/sampler/tests/test_sampler_exact.c", xs);
            self = dself;
        }
    }
    if (!self)
        self = __FILE__;
    if (!llm_c) {
        const char *f = __FILE__;
        const char *sl = strrchr(f, '/');
        size_t dl = sl ? (size_t)(sl - f) : 0;
        if (dl + 64 > sizeof(derived)) {
            printf("略過 副本檢查：原始檔路徑太長\n");
            return;
        }
        if (sl)
            snprintf(derived, sizeof(derived), "%.*s/../../../libs/engine/src/llm.c",
                     (int)dl, f);
        else
            snprintf(derived, sizeof(derived), "../../../libs/engine/src/llm.c");
        llm_c = derived;
    }
    char *up = slurp(llm_c);
    char *me = slurp(self);
    if (!up || !me) {
        printf("略過 副本檢查：讀不到 %s（用 --llm-c 指定 llm.c、--self 指定這個原始檔，或設 X_MOD_SRC）\n",
               up ? self : llm_c);
        free(up);
        free(me);
        return;
    }
    char *a = cut(up, "static uint64_t rng_state;",
                  "/* ---------------- generation");
    char *b = cut(me, "static uint64_t rng_state;",
                  "/* ---- END VERBATIM llm.c sampling");
    if (a && b && strcmp(a, b) == 0) {
        n_pass++;
        printf("通過 副本檢查：取樣程式碼與 %s 逐字相同\n", llm_c);
    } else {
        n_fail++;
        printf("失敗 副本檢查：測試裡的參考副本與 %s 的取樣程式碼不同"
               "（上游改了 sample_token？）\n", llm_c);
    }
    free(up);
    free(me);
}

/* ---- case generator (independent of rng_state) ------------------------ */

static uint64_t gs;

static uint64_t g64(void)
{
    uint64_t z = (gs += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double gu(void) /* [0,1) */
{
    return (double)(g64() >> 11) / 9007199254740992.0;
}

static int gi(int n) /* [0,n) */
{
    return (int)(gu() * n);
}

static double gnorm(void)
{
    double u1 = gu(), u2 = gu();
    if (u1 < 1e-300)
        u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

enum { D_GAUSS, D_LEVELS, D_ZEROS, D_INF, D_NAN, D_EQUAL, D_TINY, D_HUGE,
       D_PEAKED, N_DIST };
static const char *const dist_name[N_DIST] = {
    "gauss", "levels", "zeros", "inf", "nan", "equal", "tiny", "huge", "peaked",
};

static void gen_logits(float *l, int n, int dist)
{
    double sc = 0.1 + gu() * 20.0, off = gnorm() * 5.0;
    int lv = 1 + gi(6);
    float c = (float)(gnorm() * 3.0);
    for (int i = 0; i < n; i++) {
        float v;
        switch (dist) {
        case D_LEVELS: /* few distinct values: many exact ties */
            v = (float)(gi(lv) - lv / 2) * 0.5f;
            break;
        case D_ZEROS: /* +0 and -0 ties around a few other values */
            v = gi(3) ? (gi(2) ? 0.0f : -0.0f) : (float)gnorm();
            break;
        case D_EQUAL:
            v = c;
            break;
        case D_TINY: /* subnormal-range values: /T may round to +-0 */
            v = (float)(gnorm() * 1e-40);
            if (gi(4) == 0)
                v = gi(2) ? 1.4e-45f : -1.4e-45f;
            break;
        case D_HUGE: /* /T may overflow to +-inf */
            v = (float)(gnorm() * 3e38);
            break;
        case D_PEAKED:
            v = (float)(gnorm() * 2.0 + off);
            if (gi(n > 50 ? n / 10 : 5) == 0)
                v = (float)(off + 25.0 + gu() * 5.0);
            break;
        default:
            v = (float)(gnorm() * sc + off);
            break;
        }
        l[i] = v;
    }
    if (dist == D_INF || dist == D_NAN) {
        int k = 1 + gi(n < 8 ? n : 8);
        for (int j = 0; j < k; j++) {
            int i = gi(n);
            int t = gi(dist == D_NAN ? 4 : 2);
            l[i] = t == 0 ? INFINITY : t == 1 ? -INFINITY : t == 2 ? NAN : -NAN;
        }
        if (dist == D_NAN && gi(3) == 0)
            l[gi(n)] = NAN;
    }
    /* occasionally plant exact duplicates of the maximum and of zero */
    if (gi(3) == 0 && n > 1) {
        int a = gi(n), b = gi(n);
        l[b] = l[a];
        if (gi(2))
            l[gi(n)] = gi(2) ? 0.0f : -0.0f;
    }
}

static float pick_temp(void)
{
    static const float tg[] = { 0.7f, 1.0f, 0.5f, 0.1f, 1.5f, 3.0f, 1e-3f,
                                0.9f, 2.0f, 1e-30f, 1e30f };
    int r = gi(40);
    if (r == 0)
        return 0.0f;
    if (r == 1)
        return -1.0f;
    if (r == 2)
        return NAN;
    if (r == 3)
        return INFINITY;
    if (r < 12)
        return (float)(0.05 + gu() * 3.0);
    return tg[gi((int)(sizeof(tg) / sizeof(tg[0])))];
}

static int pick_topk(int n)
{
    switch (gi(12)) {
    case 0: return 0;
    case 1: return -1;
    case 2: return 1;
    case 3: return 2;
    case 4: return 40;
    case 5: return n - 1;
    case 6: return n;
    case 7: return n + 5;
    case 8: return 1 + gi(n);
    case 9: return 100;
    default: return gi(3) ? 0 : 1 + gi(n < 50 ? n : 50);
    }
}

static float pick_topp(void)
{
    static const float pg[] = { 0.9f, 0.95f, 0.5f, 0.1f, 0.999f, 1.0f, 0.0f,
                                -0.5f, 1.5f, 0.8f, 0.99f };
    int r = gi(30);
    if (r == 0)
        return NAN;
    if (r < 8)
        return (float)gu();
    return pg[gi((int)(sizeof(pg) / sizeof(pg[0])))];
}

static int pick_n(void)
{
    int r = gi(1000);
    if (r < 2)
        return 151936;
    if (r < 4)
        return 128256;
    if (r < 10)
        return 32000;
    if (r < 250)
        return 256;
    if (r < 600)
        return 1 + gi(64);
    return 1 + gi(3000);
}

/* ---- boundary cases ----------------------------------------------------
 * A uniformly random rng state almost never puts r = rng_next() * sum within
 * a few ulps of a cumulative sum, so a sampler that sums in another order
 * or rounds exp differently would almost always pick the same token.  The
 * helpers below choose the rng state (and sometimes top_p) so that r lands
 * within +-2 grid steps of a cumulative sum (and top_p on a cumulative
 * probability) computed in the reference's order, which makes such
 * differences visible. */

static uint64_t inv_odd(uint64_t a) /* inverse of an odd number mod 2^64 */
{
    uint64_t x = a;
    for (int i = 0; i < 6; i++)
        x *= 2 - a * x;
    return x;
}

/* inverse of the three xorshift steps of rng_next() */
static uint64_t unxorshift(uint64_t y)
{
    y ^= (y >> 27) ^ (y >> 54);
    y ^= (y << 25) ^ (y << 50);
    y ^= (y >> 12) ^ (y >> 24) ^ (y >> 36) ^ (y >> 48) ^ (y >> 60);
    return y;
}

/* an rng state whose next rng_next() returns exactly v / 2^53 */
static uint64_t state_for(uint64_t v)
{
    uint64_t w = (v << 11) | (g64() & 0x7ff);
    return unxorshift(w * inv_odd(0x2545F4914F6CDD1DULL));
}

static int crafted_ok, crafted_bad;

/* Picks top_p (sometimes) and the rng state for a boundary case.  Returns
 * 0 when not applicable (greedy, or sums that are not finite). */
static int craft(const float *src, int n, llm_params *p, float *work, int *idx,
                 uint64_t *state)
{
    if (!(p->temperature > 0) || n < 1)
        return 0;
    float T = p->temperature;
    for (int i = 0; i < n; i++)
        work[i] = src[i] / T;
    int m = n;
    int need_sort = (p->top_k > 0 && p->top_k < n) ||
                    (p->top_p > 0 && p->top_p < 1.0f);
    if (need_sort) {
        for (int i = 0; i < n; i++)
            idx[i] = i;
        sort_logit_indices(idx, n, work);
        if (p->top_k > 0 && p->top_k < m)
            m = p->top_k;
    }
    float mx = need_sort ? work[idx[0]] : work[argmax(work, n)];
    if (need_sort && p->top_p > 0 && p->top_p < 1.0f) {
        double sum = 0;
        for (int i = 0; i < m; i++)
            sum += exp((double)(work[idx[i]] - mx));
        if (!(sum > 0) || sum > 1e300)
            return 0;
        if (gi(2)) {
            int j = gi(m);
            double acc = 0;
            for (int i = 0; i <= j; i++)
                acc += exp((double)(work[idx[i]] - mx)) / sum;
            float tp = (float)acc;
            int d = gi(3);
            if (d == 1)
                tp = nextafterf(tp, 0.0f);
            else if (d == 2)
                tp = nextafterf(tp, 1.0f);
            if (tp > 0 && tp < 1.0f)
                p->top_p = tp;
        }
        if (p->top_p > 0 && p->top_p < 1.0f) {
            double acc = 0;
            int keep = m;
            for (int i = 0; i < m; i++) {
                acc += exp((double)(work[idx[i]] - mx)) / sum;
                if (acc >= (double)p->top_p) {
                    keep = i + 1;
                    break;
                }
            }
            m = keep;
        }
    }
    double S = 0;
    for (int i = 0; i < m; i++)
        S += exp((double)(work[need_sort ? idx[i] : i] - mx));
    if (!(S > 0) || S > 1e300)
        return 0;
    int k = gi(m);
    double acc = 0;
    for (int i = 0; i <= k; i++)
        acc += exp((double)(work[need_sort ? idx[i] : i] - mx));
    double u = acc / S;
    if (!(u >= 0) || u > 1)
        return 0;
    int64_t v = (int64_t)(u * 9007199254740992.0) + (gi(5) - 2);
    if (v < 0)
        v = 0;
    if (v > (int64_t)9007199254740991LL)
        v = 9007199254740991LL;
    *state = state_for((uint64_t)v);
    /* self-check of the inversion */
    uint64_t save = rng_state;
    rng_state = *state;
    if (rng_next() == (double)v / 9007199254740992.0)
        crafted_ok++;
    else
        crafted_bad++;
    rng_state = save;
    return 1;
}

static void usage(const char *a0)
{
    fprintf(stderr, "用法：%s [--cases N] [--seed S] [--llm-c <llm.c 路徑>] [--self <本原始檔路徑>]\n", a0);
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    long cases = 100000;
    uint64_t seed = 20261222;
    const char *llm_c = NULL, *self = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--cases") == 0 && i + 1 < argc)
            cases = atol(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
            seed = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--llm-c") == 0 && i + 1 < argc)
            llm_c = argv[++i];
        else if (strcmp(argv[i], "--self") == 0 && i + 1 < argc)
            self = argv[++i];
        else if (strchr(argv[i], '/') && i == 1 && argc == 2)
            ; /* a lone directory argument (module-test convention): ignored */
        else {
            usage(argv[0]);
            return 2;
        }
    }
    if (cases < 1) {
        usage(argv[0]);
        return 2;
    }
    gs = seed;
    printf("取樣器逐位元比對：x5090_sample_token 對上游 sample_token，%ld 個案例，種子 %llu\n",
           cases, (unsigned long long)seed);
    check_copy(llm_c, self);

    const int nmax = 151936 + 8;
    float *src = malloc((size_t)nmax * sizeof(float));
    float *la = malloc((size_t)nmax * sizeof(float));
    float *lb = malloc((size_t)nmax * sizeof(float));
    int *ibuf = malloc((size_t)nmax * sizeof(int));
    if (!src || !la || !lb || !ibuf) {
        printf("記憶體不足\n");
        return 1;
    }
    long bad = 0, by_dist[N_DIST] = { 0 }, bad_dist[N_DIST] = { 0 };
    long greedy = 0, plain = 0, sorted_full = 0, partial = 0, nan_cases = 0;
    long big = 0, crafted = 0;
    for (long c = 0; c < cases; c++) {
        int n = pick_n();
        int dist = gi(N_DIST);
        gen_logits(src, n, dist);
        llm_params p;
        memset(&p, 0, sizeof(p));
        p.temperature = pick_temp();
        p.top_k = pick_topk(n);
        p.top_p = pick_topp();
        uint64_t rs = g64() | 1;
        if (gi(50) == 0)
            rs = 0x9E3779B97F4A7C15ULL; /* the engine's default seed */
        if (gi(5) < 2 && craft(src, n, &p, la, ibuf, &rs))
            crafted++;

        memcpy(la, src, (size_t)n * sizeof(float));
        memcpy(lb, src, (size_t)n * sizeof(float));
        rng_state = rs;
        int ta = sample_token(la, n, &p);
        uint64_t sa = rng_state;
        rng_state = rs;
        int tb = x5090_sample_token(lb, n, &p);
        uint64_t sb = rng_state;

        by_dist[dist]++;
        if (n >= 32000)
            big++;
        if (p.temperature <= 0) {
            greedy++;
        } else {
            int ns = (p.top_k > 0 && p.top_k < n) ||
                     (p.top_p > 0 && p.top_p < 1.0f);
            int nan = 0;
            for (int i = 0; i < n && !nan; i++)
                nan = la[i] != la[i];
            if (!ns)
                plain++;
            else if (nan)
                nan_cases++;
            else if (p.top_k > 0 && p.top_k < n)
                partial++;
            else
                sorted_full++;
        }
        if (ta != tb || sa != sb ||
            memcmp(la, lb, (size_t)n * sizeof(float)) != 0) {
            bad++;
            bad_dist[dist]++;
            if (bad <= 5)
                printf("  不同：案例 %ld n=%d 分佈=%s T=%g top_k=%d top_p=%g "
                       "token %d/%d rng %s logits %s\n",
                       c, n, dist_name[dist], (double)p.temperature, p.top_k,
                       (double)p.top_p, ta, tb, sa == sb ? "同" : "不同",
                       memcmp(la, lb, (size_t)n * sizeof(float)) ? "不同" : "同");
        }
    }
    printf("  路徑：貪婪 %ld、不排序 %ld、完整排序 %ld、top_k 部分選取 %ld、含 NaN %ld；"
           "詞彙 >= 32000 的案例 %ld\n",
           greedy, plain, sorted_full, partial, nan_cases, big);
    printf("  邊界案例（r 落在累計和旁邊）：%ld 個；rng 反推自我檢查 %d 對、%d 錯\n",
           crafted, crafted_ok, crafted_bad);
    for (int d = 0; d < N_DIST; d++)
        printf("  分佈 %-7s %6ld 個，不同 %ld\n", dist_name[d], by_dist[d], bad_dist[d]);
    if (crafted_bad) {
        n_fail++;
        printf("失敗 邊界案例的 rng 狀態反推不正確（%d 個）\n", crafted_bad);
    }
    if (bad == 0 && greedy && plain && sorted_full && partial && nan_cases && big &&
        crafted) {
        n_pass++;
        printf("通過 隨機案例：%ld 個全部逐位元相同（token、rng 狀態、logits）\n", cases);
    } else if (bad == 0) {
        n_fail++;
        printf("失敗 隨機案例：沒有走遍所有路徑（案例數太少？）\n");
    } else {
        n_fail++;
        printf("失敗 隨機案例：%ld / %ld 個不同\n", bad, cases);
    }

    /* timing on this host, for information only (not a pass criterion) */
    {
        int n = 128256;
        gs = seed ^ 0x5A5A;
        gen_logits(src, n, D_GAUSS);
        llm_params p;
        memset(&p, 0, sizeof(p));
        p.temperature = 0.7f;
        p.top_p = 0.9f;
        const int reps = 5;
        double t0 = now_s();
        for (int r = 0; r < reps; r++) {
            memcpy(la, src, (size_t)n * sizeof(float));
            rng_state = 1 + r;
            (void)sample_token(la, n, &p);
        }
        double t1 = now_s();
        for (int r = 0; r < reps; r++) {
            memcpy(lb, src, (size_t)n * sizeof(float));
            rng_state = 1 + r;
            (void)x5090_sample_token(lb, n, &p);
        }
        double t2 = now_s();
        printf("  參考時間（本機，僅供參考）：n=%d T=0.7 top_p=0.9，上游 %.2f ms，"
               "x5090 %.2f ms（每次平均，%d 次）\n",
               n, (t1 - t0) * 1e3 / reps, (t2 - t1) * 1e3 / reps, reps);
    }
    free(src);
    free(la);
    free(lb);
    free(ibuf);
    printf("sampler_exact: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
