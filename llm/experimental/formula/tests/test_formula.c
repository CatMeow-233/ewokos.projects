/*
 * test_formula.c - tests of the "formula" module (include/fnet.h):
 * oblivious piecewise sparse formula networks.
 *
 *   - hand-computed tiny models; the separate and the FMA mode differ
 *     exactly where fnet.h section 2 says they do;
 *   - fnet_eval (float, both modes) against fnet_eval_ref (double) on many
 *     random models and inputs.  An input is excluded (and counted) when
 *     some gate is within GATE_TOL * (|c| + sum |a_i x_i|) of its boundary
 *     in double, because float rounding may then legitimately pick the
 *     other bucket; otherwise the buckets must agree and every output must
 *     be within OUT_TOL * (sum over tables of |b| + sum |w_j x_j|);
 *   - boundary semantics (+0, -0, NaN, +-Inf), D = 0, empty support,
 *     K > 1, n = 1, M = 0, the limits;
 *   - writer -> loader round trip is bit exact; the number syntax; the
 *     loader rejects malformed texts with the right line and reason;
 *   - generated code (fnet_emit_c): compiled with $X_TEST_CC (default cc)
 *     -ffp-contract=off, its outputs must be bit-identical to fnet_eval for
 *     many inputs, several shapes, both modes (FMA only where the host has
 *     it), once as C++ when a C++ compiler is found; the NAME rules and
 *     distinct include guards; an assembly check that the function body
 *     has no conditional branch, call, indirect jump or division (host
 *     compiler at -O0, -Og and -O2, and AArch64 through clang at -O2 when
 *     present), with a negative control for each defect, and the count of
 *     fused instructions (FMA mode: present when the model has a product;
 *     separate mode: none), vector fmla included on AArch64;
 *   - the fnetc tool from $X_MOD_BIN (gen, check, emit, eval agree with the
 *     library; exit codes, also when standard output cannot be written);
 *   - the Python bridge $X_MOD_SRC/formula/py/fnetpy.py: its selftest with
 *     --fnetc (when python3 >= 3.8 is on PATH; the parts it skips, e.g.
 *     without numpy, are forwarded as "略過" lines); usage errors exit 2
 *     also with standard error closed; SIGTERM / SIGINT sent at fixed
 *     points (FNETPY_TEST_KILL) leave no work directory; and the source
 *     directory stays free of bytecode caches.
 *
 * Run in an empty directory with one argument (the kuda/cubin directory,
 * unused here); everything the test creates is removed before it exits.
 * A sub-check that cannot run on this host prints a "略過" line and is not
 * counted as passed.  Last line: "formula: N passed, M failed".
 */
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include "fnet.h"

#define GATE_TOL 1e-5
#define OUT_TOL 1e-5
#define F_TRUE_MIN 0x1p-149f   /* FLT_TRUE_MIN is C11 */

static int n_pass, n_fail, n_skip;

static void check(int ok, const char *fmt, ...)
{
    va_list ap;

    printf("%s ", ok ? "ok  " : "FAIL");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    if (ok)
        n_pass++;
    else
        n_fail++;
}

static void skip(const char *fmt, ...)
{
    va_list ap;

    printf("略過 ");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    n_skip++;
}

/* ---------------- deterministic PRNG (splitmix64) ---------------- */

static uint64_t rng_state;

static uint64_t rng_u64(void)
{
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);

    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static int rng_below(int n)
{
    return (int)(((rng_u64() >> 32) * (uint64_t)n) >> 32);
}

/* Uniform float in [-r, r). */
static float rng_f(float r)
{
    return r * ((float)((long)(rng_u64() >> 40) - 8388608L) * (1.0f / 8388608.0f));
}

static uint32_t fbits(float v)
{
    uint32_t u;

    memcpy(&u, &v, sizeof u);
    return u;
}

/* Bit-identical, or both NaN. */
static int same_f(float a, float b)
{
    return fbits(a) == fbits(b) || (a != a && b != b);
}

/* ---------------- helpers on models ---------------- */

static fnet_model *load_txt(const char *txt)
{
    fnet_error err;
    fnet_model *m = fnet_load_mem(txt, strlen(txt), &err);

    if (!m)
        printf("     （載入失敗：%s）\n", err.msg);
    return m;
}

/* Double reference bucket of table t and the smallest relative gate
 * margin |g| / (|c| + sum |a x|) (1e300 when no gate has a scale). */
static int ref_bucket(const fnet_model *m, int t, const double *x, double *margin)
{
    const fnet_table *tb = &m->tables[t];
    const int *gi = tb->gate_idx;
    const float *ga = tb->gate_a;
    int d, e, k = 0;

    for (d = 0; d < tb->depth; d++) {
        double g = tb->gate_c[d], sc = fabs(tb->gate_c[d]);

        for (e = 0; e < tb->gate_nnz[d]; e++) {
            g += (double)ga[e] * x[gi[e]];
            sc += fabs((double)ga[e] * x[gi[e]]);
        }
        if (sc > 0 && fabs(g) / sc < *margin)
            *margin = fabs(g) / sc;
        k |= (g > 0) << d;
        gi += tb->gate_nnz[d];
        ga += tb->gate_nnz[d];
    }
    return k;
}

/* Sum over tables of |b| + sum |w x| for output o (reference buckets). */
static double out_scale(const fnet_model *m, const double *x, int o)
{
    double s = 0, mg = 1e300;
    int t, j;

    for (t = 0; t < m->n_tables; t++) {
        const fnet_table *tb = &m->tables[t];
        int k = ref_bucket(m, t, x, &mg), K = m->n_out, S = tb->n_support;
        const float *w = tb->weight + ((size_t)k * K + o) * S;

        s += fabs(tb->bias[(size_t)k * K + o]);
        for (j = 0; j < S; j++)
            s += fabs((double)w[j] * x[tb->support[j]]);
    }
    return s;
}

/* Compares every stored value bitwise. */
static int models_equal(const fnet_model *a, const fnet_model *b)
{
    int t, d, j;

    if (a->n_in != b->n_in || a->n_out != b->n_out || a->n_tables != b->n_tables ||
        a->n_coefs != b->n_coefs)
        return 0;
    for (t = 0; t < a->n_tables; t++) {
        const fnet_table *x = &a->tables[t], *y = &b->tables[t];
        long nnz = 0, nb, nw;

        if (x->depth != y->depth || x->n_support != y->n_support)
            return 0;
        for (d = 0; d < x->depth; d++) {
            if (x->gate_nnz[d] != y->gate_nnz[d] || fbits(x->gate_c[d]) != fbits(y->gate_c[d]))
                return 0;
            nnz += x->gate_nnz[d];
        }
        for (j = 0; j < nnz; j++)
            if (x->gate_idx[j] != y->gate_idx[j] || fbits(x->gate_a[j]) != fbits(y->gate_a[j]))
                return 0;
        for (j = 0; j < x->n_support; j++)
            if (x->support[j] != y->support[j])
                return 0;
        nb = (1L << x->depth) * a->n_out;
        nw = nb * x->n_support;
        for (j = 0; j < nb; j++)
            if (fbits(x->bias[j]) != fbits(y->bias[j]))
                return 0;
        for (j = 0; j < nw; j++)
            if (fbits(x->weight[j]) != fbits(y->weight[j]))
                return 0;
    }
    return 1;
}

static fnet_model *rand_model(int n, int K, int M, int D, int S, int Z, uint64_t seed)
{
    fnet_shape sh;
    fnet_error err;
    fnet_model *m;

    sh.n_in = n;
    sh.n_out = K;
    sh.n_tables = M;
    sh.depth = D;
    sh.support = S;
    sh.gate_nnz = Z;
    m = fnet_model_random(&sh, seed, &err);
    if (!m)
        printf("     （隨機模型失敗：%s）\n", err.msg);
    return m;
}

/* ---------------- 1. hand-computed models ---------------- */

static const char *HAND_A =
    "# hand model A: one gate on x0 - 1\n"
    "fnet 1\n"
    "inputs 2\n"
    "outputs 1\n"
    "tables 1\n"
    "table 0 depth 1 support 2\n"
    "gate 0 -1 1 0 1\n"
    "support 0 1\n"
    "row 0 1 2 3\n"
    "row 1 -1 0.5 -4\n"
    "end\n";

/* B: two tables, K = 2.  Table 0: D = 2 (gate 0: x1 > 0.5, gate 1:
 * -x0 + x2 > 0), support {2}.  Table 1: D = 0, support {0, 1}. */
static const char *HAND_B =
    "fnet 1\r\n"
    "inputs 3\n"
    "outputs 2\n"
    "tables 2\n"
    "table 0 depth 2 support 1\n"
    "  gate 0 -0.5 1 1 1\n"
    "\tgate 1 0 2 2 1 0 -1\n"
    "support 2\n"
    "row 0 10 20 1 2\n"
    "row 1 11 21 -1 -2\n"
    "row 2 12 22 0.25 0.5\n"
    "row 3 13 23 4 8\n"
    "\n"
    "table 1 depth 0 support 2\n"
    "support 0 1\n"
    "row 0 0x1p-1 -0x1p+0 1 1 2 -2\n"
    "end\n"
    "# trailing comment\n";

static void hand_b_expect(const float *x, float *y)
{
    int k = (x[1] - 0.5f > 0) | ((x[2] - x[0] > 0) << 1);
    static const float rows[4][4] = {
        {10, 20, 1, 2}, {11, 21, -1, -2}, {12, 22, 0.25f, 0.5f}, {13, 23, 4, 8}};

    y[0] = (rows[k][0] + rows[k][2] * x[2]) + (0.5f + x[0] + x[1]);
    y[1] = (rows[k][1] + rows[k][3] * x[2]) + (-1.0f + 2 * x[0] - 2 * x[1]);
}

static void t_hand(void)
{
    fnet_model *m;
    float x[3], y[2], e[2];
    double xd[3], yd[2];
    int i, ok;

    check(fnet_api_version() == FNET_API_VERSION && FNET_API_VERSION == 1,
          "fnet_api_version() = %d = FNET_API_VERSION", fnet_api_version());

    m = load_txt(HAND_A);
    check(m != NULL, "手算模型 A 載入");
    if (m) {
        x[0] = 0; x[1] = 1;
        fnet_eval(m, x, y, FNET_MODE_SEPARATE);
        check(y[0] == 4.0f && fnet_bucket(m, 0, x, 0) == 0, "A(0,1) = 1 + 0 + 3 = 4（桶 0）：%g", y[0]);
        x[0] = 2; x[1] = 1;
        fnet_eval(m, x, y, FNET_MODE_FMA);
        check(y[0] == -4.0f && fnet_bucket(m, 0, x, 1) == 1, "A(2,1) = -1 + 1 - 4 = -4（桶 1）：%g", y[0]);
        x[0] = 1; x[1] = 7;    /* g = -1 + 1 = +0: bit 0 */
        fnet_eval(m, x, y, FNET_MODE_SEPARATE);
        check(y[0] == 24.0f, "A(1,7)：閘值剛好 +0 → 桶 0 → 1 + 2 + 21 = 24：%g", y[0]);
        fnet_model_free(m);
    }

    m = load_txt(HAND_B);
    check(m != NULL, "手算模型 B 載入（CRLF、縮排、空行與註解）");
    if (m) {
        static const float xs[][3] = {
            {0, 0, 0}, {0, 1, 0}, {-1, 0, 2}, {1, 2, 3}, {0.75f, 0.25f, -3}, {2, 0.5f, 2}};

        ok = 1;
        for (i = 0; i < 6; i++) {
            fnet_eval(m, xs[i], y, FNET_MODE_SEPARATE);
            hand_b_expect(xs[i], e);
            xd[0] = xs[i][0]; xd[1] = xs[i][1]; xd[2] = xs[i][2];
            fnet_eval_ref(m, xd, yd);
            ok &= y[0] == e[0] && y[1] == e[1] && yd[0] == e[0] && yd[1] == e[1];
        }
        check(ok, "手算模型 B：6 個輸入、兩個輸出、float 與 double 都等於手算值");
        fnet_model_free(m);
    }

    /* FMA vs separate: a = x = 1 + 2^-12, c = -(1 + 2^-11).  a*x =
     * 1 + 2^-11 + 2^-24 rounds (tie to even) to 1 + 2^-11, so the separate
     * gate is exactly +0 (bit 0); the fused gate is 2^-24 (bit 1). */
    m = load_txt("fnet 1\ninputs 1\noutputs 1\ntables 1\n"
                 "table 0 depth 1 support 0\ngate 0 -0x1.002p0 1 0 0x1.001p0\nsupport\n"
                 "row 0 5\nrow 1 7\nend\n");
    check(m != NULL, "分開／融合乘加的差別模型載入");
    if (m) {
        x[0] = 1.0f + 1.0f / 4096.0f;
        fnet_eval(m, x, y, FNET_MODE_SEPARATE);
        fnet_eval(m, x, e, FNET_MODE_FMA);
        check(y[0] == 5.0f && e[0] == 7.0f,
              "分開乘加：閘值捨入成 +0 → 桶 0（5）；融合乘加：閘值 2^-24 → 桶 1（7）：%g %g", y[0], e[0]);
        fnet_model_free(m);
    }

    /* M = 0: y = +0. */
    m = load_txt("fnet 1\ninputs 1\noutputs 2\ntables 0\nend\n");
    check(m != NULL, "M = 0 的模型載入");
    if (m) {
        x[0] = -3;
        y[0] = y[1] = -1;
        fnet_eval(m, x, y, FNET_MODE_SEPARATE);
        check(fbits(y[0]) == 0 && fbits(y[1]) == 0, "M = 0：輸出是 +0");
        fnet_model_free(m);
    }
}

/* ---------------- 2. random models vs the double reference ---------------- */

static void t_random(void)
{
    static const int shapes[][6] = {   /* n, K, M, D, S, gate nnz */
        {16, 1, 8, 4, 4, 4}, {16, 9, 8, 4, 6, 4}, {1, 1, 3, 2, 1, 1}, {5, 3, 4, 0, 3, 0},
        {6, 2, 3, 3, 0, 2}, {8, 2, 0, 0, 0, 0}, {4, 1, 2, 5, 2, 0}, {32, 4, 16, 6, 8, 8},
        {64, 3, 5, 8, 16, 16}, {3, 5, 1, 1, 3, 3}, {10, 1, 40, 2, 2, 3}, {7, 7, 7, 7, 7, 7}};
    int s, mode;

    rng_state = 42;
    for (s = 0; s < (int)(sizeof shapes / sizeof shapes[0]); s++) {
        const int *sh = shapes[s];
        int rep;

        for (mode = 0; mode < 2; mode++) {
            long n_ok = 0, n_bad = 0, n_excl = 0, n_bucket_bad = 0;
            double worst = 0;

            for (rep = 0; rep < 4; rep++) {
                fnet_model *m = rand_model(sh[0], sh[1], sh[2], sh[3], sh[4], sh[5],
                                           1000u + 17u * (unsigned)s + (unsigned)rep);
                float x[64], y[16];
                double xd[64], yd[16];
                int it, i, o, t;

                if (!m) {
                    n_bad++;
                    continue;
                }
                for (it = 0; it < 250; it++) {
                    double mg = 1e300;
                    int good = 1;

                    for (i = 0; i < m->n_in; i++) {
                        x[i] = rng_f(2.0f);
                        xd[i] = x[i];
                    }
                    for (t = 0; t < m->n_tables; t++)
                        ref_bucket(m, t, xd, &mg);
                    if (mg <= GATE_TOL) {
                        n_excl++;
                        continue;
                    }
                    fnet_eval(m, x, y, mode);
                    fnet_eval_ref(m, xd, yd);
                    for (t = 0; t < m->n_tables; t++) {
                        double dm = 1e300;

                        if (fnet_bucket(m, t, x, mode) != ref_bucket(m, t, xd, &dm))
                            n_bucket_bad++;
                    }
                    for (o = 0; o < m->n_out; o++) {
                        double sc = out_scale(m, xd, o), err = fabs(y[o] - yd[o]);

                        if (sc > 0 && err / sc > worst)
                            worst = err / sc;
                        if (err > OUT_TOL * sc)
                            good = 0;
                    }
                    if (good)
                        n_ok++;
                    else
                        n_bad++;
                }
                fnet_model_free(m);
            }
            check(n_bad == 0 && n_bucket_bad == 0 && n_ok > 0,
                  "隨機模型 n=%d K=%d M=%d D=%d S=%d 閘項數=%d（%s）：%ld 個輸入一致、%ld 個不一致、桶不同 %ld、"
                  "靠近邊界而排除 %ld；最大相對誤差 %.3g（容許 %g）",
                  sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], mode ? "融合乘加" : "分開乘加",
                  n_ok, n_bad, n_bucket_bad, n_excl, worst, OUT_TOL);
        }
    }
}

/* ---------------- 3. boundary semantics and limits ---------------- */

static void t_boundary(void)
{
    fnet_model *m;
    float x[16], y[2];
    int i, mode, ok, it;
    const float inf = INFINITY, nan_ = NAN;

    /* Gate 0: 0 + 1*x0; gate 1: -0 + 1*x0 (both evaluated on x0);
     * gate 2: constant 0 (no terms); gate 3: 0 + 0*x0. */
    m = load_txt("fnet 1\ninputs 1\noutputs 1\ntables 1\n"
                 "table 0 depth 4 support 0\n"
                 "gate 0 0 1 0 1\ngate 1 -0x0p+0 1 0 1\ngate 2 0 0\ngate 3 0 1 0 0\n"
                 "support\n"
                 "row 0 0\nrow 1 1\nrow 2 2\nrow 3 3\nrow 4 4\nrow 5 5\nrow 6 6\nrow 7 7\n"
                 "row 8 8\nrow 9 9\nrow 10 10\nrow 11 11\nrow 12 12\nrow 13 13\nrow 14 14\nrow 15 15\n"
                 "end\n");
    check(m != NULL, "邊界模型載入");
    if (m) {
        static const struct { float x; int k; const char *what; } cases[] = {
            {0.0f, 0, "+0"}, {-0.0f, 0, "-0"}, {1.0f, 3, "1（第 3 個閘 0 + 0*1 = +0 → 0）"},
            {-1.0f, 0, "-1"}, {F_TRUE_MIN, 3, "最小次正規數"}, {-F_TRUE_MIN, 0, "-最小次正規數"}};
        float vals[3];

        vals[0] = inf; vals[1] = -inf; vals[2] = nan_;
        for (mode = 0; mode < 2; mode++) {
            for (i = 0; i < 6; i++) {
                x[0] = cases[i].x;
                fnet_eval(m, x, y, mode);
                /* gate 3 is 0 + 0*x = +0 for every finite x: bit 0 */
                check(fnet_bucket(m, 0, x, mode) == cases[i].k && y[0] == (float)cases[i].k,
                      "%s：x = %s → 桶 %d", mode ? "融合" : "分開", cases[i].what, cases[i].k);
            }
            x[0] = vals[0];
            fnet_eval(m, x, y, mode);
            check(fnet_bucket(m, 0, x, mode) == 3 && y[0] == 3.0f,
                  "%s：x = +Inf → 閘 0、1 為 1；0*Inf = NaN → 閘 3 為 0；桶 3", mode ? "融合" : "分開");
            x[0] = vals[1];
            check(fnet_bucket(m, 0, x, mode) == 0, "%s：x = -Inf → 桶 0", mode ? "融合" : "分開");
            x[0] = vals[2];
            fnet_eval(m, x, y, mode);
            check(fnet_bucket(m, 0, x, mode) == 0 && y[0] == 0.0f, "%s：x = NaN → 每個閘都是 0 → 桶 0", mode ? "融合" : "分開");
        }
        fnet_model_free(m);
    }

    /* Non-finite inputs on a D = 16 model never give an out-of-range
     * bucket (ASan would also flag an out-of-bounds row). */
    m = rand_model(16, 2, 3, 16, 4, 5, 77);
    check(m != NULL, "D = 16 的隨機模型（65536 個桶）");
    if (m) {
        const float sp[] = {0.0f, -0.0f, INFINITY, -INFINITY, NAN, FLT_MAX, -FLT_MAX, F_TRUE_MIN};
        double xd[16], yd[2];

        ok = 1;
        rng_state = 99;
        for (it = 0; it < 3000; it++) {
            for (i = 0; i < 16; i++)
                x[i] = rng_below(3) ? sp[rng_below(8)] : rng_f(4.0f);
            for (mode = 0; mode < 2; mode++) {
                int t;

                for (t = 0; t < m->n_tables; t++) {
                    int k = fnet_bucket(m, t, x, mode);

                    ok &= k >= 0 && k < 65536;
                }
                fnet_eval(m, x, y, mode);
            }
            for (i = 0; i < 16; i++)
                xd[i] = x[i];
            fnet_eval_ref(m, xd, yd);
        }
        check(ok, "3000 個含 0、-0、±Inf、NaN、±FLT_MAX 的輸入：桶索引都在 [0, 65536)、沒有當掉");
        fnet_model_free(m);
    }

    /* Limits of fnet_model_new. */
    {
        static int dep[FNET_MAX_TABLES + 1], sup[FNET_MAX_TABLES + 1], nnz[1];
        fnet_error err;
        fnet_model *a;
        int d17 = 17, d16 = 16, z = 0;
        int gz[16];

        memset(gz, 0, sizeof gz);
        a = fnet_model_new(FNET_MAX_INPUTS, FNET_MAX_OUTPUTS, 1, &z, &z, NULL, &err);
        check(a != NULL, "上限：inputs %d、outputs %d 可以", FNET_MAX_INPUTS, FNET_MAX_OUTPUTS);
        fnet_model_free(a);
        check(fnet_model_new(FNET_MAX_INPUTS + 1, 1, 0, NULL, NULL, NULL, &err) == NULL &&
              strstr(err.msg, "inputs") != NULL, "inputs %d 拒絕：%s", FNET_MAX_INPUTS + 1, err.msg);
        check(fnet_model_new(1, FNET_MAX_OUTPUTS + 1, 0, NULL, NULL, NULL, &err) == NULL,
              "outputs %d 拒絕：%s", FNET_MAX_OUTPUTS + 1, err.msg);
        a = fnet_model_new(1, 1, FNET_MAX_TABLES, dep, sup, nnz, &err);
        check(a != NULL, "tables %d 可以", FNET_MAX_TABLES);
        fnet_model_free(a);
        check(fnet_model_new(1, 1, FNET_MAX_TABLES + 1, dep, sup, nnz, &err) == NULL,
              "tables %d 拒絕：%s", FNET_MAX_TABLES + 1, err.msg);
        check(fnet_model_new(1, 1, 1, &d17, &z, gz, &err) == NULL, "depth 17 拒絕：%s", err.msg);
        /* 16 + 2^16 * 255 <= 2^24 < 16 + 2^16 * 256 */
        a = fnet_model_new(1, 255, 1, &d16, &z, gz, &err);
        check(a != NULL && a->n_coefs == 16 + 65536L * 255, "係數 %ld 個（上限 %ld）可以",
              a ? a->n_coefs : -1L, (long)FNET_MAX_COEFS);
        if (a) {
            x[0] = 1;
            a->tables[0].bias[65535L * 255 + 254] = 3.5f;
            {
                float yy[255];

                fnet_eval(a, x, yy, 0);
                check(yy[0] == 0.0f && fnet_model_validate(a, NULL) == 0, "上限大小的模型可以求值與驗證");
            }
            fnet_model_free(a);
        }
        check(fnet_model_new(1, 256, 1, &d16, &z, gz, &err) == NULL && strstr(err.msg, "上限") != NULL,
              "係數 16 + 2^16*256 個拒絕：%s", err.msg);
    }
}

/* ---------------- 4. number syntax, round trip, loader errors ---------------- */

static void t_numbers(void)
{
    static const struct { const char *s; int ok; uint32_t bits; } cases[] = {
        {"0x1p-149", 1, 0x00000001u}, {"0x1p-150", 0, 0}, {"0x1.000001p0", 0, 0},
        {"0x1.fffffep127", 1, 0x7f7fffffu}, {"0x1p128", 0, 0}, {"-0x0p+0", 1, 0x80000000u},
        {"0x0.0000000000000000000000000001p+112", 1, 0x3f800000u}, {"0X1.8P1", 1, 0x40400000u},
        {"1.5", 1, 0x3fc00000u}, {"-0", 1, 0x80000000u}, {"1.", 1, 0x3f800000u}, {".5", 1, 0x3f000000u},
        {"+2", 1, 0x40000000u}, {"1e39", 0, 0}, {"inf", 0, 0}, {"nan", 0, 0}, {"0x", 0, 0},
        {"1e", 0, 0}, {"1,5", 0, 0}, {"", 0, 0}, {"0x1p", 0, 0}, {"1.5f", 0, 0}, {"--1", 0, 0},
        {"0x1.8", 0, 0}, {"3.4028235e38", 1, 0x7f7fffffu}, {"1.4e-45", 1, 0x00000001u},
        {"0x1.123456789abcdef0p0", 0, 0}, {"+0x.8p1", 1, 0x3f800000u}, {"0x1.p0", 1, 0x3f800000u},
        {"-.5e1", 1, 0xc0a00000u}, {"0x.p0", 0, 0}, {".", 0, 0}, {"+", 0, 0}, {" 1", 0, 0}};
    int i;

    for (i = 0; i < (int)(sizeof cases / sizeof cases[0]); i++) {
        float v = 0;
        int r = fnet_parse_float(cases[i].s, &v);

        check(cases[i].ok ? (r == 0 && fbits(v) == cases[i].bits) : r != 0,
              "數字「%s」%s", cases[i].s, cases[i].ok ? "接受且值正確" : "拒絕");
    }
    {
        int ok = 1;
        char buf[40];

        rng_state = 5;
        for (i = 0; i < 200000; i++) {
            uint32_t u = (uint32_t)(rng_u64() >> 32);
            float v, w;

            memcpy(&v, &u, sizeof v);
            if (v != v || v - v != 0)
                continue;
            fnet_format_hex(v, buf);
            ok &= fnet_parse_float(buf, &w) == 0 && fbits(w) == u;
        }
        check(ok, "20 萬個隨機有限 float：fnet_format_hex → fnet_parse_float 逐位元相同");
    }
    {
        /* decimal: at most 64 characters after the sign (fnet.h section 3) */
        char d64[80], d65[80];
        float v = 0, w = 0;
        int r64, r65;

        memset(d64, '0', 65);
        d64[0] = '-';
        d64[1] = '1';
        d64[2] = '.';
        d64[65] = 0;              /* "-1.000...0": sign + 64 characters */
        memset(d65, '0', 65);
        d65[0] = '1';
        d65[1] = '.';
        d65[65] = 0;              /* "1.000...0": 65 characters */
        r64 = fnet_parse_float(d64, &v);
        r65 = fnet_parse_float(d65, &w);
        check(r64 == 0 && v == -1.0f && r65 != 0,
              "十進位數字：正負號之後 64 個字元接受（值 %g），65 個字元拒絕", (double)v);
    }
}

static void t_roundtrip(void)
{
    static const int shapes[][6] = {{16, 9, 8, 4, 6, 4}, {1, 1, 3, 2, 1, 1}, {5, 3, 4, 0, 3, 0},
                                    {6, 2, 3, 3, 0, 2}, {8, 2, 0, 0, 0, 0}, {3, 1, 1, 10, 3, 3}};
    int s;

    for (s = 0; s < (int)(sizeof shapes / sizeof shapes[0]); s++) {
        const int *sh = shapes[s];
        fnet_model *m = rand_model(sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], 7u + (unsigned)s), *b = NULL;
        char *t1 = NULL, *t2 = NULL;
        size_t l1 = 0, l2 = 0;
        fnet_error err;

        if (m && m->n_tables > 0) {
            /* special values must survive too */
            fnet_table *tb = &m->tables[0];

            tb->bias[0] = -0.0f;
            if (tb->depth > 0)
                tb->gate_c[0] = F_TRUE_MIN;
            if (tb->n_support > 0)
                tb->weight[0] = FLT_MAX;
            tb->bias[(1L << tb->depth) * m->n_out - 1] = -FLT_MIN;
        }
        if (m && fnet_write_mem(m, &t1, &l1, &err) == 0)
            b = fnet_load_mem(t1, l1, &err);
        if (b)
            fnet_write_mem(b, &t2, &l2, &err);
        check(m && b && models_equal(m, b) && t2 && l1 == l2 && memcmp(t1, t2, l1) == 0,
              "寫出 → 載入 → 寫出（n=%d K=%d M=%d D=%d S=%d）：模型逐位元相同、文字相同（%lu 位元組）",
              sh[0], sh[1], sh[2], sh[3], sh[4], (unsigned long)l1);
        free(t1);
        free(t2);
        fnet_model_free(m);
        fnet_model_free(b);
    }
}

#define HDR "fnet 1\ninputs 3\noutputs 2\ntables 1\n"

static void t_loader_errors(void)
{
    static const struct { const char *txt; int line; const char *why; } bad[] = {
        {"", 0, "檔案是空的"},
        {"# only a comment\n\n", 2, "檔案是空的"},
        {"fnet 2\n", 1, "不支援的格式版本 2"},
        {"fnet\n", 1, "少了版本"},
        {"fnet 1 x\n", 1, "多餘的內容「x」"},
        {"fmet 1\n", 1, "應該是「fnet」"},
        {"fnet 1\ninputs 0\n", 2, "inputs 0 超出範圍"},
        {"fnet 1\ninputs 65537\n", 2, "inputs 65537 超出範圍"},
        {"fnet 1\ninputs -1\n", 2, "不是 0 到"},
        {"fnet 1\ninputs 99999999999\n", 2, "不是 0 到"},
        {"fnet 1\ninputs 3 4\n", 2, "多餘的內容「4」"},
        {"fnet 1\ninputs 3\noutputs 1025\n", 3, "outputs 1025 超出範圍"},
        {"fnet 1\ninputs 3\ntables 1\n", 3, "應該是以「outputs」開頭"},
        {"fnet 1\ninputs 3\noutputs 2\ntables 65537\n", 4, "tables 65537 超出範圍"},
        {HDR "table 1 depth 0 support 0\n", 5, "子表編號應該是 0，卻是 1"},
        {HDR "table 0 depth 17 support 0\n", 5, "depth 17 超出範圍"},
        {HDR "table 0 depth 0 support 4\n", 5, "support 大小 4 超出範圍"},
        {HDR "table 0 dept 0 support 0\n", 5, "應該是「depth」"},
        {"fnet 1\ninputs 3\noutputs 1024\ntables 1\ntable 0 depth 16 support 0\n", 5, "係數總數超過上限"},
        {HDR "table 0 depth 1 support 0\ngate 1 0 0\n", 6, "閘編號應該是 0，卻是 1"},
        {HDR "table 0 depth 1 support 0\ngate 0 0 2 1 1 1 2\n", 6, "輸入索引 1 重複"},
        {HDR "table 0 depth 1 support 0\ngate 0 0 1 3 1\n", 6, "閘的輸入索引 3 超出範圍"},
        {HDR "table 0 depth 1 support 0\ngate 0 0 4\n", 6, "閘的項數 4 超出範圍"},
        {HDR "table 0 depth 1 support 0\ngate 0 0 2 0 1\n", 6, "少了閘的輸入索引"},
        {HDR "table 0 depth 1 support 0\ngate 0 inf 0\n", 6, "閘常數「inf」不是有限的 float"},
        {HDR "table 0 depth 1 support 0\ngate 0 0 1 0 1e39\n", 6, "閘係數「1e39」不是有限的 float"},
        {HDR "table 0 depth 1 support 0\ngate 0 0 1 0 0x1.000001p0\n", 6, "不是有限的 float"},
        {HDR "table 0 depth 1 support 0\ngate 0 0 0 junk\n", 6, "多餘的內容「junk」"},
        {HDR "table 0 depth 0 support 2\nsupport 2 1\n", 6, "必須嚴格遞增（2 之後是 1）"},
        {HDR "table 0 depth 0 support 2\nsupport 1 1\n", 6, "必須嚴格遞增"},
        {HDR "table 0 depth 0 support 2\nsupport 1\n", 6, "少了support 的索引"},
        {HDR "table 0 depth 0 support 1\nsupport 1 2\n", 6, "多於宣告的 1 個"},
        {HDR "table 0 depth 0 support 1\nsupport 5\n", 6, "support 的索引 5 超出範圍"},
        {HDR "table 0 depth 0 support 1\nrow 0\n", 6, "應該是以「support」開頭"},
        {HDR "table 0 depth 0 support 1\nsupport 0\nrow 1 1 2 3 4\n", 7, "列編號應該是 0，卻是 1"},
        {HDR "table 0 depth 0 support 1\nsupport 0\nrow 0 1\n", 7, "少了偏差項"},
        {HDR "table 0 depth 0 support 1\nsupport 0\nrow 0 1 2 3\n", 7, "少了權重"},
        {HDR "table 0 depth 0 support 1\nsupport 0\nrow 0 1 2 3 4 5\n", 7, "多餘的內容「5」"},
        {HDR "table 0 depth 0 support 1\nsupport 0\nrow 0 1 2 nan 4\n", 7, "權重「nan」不是有限的 float"},
        {HDR "table 0 depth 1 support 0\ngate 0 0 0\nsupport\nrow 0 1 2\n", 0, "檔案提前結束：應該還有以「row」開頭"},
        {HDR "table 0 depth 0 support 0\nsupport\nrow 0 1 2\n", 0, "檔案提前結束：應該還有以「end」開頭"},
        {HDR "table 0 depth 0 support 0\nsupport\nrow 0 1 2\nend\nrow 1\n", 9, "「end」之後還有內容"},
        {HDR "table 0 depth 0 support 0\nsupport\nrow 0 1 2\nend extra\n", 8, "多餘的內容「extra」"},
        {"fnet 1\ninputs\t3\r\noutputs 1\r\r\n", 3, "outputs「1?」不是 0 到"},
    };
    int i;

    for (i = 0; i < (int)(sizeof bad / sizeof bad[0]); i++) {
        fnet_error err;
        fnet_model *m = fnet_load_mem(bad[i].txt, strlen(bad[i].txt), &err);
        int line = bad[i].line;
        char want[32];

        /* line 0 in the table = "the line after the last one" */
        if (line == 0) {
            const char *p;

            for (p = bad[i].txt, line = 0; *p; p++)
                line += *p == '\n';
        }
        /* no line read (empty text): line 0 and no "第 N 行：" prefix */
        if (line > 0)
            snprintf(want, sizeof want, "第 %d 行：", line);
        else
            snprintf(want, sizeof want, "%s", bad[i].why);
        check(!m && err.line == line && strstr(err.msg, bad[i].why) && strncmp(err.msg, want, strlen(want)) == 0,
              "拒絕 #%d：第 %d 行「%s」（得到：第 %d 行，%s）", i, line, bad[i].why, err.line, err.msg);
        fnet_model_free(m);
    }
    {
        static const char nul[] = "fnet 1\ninputs 3\0\noutputs 1\n";
        fnet_error err;
        fnet_model *m = fnet_load_mem(nul, sizeof nul - 1, &err);

        check(!m && err.line == 2 && strstr(err.msg, "NUL"), "拒絕含 NUL 的一行（第 2 行）：%s", err.msg);
        fnet_model_free(m);
    }
    {
        /* Truncations of a valid text never crash and are rejected
         * (except the full text). */
        fnet_model *g = rand_model(4, 2, 3, 2, 2, 2, 3);
        char *txt = NULL;
        size_t len = 0, cut;
        int ok = 1, nacc = 0;

        if (g && fnet_write_mem(g, &txt, &len, NULL) == 0) {
            for (cut = 0; cut <= len; cut++) {
                char *c = (char *)malloc(cut ? cut : 1);
                fnet_model *m;

                memcpy(c, txt, cut);
                m = fnet_load_mem(c, cut, NULL);
                if (m) {
                    nacc++;
                    ok &= cut >= len - 1;   /* full text, or without the final LF */
                }
                fnet_model_free(m);
                free(c);
            }
        } else
            ok = 0;
        check(ok && nacc == 2, "一個有效檔案的每一種截斷（%lu 種）：只接受完整的（含或不含最後的換行）",
              (unsigned long)len + 1);
        free(txt);
        fnet_model_free(g);
    }
    check(fnet_load_file("no_such_file.fnet", NULL) == NULL, "不存在的檔案：回傳 NULL");
    {
        /* integers: 1..10 digits, leading zeros allowed; numbers with a
         * '+' and digits on one side of the point only (fnet.h section 3) */
        static const char lax[] = "fnet 01\ninputs 0000000003\noutputs 1\ntables 1\n"
                                  "table 0 depth 0 support 1\nsupport 002\nrow 0 +.5 1.\nend\n";
        static const char eleven[] = "fnet 1\ninputs 00000000003\n";
        fnet_error err, err2;
        fnet_model *m = fnet_load_mem(lax, sizeof lax - 1, &err);
        fnet_model *m2 = fnet_load_mem(eleven, sizeof eleven - 1, &err2);

        check(m && m->n_in == 3 && m->tables[0].support[0] == 2 && m->tables[0].bias[0] == 0.5f &&
                  m->tables[0].weight[0] == 1.0f && !m2 && err2.line == 2,
              "整數的前導零接受、11 位數拒絕；「+.5」「1.」接受（%s）", m2 ? "" : err2.msg);
        fnet_model_free(m);
        fnet_model_free(m2);
    }
    {
        /* an over-long decimal has its own message */
        char txt[300];
        fnet_error err;
        fnet_model *m;

        snprintf(txt, sizeof txt, HDR "table 0 depth 0 support 0\nsupport\nrow 0 0.%064d1 2\nend\n", 0);
        m = fnet_load_mem(txt, strlen(txt), &err);
        check(!m && err.line == 7 && strstr(err.msg, "太長") && strstr(err.msg, "64 個字元"),
              "67 個字元的十進位數字：第 7 行，訊息說太長（%s）", m ? "" : err.msg);
        fnet_model_free(m);
    }
}

/* ---------------- 5. generated code ---------------- */

static const char *cc_cmd(void)
{
    const char *c = getenv("X_TEST_CC");

    return (c && *c) ? c : "cc";
}

/* Runs a shell command; returns its exit status (-1 if it did not exit). */
static int run(const char *cmd)
{
    int r = system(cmd);

    if (r == -1 || !WIFEXITED(r))
        return -1;
    return WEXITSTATUS(r);
}

static int write_file(const char *path, const char *txt, size_t n)
{
    FILE *f = fopen(path, "wb");
    int bad;

    if (!f)
        return -1;
    bad = fwrite(txt, 1, n, f) != n;
    bad |= fclose(f) != 0;
    return bad ? -1 : 0;
}

static char *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    char *b = NULL;
    long l;

    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (l = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0) {
        b = (char *)malloc((size_t)l + 1);
        if (b && fread(b, 1, (size_t)l, f) != (size_t)l) {
            free(b);
            b = NULL;
        }
        if (b) {
            b[l] = 0;
            if (n)
                *n = (size_t)l;
        }
    }
    fclose(f);
    return b;
}

/* Every file name the test may create (removed at exit). */
static const char *const scratch[] = {
    "m.h", "main.c", "main.cpp", "prog", "in.bin", "out.bin", "cc.log", "probe.c", "probe.s",
    "bad.c", "bad.s", "fma.c", "fma_probe", "g.fnet", "g.h", "g2.h", "bad.fnet", "o.txt", "e.txt",
    "cxx.log", NULL};

static void cleanup(void)
{
    int i;

    for (i = 0; scratch[i]; i++)
        remove(scratch[i]);
}

static void show_log(const char *path)
{
    char *t = read_file(path, NULL);

    if (t) {
        printf("     --- %s ---\n%s\n     ---\n", path, t);
        free(t);
    }
}

static const char *MAIN_SRC =
    "#include <stdio.h>\n"
    "#include \"m.h\"\n"
    "int main(void)\n"
    "{\n"
    "    float x[NX], y[NY];\n"
    "    FILE *fi = fopen(\"in.bin\", \"rb\"), *fo = fopen(\"out.bin\", \"wb\");\n"
    "    if (!fi || !fo)\n"
    "        return 1;\n"
    "    while (fread(x, sizeof(float), NX, fi) == NX) {\n"
    "        fm(x, y);\n"
    "        if (fwrite(y, sizeof(float), NY, fo) != NY)\n"
    "            return 1;\n"
    "#if NY == 1\n"
    "        y[0] = fm_scalar(x);\n"
    "        if (fwrite(y, sizeof(float), 1, fo) != 1)\n"
    "            return 1;\n"
    "#endif\n"
    "    }\n"
    "    fclose(fi);\n"
    "    return fclose(fo) != 0;\n"
    "}\n";

/* Host FMA support for the generated FMA mode: returns the extra compiler
 * flag ("" or "-mfma") or NULL when the host has no FMA instruction. */
static const char *host_fma_flag(void)
{
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("fma"))
        return "-mfma";
#endif
    return NULL;
#elif defined(__aarch64__)
    return "";
#else
    return NULL;
#endif
}

/* Writes m.h, compiles main.c (or main.cpp with cxx) and checks the outputs
 * against fnet_eval for nin input vectors (in.bin). */
static int emit_and_run(const fnet_model *m, int mode, const char *cc, const char *extra,
                        int cxx, const float *xs, int nin, char *why, size_t whycap)
{
    char *txt = NULL, cmd[1024], *out;
    size_t n, on;
    fnet_error err;
    int i, o, per = m->n_out + (m->n_out == 1), ok = 1;
    float y[16];

    why[0] = 0;
    if (fnet_emit_c(m, "fm", mode, &txt, &n, &err) || write_file("m.h", txt, n)) {
        snprintf(why, whycap, "產生失敗：%s", err.msg);
        free(txt);
        return 0;
    }
    free(txt);
    if (write_file(cxx ? "main.cpp" : "main.c", MAIN_SRC, strlen(MAIN_SRC)) ||
        write_file("in.bin", (const char *)xs, sizeof(float) * (size_t)nin * m->n_in)) {
        snprintf(why, whycap, "寫檔失敗");
        return 0;
    }
    snprintf(cmd, sizeof cmd,
             "%s %s -O2 -Wall -Wextra -Werror -ffp-contract=off %s -DNX=%d -DNY=%d -o prog %s > cc.log 2>&1",
             cc, cxx ? "-std=c++11" : "-std=c99", extra, m->n_in, m->n_out, cxx ? "main.cpp" : "main.c");
    if (run(cmd) != 0) {
        show_log("cc.log");
        printf("     （命令：%s）\n", cmd);
        snprintf(why, whycap, "編譯失敗");
        return 0;
    }
    if (run("./prog") != 0 || !(out = read_file("out.bin", &on))) {
        snprintf(why, whycap, "執行失敗");
        return 0;
    }
    if (on != sizeof(float) * (size_t)nin * per) {
        free(out);
        snprintf(why, whycap, "輸出大小 %lu 不對", (unsigned long)on);
        return 0;
    }
    for (i = 0; i < nin && ok; i++) {
        float got[17];

        memcpy(got, out + sizeof(float) * (size_t)i * per, sizeof(float) * per);
        fnet_eval(m, xs + (size_t)i * m->n_in, y, mode);
        for (o = 0; o < m->n_out; o++) {
            if (!same_f(got[o], y[o]) || (y[o] == y[o] && fbits(got[o]) != fbits(y[o]))) {
                snprintf(why, whycap, "第 %d 個輸入的 y[%d]：產生的程式 %a，fnet_eval %a", i, o,
                         (double)got[o], (double)y[o]);
                ok = 0;
            }
        }
        if (m->n_out == 1 && ok && !same_f(got[1], y[0])) {
            snprintf(why, whycap, "第 %d 個輸入的 fm_scalar 不同", i);
            ok = 0;
        }
    }
    free(out);
    return ok;
}

static float *make_inputs(int n, int nin)
{
    float *xs = (float *)malloc(sizeof(float) * (size_t)n * nin);
    const float sp[] = {0.0f, -0.0f, INFINITY, -INFINITY, NAN, F_TRUE_MIN, -FLT_MIN, 1e30f};
    int i;

    if (!xs)
        return NULL;
    for (i = 0; i < n * nin; i++)
        xs[i] = rng_f(3.0f);
    /* the last 32 vectors carry special values */
    for (i = (nin - 32) * n; i < n * nin; i++) {
        if (rng_below(3) == 0)
            xs[i] = sp[rng_below(8)];
    }
    return xs;
}

static fnet_model *special_model(int n, int K, int M, int D, int S, int Z, uint64_t seed)
{
    fnet_model *m = rand_model(n, K, M, D, S, Z, seed);

    if (m && M > 0) {
        fnet_table *tb = &m->tables[0];

        tb->bias[0] = -0.0f;
        if (tb->n_support > 1)
            tb->weight[1] = F_TRUE_MIN;
        if (tb->n_support > 2)
            tb->weight[2] = 0.0f;
        if (tb->depth > 0)
            tb->gate_c[0] = -FLT_MIN;
        if (tb->depth > 0 && tb->gate_nnz[0] > 0)
            tb->gate_a[0] = -0.0f;
    }
    return m;
}

static const int emit_shapes[][6] = {   /* n, K, M, D, S, gate nnz */
    {16, 1, 8, 4, 4, 4}, {16, 9, 8, 4, 6, 4}, {1, 1, 3, 2, 1, 1}, {5, 3, 4, 0, 3, 0},
    {6, 2, 3, 3, 0, 2}, {8, 2, 0, 0, 0, 0}, {4, 1, 2, 5, 2, 0}};
#define N_EMIT_SHAPES ((int)(sizeof emit_shapes / sizeof emit_shapes[0]))
#define N_VEC 600

/* NAME rules of fnet_emit_c and the include guard: keywords, "main",
 * predefined macro names (linux, unix, i386) and reserved identifiers are
 * refused; names that differ only in case get
 * distinct guards, so both headers work in one translation unit. */
static void t_emit_names(const char *cc)
{
    static const char *const refused[] = {
        "int", "float", "return", "_Bool", "_Static_assert", "class", "new", "main", "constexpr",
        "restrict", "__x", "_X", "9bad", "a-b", "", "linux", "unix", "i386", NULL};
    static const char *const accepted[] = {"net", "NET", "_net", "b", "k", "x", "Int", NULL};
    fnet_model *m = rand_model(3, 1, 2, 3, 2, 2, 41);
    char *t1 = NULL, *t2 = NULL, cmd[600];
    size_t n1 = 0, n2 = 0;
    int i, bad = 0;

    for (i = 0; m && refused[i]; i++) {
        char *t = NULL;

        if (fnet_emit_c(m, refused[i], FNET_MODE_SEPARATE, &t, NULL, NULL) == 0) {
            printf("     名稱「%s」被接受了\n", refused[i]);
            bad++;
            free(t);
        }
    }
    for (i = 0; m && accepted[i]; i++) {
        char *t = NULL;

        if (fnet_emit_c(m, accepted[i], FNET_MODE_SEPARATE, &t, NULL, NULL) != 0) {
            printf("     名稱「%s」被拒絕了\n", accepted[i]);
            bad++;
        }
        free(t);
    }
    check(m && bad == 0, "fnet_emit_c 的名稱規則：關鍵字、main、編譯器預先定義的巨集名稱、保留名稱拒絕，一般名稱接受（%d 個不對）", bad);
    if (m && fnet_emit_c(m, "net", FNET_MODE_SEPARATE, &t1, &n1, NULL) == 0 &&
        fnet_emit_c(m, "NET", FNET_MODE_SEPARATE, &t2, &n2, NULL) == 0 && write_file("g.h", t1, n1) == 0 &&
        write_file("g2.h", t2, n2) == 0) {
        static const char src[] =
            "#include \"g.h\"\n#include \"g2.h\"\n"
            "float both(const float *x) { return net_scalar(x) + NET_scalar(x); }\n";
        int r;

        write_file("main.c", src, sizeof src - 1);
        snprintf(cmd, sizeof cmd, "%s -std=c99 -Wall -Wextra -Werror -ffp-contract=off -c -o prog main.c > cc.log 2>&1", cc);
        r = run(cmd);
        if (r != 0)
            show_log("cc.log");
        check(strstr(t1, "#ifndef FNET_GEN_net_H") && strstr(t2, "#ifndef FNET_GEN_NET_H") && r == 0,
              "名稱 net 與 NET 的標頭有不同的 include guard，可以一起 include 並呼叫");
    } else
        check(0, "名稱 net 與 NET：產生標頭失敗");
    free(t1);
    free(t2);
    fnet_model_free(m);
}

static void t_emit(void)
{
    const char *cc = cc_cmd(), *fma = host_fma_flag();
    char why[512], cmd[600];
    int s, mode, r;

    printf("產生的程式碼用 X_TEST_CC=「%s」編譯\n", cc);
    rng_state = 2024;
    for (s = 0; s < N_EMIT_SHAPES; s++) {
        const int *sh = emit_shapes[s];
        fnet_model *m = special_model(sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], 500u + (unsigned)s);
        float *xs = make_inputs(sh[0], N_VEC);

        for (mode = 0; mode < 2 && m && xs; mode++) {
            const char *extra = "";

            if (mode == FNET_MODE_FMA) {
                if (!fma) {
                    skip("產生的程式（融合乘加）n=%d K=%d M=%d D=%d：這台主機沒有 FMA 指令", sh[0], sh[1], sh[2], sh[3]);
                    continue;
                }
                extra = fma;
            }
            r = emit_and_run(m, mode, cc, extra, 0, xs, N_VEC, why, sizeof why);
            check(r, "產生的 C 程式（%s%s%s）n=%d K=%d M=%d D=%d S=%d：%d 個輸入與 fnet_eval 逐位元相同%s%s",
                  mode ? "融合乘加" : "分開乘加", *extra ? " " : "", extra, sh[0], sh[1], sh[2], sh[3], sh[4],
                  N_VEC, why[0] ? "：" : "", why);
            /* The separate mode stays separate even when the compiler may use
             * FMA instructions (needs -ffp-contract=off). */
            if (mode == FNET_MODE_SEPARATE && fma && *fma && s < 2) {
                r = emit_and_run(m, mode, cc, fma, 0, xs, N_VEC, why, sizeof why);
                check(r, "產生的 C 程式（分開乘加，以 %s -ffp-contract=off 編譯）n=%d K=%d：仍與 fnet_eval 逐位元相同%s%s",
                      fma, sh[0], sh[1], why[0] ? "：" : "", why);
            }
        }
        free(xs);
        fnet_model_free(m);
    }

    /* C++ */
    {
        static const char *cands[] = {"c++", "g++", "clang++", NULL};
        const char *cxx = NULL;
        char guess[256];
        int i;

        /* derive from X_TEST_CC first: gcc -> g++, clang -> clang++, cc -> c++ */
        snprintf(guess, sizeof guess, "%s", cc);
        {
            char *sp = strchr(guess, ' ');
            size_t l;

            if (sp)
                *sp = 0;
            l = strlen(guess);
            if (l >= 3 && !strcmp(guess + l - 3, "gcc") && l - 1 < sizeof guess - 2)
                strcpy(guess + l - 2, "++");
            else if (l >= 5 && !strcmp(guess + l - 5, "clang") && l + 2 < sizeof guess)
                strcat(guess, "++");
            else if (l >= 2 && !strcmp(guess + l - 2, "cc"))
                strcpy(guess + l - 2, "c++");
        }
        snprintf(cmd, sizeof cmd, "%s --version > cxx.log 2>&1", guess);
        if (run(cmd) == 0)
            cxx = guess;
        for (i = 0; !cxx && cands[i]; i++) {
            snprintf(cmd, sizeof cmd, "%s --version > cxx.log 2>&1", cands[i]);
            if (run(cmd) == 0)
                cxx = cands[i];
        }
        if (!cxx)
            skip("產生的程式碼以 C++ 編譯：找不到 C++ 編譯器");
        else {
            for (s = 0; s < 2; s++) {
                const int *sh = emit_shapes[s];
                fnet_model *m = special_model(sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], 900u + (unsigned)s);
                float *xs = make_inputs(sh[0], 200);

                for (mode = 0; mode < 2 && m && xs; mode++) {
                    if (mode == FNET_MODE_FMA && !fma) {
                        skip("產生的程式碼以 C++ 編譯（融合乘加）：這台主機沒有 FMA 指令");
                        continue;
                    }
                    r = emit_and_run(m, mode, cxx, mode ? fma : "", 1, xs, 200, why, sizeof why);
                    check(r, "產生的標頭以 C++（%s -std=c++11 -Wall -Wextra -Werror）編譯（%s）n=%d K=%d：與 fnet_eval 逐位元相同%s%s",
                          cxx, mode ? "融合乘加" : "分開乘加", sh[0], sh[1], why[0] ? "：" : "", why);
                }
                free(xs);
                fnet_model_free(m);
            }
        }
    }
    t_emit_names(cc);
}

/* ---------------- 6. assembly check ---------------- */

enum { ARCH_X86, ARCH_A64 };
#define ASM_MACHO 0x100 /* or'ed into arch: Mach-O syntax (Apple) */

/* x86 instruction prefixes and pseudo-prefixes ("{disp32}", "rex.W") */
static int x86_prefix(const char *mn)
{
    static const char *const pfx[] = {"notrack", "bnd", "rep", "repe", "repz", "repne", "repnz",
                                      "lock", "ds", "cs", "es", "ss", "fs", "gs", "addr16", "addr32",
                                      "data16", "data32", "rex", "rex64", "xacquire", "xrelease", NULL};
    int j;

    if (mn[0] == '{' || !strncmp(mn, "rex.", 4))
        return 1;
    for (j = 0; pfx[j]; j++)
        if (!strcmp(mn, pfx[j]))
            return 1;
    return 0;
}

/* AArch64 pointer-authentication branches (braa, braaz, blraa, ...) */
static int a64_pac_branch(const char *mn)
{
    return (!strncmp(mn, "bra", 3) || !strncmp(mn, "blra", 4)) &&
           (mn[strlen(mn) - 1] == 'a' || mn[strlen(mn) - 1] == 'b' || mn[strlen(mn) - 1] == 'z');
}

/* AArch64 fused multiply-add: scalar (fmadd, fmsub, fnmadd, fnmsub),
 * vector and by-element (fmla, fmls, the widening fmlal/fmlsl, bfmla...),
 * and the SVE destructive forms (fmad, fmsb, fnmad, fnmsb, fnmla, fnmls).
 * clang vectorises small generated functions into "fmla v.2s" */
static int a64_fused(const char *mn)
{
    static const char *const pfx[] = {"fmla", "fmls", "fnmla", "fnmls", "bfmla", "bfmls", NULL};
    static const char *const ex[] = {"fmadd", "fmsub", "fnmadd", "fnmsub", "fmad", "fmsb", "fnmad", "fnmsb", NULL};
    int j;

    for (j = 0; pfx[j]; j++)
        if (!strncmp(mn, pfx[j], strlen(pfx[j])))
            return 1;
    for (j = 0; ex[j]; j++)
        if (!strcmp(mn, ex[j]))
            return 1;
    return 0;
}

static int asm_ident(int c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
           c == '.' || c == '$';
}

/* Scans the assembly of function fn in file path: counts conditional
 * branches, calls and other transfers out of the straight line (tail jumps
 * to other symbols, indirect jumps and calls such as a jump-table dispatch)
 * and divisions; returns the instruction count, or -1 when fn is not
 * found.  The scan reads every statement: comments are dropped ("#" on
 * x86, "//" on AArch64, ";" in Mach-O AArch64), ";" otherwise separates
 * statements on one line, and labels ("name:") in front of a statement are
 * dropped, not the statement.  x86 instruction prefixes and pseudo-prefixes
 * (notrack, bnd, rep, lock, segment, addr32, data16, rex64, rex.W,
 * {disp32}, ...) are skipped before the mnemonic is read: gcc with
 * -fcf-protection writes a jump-table dispatch as "notrack jmp *%rax".
 * With ASM_MACHO the function label is "_fn:", local labels start with
 * "L" and the function ends at the next non-local label.  A non-local
 * label also ends it on ELF, so a cold part that a compiler places inside
 * the function ("fm.cold:") would end the scan early; gcc places it after
 * the hot part, and the branch that reaches it is counted.  Not covered:
 * rep-prefixed string instructions (a run time that depends on a count
 * register), which the generator does not produce. */
static int scan_asm(const char *path, const char *fn, int arch, int *nbr, int *ncall, int *ndiv,
                    int *nfused)
{
    FILE *f = fopen(path, "r");
    char line[512], lab[160];
    int in = 0, ninsn = 0, macho = (arch & ASM_MACHO) != 0, done = 0;
    const char *loc = macho ? "L" : ".L";

    arch &= ~ASM_MACHO;
    *nbr = *ncall = *ndiv = *nfused = 0;
    if (!f)
        return -1;
    snprintf(lab, sizeof lab, "%s%s:", macho ? "_" : "", fn);
    while (!done && fgets(line, sizeof line, f)) {
        char *st, *nx, *q;

        line[strcspn(line, "\r\n")] = 0;
        if (arch == ARCH_X86) {
            /* "#" starts a comment, except in a character constant
             * ("$'#'") or a string */
            for (q = line; *q && *q != '#'; q++) {
                if (*q == '\'' && q[1]) {
                    q++;
                    if (q[1] == '\'')
                        q++;
                } else if (*q == '"') {
                    while (q[1] && q[1] != '"')
                        q++;
                    if (q[1])
                        q++;
                }
            }
            *q = 0;
        } else {
            if ((q = strstr(line, "//")))
                *q = 0;
            if (macho && (q = strchr(line, ';')))
                *q = 0;
        }
        if (!in) {
            if (strncmp(line, lab, strlen(lab)))
                continue;
            in = 1;              /* a statement after the label is read too */
            memmove(line, line + strlen(lab), strlen(line + strlen(lab)) + 1);
        }
        for (st = line; st && !done; st = nx) {
            char *p = st, mn[64], op[512];
            int k, local;

            if ((nx = strchr(st, ';')))
                *nx++ = 0;
            while (*p == ' ' || *p == '\t')
                p++;
            /* labels in front of the statement; a non-local label (the next
             * function or object) or the end-of-function label ends fn */
            for (;;) {
                char *e = p;

                while (asm_ident((unsigned char)*e))
                    e++;
                if (e == p || *e != ':')
                    break;
                local = macho ? (p[0] == 'L' || p[0] == 'l') : !strncmp(p, ".L", 2);
                if (!local || !strncmp(p + (p[0] == '.'), "Lfunc_end", 9)) {
                    done = 1;
                    break;
                }
                p = e + 1;
                while (*p == ' ' || *p == '\t')
                    p++;
            }
            if (done)
                break;
            if (!strncmp(p, ".size", 5) || !strncmp(p, ".cfi_endproc", 12)) {
                done = 1;
                break;
            }
            if (!*p || *p == '.')
                continue;                /* empty or a directive */
            for (;;) {
                k = 0;
                while (*p && *p != ' ' && *p != '\t' && k < 63)
                    mn[k++] = *p++;
                mn[k] = 0;
                while (*p == ' ' || *p == '\t')
                    p++;
                if (arch != ARCH_X86 || !x86_prefix(mn) || !*p)
                    break;
            }
            snprintf(op, sizeof op, "%s", p);
            ninsn++;
            if (arch == ARCH_X86) {
                if (mn[0] == 'j' && strcmp(mn, "jmp") && strcmp(mn, "jmpq"))
                    (*nbr)++;
                else if (!strncmp(mn, "loop", 4))
                    (*nbr)++;
                else if (!strncmp(mn, "call", 4))
                    (*ncall)++;
                else if ((!strcmp(mn, "jmp") || !strcmp(mn, "jmpq")) && strncmp(op, loc, strlen(loc)))
                    (*ncall)++;          /* tail call or indirect jump ("*%rax") */
                if (strstr(mn, "div"))
                    (*ndiv)++;
                if (!strncmp(mn, "vfmadd", 6) || !strncmp(mn, "vfmsub", 6) || !strncmp(mn, "vfnmadd", 7) ||
                    !strncmp(mn, "vfnmsub", 7))
                    (*nfused)++;
            } else {
                /* b.cond, bc.cond (FEAT_HBC), cbz, cbnz and the compare-and-
                 * branch forms cb<cc>, cbb<cc>, cbh<cc> (FEAT_CMPBR), tbz, tbnz */
                if (!strncmp(mn, "b.", 2) || !strncmp(mn, "bc.", 3) || !strncmp(mn, "cb", 2) ||
                    !strcmp(mn, "tbz") || !strcmp(mn, "tbnz"))
                    (*nbr)++;
                else if (!strcmp(mn, "bl") || !strcmp(mn, "blr") || !strcmp(mn, "br") || a64_pac_branch(mn) ||
                         (!strcmp(mn, "b") && strncmp(op, loc, strlen(loc))))
                    (*ncall)++;
                if (strstr(mn, "div"))
                    (*ndiv)++;
                if (a64_fused(mn))
                    (*nfused)++;
            }
        }
    }
    fclose(f);
    return in ? ninsn : -1;
}

static const char *BAD_SRC =
    "extern void fnet_ext_sink(float v);\n"
    "void bad_branch(const float *x, float *y)\n"
    "{\n"
    "    float s = 0.0f;\n"
    "    while (s < x[0])\n"
    "        s = s + x[1] + 1.0f;\n"
    "    y[0] = s;\n"
    "}\n"
    "void bad_call(const float *x, float *y)\n"
    "{\n"
    "    fnet_ext_sink(x[0]);\n"
    "    y[0] = x[1];\n"
    "}\n"
    "void bad_div(const float *x, float *y)\n"
    "{\n"
    "    y[0] = x[0] / x[1];\n"
    "}\n"
    "void bad_jtab(const float *x, float *y)\n"
    "{\n"
    "    unsigned k = (unsigned)(x[0] > 0.0f) | ((unsigned)(x[1] > 0.0f) << 1) |\n"
    "                 ((unsigned)(x[2] > 0.0f) << 2);\n"
    "    switch (k & 7u) {\n"
    "    case 0: y[0] = x[1] * 3.0f; break;\n"
    "    case 1: y[0] = x[2] + 1.0f; break;\n"
    "    case 2: y[0] = x[3] - 7.0f; break;\n"
    "    case 3: y[0] = x[4] * x[5]; break;\n"
    "    case 4: y[0] = x[6] * 2.5f; break;\n"
    "    case 5: y[0] = x[7] - x[3]; break;\n"
    "    case 6: y[0] = x[7] * x[1]; break;\n"
    "    case 7: y[0] = x[0] + x[5] * 9.0f; break;\n"
    "    }\n"
    "}\n"
    "void good_fn(const float *x, float *y)\n"
    "{\n"
    "    y[0] = x[0] * x[1] + (float)(x[2] > 0.0f);\n"
    "}\n";

/* Taking the address keeps fm (and fm_scalar) as functions of their own,
 * so the checker scans the generated body itself, inlined or not. */
static const char *PROBE_SRC =
    "#include \"m.h\"\n"
    "void (*fnet_keep)(const float *, float *) = fm;\n"
    "#if NY == 1\n"
    "float (*fnet_keep1)(const float *) = fm_scalar;\n"
    "#endif\n";

/* Shapes for the assembly check only (same columns as emit_shapes): no
 * gates and several outputs, which clang -O2 vectorises for AArch64 into
 * "fmla v.2s" in the FMA mode, so the scanner must count vector fused
 * instructions. */
static const int asm_shapes[][6] = {{8, 2, 2, 0, 2, 0}, {8, 16, 2, 0, 2, 0}};
#define N_ASM_SHAPES ((int)(sizeof asm_shapes / sizeof asm_shapes[0]))

/* opts: the optimisation levels the generated code is compiled at (the
 * negative controls use -O2).  gcc at -O0 / -Og keeps a comparison inside
 * a larger expression as a conditional jump, hence the low levels. */
static void asm_one(const char *label, const char *cc, const char *flags, int arch, const char *fma,
                    const char *const *opts)
{
    char cmd[1024];
    int nb, nc, nd, nf, ni, s, mode, oi;
    struct { const char *fn; int want; } neg[] = {
        {"bad_branch", 0}, {"bad_call", 1}, {"bad_div", 2}, {"bad_jtab", 3}, {"good_fn", -1}};
    int k;

    /* negative controls: the checker must see each defect */
    write_file("bad.c", BAD_SRC, strlen(BAD_SRC));
    snprintf(cmd, sizeof cmd, "%s %s -std=c99 -O2 -fno-asynchronous-unwind-tables -S -o bad.s bad.c > cc.log 2>&1",
             cc, flags);
    if (run(cmd) != 0) {
        show_log("cc.log");
        check(0, "組語檢查（%s）：無法編譯對照組：%s", label, cmd);
        return;
    }
    for (k = 0; k < 5; k++) {
        int got[4];

        ni = scan_asm("bad.s", neg[k].fn, arch, &got[0], &got[1], &got[2], &got[3]);
        if (neg[k].want == 3)   /* switch on x: a jump table (gcc x86-64: "notrack jmp *%rax") or a branch tree */
            check(ni > 0 && got[0] + got[1] > 0,
                  "組語檢查（%s）對照組：在 %s 找到條件分支或間接跳躍（%d、%d 個）", label, neg[k].fn, got[0], got[1]);
        else if (neg[k].want < 0)
            check(ni > 0 && got[0] == 0 && got[1] == 0 && got[2] == 0,
                  "組語檢查（%s）對照組：沒有缺陷的 %s 通過（%d 個指令）", label, neg[k].fn, ni);
        else
            check(ni > 0 && got[neg[k].want] > 0, "組語檢查（%s）對照組：在 %s 找到%s（%d 個）", label, neg[k].fn,
                  neg[k].want == 0 ? "條件分支" : neg[k].want == 1 ? "呼叫或間接跳躍" : "除法指令", got[neg[k].want]);
    }
    rng_state = 77;
    for (s = 0; s < N_EMIT_SHAPES + N_ASM_SHAPES; s++) {
        const int *sh = s < N_EMIT_SHAPES ? emit_shapes[s] : asm_shapes[s - N_EMIT_SHAPES];
        fnet_model *m = rand_model(sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], 300u + (unsigned)s);
        char *txt;
        size_t n;

        for (mode = 0; mode < 2 && m; mode++) {
            if (mode == FNET_MODE_FMA && !fma) {
                skip("組語檢查（%s，融合乘加）n=%d K=%d：目標沒有 FMA 指令", label, sh[0], sh[1]);
                continue;
            }
            if (fnet_emit_c(m, "fm", mode, &txt, &n, NULL) || write_file("m.h", txt, n)) {
                check(0, "組語檢查（%s）：產生程式碼失敗", label);
                continue;
            }
            free(txt);
            write_file("probe.c", PROBE_SRC, strlen(PROBE_SRC));
            for (oi = 0; opts[oi]; oi++) {
                snprintf(cmd, sizeof cmd,
                         "%s %s %s -std=c99 %s -ffp-contract=off -fno-asynchronous-unwind-tables -DNY=%d -S -o probe.s probe.c > cc.log 2>&1",
                         cc, flags, fma ? fma : "", opts[oi], sh[1]);
                if (run(cmd) != 0) {
                    show_log("cc.log");
                    check(0, "組語檢查（%s）：無法編譯：%s", label, cmd);
                    continue;
                }
                /* Both modes are compiled for a target with FMA when there is
                 * one: the separate mode must then still contain no fused
                 * instruction (-ffp-contract=off), the FMA mode must use them
                 * whenever the model has a product. */
                {
                    const char *fns[2] = {"fm", "fm_scalar"};
                    int f, prod = sh[2] > 0 && (sh[4] > 0 || (sh[3] > 0 && sh[5] > 0));

                    for (f = 0; f < (sh[1] == 1 ? 2 : 1); f++) {
                        int fused_ok;

                        ni = scan_asm("probe.s", fns[f], arch, &nb, &nc, &nd, &nf);
                        fused_ok = mode ? (nf > 0) == prod : nf == 0;
                        check(ni > 0 && nb == 0 && nc == 0 && nd == 0 && (fma == NULL || fused_ok),
                              "組語檢查（%s %s%s%s，%s）%s，n=%d K=%d M=%d D=%d：%d 個指令，條件分支 %d、呼叫或間接跳躍 %d、除法 %d、融合乘加 %d",
                              label, opts[oi], fma && *fma ? " " : "", fma ? fma : "", mode ? "融合乘加" : "分開乘加", fns[f],
                              sh[0], sh[1], sh[2], sh[3], ni, nb, nc, nd, nf);
                    }
                }
            }
        }
        fnet_model_free(m);
    }
}

/* The scanner itself on hand-written assembly: forms that leave the
 * straight line must be found (want 1), straight-line code must pass
 * (want 0) and a missing function gives -1 (want -1). */
static void t_scan_asm(void)
{
    static const struct { int arch; const char *fn, *txt; int want; } C[] = {
        {ARCH_X86, "fm", "fm:\n\tmovl %eax, %ebx; jne .L3\n\tret\n.L3:\n\tret\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n.L2:\tjne .L3\n\tret\n.L3:\n\tret\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n\taddr32 call foo\n\tret\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n\trex64 jmp *%rax\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n\tdata16 jmp *%rax\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n\t{disp32} jne .L1\n.L1:\n\tret\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n\tnotrack jmp *%rax\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n\tjrcxz .L1\n.L1:\tloop .L1\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n\tdivss %xmm1, %xmm0 # x / y\n\tret\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n\tmovss (%rdi), %xmm0 # jne .L9\n\tjmp .L2\n.L2:\n\tret\n\t.size fm, .-fm\n"
                         "other:\n\tjne .L9\n", 0},
        {ARCH_X86, "fm", "fm:\n\tret\nother:\n\tcall abort\n", 0},
        {ARCH_X86, "fm", "fm:\n\tmovb $'#', %al; jne .L3\n.L3:\n\tret\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\n\tmovb $'#, %al\n\t.ascii \"#\"; jne .L3\n.L3:\n\tret\n\t.size fm, .-fm\n", 1},
        {ARCH_X86, "fm", "fm:\tjne .L1\n.L1:\n\tret\n\t.size fm, .-fm\n", 1},
        {ARCH_A64, "fm", "fm:\n\tbc.eq .L1\n.L1:\n\tret\n.Lfunc_end0:\n", 1},
        {ARCH_A64, "fm", "fm:\n\tcbgt w0, #3, .L1\n.L1:\n\tret\n.Lfunc_end0:\n", 1},
        {ARCH_A64, "fm", "fm:\n\tcbbne w0, w1, .L1\n.L1:\n\tret\n.Lfunc_end0:\n", 1},
        {ARCH_A64, "fm", "fm:\n\tbraaz x1\n\tret\n.Lfunc_end0:\n", 1},
        {ARCH_A64, "fm", "fm:\n\tblraa x1, x2\n\tretaa\n.Lfunc_end0:\n", 1},
        {ARCH_A64, "fm", "fm:\n\tsdivr z0.s, p0/m, z0.s, z1.s\n\tret\n.Lfunc_end0:\n", 1},
        {ARCH_A64, "fm", "fm:\n\tfmov s0, #1.0; cbz w8, .L1\n.L1:\n\tret\n.Lfunc_end0:\n", 1},
        {ARCH_A64, "fm", "fm:\n\tfcmp s0, #0.0\n\tfcsel s0, s1, s0, gt // b.gt .L9\n\tb .L2\n.L2:\n\tret\n"
                         ".Lfunc_end0:\n", 0},
        {ARCH_A64 | ASM_MACHO, "fm", "_fm:                ; @fm\n\tcmp w8, #3\n\tb.gt LBB0_4\nLBB0_4:\n\tret\n"
                                     "\t.cfi_endproc\n", 1},
        {ARCH_A64 | ASM_MACHO, "fm", "_fm:                ; @fm\n\tb _sink\n", 1},
        {ARCH_A64 | ASM_MACHO, "fm", "_fm:                ; @fm\n\tfmov s0, #1.0 ; b.gt LBB9\n\tb LBB0_1\n"
                                     "LBB0_1:\n\tret\n_next:\n\tbl _abort\n", 0},
        {ARCH_A64, "fm", "_fm:\n\tret\n", -1},
    };
    /* fused multiply-add count (nf) */
    static const struct { int arch; const char *txt; int nf; } F[] = {
        {ARCH_X86, "fm:\n\tvfmadd231ps %xmm2, %xmm1, %xmm0\n\tvfnmsub132ss %xmm2, %xmm1, %xmm0\n\tret\n"
                   "\t.size fm, .-fm\n", 2},
        {ARCH_X86, "fm:\n\tvmulss %xmm2, %xmm1, %xmm0\n\tvaddss %xmm3, %xmm0, %xmm0\n\tret\n\t.size fm, .-fm\n", 0},
        {ARCH_A64, "fm:\n\tfmadd s0, s1, s2, s0\n\tfmla v2.2s, v1.2s, v0.s[0]\n\tfmls v0.4s, v1.4s, v2.4s\n"
                   "\tret\n.Lfunc_end0:\n", 3},
        {ARCH_A64, "fm:\n\tfmad z0.s, p0/m, z1.s, z2.s\n\tfnmla z0.s, p0/m, z1.s, z2.s\n\tfmlal v0.4s, v1.4h, v2.4h\n"
                   "\tret\n.Lfunc_end0:\n", 3},
        {ARCH_A64, "fm:\n\tfmul v0.2s, v1.2s, v2.2s\n\tfadd v0.2s, v0.2s, v3.2s\n\tfmax s0, s0, s1\n\tret\n"
                   ".Lfunc_end0:\n", 0},
        {ARCH_A64 | ASM_MACHO, "_fm:                ; @fm\n\tfmla.4s v4, v2, v0\n\tfmul.4s v1, v1, v2\n\tret\n"
                               "\t.cfi_endproc\n", 1},
    };
    int i, bad = 0, n = (int)(sizeof C / sizeof C[0]), nfc = (int)(sizeof F / sizeof F[0]);

    for (i = 0; i < nfc; i++) {
        int nb, nc, nd, nf, ni;

        write_file("scan.s", F[i].txt, strlen(F[i].txt));
        ni = scan_asm("scan.s", "fm", F[i].arch, &nb, &nc, &nd, &nf);
        if (ni < 0 || nb || nc || nd || nf != F[i].nf) {
            printf("     | 組語掃描融合乘加例子 %d：應該是 %d 個，得到 %d（%d 個指令，分支 %d、呼叫 %d、除法 %d）\n", i,
                   F[i].nf, nf, ni, nb, nc, nd);
            bad++;
        }
    }
    for (i = 0; i < n; i++) {
        int nb, nc, nd, nf, ni, res;

        write_file("scan.s", C[i].txt, strlen(C[i].txt));
        ni = scan_asm("scan.s", C[i].fn, C[i].arch, &nb, &nc, &nd, &nf);
        res = ni < 0 ? -1 : (nb || nc || nd) ? 1 : 0;
        if (res != C[i].want) {
            printf("     | 組語掃描例子 %d：應該是 %d，得到 %d（%d 個指令，分支 %d、呼叫 %d、除法 %d）\n", i, C[i].want,
                   res, ni, nb, nc, nd);
            bad++;
        }
    }
    remove("scan.s");
    check(bad == 0, "組語掃描器（手寫組語 %d 例：「;」分隔、標籤後的指令、x86 前綴與 {disp32}、AArch64 PAC 分支、"
          "SVE 除法、Mach-O 語法；直線程式碼通過；另 %d 例融合乘加計數，含 AArch64 向量 fmla 與 SVE）：%d 例不對",
          n, nfc, bad);
}

static void t_asm(void)
{
    static const char *const host_opts[] = {"-O0", "-Og", "-O2", NULL};
    static const char *const cross_opts[] = {"-O2", NULL};
    const char *cc = cc_cmd(), *fma = host_fma_flag();

    t_scan_asm();

#if defined(__APPLE__)
#define HOST_OBJ ASM_MACHO
#else
#define HOST_OBJ 0
#endif
#if defined(__x86_64__)
    asm_one("主機 x86-64", cc, "", ARCH_X86 | HOST_OBJ, fma, host_opts);
#elif defined(__aarch64__)
    asm_one("主機 AArch64", cc, "", ARCH_A64 | HOST_OBJ, fma, host_opts);
#else
    skip("組語檢查（主機）：這個架構沒有指令分類表");
#endif
    if (run("clang --version > cc.log 2>&1") == 0) {
        char probe[256];

        /* the cross target must work without system headers: the probe and
         * the generated header include none */
        snprintf(probe, sizeof probe, "clang --target=aarch64-linux-gnu -std=c99 -O2 -S -o bad.s -x c /dev/null > cc.log 2>&1");
        if (run(probe) == 0)
            asm_one("clang --target=aarch64-linux-gnu", "clang", "--target=aarch64-linux-gnu", ARCH_A64, "", cross_opts);
        else
            skip("組語檢查（AArch64）：clang 不能產生 aarch64 組語");
        /* Mach-O syntax ("_fm:", "LBB0_2", ";" comments), as on an Apple
         * host: checks the scanner on that syntax without a Mac */
        snprintf(probe, sizeof probe, "clang --target=arm64-apple-macos11 -std=c99 -O2 -S -o bad.s -x c /dev/null > cc.log 2>&1");
        if (run(probe) == 0)
            asm_one("clang --target=arm64-apple-macos11", "clang", "--target=arm64-apple-macos11", ARCH_A64 | ASM_MACHO, "",
                    cross_opts);
        else
            skip("組語檢查（Mach-O AArch64）：clang 不能產生 arm64-apple-macos 組語");
    } else
        skip("組語檢查（AArch64）：找不到 clang");
}

/* ---------------- 7. the fnetc tool ---------------- */

/* Single-quotes s for /bin/sh ("'" becomes '\''); 0 ok, -1 too long. */
static int shell_quote(const char *s, char *out, size_t cap)
{
    size_t o = 0;

    if (cap < 3)
        return -1;
    out[o++] = '\'';
    for (; *s; s++) {
        if (*s == '\'') {
            if (o + 4 >= cap)
                return -1;
            memcpy(out + o, "'\\''", 4);
            o += 4;
        } else {
            if (o + 1 >= cap)
                return -1;
            out[o++] = *s;
        }
    }
    if (o + 2 > cap)
        return -1;
    out[o++] = '\'';
    out[o] = 0;
    return 0;
}

/* Runs a command whose output goes to o.txt and that must exit with
 * status 2 printing want: a shell syntax error (also status 2) does not
 * count. */
static int exit2_with(const char *cmd, const char *want)
{
    int r = run(cmd);
    char *o = read_file("o.txt", NULL);
    int ok = r == 2 && o && strstr(o, want);

    free(o);
    return ok;
}

/* usage error: status 2 and the usage text */
static int usage_error(const char *cmd)
{
    return exit2_with(cmd, "fnetc check <模型.fnet>");
}

static void t_tool(void)
{
    const char *bin = getenv("X_MOD_BIN");
    char tool[1024], qt[4200], cmd[8192];
    fnet_shape sh;
    fnet_model *ref, *m;
    char *want = NULL, *got = NULL;
    size_t wl = 0, gl = 0;
    int r, ok, o;

    if (!bin || !*bin) {
        skip("fnetc 工具：沒有設定 X_MOD_BIN（由 tests/run.sh 提供）");
        return;
    }
    snprintf(tool, sizeof tool, "%s/fnetc", bin);
    {
        FILE *f = fopen(tool, "rb");

        check(f != NULL, "fnetc 工具存在：%s", tool);
        if (!f)
            return;
        fclose(f);
    }
    if (shell_quote(tool, qt, sizeof qt)) {
        check(0, "fnetc 工具的路徑太長：%s", tool);
        return;
    }
    snprintf(cmd, sizeof cmd, "%s --help > o.txt 2>&1", qt);
    check(run(cmd) == 0, "fnetc --help：結束碼 0");
    snprintf(cmd, sizeof cmd, "%s > o.txt 2>&1", qt);
    check(usage_error(cmd), "fnetc（沒有參數）：結束碼 2，印出用法");
    snprintf(cmd, sizeof cmd, "%s frobnicate > o.txt 2>&1", qt);
    check(usage_error(cmd), "fnetc frobnicate：結束碼 2，印出用法");
    snprintf(cmd, sizeof cmd, "%s gen --inputs 3 > o.txt 2>&1", qt);
    check(usage_error(cmd), "fnetc gen 少了參數：結束碼 2，印出用法");
    snprintf(cmd, sizeof cmd, "%s gen --inputs 3 --outputs 1 --tables 1 --gates 17 --support 1 > o.txt 2>&1", qt);
    check(usage_error(cmd), "fnetc gen --gates 17：結束碼 2，印出用法");
    snprintf(cmd, sizeof cmd, "%s check no_such.fnet > o.txt 2>&1", qt);
    check(run(cmd) == 1, "fnetc check 不存在的檔案：結束碼 1");
    {
        static const char bt[] = "fnet 1\ninputs 2\noutputs 1\ntables 1\ntable 0 depth 0 support 3\n";

        write_file("bad.fnet", bt, sizeof bt - 1);
    }
    snprintf(cmd, sizeof cmd, "%s check bad.fnet > o.txt 2> e.txt", qt);
    r = run(cmd);
    got = read_file("e.txt", NULL);
    check(r == 1 && got && strstr(got, "第 5 行") && strstr(got, "support 大小 3 超出範圍"),
          "fnetc check 有錯的檔案：結束碼 1，訊息有行號與原因");
    free(got);

    sh.n_in = 16;
    sh.n_out = 9;
    sh.n_tables = 6;
    sh.depth = 4;
    sh.support = 5;
    sh.gate_nnz = 3;
    snprintf(cmd, sizeof cmd,
             "%s gen --inputs 16 --outputs 9 --tables 6 --gates 4 --support 5 --gate-nnz 3 --seed 31337 -o g.fnet > o.txt 2>&1",
             qt);
    r = run(cmd);
    ref = fnet_model_random(&sh, 31337, NULL);
    got = read_file("g.fnet", &gl);
    ok = ref && fnet_write_mem(ref, &want, &wl, NULL) == 0;
    check(r == 0 && ok && got && gl == wl && memcmp(got, want, wl) == 0,
          "fnetc gen：檔案與 fnet_model_random（同一個種子）的寫出逐位元組相同（%lu 位元組）", (unsigned long)gl);
    free(got);
    free(want);
    want = got = NULL;

    snprintf(cmd, sizeof cmd, "%s check g.fnet > o.txt 2>&1", qt);
    r = run(cmd);
    got = read_file("o.txt", NULL);
    check(r == 0 && got && strstr(got, "格式正確") && strstr(got, "inputs 16") && strstr(got, "tables 6"),
          "fnetc check：結束碼 0，摘要正確");
    free(got);

    for (o = 0; o < 2 && ref; o++) {
        snprintf(cmd, sizeof cmd, "%s emit g.fnet -o g.h --name tool_fn%s > o.txt 2>&1", qt, o ? " --fma" : "");
        r = run(cmd);
        got = read_file("g.h", &gl);
        ok = fnet_emit_c(ref, "tool_fn", o, &want, &wl, NULL) == 0;
        check(r == 0 && ok && got && gl == wl && memcmp(got, want, wl) == 0,
              "fnetc emit%s：與 fnet_emit_c 的輸出逐位元組相同", o ? " --fma" : "");
        free(got);
        free(want);
        want = got = NULL;
    }
    snprintf(cmd, sizeof cmd, "%s emit g.fnet -o g2.h --name 9bad > o.txt 2>&1", qt);
    check(run(cmd) == 1, "fnetc emit --name 9bad（不合用的名稱）：結束碼 1");

    m = fnet_load_file("g.fnet", NULL);
    for (o = 0; o < 2 && m; o++) {
        float x[16], y[9];
        double xd[16], yd[9];
        char args[1024], hx[40], *p;
        int i, nl = 0;

        args[0] = 0;
        for (i = 0; i < 16; i++) {
            x[i] = i == 3 ? NAN : i == 5 ? -INFINITY : rng_f(2.0f);
            xd[i] = x[i];
            if (i == 3)
                strcpy(hx, "nan");
            else
                fnet_format_hex(x[i], hx);
            strcat(args, " ");
            strcat(args, hx);
        }
        fnet_eval(m, x, y, o);
        fnet_eval_ref(m, xd, yd);
        snprintf(cmd, sizeof cmd, "%s eval g.fnet%s%s > o.txt 2>&1", qt, o ? " --fma" : "", args);
        r = run(cmd);
        got = read_file("o.txt", NULL);
        ok = r == 0 && got != NULL;
        for (p = got; ok && p && (p = strstr(p, "y[")) != NULL; p++) {
            int idx;
            char h[64], rs[64];
            float v;
            double rv;

            if (sscanf(p, "y[%d] = %*s (%63[^)])  ref = %63s", &idx, h, rs) != 3 || idx < 0 || idx > 8 ||
                (fnet_parse_float(h, &v) != 0 && strcmp(h, "nan") && strcmp(h, "inf") && strcmp(h, "-inf"))) {
                ok = 0;
                break;
            }
            if (!strcmp(h, "nan"))
                v = NAN;
            else if (!strcmp(h, "inf"))
                v = INFINITY;
            else if (!strcmp(h, "-inf"))
                v = -INFINITY;
            rv = strtod(rs, NULL);
            ok &= same_f(v, y[idx]) && (rv == yd[idx] || (rv != rv && yd[idx] != yd[idx]) ||
                                        fabs(rv - yd[idx]) <= 1e-15 * fabs(yd[idx]));
            nl++;
        }
        check(ok && nl == 9, "fnetc eval%s（含 NaN、-Inf 輸入）：9 個輸出與 fnet_eval 逐位元相同、參考值相同",
              o ? " --fma" : "");
        free(got);
    }
    snprintf(cmd, sizeof cmd, "%s eval g.fnet 1 2 3 > o.txt 2>&1", qt);
    check(exit2_with(cmd, "個輸入，卻給了 3 個值"), "fnetc eval 輸入個數不對：結束碼 2，訊息說明個數");
    snprintf(cmd, sizeof cmd, "%s bench g.fnet --iters 2000 > o.txt 2>&1", qt);
    r = run(cmd);
    got = read_file("o.txt", NULL);
    check(r == 0 && got && strstr(got, "ns") && strstr(got, "只量這台主機"),
          "fnetc bench：結束碼 0，輸出說明只量這台主機");
    free(got);
    snprintf(cmd, sizeof cmd, "%s bench g.fnet --iters 0 > o.txt 2>&1", qt);
    check(usage_error(cmd), "fnetc bench --iters 0：結束碼 2，印出用法");
    snprintf(cmd, sizeof cmd, "%s gen --inputs 2 --outputs 1 --tables 1 --gates 1 --support 1 --seed ' -5' > o.txt 2>&1",
             qt);
    check(usage_error(cmd), "fnetc gen --seed ' -5'（前面有空白的負數）：結束碼 2，印出用法");
    {
        /* every numeric option: decimal digits only (no blank, no sign) */
        static const char *const badn[] = {
            "--inputs ' 3'", "--inputs '+3'", "--inputs '3 '", "--tables '-0'", "--tables '+0'",
            "--gates ''", "--seed '+5'", "--seed 0x", "--seed 0xg", "--seed 08x", NULL};
        static const char *const G = "--inputs 3 --outputs 1 --tables 1 --gates 1 --support 1";
        int bad = 0, i;

        for (i = 0; badn[i]; i++) {
            /* the bad option comes last, so it overrides a good one */
            snprintf(cmd, sizeof cmd, "%s gen %s %s > o.txt 2>&1", qt, G, badn[i]);
            if (!usage_error(cmd)) {
                printf("     | gen %s：不是用法錯誤\n", badn[i]);
                bad++;
            }
        }
        snprintf(cmd, sizeof cmd, "%s bench g.fnet --iters ' 5' > o.txt 2>&1", qt);
        if (!usage_error(cmd)) {
            printf("     | bench --iters ' 5'：不是用法錯誤\n");
            bad++;
        }
        check(bad == 0, "fnetc 的整數選項只收十進位數字（前面的空白、+、- 都是用法錯誤；%d 個例外）", bad);
    }
    {
        /* a leading 0 is decimal: 010 is 10 (not octal 8), 08 is 8;
         * 0x10 is 16 */
        static const char *const pair[][2] = {{"010", "10"}, {"08", "8"}, {"0x10", "16"}, {"0X1f", "31"}};
        static const char *const G = "--inputs 3 --outputs 2 --tables 2 --gates 2 --support 2";
        int bad = 0, i;

        for (i = 0; i < 4; i++) {
            char *a, *b;
            size_t la = 0, lb = 0;

            snprintf(cmd, sizeof cmd, "%s gen %s --seed %s -o sa.fnet > o.txt 2>&1", qt, G, pair[i][0]);
            r = run(cmd);
            snprintf(cmd, sizeof cmd, "%s gen %s --seed %s -o sb.fnet > o.txt 2>&1", qt, G, pair[i][1]);
            r |= run(cmd);
            a = read_file("sa.fnet", &la);
            b = read_file("sb.fnet", &lb);
            if (r || !a || !b || la != lb || memcmp(a, b, la)) {
                printf("     | --seed %s 與 --seed %s 的模型不同（或失敗）\n", pair[i][0], pair[i][1]);
                bad++;
            }
            free(a);
            free(b);
            remove("sa.fnet");
            remove("sb.fnet");
        }
        {
            /* 011 is not octal 9 */
            char *a, *b;
            size_t la = 0, lb = 0;

            snprintf(cmd, sizeof cmd, "%s gen %s --seed 9 -o sa.fnet > o.txt 2>&1", qt, G);
            r = run(cmd);
            snprintf(cmd, sizeof cmd, "%s gen %s --seed 011 -o sb.fnet > o.txt 2>&1", qt, G);
            r |= run(cmd);
            a = read_file("sa.fnet", &la);
            b = read_file("sb.fnet", &lb);
            if (r || !a || !b || (la == lb && !memcmp(a, b, la))) {
                printf("     | --seed 011 和 --seed 9（八進位的 011）給了相同的模型（或失敗）\n");
                bad++;
            }
            free(a);
            free(b);
            remove("sa.fnet");
            remove("sb.fnet");
        }
        check(bad == 0, "fnetc gen --seed：開頭的 0 仍是十進位（010 = 10、08 = 8），0x 開頭是十六進位（%d 個例外）",
              bad);
    }
    snprintf(cmd, sizeof cmd, "%s emit g.fnet -o g2.h --name int > o.txt 2>&1", qt);
    check(run(cmd) == 1, "fnetc emit --name int（關鍵字）：結束碼 1");

    /* A write error on standard output (here /dev/full: every write fails
     * with ENOSPC) is a failure, not a silent success. */
    {
        FILE *f = fopen("/dev/full", "w");
        int full = 0;

        if (f) {
            full = fputc('x', f) == EOF || fflush(f) != 0;
            fclose(f);
        }
        if (!full)
            skip("fnetc 寫入標準輸出失敗的結束碼：這台主機沒有 /dev/full");
        else {
            static const char *const sub[] = {
                "check g.fnet", "eval g.fnet 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16",
                "gen --inputs 2 --outputs 1 --tables 1 --gates 1 --support 1", "--help", NULL};
            int i;

            for (i = 0; sub[i]; i++) {
                snprintf(cmd, sizeof cmd, "%s %s > /dev/full 2> e.txt", qt, sub[i]);
                r = run(cmd);
                got = read_file("e.txt", NULL);
                check(r == 1 && got && strstr(got, "寫入標準輸出失敗"),
                      "fnetc %.20s… > /dev/full：結束碼 1（得到 %d），訊息說寫入失敗", sub[i], r);
                free(got);
            }
        }
    }
    fnet_model_free(m);
    fnet_model_free(ref);
}

/* ---------------- 8. the Python bridge (formula/py/fnetpy.py) ---------------- */

/* A signal during the selftest: its work directory is removed and the
 * status is that of the signal.  The selftest sends the signal to itself
 * at fixed points (FNETPY_TEST_KILL, fnetpy.py _test_kill), so no delay
 * decides the outcome: "made" right after the directory was created and
 * before its name is recorded, "run" in the middle of the run, "clean" at
 * the start of each of the two removal passes (with "run": three signals).
 * Both the temporary directory (TMPDIR) and --work are covered.  A signal
 * that is ignored where this test runs cannot be tested (a skip line). */
static void t_python_signals(const char *qs)
{
    static const struct { const char *sig, *points; int work; } C[] = {
        {"TERM", "made", 0}, {"TERM", "made", 1}, {"TERM", "run", 0}, {"TERM", "run,clean", 0},
        {"TERM", "clean", 0}, {"TERM", "clean", 1}, {"INT", "made", 0}, {"INT", "run,clean", 1},
        {"INT", "clean", 0}};
    char cmd[9000];
    char *got;
    int i, r, st, bad = 0, n = 0, ign[2] = {0, 0};

    /* SIG_IGN is inherited: the selftest then keeps it (no handler) */
    r = run("python3 -B -c 'import signal; print(\"IGN %d %d\" % (signal.getsignal(signal.SIGTERM) is signal.SIG_IGN, "
            "signal.getsignal(signal.SIGINT) is signal.SIG_IGN))' > py.txt 2>&1");
    got = read_file("py.txt", NULL);
    if (r != 0 || !got || !strstr(got, "IGN ") || sscanf(strstr(got, "IGN "), "IGN %d %d", &ign[0], &ign[1]) != 2) {
        check(0, "fnetpy：無法查詢 SIGTERM／SIGINT 是否被忽略（結束碼 %d）", r);
        free(got);
        return;
    }
    free(got);
    for (i = 0; i < (int)(sizeof C / sizeof C[0]); i++) {
        int want = !strcmp(C[i].sig, "TERM") ? 143 : 130;

        if (ign[want == 130]) {
            skip("fnetpy selftest 收到 SIG%s（%s）：這裡的 SIG%s 被忽略，無法測試", C[i].sig, C[i].points, C[i].sig);
            continue;
        }
        n++;
        snprintf(cmd, sizeof cmd,
                 "rm -rf py_tmp && mkdir py_tmp && "
                 "{ TMPDIR=\"$PWD/py_tmp\" FNETPY_TEST_SIGNAL=%s FNETPY_TEST_KILL=%s python3 -B %s selftest%s "
                 "> py_sig.txt 2>&1; echo $? > py.txt; } && test -z \"$(ls -A py_tmp)\"",
                 C[i].sig, C[i].points, qs, C[i].work ? " --work py_tmp/w" : "");
        r = run(cmd);
        got = read_file("py.txt", NULL);
        st = got ? atoi(got) : -1;
        free(got);
        if (r != 0 || st != want) {
            printf("     | SIG%s 在 %s（%s）：結束碼 %d（應為 %d），%s\n", C[i].sig, C[i].points,
                   C[i].work ? "--work" : "TMPDIR", st, want, r ? "工作目錄沒有刪除" : "工作目錄已刪除");
            bad++;
        }
    }
    if (n)
        check(bad == 0,
              "fnetpy selftest 收到 SIGTERM 或 SIGINT（在固定的位置自己送出：目錄剛建立、執行中、兩次清理的開頭，"
              "%d 種情況）：結束碼 143／130，暫存目錄與 --work 目錄都已刪除（%d 種不對）", n, bad);
    run("rm -rf py_tmp");
    remove("py_sig.txt");
    remove("py.txt");
}

static void t_python(void)
{
    const char *src = getenv("X_MOD_SRC"), *bin = getenv("X_MOD_BIN");
    char path[1024], qs[4200], qt[4200], qd[4200], cmd[13000], hyg[9000], sum[64];
    char *got, *p, *last = NULL;
    int r, np = -1, nf = -1, ok, clean;

    if (!src || !*src) {
        skip("fnetpy（Python 橋接）：沒有設定 X_MOD_SRC（由 tests/run.sh 提供）");
        return;
    }
    if (!bin || !*bin) {
        skip("fnetpy（Python 橋接）：沒有設定 X_MOD_BIN（由 tests/run.sh 提供）");
        return;
    }
    if (run("command -v python3 > /dev/null 2>&1") != 0) {
        skip("fnetpy（Python 橋接）：PATH 上找不到 python3");
        return;
    }
    {
        /* the version is printed, so a python3 that cannot run at all is
         * told apart from an old one */
        int maj = 0, mnr = 0;

        r = run("python3 -B -c 'import sys; print(\"PYVER %d %d\" % sys.version_info[:2])' > py.txt 2>&1");
        got = read_file("py.txt", NULL);
        p = got ? strstr(got, "PYVER ") : NULL;
        ok = r == 0 && p && sscanf(p, "PYVER %d %d", &maj, &mnr) == 2;
        free(got);
        remove("py.txt");
        if (!ok) {
            skip("fnetpy（Python 橋接）：python3 無法執行（結束碼 %d，沒有印出版本）", r);
            return;
        }
        if (maj < 3 || (maj == 3 && mnr < 8)) {
            skip("fnetpy（Python 橋接）：python3 比 3.8 舊（%d.%d）", maj, mnr);
            return;
        }
    }
    snprintf(path, sizeof path, "%s/formula/py/fnetpy.py", src);
    if (shell_quote(path, qs, sizeof qs)) {
        check(0, "fnetpy 的路徑太長：%s", path);
        return;
    }
    snprintf(path, sizeof path, "%s/fnetc", bin);
    if (shell_quote(path, qt, sizeof qt)) {
        check(0, "fnetc 工具的路徑太長：%s", path);
        return;
    }
    snprintf(path, sizeof path, "%s/formula/py", src);
    if (shell_quote(path, qd, sizeof qd)) {
        check(0, "fnetpy 目錄的路徑太長：%s", path);
        return;
    }
    /* Bytecode in the source directory before this run was not made by
     * it: the after-run check below would blame this test for it. */
    snprintf(hyg, sizeof hyg, "test ! -e %s/__pycache__ && test -z \"$(find %s -name '*.py[co]' 2>/dev/null)\"", qd, qd);
    clean = run(hyg) == 0;
    /* Everything it writes goes under py_work (inside this test's own
     * directory); the selftest creates and removes it, and so does this
     * function in case the script stopped half way. */
    snprintf(cmd, sizeof cmd, "python3 -B %s selftest --fnetc %s --work py_work > py.txt 2>&1", qs, qt);
    r = run(cmd);
    got = read_file("py.txt", NULL);
    for (p = got; p && *p;) {
        char *nl = strchr(p, '\n');

        if (nl)
            *nl = 0;
        if (!strncmp(p, "略過 ", strlen("略過 ")))
            skip("fnetpy：%s", p + strlen("略過 "));
        if (*p)
            last = p;
        p = nl ? nl + 1 : p + strlen(p);
    }
    ok = last && sscanf(last, "fnetpy: %d passed, %d failed", &np, &nf) == 2;
    if (ok)
        snprintf(sum, sizeof sum, "%d passed, %d failed", np, nf);
    else
        snprintf(sum, sizeof sum, "沒有找到這一行");
    check(r == 0 && ok && np > 0 && nf == 0,
          "fnetpy selftest --fnetc：結束碼 0（得到 %d），最後一行「fnetpy: N passed, 0 failed」且 N > 0（%s）", r, sum);
    if (!(r == 0 && ok && np > 0 && nf == 0)) {
        /* show the script's output; "|" keeps its 略過 lines from being
         * counted again */
        free(got);
        got = read_file("py.txt", NULL);
        for (p = got; p && *p;) {
            char *nl = strchr(p, '\n');

            if (nl)
                *nl = 0;
            printf("     | %s\n", p);
            p = nl ? nl + 1 : p + strlen(p);
        }
    }
    free(got);

    /* imported as a module (python3 -B, as fnetpy.py section 0 says): the
     * import is what would write bytecode without -B */
    snprintf(cmd, sizeof cmd,
             "python3 -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import fnetpy; "
             "sys.exit(0 if fnetpy.parse_float(\"0x1.8p1\") == 3.0 else 1)' %s > py.txt 2>&1", qd);
    check(run(cmd) == 0, "fnetpy 可以當模組 import（python3 -B）");

    /* standard output closed: the zh-TW write-failure message, status 1 */
    snprintf(cmd, sizeof cmd, "python3 -B %s --help >&- 2> py.txt", qs);
    r = run(cmd);
    got = read_file("py.txt", NULL);
    check(r == 1 && got && strstr(got, "寫入標準輸出失敗") && !strstr(got, "Traceback"),
          "fnetpy --help（標準輸出已關閉）：結束碼 1（得到 %d），印出寫入失敗的訊息而不是 Traceback", r);
    free(got);

    /* standard error closed: a usage error still ends with status 2 */
    snprintf(cmd, sizeof cmd, "python3 -B %s bogus 2>&-; echo $? > py.txt; python3 -B %s 2>&-; echo $? >> py.txt", qs, qs);
    run(cmd);
    got = read_file("py.txt", NULL);
    ok = got && !strcmp(got, "2\n2\n");
    for (p = got; p && *p; p++)
        if (*p == '\n')
            *p = ' ';
    check(ok, "fnetpy 用法錯誤（不認得的子命令、沒有參數；標準錯誤已關閉）：結束碼都是 2（得到 %s）", got ? got : "?");
    free(got);

    t_python_signals(qs);

    if (clean)
        check(run(hyg) == 0, "fnetpy：這次測試沒有在原始碼目錄留下 __pycache__ 或 .pyc");
    else
        skip("fnetpy：原始碼目錄 %s 在測試前就有 __pycache__ 或 .pyc（不是這次測試產生的；"
             "刪掉之後才能檢查這次有沒有留下）", path);
    run("rm -rf py_work");
    remove("py.txt");
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    setvbuf(stdout, NULL, _IOLBF, 0);
    t_hand();
    t_random();
    t_boundary();
    t_numbers();
    t_roundtrip();
    t_loader_errors();
    fflush(stdout);
    t_emit();
    t_asm();
    t_tool();
    t_python();
    cleanup();
    if (n_skip)
        printf("（%d 項因為這台主機缺少條件而略過，不算通過）\n", n_skip);
    printf("formula: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
