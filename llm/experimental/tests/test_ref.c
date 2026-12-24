/*
 * test_ref.c - FP64 tests of the host reference library of the "speed"
 * primitives (llm/experimental/speed/src/llmx_ref.c, llmx_host.h):
 * RMSNorm fold identity, chunked linear cross-entropy, top-K + tail-bucket
 * KL (DESIGN 3.1-3.3).  One line per check, final "ref: N passed, M failed",
 * exit status 1 on any failure.  Random data come from a fixed-seed PRNG.
 *
 * Build and run (from the projects root, scratch output; gcc or clang,
 * any of -O0/-O2, optionally -fsanitize=address,undefined):
 *   P=$PWD; O=$P/llm/build/x_tests; mkdir -p $O
 *   cc -std=gnu99 -Wall -Wextra -O2 -I$P/kuda/include \
 *      -I$P/llm/experimental/speed/include -I$P/llm/experimental/speed/src \
 *      $P/llm/experimental/tests/test_ref.c $P/llm/experimental/speed/src/llmx_ref.c \
 *      -lm -o $O/test_ref && $O/test_ref
 */
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <llmx_speed.h>
#include "llmx_host.h"

static int n_pass, n_fail;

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

/* ---------------- deterministic PRNG (splitmix64) ---------------- */

static uint64_t rng_state;

static void rng_seed(uint64_t s)
{
    rng_state = s;
}

static uint64_t rng_u64(void)
{
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

/* uniform in [0, 1) */
static double rng_u(void)
{
    return (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
}

/* uniform in [a, b) */
static double rng_r(double a, double b)
{
    return a + (b - a) * rng_u();
}

static double rng_n(void)
{
    double u = rng_u(), v = rng_u();
    if (u < 1e-300)
        u = 1e-300;
    return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v);
}

static size_t rng_below(size_t n)
{
    return (size_t)(rng_u64() % n);
}

static double *dalloc(size_t n)
{
    double *p = (double *)calloc(n ? n : 1, sizeof(double));
    if (!p) {
        printf("FAIL out of memory\n");
        exit(1);
    }
    return p;
}

static void fill_n(double *x, size_t n, double sd)
{
    size_t i;
    for (i = 0; i < n; i++)
        x[i] = sd * rng_n();
}

/* max|a - b| / max|b| (norm-wise relative error); max|a-b| when b == 0 */
static double nwerr(const double *a, const double *b, size_t n)
{
    double md = 0.0, mb = 0.0;
    size_t i;
    for (i = 0; i < n; i++) {
        double d = fabs(a[i] - b[i]);
        if (!(d <= md))
            md = d;                 /* also propagates NaN */
        if (fabs(b[i]) > mb)
            mb = fabs(b[i]);
    }
    return mb > 0.0 ? md / mb : md;
}

static double maxabs(const double *a, size_t n)
{
    double m = 0.0;
    size_t i;
    for (i = 0; i < n; i++)
        if (!(fabs(a[i]) <= m))
            m = fabs(a[i]);
    return m;
}

static int all_fin(const double *a, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        if (!isfinite(a[i]))
            return 0;
    return 1;
}

static double relerr(double a, double b)
{
    double d = fabs(a - b), m = fabs(b) > 1.0 ? fabs(b) : 1.0;
    return isnan(d) ? INFINITY : d / m;
}

/* Z = H W^T */
static void logits_of(const double *H, const double *W, size_t N, size_t V, size_t E, double *Z)
{
    size_t n, v, k;
    for (n = 0; n < N; n++)
        for (v = 0; v < V; v++) {
            double a = 0.0;
            for (k = 0; k < E; k++)
                a += H[n * E + k] * W[v * E + k];
            Z[n * V + v] = a;
        }
}

/* gH = gz W, gW = gz^T H */
static void grads_from_gz(const double *gz, const double *H, const double *W, size_t N, size_t V,
                          size_t E, double *gH, double *gW)
{
    size_t n, v, k;
    memset(gH, 0, N * E * sizeof(*gH));
    memset(gW, 0, V * E * sizeof(*gW));
    for (n = 0; n < N; n++)
        for (v = 0; v < V; v++)
            for (k = 0; k < E; k++) {
                gH[n * E + k] += gz[n * V + v] * W[v * E + k];
                gW[v * E + k] += gz[n * V + v] * H[n * E + k];
            }
}

/* ================================================================== */
/* 1. RMSNorm fold                                                     */
/* ================================================================== */

static void rmsnorm(const double *x, const double *g, size_t n, double eps, double *y)
{
    double ss = 0.0, inv;
    size_t j;
    for (j = 0; j < n; j++)
        ss += x[j] * x[j];
    inv = 1.0 / sqrt(ss / (double)n + eps);
    for (j = 0; j < n; j++)
        y[j] = x[j] * inv * (g ? g[j] : 1.0);
}

static void matvec(const double *W, const double *x, size_t R, size_t C, double *y)
{
    size_t r, j;
    for (r = 0; r < R; r++) {
        double a = 0.0;
        for (j = 0; j < C; j++)
            a += W[r * C + j] * x[j];
        y[r] = a;
    }
}

static void test_fold(void)
{
    static const size_t shapes[][2] = { { 1, 1 }, { 3, 7 }, { 17, 64 }, { 40, 300 }, { 5, 257 } };
    size_t si, r, j;

    printf("== 3.1 RMSNorm fold (FP64) ==\n");
    check(llmx_speed_api_version() == LLMX_SPEED_API_VERSION, "api version %d",
          llmx_speed_api_version());
    rng_seed(101);
    for (si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        size_t R = shapes[si][0], C = shapes[si][1];
        double *W = dalloc(R * C), *Wf = dalloc(R * C), *g = dalloc(C), *x = dalloc(C);
        double *xn = dalloc(C), *xg = dalloc(C), *y1 = dalloc(R), *y2 = dalloc(R);
        double worst = 0.0;
        int exact = 1, trial;
        fill_n(W, R * C, 0.1);
        for (j = 0; j < C; j++)
            g[j] = 1.0 + 0.3 * rng_n();
        memcpy(Wf, W, R * C * sizeof(*W));
        llmx_fold_cols_f64(Wf, R, C, g);
        for (r = 0; r < R; r++)
            for (j = 0; j < C; j++)
                if (Wf[r * C + j] != W[r * C + j] * g[j])
                    exact = 0;
        check(exact, "fold_cols_f64 %zux%zu: W'[r][j] == W[r][j]*g[j] exactly", R, C);
        for (trial = 0; trial < 8; trial++) {
            double e;
            fill_n(x, C, trial < 4 ? 1.0 : 30.0);
            /* original: Linear_W(RMSNorm_g(x)) */
            rmsnorm(x, g, C, 1e-5, xg);
            matvec(W, xg, R, C, y1);
            /* folded: (W diag g) (x / rms) */
            rmsnorm(x, NULL, C, 1e-5, xn);
            matvec(Wf, xn, R, C, y2);
            e = nwerr(y2, y1, R);
            if (e > worst)
                worst = e;
        }
        check(worst <= 1e-14, "RMSNorm->Linear composition %zux%zu: max|dy|/max|y| = %.2e (<= 1e-14)",
              R, C, worst);
        free(W); free(Wf); free(g); free(x); free(xn); free(xg); free(y1); free(y2);
    }

    /* f32: (float)((double)w*g) is the IEEE f32 product, bit for bit,
     * including subnormal results and overflow to inf */
    {
        size_t R = 9, C = 300, bad = 0;
        float *W = (float *)malloc(R * C * sizeof(float)), *Wf = (float *)malloc(R * C * sizeof(float));
        float *g = (float *)malloc(C * sizeof(float));
        for (j = 0; j < C; j++)
            g[j] = (float)(j % 50 == 0 ? 1e-30 : (j % 77 == 0 ? 3e30 : 1.0 + 0.5 * rng_n()));
        for (r = 0; r < R * C; r++)
            W[r] = (float)(r % 31 == 0 ? 1e-15 * rng_n() : rng_n());
        memcpy(Wf, W, R * C * sizeof(float));
        llmx_fold_cols_f32(Wf, R, C, g);
        for (r = 0; r < R; r++)
            for (j = 0; j < C; j++) {
                volatile float a = W[r * C + j], b = g[j];
                volatile float p = a * b;
                float got = Wf[r * C + j], want = p;
                if (memcmp(&got, &want, sizeof(float)))
                    bad++;
            }
        check(bad == 0, "fold_cols_f32 == IEEE f32 multiply bit for bit (%zu mismatches)", bad);
        llmx_fold_cols_f32(NULL, R, C, g);
        llmx_fold_cols_f32(Wf, R, C, NULL);
        llmx_fold_cols_f32(Wf, 0, C, g);
        llmx_fold_cols_f64(NULL, R, C, NULL);
        check(1, "fold_cols with NULL / zero rows is a no-op");
        free(W); free(Wf); free(g);
    }
}

/* ================================================================== */
/* 2. Chunked cross-entropy                                            */
/* ================================================================== */

/* independent naive CE (max-shifted, no shared helpers) */
static double naive_ce(const double *Z, const int *y, size_t N, size_t V)
{
    double L = 0.0;
    size_t n, v;
    for (n = 0; n < N; n++) {
        double mx = -INFINITY, s = 0.0;
        for (v = 0; v < V; v++)
            if (Z[n * V + v] > mx)
                mx = Z[n * V + v];
        for (v = 0; v < V; v++)
            s += exp(Z[n * V + v] - mx);
        L += (mx + log(s) - Z[n * V + y[n]]) / (double)N;
    }
    return L;
}

static void test_ce_case(size_t N, size_t V, size_t E, double wsd, uint64_t seed)
{
    size_t chunks[8] = { 1, 2, 5, 7, V - 1, V, V + 11, 1000 }, ci, n;
    double *H = dalloc(N * E), *W = dalloc(V * E), *Z = dalloc(N * V);
    double *gHf = dalloc(N * E), *gWf = dalloc(V * E), *gH = dalloc(N * E), *gW = dalloc(V * E);
    int *y = (int *)malloc(N * sizeof(int));
    double Lf, L, Ln, worst_l = 0.0, worst_g = 0.0;
    int rc;

    rng_seed(seed);
    fill_n(H, N * E, 1.0);
    fill_n(W, V * E, wsd);
    for (n = 0; n < N; n++)
        y[n] = (int)rng_below(V);
    y[0] = 0;
    y[N - 1] = (int)V - 1;
    logits_of(H, W, N, V, E, Z);
    Ln = naive_ce(Z, y, N, V);
    rc = llmx_ref_ce_full(H, W, y, N, V, E, &Lf, gHf, gWf);
    check(rc == 0 && relerr(Lf, Ln) <= 1e-13,
          "ce_full N=%zu V=%zu E=%zu (max|z| %.0f): L = %.15g, naive %.15g, rel %.1e", N, V, E,
          maxabs(Z, N * V), Lf, Ln, relerr(Lf, Ln));
    for (ci = 0; ci < 8; ci++) {
        size_t C = chunks[ci];
        double el, eg;
        if (C == 0)
            continue;
        rc = llmx_ref_ce_chunked(H, W, y, N, V, E, C, &L, gH, gW);
        el = relerr(L, Lf);
        eg = nwerr(gH, gHf, N * E);
        if (nwerr(gW, gWf, V * E) > eg)
            eg = nwerr(gW, gWf, V * E);
        if (rc || el > worst_l)
            worst_l = rc ? INFINITY : el;
        if (rc || eg > worst_g)
            worst_g = rc ? INFINITY : eg;
    }
    check(worst_l <= 1e-13 && worst_g <= 1e-13,
          "ce_chunked == ce_full, chunks {1,2,5,7,V-1,V,V+11,1000}: loss rel %.1e, grads norm-wise %.1e (<= 1e-13)",
          worst_l, worst_g);
    {
        double L2 = NAN;
        rc = llmx_ref_ce_chunked(H, W, y, N, V, E, 7, &L2, NULL, NULL);
        check(rc == 0 && relerr(L2, Lf) <= 1e-13, "ce_chunked loss only (no gradients): rel %.1e",
              relerr(L2, Lf));
    }
    /* central finite differences on the chunked form */
    {
        double h = 1e-6, worst = 0.0;
        int t;
        llmx_ref_ce_chunked(H, W, y, N, V, E, 5, &L, gH, gW);
        for (t = 0; t < 12; t++) {
            double *P = t < 6 ? H : W, *G = t < 6 ? gH : gW, lp, lm, fd, keep;
            size_t idx = rng_below(t < 6 ? N * E : V * E);
            keep = P[idx];
            P[idx] = keep + h;
            llmx_ref_ce_chunked(H, W, y, N, V, E, 5, &lp, NULL, NULL);
            P[idx] = keep - h;
            llmx_ref_ce_chunked(H, W, y, N, V, E, 5, &lm, NULL, NULL);
            P[idx] = keep;
            fd = (lp - lm) / (2.0 * h);
            if (fabs(fd - G[idx]) > worst)
                worst = fabs(fd - G[idx]);
        }
        check(worst <= 1e-7, "ce finite differences (h=1e-6) on gH/gW: max abs %.1e (<= 1e-7)", worst);
    }
    free(H); free(W); free(Z); free(gHf); free(gWf); free(gH); free(gW); free(y);
}

static void test_ce(void)
{
    double H[6] = { 1, 2, 3, 4, 5, 6 }, W[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, L;
    int y[2] = { 0, 2 }, yb[2] = { 0, 3 }, yn[2] = { -1, 0 };

    printf("== 3.2 chunked linear cross-entropy (FP64) ==\n");
    test_ce_case(4, 53, 9, 1.0, 201);
    test_ce_case(3, 300, 16, 0.5, 202);
    test_ce_case(1, 2, 1, 1.0, 203);
    /* logits in the +-700 range: still finite and exact */
    test_ce_case(3, 41, 4, 200.0, 204);

    check(llmx_ref_ce_full(H, W, y, 2, 3, 3, &L, NULL, NULL) == 0, "ce_full valid small case");
    check(llmx_ref_ce_chunked(H, W, y, 2, 3, 3, 0, &L, NULL, NULL) == -1, "ce_chunked chunk == 0 -> -1");
    check(llmx_ref_ce_chunked(H, W, yb, 2, 3, 3, 2, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_full(H, W, yb, 2, 3, 3, &L, NULL, NULL) == -1, "y == V -> -1");
    check(llmx_ref_ce_chunked(H, W, yn, 2, 3, 3, 2, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_full(H, W, yn, 2, 3, 3, &L, NULL, NULL) == -1, "y < 0 -> -1");
    check(llmx_ref_ce_chunked(NULL, W, y, 2, 3, 3, 2, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_chunked(H, NULL, y, 2, 3, 3, 2, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_chunked(H, W, NULL, 2, 3, 3, 2, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_full(NULL, W, y, 2, 3, 3, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_full(H, W, NULL, 2, 3, 3, &L, NULL, NULL) == -1, "NULL H/W/y -> -1");
    check(llmx_ref_ce_chunked(H, W, y, 0, 3, 3, 2, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_chunked(H, W, y, 2, 0, 3, 2, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_chunked(H, W, y, 2, 3, 0, 2, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_full(H, W, y, 0, 3, 3, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_full(H, W, y, 2, 3, 0, &L, NULL, NULL) == -1, "N/V/E == 0 -> -1");
    check(llmx_ref_ce_chunked(H, W, y, SIZE_MAX / 2, 3, 3, 2, &L, NULL, NULL) == -1,
          "N*E overflow -> -1");
    H[4] = NAN;
    check(llmx_ref_ce_chunked(H, W, y, 2, 3, 3, 2, &L, NULL, NULL) == -1 &&
          llmx_ref_ce_full(H, W, y, 2, 3, 3, &L, NULL, NULL) == -1, "NaN in H -> -1");
    H[4] = 5;
    W[8] = INFINITY;
    check(llmx_ref_ce_chunked(H, W, y, 2, 3, 3, 2, &L, NULL, NULL) == -1, "inf in W -> -1");
}

/* ================================================================== */
/* online LSE helper                                                   */
/* ================================================================== */

static void test_lse(void)
{
    double z[6] = { -INFINITY, -INFINITY, 1.0, -INFINITY, 2.0, 0.5 }, m, s, want;
    double big[3] = { 1e4, 1e4 + 1, 1e4 + 2 };
    size_t c, v0;
    int ok = 1;

    printf("== online log-sum-exp ==\n");
    want = log(exp(1.0) + exp(2.0) + exp(0.5));
    for (c = 1; c <= 7; c++) {
        llmx_lse_init(&m, &s);
        for (v0 = 0; v0 < 6; v0 += c)
            llmx_lse_update(&m, &s, z + v0, 6 - v0 < c ? 6 - v0 : c);
        if (!(fabs(llmx_lse_final(m, s) - want) <= 1e-15))
            ok = 0;
    }
    check(ok, "masked (-inf) entries, every chunk size 1..7: LSE exact, no NaN");
    llmx_lse_init(&m, &s);
    llmx_lse_update(&m, &s, z, 2);
    llmx_lse_update(&m, &s, z, 0);
    check(llmx_lse_final(m, s) == -INFINITY, "all -inf / empty row -> -inf");
    llmx_lse_init(&m, &s);
    llmx_lse_update(&m, &s, big, 3);
    check(fabs(llmx_lse_final(m, s) - (1e4 + 2 + log(1 + exp(-1.0) + exp(-2.0)))) <= 1e-12,
          "logits ~1e4: no overflow");
    check(fabs(llmx_log1mexp(-1e-20) - log(1e-20)) <= 1e-12 &&
          fabs(llmx_log1mexp(-50.0) - log1p(-exp(-50.0))) == 0.0 &&
          llmx_log1mexp(0.0) == -INFINITY,
          "log1mexp accurate near 0 (%.15g) and far (%.3g)", llmx_log1mexp(-1e-20),
          llmx_log1mexp(-50.0));
}

/* ================================================================== */
/* 3. top-K + tail-bucket KL                                           */
/* ================================================================== */

/* Direct (K+1)-bucket KL and gradient in long double from full rows.
 * zS, zT: [V]; S: [K].  g (optional) [V] = d/dzS (NOT divided by N). */
static long double ld_bucket_kl(const double *zS, const double *zT, const int *S, size_t K,
                                size_t V, long double *g)
{
    /* log domain with separate maxima for the full rows and the tails, so
     * the reference stays valid where long double == double (e.g. under
     * valgrind or on targets without an 80-bit type) */
    long double mS = -INFINITY, mT = -INFINITY, tmS = -INFINITY, tmT = -INFINITY;
    long double sS = 0, sT = 0, tS = 0, tT = 0, kl = 0, lseS, lseT, lr = -INFINITY;
    char *in = (char *)calloc(V, 1);
    size_t v, i;

    for (i = 0; i < K; i++)
        in[S[i]] = 1;
    for (v = 0; v < V; v++) {
        if (zS[v] > mS)
            mS = zS[v];
        if (zT[v] > mT)
            mT = zT[v];
        if (!in[v] && zS[v] > tmS)
            tmS = zS[v];
        if (!in[v] && zT[v] > tmT)
            tmT = zT[v];
    }
    for (v = 0; v < V; v++) {
        sS += expl((long double)zS[v] - mS);
        sT += expl((long double)zT[v] - mT);
        if (!in[v]) {
            tS += expl((long double)zS[v] - tmS);
            tT += expl((long double)zT[v] - tmT);
        }
    }
    lseS = mS + logl(sS);
    lseT = mT + logl(sT);
    for (i = 0; i < K; i++) {
        long double lpT = (long double)zT[S[i]] - lseT, lpS = (long double)zS[S[i]] - lseS;
        long double pT = expl(lpT);
        if (pT > 0)
            kl += pT * (lpT - lpS);
    }
    if (tT > 0) {
        long double lpTt = tmT + logl(tT) - lseT, lq = tmS + logl(tS) - lseS;
        lr = lpTt - lq;                         /* log(p_T(tail) / q_tail) */
        kl += expl(lpTt) * lr;
    }
    if (g) {
        for (v = 0; v < V; v++) {
            long double lpS = (long double)zS[v] - lseS;
            /* p_S(u) (1 - r), r = exp(lr), without forming r */
            if (lr <= 0)
                g[v] = expl(lpS) * -expm1l(lr);
            else
                g[v] = -expl(lpS + lr) * -expm1l(-lr);
        }
        for (i = 0; i < K; i++)
            g[S[i]] = expl((long double)zS[S[i]] - lseS) - expl((long double)zT[S[i]] - lseT);
    }
    free(in);
    return kl;
}

/* a random teacher/student pair; payload via llmx_topk_from_logits */
typedef struct {
    size_t N, V, K;
    double *zS, *zT, *logit, *logZ, *lpt;
    int *ids;
    llmx_topk t;
} klcase;

static void kl_free(klcase *c)
{
    free(c->zS); free(c->zT); free(c->logit); free(c->logZ); free(c->lpt); free(c->ids);
}

static int kl_make(klcase *c, size_t N, size_t V, size_t K, double sdS, double sdT)
{
    memset(c, 0, sizeof(*c));
    c->N = N; c->V = V; c->K = K;
    c->zS = dalloc(N * V); c->zT = dalloc(N * V);
    c->logit = dalloc(N * K); c->logZ = dalloc(N); c->lpt = dalloc(N);
    c->ids = (int *)malloc(N * K * sizeof(int));
    fill_n(c->zS, N * V, sdS);
    fill_n(c->zT, N * V, sdT);
    c->t.K = K; c->t.ids = c->ids; c->t.logit = c->logit; c->t.logZ = c->logZ; c->t.log_ptail = c->lpt;
    return 0;
}

static int kl_payload(klcase *c)
{
    return llmx_topk_from_logits(c->zT, c->N, c->V, c->K, c->ids, c->logit, c->logZ, c->lpt);
}

static void test_topk(void)
{
    double z[5] = { 1, 3, 3, 2, 3 }, logit[5], logZ, lpt, want;
    int ids[5];
    double zi[4] = { -INFINITY, 0.0, -INFINITY, 1.0 };
    double zbad[3] = { 0, NAN, 1 }, zinf[3] = { 0, INFINITY, 1 }, zall[2] = { -INFINITY, -INFINITY };
    int rc;

    printf("== top-K payload from full teacher logits ==\n");
    rc = llmx_topk_from_logits(z, 1, 5, 3, ids, logit, &logZ, &lpt);
    want = log(exp(1.0) + 3 * exp(3.0) + exp(2.0));
    check(rc == 0 && ids[0] == 1 && ids[1] == 2 && ids[2] == 4 && logit[2] == 3.0,
          "ties: lower id first (ids %d,%d,%d)", ids[0], ids[1], ids[2]);
    check(fabs(logZ - want) <= 1e-15 &&
          fabs(lpt - log((exp(1.0) + exp(2.0)) / exp(want))) <= 1e-14,
          "logZ = %.15g and log_ptail = %.15g exact", logZ, lpt);
    rc = llmx_topk_from_logits(z, 1, 5, 5, ids, logit, &logZ, &lpt);
    check(rc == 0 && lpt == -INFINITY && ids[3] == 3 && ids[4] == 0, "K == V: log_ptail = -inf, all ids");
    rc = llmx_topk_from_logits(zi, 1, 4, 3, ids, logit, &logZ, &lpt);
    check(rc == 0 && ids[0] == 3 && ids[1] == 1 && ids[2] == 0 && logit[2] == -INFINITY &&
          lpt == -INFINITY, "-inf teacher logits allowed (zero probability)");
    rc = llmx_topk_from_logits(zi, 1, 4, 2, ids, NULL, NULL, NULL);
    check(rc == 0 && ids[0] == 3, "optional outputs NULL");
    check(llmx_topk_from_logits(zbad, 1, 3, 1, ids, logit, &logZ, &lpt) == -1, "NaN teacher logit -> -1");
    check(llmx_topk_from_logits(zinf, 1, 3, 1, ids, logit, &logZ, &lpt) == -1, "+inf teacher logit -> -1");
    check(llmx_topk_from_logits(zall, 1, 2, 1, ids, logit, &logZ, &lpt) == -1, "all -inf row -> -1");
    check(llmx_topk_from_logits(z, 1, 5, 0, ids, logit, &logZ, &lpt) == -1 &&
          llmx_topk_from_logits(z, 1, 5, 6, ids, logit, &logZ, &lpt) == -1, "K == 0 / K > V -> -1");
    check(llmx_topk_from_logits(NULL, 1, 5, 2, ids, logit, &logZ, &lpt) == -1 &&
          llmx_topk_from_logits(z, 1, 5, 2, NULL, logit, &logZ, &lpt) == -1 &&
          llmx_topk_from_logits(z, 0, 5, 2, ids, logit, &logZ, &lpt) == -1 &&
          llmx_topk_from_logits(z, 1, 0, 2, ids, logit, &logZ, &lpt) == -1, "NULL / N == 0 / V == 0 -> -1");
    /* tiny teacher tail: the masked LSE keeps it, 1 - sum does not */
    {
        double zt[6] = { 10, 9, 8, -40, -41, -42 };
        long double tail = expl(-40.0L) + expl(-41.0L) + expl(-42.0L);
        long double all = expl(10.0L) + expl(9.0L) + expl(8.0L) + tail;
        double exact = (double)logl(tail / all), s1 = 0;
        int i;
        llmx_topk_from_logits(zt, 1, 6, 3, ids, logit, &logZ, &lpt);
        for (i = 0; i < 3; i++)
            s1 += exp(logit[i] - logZ);
        check(fabs(lpt - exact) <= 1e-13 * fabs(exact),
              "tiny teacher tail: log_ptail %.15g vs exact %.15g (1 - sum p_T = %.3g)", lpt, exact, 1 - s1);
    }
}

static void test_kl_random(void)
{
    int t, ok_bucket = 1, ok_le = 1, ok_chain = 1, ok_dec = 1, ok_nullpt = 1;
    double w_bucket = 0, w_le = 0, w_chain = 0, w_dec = 0, w_null = 0;

    printf("== 3.3 top-K + tail-bucket KL: identities on random cases ==\n");
    rng_seed(301);
    for (t = 0; t < 200; t++) {
        size_t V = 2 + rng_below(60), K = 1 + rng_below(V), N = 1 + rng_below(4), n, i, v;
        double sdS = rng_r(0.1, 4.0), sdT = rng_r(0.1, 4.0);
        double Lt, Lf, Lr, Lnull;
        (void)Lr;
        long double kb = 0;
        klcase c;
        kl_make(&c, N, V, K, sdS, sdT);
        if (kl_payload(&c)) {
            ok_bucket = 0;
            kl_free(&c);
            continue;
        }
        if (llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &Lt, NULL) ||
            llmx_ref_kl_full_logits(c.zS, c.zT, N, V, &Lf, NULL) ||
            llmx_ref_kl_topk_renorm_logits(c.zS, &c.t, N, V, &Lr)) {
            ok_bucket = 0;
            kl_free(&c);
            continue;
        }
        for (n = 0; n < N; n++)
            kb += ld_bucket_kl(c.zS + n * V, c.zT + n * V, c.ids + n * K, K, V, NULL) / N;
        if (relerr(Lt, (double)kb) > w_bucket)
            w_bucket = relerr(Lt, (double)kb);
        /* lower bound */
        if (Lt > Lf + 1e-13 * (1 + Lf))
            ok_le = 0;
        if (Lt - Lf > w_le)
            w_le = Lt - Lf;
        /* chain rule: KL_full - KL_tail = p_T(tail) KL(p_T(.|tail) || p_S(.|tail)) */
        {
            long double ch = 0, dec = 0;
            for (n = 0; n < N; n++) {
                const double *zs = c.zS + n * V, *zt = c.zT + n * V;
                const int *S = c.ids + n * K;
                char *in = (char *)calloc(V, 1);
                long double sS = 0, sT = 0, tS = 0, tT = 0, kc = 0, PS = 0, PT = 0, kr = 0;
                long double rS = 0, rT = 0;
                for (i = 0; i < K; i++)
                    in[S[i]] = 1;
                for (v = 0; v < V; v++) {
                    sS += expl(zs[v]);
                    sT += expl(zt[v]);
                    if (!in[v]) {
                        tS += expl(zs[v]);
                        tT += expl(zt[v]);
                    }
                }
                for (v = 0; v < V; v++)
                    if (!in[v])
                        kc += expl(zt[v]) / tT * logl((expl(zt[v]) / tT) / (expl(zs[v]) / tS));
                if (tT > 0)
                    ch += (tT / sT) * kc / N;
                /* decomposition: KL_bin(P_T(S) || P_S(S)) + P_T(S) KL_renorm */
                for (i = 0; i < K; i++) {
                    rS += expl(zs[S[i]]);
                    rT += expl(zt[S[i]]);
                }
                PS = rS / sS;
                PT = rT / sT;
                for (i = 0; i < K; i++)
                    kr += expl(zt[S[i]]) / rT * logl((expl(zt[S[i]]) / rT) / (expl(zs[S[i]]) / rS));
                {
                    long double kbin = PT * logl(PT / PS);
                    if (tT > 0)
                        kbin += (tT / sT) * logl((tT / sT) / (tS / sS));
                    dec += (kbin + PT * kr) / N;
                }
                free(in);
            }
            if (fabs((Lf - Lt) - (double)ch) > 1e-13 * (1 + Lf))
                ok_chain = 0;
            if (fabs((Lf - Lt) - (double)ch) > w_chain)
                w_chain = fabs((Lf - Lt) - (double)ch);
            if (fabs(Lt - (double)dec) > 1e-13 * (1 + Lt))
                ok_dec = 0;
            if (fabs(Lt - (double)dec) > w_dec)
                w_dec = fabs(Lt - (double)dec);
        }
        /* NULL log_ptail (derived 1 - sum p_T) agrees for ordinary tails */
        c.t.log_ptail = NULL;
        if (llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &Lnull, NULL) ||
            relerr(Lnull, Lt) > 1e-11)
            ok_nullpt = 0;
        if (relerr(Lnull, Lt) > w_null)
            w_null = relerr(Lnull, Lt);
        kl_free(&c);
    }
    check(ok_bucket && w_bucket <= 1e-13,
          "KL_tail == direct (K+1)-bucket KL (long double), 200 cases: max rel %.1e (<= 1e-13)", w_bucket);
    check(ok_le, "KL_tail <= KL_full on 200 random cases (max KL_tail - KL_full = %.1e)", w_le);
    check(ok_chain, "KL_full = KL_tail + p_T(tail) KL(p_T(.|tail)||p_S(.|tail)): max abs %.1e", w_chain);
    check(ok_dec, "KL_tail = KL_bin(P_T(S)||P_S(S)) + P_T(S) KL_renorm (direct): max abs %.1e", w_dec);
    check(ok_nullpt, "log_ptail NULL (derived) == given, ordinary tails: max rel %.1e", w_null);
}

/* decomposition with the library's own renormalised KL */
static void test_kl_renorm(void)
{
    double worst = 0;
    int t, ok = 1;

    rng_seed(302);
    for (t = 0; t < 100; t++) {
        size_t V = 3 + rng_below(40), K = 1 + rng_below(V - 1), n, i;
        klcase c;
        double Lt, Lr, rhs = 0;
        kl_make(&c, 1 + rng_below(3), V, K, 2.0, 2.0);
        kl_payload(&c);
        llmx_ref_kl_tail_logits(c.zS, &c.t, c.N, V, &Lt, NULL);
        for (n = 0; n < c.N; n++) {
            /* per-row renorm via the library on a single row */
            llmx_topk row = c.t;
            double lr, PT = 0, PS, lseS, m, s, pTt, qS;
            row.ids = c.ids + n * K;
            row.logit = c.logit + n * K;
            row.logZ = c.logZ + n;
            row.log_ptail = c.lpt + n;
            if (llmx_ref_kl_topk_renorm_logits(c.zS + n * V, &row, 1, V, &lr))
                ok = 0;
            for (i = 0; i < K; i++)
                PT += exp(row.logit[i] - row.logZ[0]);
            llmx_lse_init(&m, &s);
            llmx_lse_update(&m, &s, c.zS + n * V, V);
            lseS = llmx_lse_final(m, s);
            PS = 0;
            for (i = 0; i < K; i++)
                PS += exp(c.zS[n * V + row.ids[i]] - lseS);
            pTt = exp(row.log_ptail[0]);
            qS = 1 - PS;
            rhs += (PT * log(PT / PS) + (pTt > 0 ? pTt * log(pTt / qS) : 0) + PT * lr) / c.N;
        }
        (void)Lr;
        if (fabs(Lt - rhs) > worst)
            worst = fabs(Lt - rhs);
        kl_free(&c);
    }
    if (worst > 1e-12)
        ok = 0;
    check(ok, "KL_tail = KL_bin + P_T(S) * llmx_ref_kl_topk_renorm_logits: max abs %.1e (<= 1e-12)", worst);
}

static void test_kl_equal_tail(void)
{
    double worst = 0;
    int t;

    rng_seed(303);
    for (t = 0; t < 50; t++) {
        size_t V = 3 + rng_below(50), K = 1 + rng_below(V - 1), N = 2, n, v, i;
        double Lt, Lf, shift = rng_r(-3, 3);
        klcase c;
        kl_make(&c, N, V, K, 1.0, 2.0);
        kl_payload(&c);
        /* student tail = teacher tail + const: conditional tails coincide */
        for (n = 0; n < N; n++) {
            char *in = (char *)calloc(V, 1);
            for (i = 0; i < K; i++)
                in[c.ids[n * K + i]] = 1;
            for (v = 0; v < V; v++)
                if (!in[v])
                    c.zS[n * V + v] = c.zT[n * V + v] + shift;
            free(in);
        }
        llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &Lt, NULL);
        llmx_ref_kl_full_logits(c.zS, c.zT, N, V, &Lf, NULL);
        if (fabs(Lt - Lf) > worst)
            worst = fabs(Lt - Lf);
        kl_free(&c);
    }
    check(worst <= 1e-13, "KL_tail == KL_full when the conditional tails coincide: max abs %.1e", worst);
}

static void test_kl_same(void)
{
    klcase c;
    size_t N = 3, V = 40, K = 5;
    double L, *gz = dalloc(N * V);

    rng_seed(304);
    kl_make(&c, N, V, K, 1.0, 1.0);
    memcpy(c.zS, c.zT, N * V * sizeof(double));
    kl_payload(&c);
    llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &L, gz);
    check(fabs(L) <= 1e-14 && maxabs(gz, N * V) <= 1e-15,
          "student == teacher: |KL| = %.1e, max|grad| = %.1e", fabs(L), maxabs(gz, N * V));
    free(gz);
    kl_free(&c);
}

/* FD of the logits form and agreement of the gradient with long double */
static void test_kl_grad_logits(void)
{
    int t, ok = 1;
    double w_fd = 0, w_ld = 0;

    rng_seed(305);
    for (t = 0; t < 20; t++) {
        size_t V = 2 + rng_below(30), K = 1 + rng_below(V), N = 1 + rng_below(3), n, v;
        klcase c;
        double *gz = dalloc(N * V), L, h = 1e-6;
        kl_make(&c, N, V, K, 1.5, 1.5);
        kl_payload(&c);
        if (llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &L, gz))
            ok = 0;
        for (v = 0; v < 6; v++) {
            size_t idx = rng_below(N * V);
            double keep = c.zS[idx], lp, lm, fd;
            c.zS[idx] = keep + h;
            llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &lp, NULL);
            c.zS[idx] = keep - h;
            llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &lm, NULL);
            c.zS[idx] = keep;
            fd = (lp - lm) / (2 * h);
            if (fabs(fd - gz[idx]) > w_fd)
                w_fd = fabs(fd - gz[idx]);
        }
        for (n = 0; n < N; n++) {
            long double g[64];
            ld_bucket_kl(c.zS + n * V, c.zT + n * V, c.ids + n * K, K, V, g);
            for (v = 0; v < V; v++)
                if (fabs(gz[n * V + v] - (double)(g[v] / N)) > w_ld)
                    w_ld = fabs(gz[n * V + v] - (double)(g[v] / N));
        }
        free(gz);
        kl_free(&c);
    }
    check(ok && w_fd <= 1e-7, "kl_tail_logits finite differences (h=1e-6): max abs %.1e (<= 1e-7)", w_fd);
    check(w_ld <= 1e-15, "kl_tail_logits gradient == p_S-p_T on S, p_S(1-r) on tail (long double): max abs %.1e",
          w_ld);
}

/* (H, W) chunked form vs the direct logits form, and FD of gH/gW */
static void test_kl_hw(void)
{
    size_t N = 4, V = 37, E = 6, K = 5, chunks[8] = { 1, 2, 5, 7, 36, 37, 48, 1000 }, ci;
    double *H = dalloc(N * E), *W = dalloc(V * E), *gz = dalloc(N * V);
    double *gHr = dalloc(N * E), *gWr = dalloc(V * E), *gH = dalloc(N * E), *gW = dalloc(V * E);
    double Lr, L, wl = 0, wg = 0;
    int ok = 1;
    klcase c;

    printf("== 3.3 (H, W) chunked form ==\n");
    rng_seed(306);
    kl_make(&c, N, V, K, 1, 2);
    fill_n(H, N * E, 1.0);
    fill_n(W, V * E, 0.7);
    logits_of(H, W, N, V, E, c.zS);
    kl_payload(&c);
    llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &Lr, gz);
    grads_from_gz(gz, H, W, N, V, E, gHr, gWr);
    for (ci = 0; ci < 8; ci++) {
        double e;
        if (llmx_ref_kl_tail(H, W, &c.t, N, V, E, chunks[ci], &L, gH, gW)) {
            ok = 0;
            continue;
        }
        if (relerr(L, Lr) > wl)
            wl = relerr(L, Lr);
        e = nwerr(gH, gHr, N * E);
        if (e > wg)
            wg = e;
        e = nwerr(gW, gWr, V * E);
        if (e > wg)
            wg = e;
    }
    check(ok && wl <= 1e-13 && wg <= 1e-13,
          "kl_tail(H,W) == kl_tail_logits, chunks {1,2,5,7,V-1,V,V+11,1000}: loss rel %.1e, grads %.1e", wl, wg);
    {
        double L2;
        check(llmx_ref_kl_tail(H, W, &c.t, N, V, E, 7, &L2, NULL, NULL) == 0 && relerr(L2, Lr) <= 1e-13,
              "kl_tail(H,W) loss only");
    }
    {
        double h = 1e-6, worst = 0;
        int t;
        llmx_ref_kl_tail(H, W, &c.t, N, V, E, 5, &L, gH, gW);
        for (t = 0; t < 16; t++) {
            double *P = t < 8 ? H : W, *G = t < 8 ? gH : gW, lp, lm, keep;
            size_t idx = rng_below(t < 8 ? N * E : V * E);
            keep = P[idx];
            P[idx] = keep + h;
            llmx_ref_kl_tail(H, W, &c.t, N, V, E, 5, &lp, NULL, NULL);
            P[idx] = keep - h;
            llmx_ref_kl_tail(H, W, &c.t, N, V, E, 5, &lm, NULL, NULL);
            P[idx] = keep;
            if (fabs((lp - lm) / (2 * h) - G[idx]) > worst)
                worst = fabs((lp - lm) / (2 * h) - G[idx]);
        }
        check(worst <= 1e-7, "kl_tail(H,W) finite differences on gH/gW: max abs %.1e (<= 1e-7)", worst);
    }
    /* errors on the (H,W) form */
    {
        int bad[5] = { 0 };
        llmx_topk tt = c.t;
        check(llmx_ref_kl_tail(H, W, &c.t, N, V, E, 0, &L, gH, gW) == -1, "kl_tail chunk == 0 -> -1");
        check(llmx_ref_kl_tail(NULL, W, &c.t, N, V, E, 3, &L, gH, gW) == -1 &&
              llmx_ref_kl_tail(H, NULL, &c.t, N, V, E, 3, &L, gH, gW) == -1 &&
              llmx_ref_kl_tail(H, W, NULL, N, V, E, 3, &L, gH, gW) == -1, "kl_tail NULL H/W/t -> -1");
        check(llmx_ref_kl_tail(H, W, &c.t, 0, V, E, 3, &L, gH, gW) == -1 &&
              llmx_ref_kl_tail(H, W, &c.t, N, 0, E, 3, &L, gH, gW) == -1 &&
              llmx_ref_kl_tail(H, W, &c.t, N, V, 0, 3, &L, gH, gW) == -1, "kl_tail N/V/E == 0 -> -1");
        tt.K = 0;
        bad[0] = llmx_ref_kl_tail(H, W, &tt, N, V, E, 3, &L, gH, gW);
        tt.K = V + 1;
        bad[1] = llmx_ref_kl_tail(H, W, &tt, N, V, E, 3, &L, gH, gW);
        check(bad[0] == -1 && bad[1] == -1, "kl_tail K == 0 / K > V -> -1");
        H[3] = INFINITY;
        check(llmx_ref_kl_tail(H, W, &c.t, N, V, E, 3, &L, gH, gW) == -1, "kl_tail inf in H -> -1");
        H[3] = 0;
    }
    free(H); free(W); free(gz); free(gHr); free(gWr); free(gH); free(gW);
    kl_free(&c);
}

static void test_kl_kv(void)
{
    size_t N = 3, V = 17;
    double Lt, Lf, Ln, *gt = dalloc(N * V), *gf = dalloc(N * V);
    double H[3 * 2], W[17 * 2], gH[6], gW[34], L, gH0[6], gW0[34], L0;
    klcase c;
    int rc, i, k;

    printf("== 3.3 K == V and tail edge cases ==\n");
    rng_seed(307);
    kl_make(&c, N, V, V, 1.5, 1.5);
    kl_payload(&c);
    check(c.lpt[0] == -INFINITY && c.lpt[2] == -INFINITY, "K == V payload: log_ptail = -inf");
    rc = llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &Lt, gt);
    llmx_ref_kl_full_logits(c.zS, c.zT, N, V, &Lf, gf);
    check(rc == 0 && relerr(Lt, Lf) <= 1e-13 && nwerr(gt, gf, N * V) <= 1e-13,
          "K == V, log_ptail = -inf: KL_tail == KL_full (%.15g vs %.15g), grads %.1e", Lt, Lf,
          nwerr(gt, gf, N * V));
    c.t.log_ptail = NULL;
    rc = llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &Ln, NULL);
    check(rc == 0 && relerr(Ln, Lf) <= 1e-13,
          "K == V, log_ptail NULL: empty tail -> p_T(tail) = 0, KL_tail == KL_full (rel %.1e)", relerr(Ln, Lf));
    for (i = 0; i < 6; i++)
        H[i] = rng_n();
    for (i = 0; i < 34; i++)
        W[i] = rng_n();
    rc = llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &Ln, gt);
    rc |= llmx_ref_kl_tail(H, W, &c.t, N, V, 2, 4, &L0, gH0, gW0);
    check(rc == 0, "K == V, log_ptail NULL: logits and (H,W) forms -> 0");
    /* K == V with a given log_ptail of mass <= LLMX_TEACHER_TOL (llmx_speed.h,
     * llmx_topk): the tail term is dropped, results identical to NULL */
    c.t.log_ptail = c.lpt;
    for (k = 0; k < 3; k++) {
        static const char *const nm[3] = { "log(1.1e-16)", "log(5e-3)", "-30" };
        char msg[256];
        int v;

        c.lpt[1] = k == 0 ? log(1.1102230246251565e-16) : k == 1 ? log(5e-3) : -30.0;
        v = llmx_topk_validate(&c.t, N, V, msg, sizeof(msg));
        rc = llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &L, gf);
        check(v == 0 && rc == 0 && L == Ln && memcmp(gf, gt, N * V * sizeof(double)) == 0,
              "K == V, log_ptail = %s (tail mass %.2g): accepted, loss and gradient identical to "
              "NULL (validate %d \"%s\", rc %d, %.17g vs %.17g)", nm[k], exp(c.lpt[1]), v, msg, rc, L, Ln);
        rc = llmx_ref_kl_tail(H, W, &c.t, N, V, 2, 4, &L, gH, gW);
        check(rc == 0 && L == L0 && memcmp(gH, gH0, sizeof(gH)) == 0 &&
                  memcmp(gW, gW0, sizeof(gW)) == 0,
              "same through the (H,W) form: identical to NULL (rc %d)", rc);
    }
    /* tail mass 0.5 with K == V: rejected by validation, with the K == V rule */
    {
        char msg[256];
        int v;

        c.lpt[1] = log(0.5);
        v = llmx_topk_validate(&c.t, N, V, msg, sizeof(msg));
        check(v == -1 && strstr(msg, "K == V") != NULL && strstr(msg, "第 1 列") != NULL,
              "K == V, log_ptail = log(0.5): rejected by validation (\"%s\")", msg);
        check(llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &L, NULL) == -1 &&
                  llmx_ref_kl_tail(H, W, &c.t, N, V, 2, 4, &L, gH, gW) == -1,
              "K == V, log_ptail = log(0.5): logits and (H,W) forms -> -1");
    }
    c.lpt[1] = -INFINITY;
    check(llmx_ref_kl_tail(H, W, &c.t, N, V, 2, 4, &L, gH, gW) == 0, "(H,W) form with K == V, tail -inf -> 0");
    free(gt);
    free(gf);
    kl_free(&c);
}

/* q_tail ~ 1e-12 and q_tail ~ e^-750: accuracy against long double */
static void test_kl_tiny_tail(void)
{
    static const double gaps[4] = { 30.0, 60.0, 400.0, 750.0 };
    size_t N = 1, V = 30, K = 4, gi, v, i;

    rng_seed(308);
    for (gi = 0; gi < 4; gi++) {
        klcase c;
        double L, *gz = dalloc(V), lq;
        long double kl, g[30];
        double wg = 0, mg = 0;
        int rc;
        kl_make(&c, N, V, K, 1.0, 1.0);
        kl_payload(&c);
        /* push every student tail logit down by `gap` */
        {
            char in[30] = { 0 };
            double m, s, m2, s2, tmp[30];
            for (i = 0; i < K; i++)
                in[c.ids[i]] = 1;
            for (v = 0; v < V; v++)
                if (!in[v])
                    c.zS[v] -= gaps[gi];
            llmx_lse_init(&m, &s);
            llmx_lse_update(&m, &s, c.zS, V);
            for (v = 0; v < V; v++)
                tmp[v] = in[v] ? -INFINITY : c.zS[v];
            llmx_lse_init(&m2, &s2);
            llmx_lse_update(&m2, &s2, tmp, V);
            lq = llmx_lse_final(m2, s2) - llmx_lse_final(m, s);
        }
        rc = llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &L, gz);
        kl = ld_bucket_kl(c.zS, c.zT, c.ids, K, V, g);
        for (v = 0; v < V; v++) {
            if (fabs(gz[v] - (double)g[v]) > wg)
                wg = fabs(gz[v] - (double)g[v]);
            if (fabsl(g[v]) > mg)
                mg = (double)fabsl(g[v]);
        }
        check(rc == 0 && all_fin(gz, V) && relerr(L, (double)kl) <= 1e-12 && wg <= 1e-12 * mg,
              "student tail log q = %.4g (p_T(tail) = %.3g): KL %.15g vs long double %.15Lg, grad norm-wise %.1e",
              lq, exp(c.lpt[0]), L, kl, mg > 0 ? wg / mg : wg);
        free(gz);
        kl_free(&c);
    }
    /* tiny teacher tail: given log_ptail is exact, NULL-derived loses it */
    {
        klcase c;
        double L, Ln;
        long double kl;
        kl_make(&c, 1, 20, 3, 1.0, 1.0);
        for (v = 3; v < 20; v++)
            c.zT[v] = -45.0 + 0.1 * (double)v;
        c.zT[0] = 5; c.zT[1] = 4.5; c.zT[2] = 4;
        kl_payload(&c);
        llmx_ref_kl_tail_logits(c.zS, &c.t, 1, 20, &L, NULL);
        kl = ld_bucket_kl(c.zS, c.zT, c.ids, 3, 20, NULL);
        c.t.log_ptail = NULL;
        llmx_ref_kl_tail_logits(c.zS, &c.t, 1, 20, &Ln, NULL);
        check(relerr(L, (double)kl) <= 1e-13,
              "teacher tail p_T = %.2g: with log_ptail rel %.1e; (info) derived 1-sum rel %.1e", exp(c.lpt[0]),
              relerr(L, (double)kl), relerr(Ln, (double)kl));
        kl_free(&c);
    }
}

static void test_kl_extreme(void)
{
    size_t N = 3, V = 25, K = 4, E = 3, n;
    double *H = dalloc(N * E), *W = dalloc(V * E), Lt, Lf, L, *gz = dalloc(N * V);
    double *gH = dalloc(N * E), *gW = dalloc(V * E), *gHr = dalloc(N * E), *gWr = dalloc(V * E);
    klcase c;
    int rc1, rc2, rc3, ok_ld = 1;

    rng_seed(309);
    kl_make(&c, N, V, K, 1, 1);
    for (n = 0; n < N * V; n++) {
        c.zT[n] = rng_r(-700, 700);
    }
    fill_n(H, N * E, 1.0);
    fill_n(W, V * E, 1.0);
    /* scale so the student logits span about +-700 */
    {
        double mz;
        logits_of(H, W, N, V, E, c.zS);
        mz = maxabs(c.zS, N * V);
        for (n = 0; n < V * E; n++)
            W[n] *= 700.0 / mz;
        logits_of(H, W, N, V, E, c.zS);
    }
    kl_payload(&c);
    rc1 = llmx_ref_kl_tail_logits(c.zS, &c.t, N, V, &Lt, gz);
    rc2 = llmx_ref_kl_full_logits(c.zS, c.zT, N, V, &Lf, NULL);
    rc3 = llmx_ref_kl_tail(H, W, &c.t, N, V, E, 6, &L, gH, gW);
    grads_from_gz(gz, H, W, N, V, E, gHr, gWr);
    {
        long double kb = 0;
        for (n = 0; n < N; n++)
            kb += ld_bucket_kl(c.zS + n * V, c.zT + n * V, c.ids + n * K, K, V, NULL) / N;
        if (relerr(Lt, (double)kb) > 1e-12)
            ok_ld = 0;
    }
    check(rc1 == 0 && rc2 == 0 && rc3 == 0 && isfinite(Lt) && isfinite(Lf) && all_fin(gz, N * V) &&
          all_fin(gH, N * E) && all_fin(gW, V * E) && Lt <= Lf * (1 + 1e-13) && ok_ld &&
          relerr(L, Lt) <= 1e-12 && nwerr(gH, gHr, N * E) <= 1e-12 && nwerr(gW, gWr, V * E) <= 1e-12,
          "logits in +-700: finite, KL_tail %.6g <= KL_full %.6g, (H,W) == logits form, == long double", Lt, Lf);
    free(H); free(W); free(gz); free(gH); free(gW); free(gHr); free(gWr);
    kl_free(&c);
}

static void test_kl_worked(void)
{
    double zT[3] = { 0, 0, 0 }, zS[3] = { 0, 0, -5 }, logit[2], logZ, lpt, Lt, Lf, Lr, g[3];
    int ids[2], rc;
    llmx_topk t;

    printf("== 3.3 worked example (V=3, K=2, teacher (0,0,0), student (0,0,-5)) ==\n");
    rc = llmx_topk_from_logits(zT, 1, 3, 2, ids, logit, &logZ, &lpt);
    t.K = 2; t.ids = ids; t.logit = logit; t.logZ = &logZ; t.log_ptail = &lpt;
    rc |= llmx_ref_kl_tail_logits(zS, &t, 1, 3, &Lt, g);
    rc |= llmx_ref_kl_full_logits(zS, zT, 1, 3, &Lf, NULL);
    rc |= llmx_ref_kl_topk_renorm_logits(zS, &t, 1, 3, &Lr);
    printf("     ids = (%d, %d)  KL_renorm = %.10f  KL_tail = %.10f  KL_full = %.10f\n", ids[0], ids[1], Lr, Lt,
           Lf);
    printf("     gradient = (%.6f, %.6f, %.6f)\n", g[0], g[1], g[2]);
    check(rc == 0 && ids[0] == 0 && ids[1] == 1 && fabs(Lr) <= 1e-15 && fabs(Lt - 1.2645648698) <= 1e-10 &&
          fabs(Lf - 1.2645648698) <= 1e-10, "worked example: KL_renorm = 0, KL_tail = KL_full = 1.2645648698");
    check(fabs(g[0] - 0.164988) <= 5e-7 && fabs(g[1] - 0.164988) <= 5e-7 && fabs(g[2] + 0.329976) <= 5e-7,
          "worked example gradient (0.164988, 0.164988, -0.329976)");
}

/* the shared per-row host step directly: r == 1, huge / tiny r */
static void test_row_host(void)
{
    double zS[2] = { 0.0, -1.0 }, zT[2] = { 0.5, -0.2 }, logZ = 1.3, lpt, loss, le, cf, val[2];
    int ids[2] = { 0, 1 };
    llmx_topk t;
    double lse = 0.7, lse_tail = -2.0;
    int rc, k;

    printf("== shared per-row host step (llmx_host.h) ==\n");
    t.K = 2; t.ids = ids; t.logit = zT; t.logZ = &logZ; t.log_ptail = &lpt;
    lpt = lse_tail - lse;                       /* r == 1 exactly */
    rc = llmx_kl_row_host(lse, lse_tail, zS, &t, 0, 1, &loss, &le, &cf, val);
    check(rc == 0 && cf == 0.0 && le == lse, "r == 1: coef = 0, lse_eff = lse");
    for (k = 0; k < 6; k++) {
        static const double lr_tab[6] = { 800.0, 30.0, -30.0, 1e-12, -1e-12, -800.0 };
        double lr = lr_tab[k], logq, tail, z, lr_seen;
        long double want, got;
        /* a consistent row: q_tail <= 1 and p_T(tail) <= 1 */
        logq = lr >= 0 ? -0.5 - lr : -0.1;
        lpt = logq + lr;
        tail = lse + logq;                      /* student tail LSE */
        z = tail - 1.0;                         /* one tail logit, below the tail LSE */
        lr_seen = lpt - (tail - lse);           /* log r exactly as the host step forms it */
        rc = llmx_kl_row_host(lse, tail, zS, &t, 0, 2, &loss, &le, &cf, val);
        /* gradient at that tail entry: p_S(z)(1 - r)/N, 1 - r = -expm1(log r) */
        if (lr_seen <= 0)
            want = expl((long double)z - (long double)lse) * -expm1l((long double)lr_seen) / 2;
        else
            want = -expl((long double)z - (long double)lse + (long double)lr_seen) *
                   -expm1l(-(long double)lr_seen) / 2;
        got = (long double)(exp(z - le) * cf);
        check(rc == 0 && isfinite(le) && isfinite(loss) && fabsl(got - want) <= 1e-12L * fabsl(want),
              "log r = %g: tail gradient via lse_eff/coef %.6Lg vs long double %.6Lg", lr, got, want);
    }
    {
        /* empty student tail (K == V): the teacher tail term is dropped, a
         * given log_ptail gives the results of NULL (its mass is bounded by
         * llmx_topk_validate, which this direct call bypasses) */
        double loss0, le0, cf0, val0[2];
        int rc0;

        t.log_ptail = NULL;
        rc0 = llmx_kl_row_host(lse, -INFINITY, zS, &t, 0, 1, &loss0, &le0, &cf0, val0);
        t.log_ptail = &lpt;
        lpt = log(5e-3);
        rc = llmx_kl_row_host(lse, -INFINITY, zS, &t, 0, 1, &loss, &le, &cf, val);
        check(rc0 == 0 && rc == 0 && loss == loss0 && le == le0 && cf == cf0 && le == lse &&
                  memcmp(val, val0, sizeof(val0)) == 0,
              "empty student tail: log_ptail = log(5e-3) dropped, same as NULL (rc %d/%d)", rc, rc0);
    }
    check(llmx_kl_row_host(NAN, lse_tail, zS, &t, 0, 1, &loss, &le, &cf, val) == -1 &&
          llmx_kl_row_host(lse, lse_tail, zS, &t, 0, 0, &loss, &le, &cf, val) == -1,
          "non-finite lse / N == 0 -> -1");
    check(llmx_ce_row_host(1.0, NAN, 4, &loss) == -1 && llmx_ce_row_host(2.0, 1.0, 4, &loss) == 0 &&
          loss == 0.25, "ce row host: NaN gather sentinel -> -1, else (lse - zy)/N");
}

static void test_kl_errors(void)
{
    size_t N = 2, V = 6, K = 2;
    double zS[12], zT[12], logit[4] = { 1, 0.5, 2, 1 }, logZ[2] = { 2.5, 3.0 }, lpt[2], lpt0[2], L;
    int ids[4] = { 0, 3, 5, 1 };
    llmx_topk t;
    int i;

    printf("== 3.3 error paths ==\n");
    for (i = 0; i < 12; i++) {
        zS[i] = 0.1 * i;
        zT[i] = -0.2 * i;
    }
    /* a consistent payload (buckets sum to 1), so that every "-> -1" below
     * fails for the reason it names and every "accepted" is a valid row */
    lpt0[0] = lpt[0] = log(1.0 - exp(1 - 2.5) - exp(0.5 - 2.5));
    lpt0[1] = lpt[1] = log(1.0 - exp(2 - 3.0) - exp(1 - 3.0));
    t.K = K; t.ids = ids; t.logit = logit; t.logZ = logZ; t.log_ptail = lpt;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == 0, "valid payload accepted");
    ids[1] = 6;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "id == V -> -1");
    ids[1] = -1;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "id < 0 -> -1");
    ids[1] = 0;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1 &&
          llmx_ref_kl_topk_renorm_logits(zS, &t, N, V, &L) == -1, "duplicate id in a row -> -1");
    ids[1] = 3;
    ids[2] = 0;                                 /* same id in another row is fine */
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == 0, "same id in different rows accepted");
    logZ[1] = NAN;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "logZ NaN -> -1");
    logZ[1] = INFINITY;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "logZ inf -> -1");
    logZ[1] = 3.0;
    lpt[0] = NAN;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "log_ptail NaN -> -1");
    lpt[0] = INFINITY;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "log_ptail +inf -> -1");
    lpt[0] = -INFINITY;
    logZ[0] = log(exp(1.0) + exp(0.5));         /* all teacher mass on S */
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == 0, "log_ptail -inf accepted (no tail term)");
    logZ[0] = 2.5;
    lpt[0] = lpt0[0];
    logit[2] = NAN;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "teacher logit NaN -> -1");
    logit[2] = INFINITY;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "teacher logit +inf -> -1");
    logit[2] = -INFINITY;
    lpt[1] = log(1.0 - exp(1 - 3.0));
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == 0, "teacher logit -inf accepted (p_T = 0)");
    logit[3] = -INFINITY;
    lpt[1] = 0.0;                               /* all teacher mass in the tail */
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == 0 &&
          llmx_ref_kl_topk_renorm_logits(zS, &t, N, V, &L) == -1, "renorm: no teacher mass on S -> -1");
    logit[2] = 2;
    logit[3] = 1;
    lpt[1] = lpt0[1];
    zS[4] = NAN;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1 &&
          llmx_ref_kl_full_logits(zS, zT, N, V, &L, NULL) == -1 &&
          llmx_ref_kl_topk_renorm_logits(zS, &t, N, V, &L) == -1, "student logit NaN -> -1");
    zS[4] = -INFINITY;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "student logit -inf -> -1");
    zS[4] = 0.4;
    zT[7] = NAN;
    check(llmx_ref_kl_full_logits(zS, zT, N, V, &L, NULL) == -1, "kl_full teacher NaN -> -1");
    for (i = 6; i < 12; i++)
        zT[i] = -INFINITY;
    check(llmx_ref_kl_full_logits(zS, zT, N, V, &L, NULL) == -1, "kl_full all -inf teacher row -> -1");
    zT[7] = 0.0;
    check(llmx_ref_kl_full_logits(zS, zT, N, V, &L, NULL) == 0, "kl_full teacher -inf entries accepted");
    check(llmx_ref_kl_tail_logits(NULL, &t, N, V, &L, NULL) == -1 &&
          llmx_ref_kl_tail_logits(zS, NULL, N, V, &L, NULL) == -1 &&
          llmx_ref_kl_full_logits(NULL, zT, N, V, &L, NULL) == -1 &&
          llmx_ref_kl_full_logits(zS, NULL, N, V, &L, NULL) == -1 &&
          llmx_ref_kl_topk_renorm_logits(zS, NULL, N, V, &L) == -1, "NULL inputs -> -1");
    check(llmx_ref_kl_tail_logits(zS, &t, 0, V, &L, NULL) == -1 &&
          llmx_ref_kl_tail_logits(zS, &t, N, 0, &L, NULL) == -1 &&
          llmx_ref_kl_full_logits(zS, zT, 0, V, &L, NULL) == -1, "N == 0 / V == 0 -> -1");
    t.K = 0;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "K == 0 -> -1");
    t.K = 7;
    check(llmx_ref_kl_tail_logits(zS, &t, N, 6, &L, NULL) == -1, "K > V -> -1");
    t.K = K;
    t.ids = NULL;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "ids NULL -> -1");
    t.ids = ids;
    t.logZ = NULL;
    check(llmx_ref_kl_tail_logits(zS, &t, N, V, &L, NULL) == -1, "logZ NULL -> -1");
}

/* Payload consistency (llmx_speed.h, llmx_topk; LLMX_TEACHER_TOL): each
 * rule rejected just outside the tolerance (-1, message naming the row) and
 * accepted just inside it, through llmx_topk_validate and the reference. */
static void tv_case(const char *what, const llmx_topk *t, const double *zS, size_t N, size_t V, int want_ok,
                    size_t row)
{
    char msg[256], tag[32];
    double L;
    int rc = llmx_topk_validate(t, N, V, msg, sizeof(msg));
    int rr = llmx_ref_kl_tail_logits(zS, t, N, V, &L, NULL);

    snprintf(tag, sizeof(tag), "第 %zu 列", row);
    if (want_ok)
        check(rc == 0 && rr == 0 && msg[0] == 0, "%s: accepted (validate %d, ref %d)", what, rc, rr);
    else
        check(rc == -1 && rr == -1 && strstr(msg, tag) != NULL, "%s: rejected (validate %d, ref %d): %s",
              what, rc, rr, msg);
}

static void test_payload_validate(void)
{
    enum { N = 3, V = 6, K = 2 };
    const double tol = LLMX_TEACHER_TOL;
    klcase c;
    double lg[N * K], lz[N], lp[N], pS, pt;
    size_t i;

    printf("== 3.3 teacher payload consistency (LLMX_TEACHER_TOL = %g) ==\n", tol);
    rng_seed(41);
    kl_make(&c, N, V, K, 1.0, 1.0);
    kl_payload(&c);
    memcpy(lg, c.logit, sizeof(lg));
    memcpy(lz, c.logZ, sizeof(lz));
    memcpy(lp, c.lpt, sizeof(lp));
#define TV_RESET() do { memcpy(c.logit, lg, sizeof(lg)); memcpy(c.logZ, lz, sizeof(lz)); \
                        memcpy(c.lpt, lp, sizeof(lp)); c.t.log_ptail = c.lpt; } while (0)
    pS = exp(lg[K] - lz[1]) + exp(lg[K + 1] - lz[1]);
    pt = exp(lp[1]);
    check(fabs(pS + pt - 1.0) <= 1e-14 && pt > 0.05 && pt < 0.95,
          "base payload (llmx_topk_from_logits): row 1 sums to 1 (p_S %.4f + tail %.4f)", pS, pt);
    tv_case("base payload", &c.t, c.zS, N, V, 1, 0);
    c.t.log_ptail = NULL;
    tv_case("base payload, log_ptail NULL", &c.t, c.zS, N, V, 1, 0);

    /* rule 1: logit - logZ > tol (one bucket clearly above 1); the other id
     * and the tail at 0 so that only this rule can fire */
    for (i = 0; i < 2; i++) {
        double d = i ? 1.5 * tol : 0.9 * tol;
        TV_RESET();
        c.logit[K] = lz[1] + d;
        c.logit[K + 1] = -INFINITY;
        c.lpt[1] = -INFINITY;
        tv_case(i ? "logit - logZ = 1.5 tol" : "logit - logZ = 0.9 tol (p = 1.009)", &c.t, c.zS, N, V, !i, 1);
        c.t.log_ptail = NULL;
        tv_case(i ? "logit - logZ = 1.5 tol, log_ptail NULL" : "logit - logZ = 0.9 tol, log_ptail NULL",
                &c.t, c.zS, N, V, !i, 1);
    }
    /* rule 2: log_ptail > tol, all ids at probability 0 (-inf logits) */
    for (i = 0; i < 2; i++) {
        TV_RESET();
        c.logit[K] = c.logit[K + 1] = -INFINITY;
        c.lpt[1] = i ? 1.5 * tol : 0.9 * tol;
        tv_case(i ? "log_ptail = 1.5 tol" : "log_ptail = 0.9 tol (tail 1.009, ids -inf)", &c.t, c.zS, N, V, !i, 1);
    }
    /* rule 3: |sum_S p_T + p_T(tail) - 1| > tol, both signs */
    for (i = 0; i < 4; i++) {
        static const double dd[4] = { 1.05, 0.95, -1.05, -0.95 };
        char what[96];
        TV_RESET();
        c.lpt[1] = log(pt + dd[i] * tol);
        snprintf(what, sizeof(what), "buckets sum to 1 %+.4f", dd[i] * tol);
        tv_case(what, &c.t, c.zS, N, V, i == 1 || i == 3, 1);
    }
    /* rule 4: log_ptail NULL and sum_S p_T > 1 + tol (logZ too small) */
    for (i = 0; i < 2; i++) {
        double f = i ? 1.0 + 1.05 * tol : 1.0 + 0.95 * tol;
        TV_RESET();
        c.t.log_ptail = NULL;
        c.logZ[1] = lz[1] + log(pS) - log(f);
        tv_case(i ? "log_ptail NULL, sum_S p_T = 1 + 1.05 tol" : "log_ptail NULL, sum_S p_T = 1 + 0.95 tol",
                &c.t, c.zS, N, V, !i, 1);
    }
    /* the message of a structural error names the row too */
    TV_RESET();
    c.ids[2 * K + 1] = c.ids[2 * K];
    tv_case("duplicate id in row 2", &c.t, c.zS, N, V, 0, 2);
#undef TV_RESET
    kl_free(&c);

    /* rule 5: K == V, log_ptail NULL and |sum_S p_T - 1| > tol (logZ off,
     * no tail to take the missing mass), both signs; the same payloads with
     * log_ptail = -inf get the same outcome */
    kl_make(&c, N, V, V, 1.0, 1.0);
    kl_payload(&c);
    memcpy(lz, c.logZ, sizeof(lz));
    for (i = 0; i < 4; i++) {
        static const double dd[4] = { -1.05, -0.95, 1.05, 0.95 };
        char what[96];
        int ok = i == 1 || i == 3;
        memcpy(c.logZ, lz, sizeof(lz));
        c.logZ[1] = lz[1] - log(1.0 + dd[i] * tol);
        c.t.log_ptail = NULL;
        snprintf(what, sizeof(what), "K == V, log_ptail NULL, sum_S p_T = 1 %+.4f", dd[i] * tol);
        tv_case(what, &c.t, c.zS, N, V, ok, 1);
        c.t.log_ptail = c.lpt;
        snprintf(what, sizeof(what), "K == V, log_ptail -inf, sum_S p_T = 1 %+.4f", dd[i] * tol);
        tv_case(what, &c.t, c.zS, N, V, ok, 1);
    }
    kl_free(&c);
}

int main(void)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    test_fold();
    test_ce();
    test_lse();
    test_topk();
    test_kl_random();
    test_kl_renorm();
    test_kl_equal_tail();
    test_kl_same();
    test_kl_grad_logits();
    test_kl_hw();
    test_kl_kv();
    test_kl_tiny_tail();
    test_kl_extreme();
    test_kl_worked();
    test_row_host();
    test_kl_errors();
    test_payload_validate();
    printf("ref: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
