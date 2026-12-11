/*
 * test_ceql.c - tests of the CEQL basis (llm/experimental/ceql):
 * phi_inv(u; delta) = u / (u^2 + delta^2), phi_log(u; delta) =
 * (1/2) log(u^2 + delta^2), their derivatives and the neuron forms.
 *
 * Checks: agreement with C99 complex arithmetic; a long double reference
 * for values and derivatives (also at extreme magnitudes); central finite
 * differences; identities, symmetries, bounds and the delta -> 0 limits of
 * ceql.h; the singular point / NaN / infinity contract (delta = -0.0
 * included); the neuron backward pass against finite differences of the
 * forward, its accumulation (f64 and f32) and the dot product order; float
 * against double; ceql.c refusing -ffast-math and -ffinite-math-only
 * (compiled with -fsyntax-only by X_TEST_CC; without X_TEST_CC and
 * X_MOD_SRC, as when built and run alone, a "略過 " line instead).
 * Lines starting with "info" report measured worst errors and are not
 * checks; a group of checks that cannot run on this host (long double not
 * wider than double) prints a line starting with "略過 " and is not counted
 * as passed.  One line per check, final "ceql: N passed, M failed", exit
 * status 1 on any failure.  Random data come from a fixed-seed PRNG.  The
 * only argument (the kuda/cubin directory, passed by tests/run.sh) is not
 * used; no file is written.
 *
 * Build and run alone (from the projects root, scratch output; gcc or
 * clang, any of -O0/-O2, optionally -fsanitize=address,undefined):
 *   P=$PWD; O=$P/llm/build/x_tests; mkdir -p $O
 *   cc -std=gnu99 -Wall -Wextra -O2 -I$P/llm/experimental/ceql/include \
 *      $P/llm/experimental/ceql/tests/test_ceql.c \
 *      $P/llm/experimental/ceql/src/ceql.c -lm -o $O/test_ceql && $O/test_ceql
 */
#include <complex.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ceql.h>

/* smallest subnormals (DBL_TRUE_MIN / FLT_TRUE_MIN are C11) */
#define D_TMIN 0x1p-1074
#define F_TMIN 0x1p-149f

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
static double rng_unit(void)
{
    return (double)(rng_u64() >> 11) * 0x1p-53;
}

/* log-uniform magnitude 10^[lo, hi) */
static double rng_mag(double lo, double hi)
{
    return pow(10.0, lo + (hi - lo) * rng_unit());
}

static double rng_sign(void)
{
    return (rng_u64() & 1) ? -1.0 : 1.0;
}

/* ---------------- long double reference ---------------- */

/* The reference is meaningful only with a wider long double (x86 80-bit or
 * IEEE quad): more significand bits, and an exponent range that holds
 * q^3 for every double input (q <= 2 DBL_MAX^2). */
static int ref_precise(void)
{
    return LDBL_MANT_DIG >= DBL_MANT_DIG + 10;
}

static int ref_wide(void)
{
    return ref_precise() && LDBL_MAX_EXP >= 7 * DBL_MAX_EXP &&
           LDBL_MIN_EXP <= 7 * (DBL_MIN_EXP - DBL_MANT_DIG);
}

static long double r_q(long double u, long double d)
{
    return u * u + d * d;
}

static long double r_inv(long double u, long double d)
{
    return u / r_q(u, d);
}

static long double r_inv_du(long double u, long double d)
{
    long double q = r_q(u, d);
    return (d - u) * (d + u) / (q * q);
}

static long double r_inv_dd(long double u, long double d)
{
    long double q = r_q(u, d);
    return -2.0L * u * d / (q * q);
}

static long double r_inv_duu(long double u, long double d)
{
    long double q = r_q(u, d);
    return 2.0L * u * (u * u - 3.0L * d * d) / (q * q * q);
}

/* scale of the cancellation in d2/du2 phi_inv: 2|u|(u^2 + 3d^2)/q^3 */
static long double r_inv_duu_scale(long double u, long double d)
{
    long double q = r_q(u, d);
    return 2.0L * fabsl(u) * (u * u + 3.0L * d * d) / (q * q * q);
}

static long double r_log(long double u, long double d)
{
    long double q = r_q(u, d);

    if (q >= 0.5L && q <= 2.0L)
        return 0.5L * log1pl((u * u - 1.0L) + d * d);
    return 0.5L * logl(q);
}

static long double r_log_dd(long double u, long double d)
{
    return d / r_q(u, d);
}

/* ---------------- error bookkeeping ---------------- */

/* worst error in units of eps; *nbad counts samples above the tolerance */
struct acc {
    const char *name;
    double tol; /* in eps */
    double worst;
    double wu, wd; /* inputs of the worst sample */
    long nbad, n;
};

static void acc_init(struct acc *a, const char *name, double tol)
{
    memset(a, 0, sizeof(*a));
    a->name = name;
    a->tol = tol;
}

/* err_eps = |got - ref| / (eps * scale) */
static void acc_add(struct acc *a, double err_eps, double u, double d)
{
    a->n++;
    if (!(err_eps <= a->tol))
        a->nbad++;
    if (!(err_eps <= a->worst)) {
        a->worst = err_eps;
        a->wu = u;
        a->wd = d;
    }
}

static void acc_report(const struct acc *a, const char *what)
{
    printf("info %s: worst %.3g eps over %ld samples (u=%.17g delta=%.17g)\n",
           a->name, a->worst, a->n, a->wu, a->wd);
    check(a->nbad == 0 && a->n > 0, "%s %s: %ld of %ld samples above %.3g eps",
          a->name, what, a->nbad, a->n, a->tol);
}

/* error of a double result against a long double reference, in eps,
 * relative to |scale| (scale = |ref| for a relative error).  Results that
 * are subnormal or zero in double also accept an absolute error of two
 * subnormal units; a reference beyond DBL_MAX requires +-inf. */
static double err_d(double got, long double ref, long double scale)
{
    long double e;

    if (isnan(got))
        return INFINITY;
    if (fabsl(ref) > (long double)DBL_MAX)
        return (isinf(got) && (got > 0) == (ref > 0)) ? 0.0 : INFINITY;
    if (isinf(got))
        return INFINITY;
    e = fabsl((long double)got - ref);
    if (e <= 2.0L * (long double)D_TMIN)
        return 0.0;
    if (scale == 0)
        return INFINITY;
    return (double)(e / (fabsl(scale) * (long double)DBL_EPSILON));
}

static double err_f(float got, double ref, double scale)
{
    double e;

    if (isnan(got))
        return INFINITY;
    if (fabs(ref) > (double)FLT_MAX)
        return (isinf(got) && (got > 0) == (ref > 0)) ? 0.0 : INFINITY;
    if (isinf(got))
        return INFINITY;
    e = fabs((double)got - ref);
    if (e <= 2.0 * (double)F_TMIN)
        return 0.0;
    if (scale == 0)
        return INFINITY;
    return e / (fabs(scale) * (double)FLT_EPSILON);
}

/* stated tolerances, in eps (ceql.h, "Accuracy") */
#define T_INV 3.0
#define T_LOGDD 3.0
#define T_DU 6.0
#define T_DD 6.0
#define T_LOG 3.0
#define T_DUU 8.0

/* ================================================================== */

static void t_version(void)
{
    check(ceql_api_version() == CEQL_API_VERSION && CEQL_API_VERSION == 1,
          "api version %d (macro %d)", ceql_api_version(), CEQL_API_VERSION);
}

/* agreement with C99 complex arithmetic */
static void t_complex(void)
{
    struct acc ai, al;
    int i;

    rng_seed(101);
    acc_init(&ai, "inv_f64 vs creal(1/(u+i*delta))", 8.0);
    acc_init(&al, "log_f64 vs log(cabs(u+i*delta))", 8.0);
    for (i = 0; i < 40000; i++) {
        double u = rng_sign() * rng_mag(-150, 150);
        double d = rng_mag(-150, 150);
        double complex z;
        double ri, rl;

        if (i % 7 == 0) /* comparable magnitudes */
            d = fabs(u) * rng_mag(-2, 2);
        z = u + I * d;
        ri = creal(1.0 / z);
        rl = log(cabs(z));
        acc_add(&ai, err_d(ceql_inv_f64(u, d), ri, ri), u, d);
        acc_add(&al, fabs(ceql_log_f64(u, d) - rl) /
                         (DBL_EPSILON * fmax(1.0, fabs(rl))), u, d);
    }
    acc_report(&ai, "relative");
    acc_report(&al, "abs/max(1,|ref|)");
}

/* long double reference over a wide range, f64 */
static void t_ref_f64(void)
{
    struct acc a[6];
    double lo = -300, hi = 300;
    int i;

    if (!ref_precise()) {
        printf("略過 long double 只有 %d 位有效位數：f64 對 long double 參考的檢查沒有執行\n",
               LDBL_MANT_DIG);
        return;
    }
    if (!ref_wide()) {
        lo = -140;
        hi = 140;
    }
    acc_init(&a[0], "inv_f64", T_INV);
    acc_init(&a[1], "inv_du_f64", T_DU);
    acc_init(&a[2], "inv_dd_f64", T_DD);
    acc_init(&a[3], "inv_duu_f64", T_DUU);
    acc_init(&a[4], "log_f64", T_LOG);
    acc_init(&a[5], "log_dd_f64", T_LOGDD);
    rng_seed(202);
    for (i = 0; i < 200000; i++) {
        double u = rng_sign() * rng_mag(lo, hi);
        double d = rng_mag(lo, hi);
        long double U, D;

        if (i % 5 == 0)
            d = fabs(u) * rng_mag(-3, 3);
        else if (i % 5 == 1)
            d = fabs(u) * (1.0 + 1e-3 * (rng_unit() - 0.5)); /* |u| ~ delta */
        else if (i % 5 == 2) { /* near the unit circle region */
            u = rng_sign() * rng_mag(-8, 0.2);
            d = sqrt(fabs(1.0 - u * u)) * (1.0 + 1e-6 * (rng_unit() - 0.5));
        }
        if (d > DBL_MAX || d < DBL_MIN)
            continue;
        U = u;
        D = d;
        acc_add(&a[0], err_d(ceql_inv_f64(u, d), r_inv(U, D), r_inv(U, D)), u, d);
        acc_add(&a[1], err_d(ceql_inv_du_f64(u, d), r_inv_du(U, D),
                             r_inv_du(U, D)), u, d);
        acc_add(&a[2], err_d(ceql_inv_dd_f64(u, d), r_inv_dd(U, D),
                             r_inv_dd(U, D)), u, d);
        acc_add(&a[3], err_d(ceql_inv_duu_f64(u, d), r_inv_duu(U, D),
                             r_inv_duu_scale(U, D)), u, d);
        acc_add(&a[4], err_d(ceql_log_f64(u, d), r_log(U, D),
                             fmaxl(1.0L, fabsl(r_log(U, D)))), u, d);
        acc_add(&a[5], err_d(ceql_log_dd_f64(u, d), r_log_dd(U, D),
                             r_log_dd(U, D)), u, d);
    }
    for (i = 0; i < 6; i++)
        acc_report(&a[i], i == 3 ? "vs long double (scale 2|u|(u^2+3d^2)/q^3)" :
                          i == 4 ? "vs long double (abs/max(1,|ref|))" :
                                   "vs long double (relative)");
}

/* 31 fractional bits: squares of values below 2 are exact in long double
 * (<= 64 significant bits) but not in double, so the fma path is used */
static double round31(double x)
{
    return nearbyint(x * 0x1p31) * 0x1p-31;
}

/* ---- exact q - 1 for the unit-circle checks ----
 * x^2 for a double x is split exactly into three long double products
 * (Veltkamp split into 26 + 27 bits: every partial product has <= 54 bits,
 * exact in a long double with >= 64 bits); the terms of u^2 + d^2 - 1 are
 * then summed exactly into a nonoverlapping expansion (Shewchuk's
 * Grow-Expansion with TwoSum in long double), whose components, added from
 * the smallest, give q - 1 within a few units of the long double's last
 * place.  Independent of the library's fma / TwoSum in double. */
static long double ld_two_sum(long double a, long double b, long double *e)
{
    long double s = a + b, z = s - a;

    *e = (a - (s - z)) + (b - z);
    return s;
}

static int sq_terms(double x, long double *t)
{
    int ex;
    double hi, lo;

    if (x == 0) {
        t[0] = t[1] = t[2] = 0;
        return 3;
    }
    ex = ilogb(x);
    hi = ldexp(trunc(ldexp(x, 25 - ex)), ex - 25); /* top 26 bits */
    lo = x - hi;                                     /* exact */
    t[0] = (long double)hi * hi;
    t[1] = 2.0L * hi * lo;
    t[2] = (long double)lo * lo;
    return 3;
}

static long double exact_sum(const long double *t, int n)
{
    long double e[16], h, q, r = 0;
    int m = 0, i, j;

    for (i = 0; i < n; i++) {   /* Grow-Expansion */
        q = t[i];
        for (j = 0; j < m; j++) {
            q = ld_two_sum(q, e[j], &h);
            e[j] = h;
        }
        e[m++] = q;
    }
    for (j = 0; j < m; j++)     /* increasing magnitude */
        r += e[j];
    return r;
}

/* q - 1 = u^2 + d^2 - 1 for doubles u, d */
static long double exact_qm1(double u, double d)
{
    long double t[7];

    sq_terms(u, t);
    sq_terms(d, t + 3);
    t[6] = -1.0L;
    return exact_sum(t, 7);
}

/* relative accuracy of phi_log near the unit circle */
static void t_log_circle(void)
{
    struct acc a, af, b, bf;
    int i, k;

    if (!ref_precise()) {
        printf("略過 long double 只有 %d 位有效位數：單位圓附近 phi_log 的相對誤差檢查沒有執行\n",
               LDBL_MANT_DIG);
        return;
    }
    acc_init(&a, "log_f64 near u^2+delta^2=1", T_LOG);
    acc_init(&af, "log_f32 near u^2+delta^2=1", T_LOG);
    rng_seed(303);
    for (i = 0; i < 50000; i++) {
        double th = 1.5707963267948966 * rng_unit();
        double kk = rng_mag(-9, -1) * rng_sign();
        double u = round31(cos(th) * (1.0 + kk)) * rng_sign();
        double d = round31(sin(th));
        long double U = u, D = d, t, ref;
        float uf, df;
        double tf, reff;

        t = (U * U - 1.0L) + D * D; /* exact */
        if (t == 0)
            continue;
        ref = 0.5L * log1pl(t);
        acc_add(&a, err_d(ceql_log_f64(u, d), ref, ref), u, d);

        /* float: 15 fractional bits, squares exact in double, not in float */
        uf = (float)(nearbyint(u * 0x1p15) * 0x1p-15);
        df = (float)(nearbyint(d * 0x1p15) * 0x1p-15);
        tf = ((double)uf * uf - 1.0) + (double)df * df; /* exact */
        if (tf == 0)
            continue;
        reff = 0.5 * log1p(tf);
        acc_add(&af, err_f(ceql_log_f32(uf, df), reff, reff), uf, df);
    }
    acc_report(&a, "relative vs long double");
    acc_report(&af, "relative vs double");

    /* Full-width significands: u = fl(sqrt(1 - d^2)) and its neighbours,
     * where q - 1 can be as small as eps^2 and the low parts of the squares
     * matter; reference from the exact q - 1 above. */
    acc_init(&b, "log_f64 at u = fl(sqrt(1-d^2)) +- 3 ulp", T_LOG);
    acc_init(&bf, "log_f32 at u = fl(sqrt(1-d^2)) +- 3 ulp", T_LOG);
    rng_seed(304);
    for (i = 0; i < 20000; i++) {
        double d = (i % 4 == 0) ? rng_mag(-9, -0.3) : sin(1.5707963267948966 * rng_unit());
        double u0 = sqrt(1.0 - d * d);
        float df = (float)d, uf0 = (float)sqrt(1.0 - (double)df * df);

        if (i == 0) { /* cases where a plain sum of the low parts fails */
            u0 = 0x1.dd4fd7d691dd3p-1;
            d = 0x1.727fb93206649p-2;
            uf0 = 0x1.d65356p-2f;
            df = 0x1.c6cca4p-1f;
        }
        for (k = -3; k <= 3; k++) {
            double u = u0, x, y;
            float ufk = uf0, xf, yf;
            long double t, ref;
            int j;

            for (j = 0; j < (k < 0 ? -k : k); j++) {
                u = nextafter(u, k < 0 ? 0.0 : 2.0);
                ufk = nextafterf(ufk, k < 0 ? 0.0f : 2.0f);
            }
            /* random sign of u and random order of the two arguments */
            x = (rng_u64() & 1) ? -u : u;
            y = d;
            if (rng_u64() & 1) {
                x = d;
                y = u;
            }
            t = exact_qm1(x, y);
            if (t != 0) {
                ref = 0.5L * log1pl(t);
                acc_add(&b, err_d(ceql_log_f64(x, y), ref, ref), x, y);
            }
            xf = (rng_u64() & 1) ? -ufk : ufk;
            yf = df;
            if (rng_u64() & 1) {
                xf = df;
                yf = ufk;
            }
            t = exact_qm1(xf, yf);
            if (t != 0) {
                ref = 0.5L * log1pl(t);
                acc_add(&bf, err_f(ceql_log_f32(xf, yf), (double)ref, (double)ref), xf, yf);
            }
        }
    }
    acc_report(&b, "relative vs exact q - 1");
    acc_report(&bf, "relative vs exact q - 1");
}

/* central finite differences, double */
static double fd_u(double (*f)(double, double), double u, double d, double h)
{
    return (f(u + h, d) - f(u - h, d)) / (2 * h);
}

static double fd_d(double (*f)(double, double), double u, double d, double h)
{
    return (f(u, d + h) - f(u, d - h)) / (2 * h);
}

static void t_fd(void)
{
    /* columns: analytic, finite difference of, wrt u?, name, degree */
    static const struct {
        double (*df)(double, double);
        double (*f)(double, double);
        int wrt_u;
        const char *name;
        int deg; /* homogeneous degree of df: scale = s^deg */
    } T[] = {
        { ceql_inv_du_f64, ceql_inv_f64, 1, "inv_du_f64", -2 },
        { ceql_inv_dd_f64, ceql_inv_f64, 0, "inv_dd_f64", -2 },
        { ceql_inv_duu_f64, ceql_inv_du_f64, 1, "inv_duu_f64", -3 },
        { ceql_log_du_f64, ceql_log_f64, 1, "log_du_f64", -1 },
        { ceql_log_dd_f64, ceql_log_f64, 0, "log_dd_f64", -1 },
        { ceql_log_duu_f64, ceql_log_du_f64, 1, "log_duu_f64", -2 },
    };
    size_t k;
    int i;

    for (k = 0; k < sizeof(T) / sizeof(T[0]); k++) {
        long bad = 0, n = 0;
        double worst = 0;

        rng_seed(400 + k);
        for (i = 0; i < 20000; i++) {
            double u = rng_sign() * rng_mag(-4, 4);
            double d = rng_mag(-4, 4);
            double s, h, a, fd, scale, tol, fmag;

            if (i % 3 == 0)
                d = fabs(u) * rng_mag(-1, 1);
            s = fmax(fabs(u), d);
            h = 1e-5 * s;
            if (!T[k].wrt_u && d <= 2 * h)
                h = d / 4; /* keep delta - h > 0 */
            a = T[k].df(u, d);
            fd = T[k].wrt_u ? fd_u(T[k].f, u, d, h) : fd_d(T[k].f, u, d, h);
            scale = pow(s, (double)T[k].deg);
            fmag = fabs(T[k].f(u, d));
            if (T[k].f == ceql_log_f64)
                fmag = fmax(fmag, 1.0);
            /* truncation O((h/s)^2) and rounding O(eps |f| / h) */
            tol = 1e-6 * scale + 64 * DBL_EPSILON * fmag / h;
            n++;
            if (!(fabs(a - fd) <= tol))
                bad++;
            if (fabs(a - fd) / tol > worst)
                worst = fabs(a - fd) / tol;
        }
        check(bad == 0, "%s vs central finite differences: %ld of %ld above "
              "tolerance (worst %.3g of tolerance)", T[k].name, bad, n, worst);
    }
}

/* identities: d/du phi_log = phi_inv, d2/du2 phi_log = d/du phi_inv, and the
 * Cauchy-Riemann relation d/du phi_inv = -d/ddelta (delta/q) */
static void t_identities(void)
{
    long bad1 = 0, bad2 = 0, bad3 = 0;
    int i;

    rng_seed(505);
    for (i = 0; i < 20000; i++) {
        double u = rng_sign() * rng_mag(-300, 300);
        double d = rng_mag(-300, 300);
        double a, fd, h, s;
        float uf = (float)(rng_sign() * rng_mag(-40, 38));
        float df = (float)rng_mag(-40, 38);

        if (memcmp(&(double){ ceql_log_du_f64(u, d) },
                   &(double){ ceql_inv_f64(u, d) }, sizeof(double)) ||
            memcmp(&(float){ ceql_log_du_f32(uf, df) },
                   &(float){ ceql_inv_f32(uf, df) }, sizeof(float)))
            bad1++;
        if (memcmp(&(double){ ceql_log_duu_f64(u, d) },
                   &(double){ ceql_inv_du_f64(u, d) }, sizeof(double)) ||
            memcmp(&(float){ ceql_log_duu_f32(uf, df) },
                   &(float){ ceql_inv_du_f32(uf, df) }, sizeof(float)))
            bad2++;
        /* Cauchy-Riemann at moderate magnitudes */
        u = rng_sign() * rng_mag(-3, 3);
        d = fabs(u) * rng_mag(-1, 1);
        s = fmax(fabs(u), d);
        h = fmin(1e-5 * s, d / 4);
        a = ceql_inv_du_f64(u, d);
        fd = -fd_d(ceql_log_dd_f64, u, d, h);
        if (!(fabs(a - fd) <= 1e-6 / (s * s) + 64 * DBL_EPSILON / (s * h)))
            bad3++;
    }
    check(bad1 == 0, "log_du == inv bit for bit (f64 and f32): %ld mismatches", bad1);
    check(bad2 == 0, "log_duu == inv_du bit for bit (f64 and f32): %ld mismatches", bad2);
    check(bad3 == 0, "Cauchy-Riemann d/du phi_inv = -d/ddelta(delta/q): %ld mismatches", bad3);
}

static int same_d(double a, double b)
{
    return memcmp(&a, &b, sizeof(a)) == 0;
}

static int same_f(float a, float b)
{
    return memcmp(&a, &b, sizeof(a)) == 0;
}

/* symmetries in u, bit for bit, over the whole range including extremes */
static void t_symmetry(void)
{
    long bad[6] = { 0 }, badf[6] = { 0 };
    int i, k;

    rng_seed(606);
    for (i = 0; i < 40000; i++) {
        double u = rng_mag(-320, 308), d = rng_mag(-320, 308);
        float uf = (float)rng_mag(-45, 38), df = (float)rng_mag(-45, 38);

        if (i % 50 == 0)
            d = 0.0;
        if (i % 50 == 1)
            uf = u = 0.0;
        if (i % 50 == 2)
            df = 0.0f;
        bad[0] += !same_d(ceql_inv_f64(-u, d), -ceql_inv_f64(u, d));
        bad[1] += !same_d(ceql_log_f64(-u, d), ceql_log_f64(u, d));
        bad[2] += !same_d(ceql_inv_du_f64(-u, d), ceql_inv_du_f64(u, d));
        bad[3] += !same_d(ceql_inv_dd_f64(-u, d), -ceql_inv_dd_f64(u, d)) &&
                  !(u == 0 && ceql_inv_dd_f64(-u, d) == 0);
        bad[4] += !same_d(ceql_inv_duu_f64(-u, d), -ceql_inv_duu_f64(u, d));
        bad[5] += !same_d(ceql_log_dd_f64(-u, d), ceql_log_dd_f64(u, d));
        badf[0] += !same_f(ceql_inv_f32(-uf, df), -ceql_inv_f32(uf, df));
        badf[1] += !same_f(ceql_log_f32(-uf, df), ceql_log_f32(uf, df));
        badf[2] += !same_f(ceql_inv_du_f32(-uf, df), ceql_inv_du_f32(uf, df));
        badf[3] += !same_f(ceql_inv_dd_f32(-uf, df), -ceql_inv_dd_f32(uf, df)) &&
                   !(uf == 0 && ceql_inv_dd_f32(-uf, df) == 0);
        badf[4] += !same_f(ceql_inv_duu_f32(-uf, df), -ceql_inv_duu_f32(uf, df));
        badf[5] += !same_f(ceql_log_dd_f32(-uf, df), ceql_log_dd_f32(uf, df));
    }
    {
        static const char *nm[6] = {
            "phi_inv odd", "phi_log even", "d/du phi_inv even",
            "d/ddelta phi_inv odd", "d2/du2 phi_inv odd", "d/ddelta phi_log even"
        };
        for (k = 0; k < 6; k++)
            check(bad[k] == 0 && badf[k] == 0,
                  "%s bit for bit: %ld (f64) + %ld (f32) mismatches", nm[k],
                  bad[k], badf[k]);
    }
}

/* bounds |phi_inv| <= 1/(2 delta) (equality at |u| = delta) and
 * phi_log >= log(delta) (equality at u = 0) */
static void t_bounds(void)
{
    long b1 = 0, b2 = 0, b3 = 0, b4 = 0, n = 0;
    int i;

    rng_seed(707);
    for (i = 0; i < 40000; i++) {
        double u = rng_sign() * rng_mag(-300, 300), d = rng_mag(-300, 300);
        double v, bd;

        if (i % 3 == 0)
            d = fabs(u) * rng_mag(-2, 2);
        n++;
        v = ceql_inv_f64(u, d);
        bd = 0.5 / d;
        if (!(fabs(v) <= bd * (1 + 2 * DBL_EPSILON)))
            b1++;
        if (!(ceql_log_f64(u, d) >= log(d) - 2 * DBL_EPSILON * fmax(1, fabs(log(d)))))
            b2++;
        /* equality cases */
        if (!(fabs(fabs(ceql_inv_f64(d, d)) - bd) <= 2 * DBL_EPSILON * bd) ||
            !(fabs(ceql_inv_f64(-d, d) + bd) <= 2 * DBL_EPSILON * bd))
            b3++;
        if (!(fabs(ceql_log_f64(0.0, d) - log(d)) <=
              2 * DBL_EPSILON * fmax(1e-300, fabs(log(d)))))
            b4++;
    }
    check(b1 == 0, "|phi_inv| <= 1/(2 delta): %ld of %ld violated", b1, n);
    check(b2 == 0, "phi_log >= log(delta): %ld of %ld violated", b2, n);
    check(b3 == 0, "phi_inv(+-delta; delta) = +-1/(2 delta) within 2 eps: %ld of %ld off", b3, n);
    check(b4 == 0, "phi_log(0; delta) = log(delta) within 2 eps: %ld of %ld off", b4, n);
}

/* limits delta -> 0 with their error terms, r = delta/u */
static void t_limits(void)
{
    static const double R[] = { 1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-12, 1e-20 };
    long b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, n = 0;
    size_t k;
    int i;

    rng_seed(808);
    for (i = 0; i < 2000; i++) {
        double u = rng_sign() * rng_mag(-100, 100);
        for (k = 0; k < sizeof(R) / sizeof(R[0]); k++) {
            double d = R[k] * fabs(u), r = d / fabs(u);
            double vi = ceql_inv_f64(u, d), vl = ceql_log_f64(u, d);
            double ei = vi - 1.0 / u, el = vl - log(fabs(u));

            n++;
            /* phi_inv * u = 1/(1+r^2) */
            if (!(fabs(vi * u - 1.0 / (1.0 + r * r)) <= 4 * DBL_EPSILON))
                b1++;
            /* |phi_inv - 1/u| <= r^2/|u| (+ rounding of the difference) */
            if (!(fabs(ei) <= (r * r + 4 * DBL_EPSILON) / fabs(u)))
                b2++;
            /* phi_log - log|u| = (1/2) log1p(r^2), in [0, r^2/2] */
            if (!(fabs(el - 0.5 * log1p(r * r)) <=
                  4 * DBL_EPSILON * fmax(1, fabs(vl))))
                b3++;
            if (!(el >= -4 * DBL_EPSILON * fmax(1, fabs(vl)) &&
                  el <= r * r / 2 + 4 * DBL_EPSILON * fmax(1, fabs(vl))))
                b4++;
        }
        /* delta = 0 exactly */
        if (!(fabs(ceql_inv_f64(u, 0.0) - 1.0 / u) <= DBL_EPSILON / fabs(u)) ||
            !(fabs(ceql_log_f64(u, 0.0) - log(fabs(u))) <=
              2 * DBL_EPSILON * fmax(1, fabs(log(fabs(u))))))
            b5++;
    }
    check(b1 == 0, "u * phi_inv = 1/(1 + r^2), r = delta/u: %ld of %ld off", b1, n);
    check(b2 == 0, "|phi_inv - 1/u| <= r^2/|u|: %ld of %ld violated", b2, n);
    check(b3 == 0, "phi_log - log|u| = log1p(r^2)/2: %ld of %ld off", b3, n);
    check(b4 == 0, "0 <= phi_log - log|u| <= r^2/2: %ld of %ld violated", b4, n);
    check(b5 == 0, "delta = 0: phi_inv = 1/u and phi_log = log|u|: %ld of 2000 off", b5);
}

/* extreme magnitudes, f64 against the long double reference */
static void t_extreme_f64(void)
{
    static const double G[] = {
        4.9406564584124654e-324, 1e-320, 2.2250738585072014e-308, 1e-305,
        1e-300, 1e-250, 1e-200, 1e-160, 1e-155, 1e-150, 1e-145, 1e-100,
        1e-20, 0.5, 1.0, 3.0, 1e20, 1e100, 1e145, 1e150, 1e155, 1e160,
        1e200, 1e250, 1e300, 1e305, 1.7976931348623157e308, 0.0
    };
    size_t ng = sizeof(G) / sizeof(G[0]), i, j;
    long bad[6] = { 0 }, n = 0;
    static const char *nm[6] = { "inv", "inv_du", "inv_dd", "inv_duu",
                                 "log", "log_dd" };
    int k;

    if (!ref_wide()) {
        printf("略過 long double 的指數範圍不夠：f64 極端大小的檢查沒有執行\n");
        return;
    }
    for (i = 0; i < ng; i++) {
        for (j = 0; j < ng; j++) {
            int sg;
            for (sg = 0; sg < 2; sg++) {
                double u = sg ? -G[i] : G[i], d = G[j];
                long double U = u, D = d;
                double e[6];

                if (u == 0 && d == 0)
                    continue;
                n++;
                e[0] = err_d(ceql_inv_f64(u, d), r_inv(U, D), r_inv(U, D));
                e[1] = err_d(ceql_inv_du_f64(u, d), r_inv_du(U, D), r_inv_du(U, D));
                e[2] = err_d(ceql_inv_dd_f64(u, d), r_inv_dd(U, D), r_inv_dd(U, D));
                e[3] = err_d(ceql_inv_duu_f64(u, d), r_inv_duu(U, D),
                             r_inv_duu_scale(U, D));
                e[4] = err_d(ceql_log_f64(u, d), r_log(U, D),
                             fmaxl(1.0L, fabsl(r_log(U, D))));
                e[5] = err_d(ceql_log_dd_f64(u, d), r_log_dd(U, D), r_log_dd(U, D));
                /* the subnormal range loses precision gradually: there the
                 * error is measured against one subnormal unit per eps */
                for (k = 0; k < 6; k++) {
                    double tol = (k == 3) ? T_DUU : (k == 1 || k == 2) ? T_DU : T_INV;
                    if (!(e[k] <= tol)) {
                        bad[k]++;
                        printf("     extreme %s_f64(%.17g, %.17g): error %.3g eps\n",
                               nm[k], u, d, e[k]);
                    }
                }
            }
        }
    }
    for (k = 0; k < 6; k++)
        check(bad[k] == 0, "extreme magnitudes %s_f64 (1e-324..1e308 grid, "
              "finite and correct where representable): %ld of %ld off",
              nm[k], bad[k], n);
    /* named cases where the naive u*u + delta*delta fails */
    check(fabs(ceql_inv_f64(1e200, 1e200) - 5e-201) <= 2 * DBL_EPSILON * 5e-201,
          "phi_inv(1e200; 1e200) = 5e-201 (naive q overflows), got %.17g",
          ceql_inv_f64(1e200, 1e200));
    check(fabs(ceql_inv_f64(1e-200, 1e-200) - 5e199) <= 2 * DBL_EPSILON * 5e199,
          "phi_inv(1e-200; 1e-200) = 5e199 (naive q underflows), got %.17g",
          ceql_inv_f64(1e-200, 1e-200));
    check(fabs(ceql_log_f64(1e300, 1e300) - (300 * log(10.0) + 0.5 * log(2.0)))
              <= 2 * DBL_EPSILON * 700,
          "phi_log(1e300; 1e300) = 300 ln10 + ln2/2, got %.17g",
          ceql_log_f64(1e300, 1e300));
    check(fabs(ceql_log_f64(1e-300, 0) - (-300 * log(10.0))) <= 2 * DBL_EPSILON * 700,
          "phi_log(1e-300; 0) = -300 ln10, got %.17g", ceql_log_f64(1e-300, 0));
}

/* extreme magnitudes, f32 against the f64 versions (exact enough there) */
static void t_extreme_f32(void)
{
    static const float G[] = {
        1.40129846e-45f, 1e-40f, 1.17549435e-38f, 1e-35f, 1e-30f, 1e-25f,
        1e-20f, 1e-19f, 1e-18f, 1e-17f, 1e-15f, 1e-5f, 0.5f, 1.0f, 3.0f,
        1e5f, 1e15f, 1e17f, 1e18f, 1e19f, 1e20f, 1e25f, 1e30f, 1e35f,
        3.40282347e38f, 0.0f
    };
    size_t ng = sizeof(G) / sizeof(G[0]), i, j;
    long bad[6] = { 0 }, n = 0;
    static const char *nm[6] = { "inv", "inv_du", "inv_dd", "inv_duu",
                                 "log", "log_dd" };
    int k;

    for (i = 0; i < ng; i++) {
        for (j = 0; j < ng; j++) {
            int sg;
            for (sg = 0; sg < 2; sg++) {
                float u = sg ? -G[i] : G[i], d = G[j];
                double U = u, D = d;
                double e[6], rl;

                if (u == 0 && d == 0)
                    continue;
                n++;
                rl = ceql_log_f64(U, D);
                e[0] = err_f(ceql_inv_f32(u, d), ceql_inv_f64(U, D), ceql_inv_f64(U, D));
                e[1] = err_f(ceql_inv_du_f32(u, d), ceql_inv_du_f64(U, D),
                             ceql_inv_du_f64(U, D));
                e[2] = err_f(ceql_inv_dd_f32(u, d), ceql_inv_dd_f64(U, D),
                             ceql_inv_dd_f64(U, D));
                e[3] = err_f(ceql_inv_duu_f32(u, d), ceql_inv_duu_f64(U, D),
                             (double)r_inv_duu_scale(U, D));
                e[4] = err_f(ceql_log_f32(u, d), rl, fmax(1.0, fabs(rl)));
                e[5] = err_f(ceql_log_dd_f32(u, d), ceql_log_dd_f64(U, D),
                             ceql_log_dd_f64(U, D));
                for (k = 0; k < 6; k++) {
                    double tol = (k == 3) ? T_DUU : (k == 1 || k == 2) ? T_DU : T_INV;
                    if (!(e[k] <= tol)) {
                        bad[k]++;
                        printf("     extreme %s_f32(%.9g, %.9g): error %.3g eps\n",
                               nm[k], (double)u, (double)d, e[k]);
                    }
                }
            }
        }
    }
    for (k = 0; k < 6; k++)
        check(bad[k] == 0, "extreme magnitudes %s_f32 (1e-45..3.4e38 grid vs "
              "f64): %ld of %ld off", nm[k], bad[k], n);
    check(fabsf(ceql_inv_f32(1e20f, 1e20f) - 5e-21f) <= 2 * FLT_EPSILON * 5e-21f,
          "phi_inv_f32(1e20; 1e20) = 5e-21 (naive q overflows), got %.9g",
          (double)ceql_inv_f32(1e20f, 1e20f));
    check(fabsf(ceql_inv_f32(1e-20f, 1e-20f) - 5e19f) <= 2 * FLT_EPSILON * 5e19f,
          "phi_inv_f32(1e-20; 1e-20) = 5e19 (naive q underflows), got %.9g",
          (double)ceql_inv_f32(1e-20f, 1e-20f));
}

/* float against double over a wide random range */
static void t_f32_vs_f64(void)
{
    struct acc a[6];
    int i, k;

    acc_init(&a[0], "inv_f32", T_INV);
    acc_init(&a[1], "inv_du_f32", T_DU);
    acc_init(&a[2], "inv_dd_f32", T_DD);
    acc_init(&a[3], "inv_duu_f32", T_DUU);
    acc_init(&a[4], "log_f32", T_LOG);
    acc_init(&a[5], "log_dd_f32", T_LOGDD);
    rng_seed(909);
    for (i = 0; i < 200000; i++) {
        float u = (float)(rng_sign() * rng_mag(-37, 37));
        float d = (float)rng_mag(-37, 37);
        double U, D, r[6], s[6];
        float g[6];

        if (i % 5 == 0)
            d = (float)(fabs(u) * rng_mag(-3, 3));
        else if (i % 5 == 1)
            d = (float)(fabs(u) * (1.0 + 1e-3 * (rng_unit() - 0.5)));
        else if (i % 5 == 2) {
            u = (float)(rng_sign() * rng_mag(-4, 0.2));
            d = (float)(sqrt(fabs(1.0 - (double)u * u)) * (1.0 + 1e-3 * (rng_unit() - 0.5)));
        }
        if (!(d >= FLT_MIN && d <= FLT_MAX))
            continue;
        U = u;
        D = d;
        r[0] = ceql_inv_f64(U, D);
        r[1] = ceql_inv_du_f64(U, D);
        r[2] = ceql_inv_dd_f64(U, D);
        r[3] = ceql_inv_duu_f64(U, D);
        r[4] = ceql_log_f64(U, D);
        r[5] = ceql_log_dd_f64(U, D);
        s[0] = r[0], s[1] = r[1], s[2] = r[2], s[5] = r[5];
        s[3] = (double)r_inv_duu_scale(U, D);
        s[4] = fmax(1.0, fabs(r[4]));
        g[0] = ceql_inv_f32(u, d);
        g[1] = ceql_inv_du_f32(u, d);
        g[2] = ceql_inv_dd_f32(u, d);
        g[3] = ceql_inv_duu_f32(u, d);
        g[4] = ceql_log_f32(u, d);
        g[5] = ceql_log_dd_f32(u, d);
        for (k = 0; k < 6; k++) {
            /* only results that are normal floats (or overflow) count */
            if (fabs(r[k]) < FLT_MIN && k != 4)
                continue;
            acc_add(&a[k], err_f(g[k], r[k], s[k]), u, d);
        }
    }
    for (k = 0; k < 6; k++)
        acc_report(&a[k], k == 3 ? "vs f64 (scale 2|u|(u^2+3d^2)/q^3)" :
                          k == 4 ? "vs f64 (abs/max(1,|ref|))" : "vs f64 (relative)");
}

/* singular point, NaN, negative delta, infinities */
static void t_contract(void)
{
    typedef double (*fd_t)(double, double);
    typedef float (*ff_t)(float, float);
    static const fd_t FD[8] = { ceql_inv_f64, ceql_inv_du_f64, ceql_inv_dd_f64,
                                ceql_inv_duu_f64, ceql_log_f64, ceql_log_du_f64,
                                ceql_log_dd_f64, ceql_log_duu_f64 };
    static const ff_t FF[8] = { ceql_inv_f32, ceql_inv_du_f32, ceql_inv_dd_f32,
                                ceql_inv_duu_f32, ceql_log_f32, ceql_log_du_f32,
                                ceql_log_dd_f32, ceql_log_duu_f32 };
    /* values at (0, 0): inv, inv_du, inv_dd, inv_duu, log, log_du, log_dd, log_duu */
    const double Z[8] = { 0.0, INFINITY, 0.0, 0.0, -INFINITY, 0.0, INFINITY, INFINITY };
    int k, bz = 0, bn = 0, bneg = 0, binf = 0, bsz = 0;

    for (k = 0; k < 8; k++) {
        double v = FD[k](0.0, 0.0), vm = FD[k](-0.0, 0.0), vd = FD[k](0.0, -0.0);
        float f = FF[k](0.0f, 0.0f);

        if (!(v == Z[k] && vm == Z[k] && vd == Z[k] && (double)f == Z[k]))
            bz++;
        if (!isnan(FD[k](NAN, 1.0)) || !isnan(FD[k](1.0, NAN)) ||
            !isnan(FD[k](NAN, NAN)) || !isnan(FD[k](0.0, NAN)) ||
            !isnan(FF[k](NAN, 1.0f)) || !isnan(FF[k](1.0f, NAN)))
            bn++;
        if (!isnan(FD[k](1.0, -1.0)) || !isnan(FD[k](0.0, -1e-300)) ||
            !isnan(FD[k](INFINITY, -1.0)) || !isnan(FF[k](1.0f, -1.0f)))
            bneg++;
        if (!(FD[k](INFINITY, 1.0) == (k == 4 ? INFINITY : 0.0)) ||
            !(FD[k](-INFINITY, 1.0) == (k == 4 ? INFINITY : 0.0)) ||
            !(FD[k](1.0, INFINITY) == (k == 4 ? INFINITY : 0.0)) ||
            !(FD[k](INFINITY, INFINITY) == (k == 4 ? INFINITY : 0.0)) ||
            !((double)FF[k](INFINITY, 1.0f) == (k == 4 ? INFINITY : 0.0)) ||
            !((double)FF[k](1.0f, INFINITY) == (k == 4 ? INFINITY : 0.0)))
            binf++;
    }
    /* signed zeros of the odd functions at (0, 0) and at infinity */
    if (!signbit(ceql_inv_f64(-0.0, 0.0)) || signbit(ceql_inv_f64(0.0, 0.0)) ||
        !signbit(ceql_inv_f64(-INFINITY, 1.0)) || !signbit(ceql_inv_f32(-0.0f, 0.0f)) ||
        !signbit(ceql_inv_duu_f64(-0.0, 0.0)) || !signbit(ceql_inv_duu_f32(-0.0f, 0.0f)) ||
        signbit(ceql_inv_duu_f32(0.0f, 0.0f)) || !signbit(ceql_log_du_f64(-0.0, 0.0)) ||
        !signbit(ceql_log_du_f32(-0.0f, 0.0f)) || !signbit(ceql_inv_f32(-INFINITY, 1.0f)))
        bsz++;
    check(bz == 0, "(0, 0): the documented limits along u = 0 (%d functions off)", bz);
    check(bn == 0, "NaN input gives NaN (%d functions off)", bn);
    check(bneg == 0, "delta < 0 gives NaN (%d functions off)", bneg);
    check(binf == 0, "infinite input gives the limits (%d functions off)", binf);
    check(bsz == 0, "signed zeros at (-0, 0) and (-inf, delta): phi_inv, d2/du2 phi_inv, "
          "d/du phi_log (f64 and f32)");
    check(isnan(ceql_phi_f64(7, 1.0, 1.0)) && isnan(ceql_phi_du_f64(-1, 1.0, 1.0)) &&
              isnan(ceql_phi_dd_f64(2, 1.0, 1.0)) && isnan(ceql_phi_f32(7, 1.0f, 1.0f)) &&
              isnan(ceql_neuron_f64(9, 0, NULL, NULL, 1.0, 1.0)),
          "invalid kind gives NaN");
    check(ceql_inv_f64(3.0, 0.0) == 1.0 / 3.0 && ceql_inv_du_f64(2.0, 0.0) == -0.25 &&
              ceql_inv_dd_f64(2.0, 0.0) == 0.0 && ceql_log_dd_f64(2.0, 0.0) == 0.0 &&
              ceql_inv_du_f64(0.0, 2.0) == 0.25 && ceql_log_dd_f64(0.0, 2.0) == 0.5,
          "delta = 0 and u = 0 are regular (1/u, -1/u^2, 0, 0, 1/delta^2, 1/delta)");
    check(isinf(ceql_inv_du_f64(0.0, 1e-200)) && ceql_inv_du_f64(0.0, 1e-200) > 0 &&
              fabs(ceql_inv_du_f64(0.0, 1e-150) - 1e300) <= 2 * DBL_EPSILON * 1e300,
          "d/du phi_inv(0; delta) = 1/delta^2 overflows only when the true value does");
}

/* delta = -0.0 gives the same bits as delta = +0.0 (ceql.h domain
 * contract), including the sign of a zero result, for every scalar
 * function and u over the whole range (zero, subnormal, regular, huge,
 * infinite, NaN) */
static void t_neg_zero_delta(void)
{
    typedef double (*fd_t)(double, double);
    typedef float (*ff_t)(float, float);
    static const fd_t FD[8] = { ceql_inv_f64, ceql_inv_du_f64, ceql_inv_dd_f64,
                                ceql_inv_duu_f64, ceql_log_f64, ceql_log_du_f64,
                                ceql_log_dd_f64, ceql_log_duu_f64 };
    static const ff_t FF[8] = { ceql_inv_f32, ceql_inv_du_f32, ceql_inv_dd_f32,
                                ceql_inv_duu_f32, ceql_log_f32, ceql_log_du_f32,
                                ceql_log_dd_f32, ceql_log_duu_f32 };
    static const double U[] = { 0.0, 1.5, 0x1p-1074, 0x1p-1022, 1e-300, 1e-20, 0.75,
                                3.0, 1e20, 1e300, DBL_MAX, INFINITY, NAN };
    long bad = 0, n = 0;
    int i, k, sg;

    for (k = 0; k < 8; k++)
        for (i = 0; i < (int)(sizeof U / sizeof U[0]); i++)
            for (sg = -1; sg <= 1; sg += 2) {
                double u = sg * U[i];
                float uf = (float)u;
                double p = FD[k](u, 0.0), m = FD[k](u, -0.0);
                float pf = FF[k](uf, 0.0f), mf = FF[k](uf, -0.0f);

                /* NaN payloads are not part of the contract */
                bad += !(same_d(p, m) || (isnan(p) && isnan(m)));
                bad += !(same_f(pf, mf) || (isnan(pf) && isnan(mf)));
                n += 2;
            }
    check(bad == 0, "delta = -0.0 gives the same bits as +0.0 (sign of zero results "
          "included), all functions, f64 and f32: %ld of %ld off", bad, n);
}

/* d2/du2 phi_inv in float inside the cancellation band |u| ~ sqrt(3) delta
 * at magnitudes where the true value overflows float: the infinity must
 * have the true sign.  For float inputs the double function forms
 * u^2 - 3 delta^2 exactly (products of floats), so it is the reference. */
static void t_duu_band_f32(void)
{
    struct acc a;
    long nsign = 0, nov = 0;
    int i, k;

    acc_init(&a, "inv_duu_f32 near |u| = sqrt(3) delta", T_DUU);
    rng_seed(1303);
    for (i = 0; i < 20000; i++) {
        float u = (float)(rng_mag(-40, -8) * rng_sign());
        float d0 = (float)(fabs((double)u) / sqrt(3.0));

        if (i == 0) {
            u = 0x1.1519f6p-107f;
            d0 = 0x1.3ff81ap-108f;
        }
        for (k = -4; k <= 4; k++) {
            float d = d0, g;
            double r;
            int j;

            for (j = 0; j < (k < 0 ? -k : k); j++)
                d = nextafterf(d, k < 0 ? 0.0f : 1.0f);
            if (!(d > 0))
                continue;
            g = ceql_inv_duu_f32(u, d);
            r = ceql_inv_duu_f64(u, d);
            if (r != 0 && (g > 0) != (r > 0) && g != 0)
                nsign++;
            nov += fabs(r) > FLT_MAX;
            acc_add(&a, err_f(g, r, (double)r_inv_duu_scale(u, d)), u, d);
        }
    }
    acc_report(&a, "vs f64 (scale 2|u|(u^2+3d^2)/q^3)");
    check(nsign == 0 && nov > 0, "inv_duu_f32 in the cancellation band: %ld results of the wrong "
          "sign (%ld samples overflow float)", nsign, nov);
}

/* ---------------- neuron forms ---------------- */

/* One f32 backward call against the f64 derivatives on the same (float)
 * inputs.  The f32 pre-activation differs from the exact u0 by at most
 * du = (n+1) eps_f sum|w x| (+ |b|); the reference derivatives are taken
 * over [u0 - du, u0 + du] (their spread bounds the effect), plus the stated
 * relative error of phi_u / phi_d and the roundings of gy * phi' and of
 * the products with x[j] and w[j]. */
/* Reference for one f32 backward call: *c = gy phi_u and *g = gy phi_d in
 * double at the exact u0 of the float inputs, with the tolerances *tc, *tg
 * of the f32 results (dw[j], dx[j] use *c, *tc scaled by x[j], w[j]). */
static void bwd_f32_ref(int kind, int n, const float *wf, const float *xf, float bf, float df,
                        float gyf, double *c, double *tc, double *g, double *tg)
{
    double u0 = bf, sw = fabs((double)bf), du, pu, pd, su = 0, sd = 0;
    int j, sg;

    for (j = 0; j < n; j++) {
        u0 += (double)wf[j] * xf[j];
        sw += fabs((double)wf[j] * xf[j]);
    }
    du = (n + 1) * FLT_EPSILON * sw;
    pu = ceql_phi_du_f64(kind, u0, df);
    pd = ceql_phi_dd_f64(kind, u0, df);
    for (sg = -1; sg <= 1; sg += 2) {
        su = fmax(su, fabs(ceql_phi_du_f64(kind, u0 + sg * du, df) - pu));
        sd = fmax(sd, fabs(ceql_phi_dd_f64(kind, u0 + sg * du, df) - pd));
    }
    *c = (double)gyf * pu;
    *tc = fabs((double)gyf) * (1.01 * su + T_DU * FLT_EPSILON * fabs(pu)) +
          FLT_EPSILON * fabs(*c);
    *g = (double)gyf * pd;
    *tg = fabs((double)gyf) * (1.01 * sd + T_DD * FLT_EPSILON * fabs(pd)) +
          FLT_EPSILON * fabs(*g);
}

static int bwd_f32_ok(int kind, int n, const float *wf, const float *xf, float bf, float df,
                      float gyf)
{
    float dwf[16], dxf[16], dbf = 0, ddf = 0;
    double tc, td, c, g, e;
    int j, ok = 1;

    for (j = 0; j < n; j++)
        dwf[j] = dxf[j] = 0;
    bwd_f32_ref(kind, n, wf, xf, bf, df, gyf, &c, &tc, &g, &td);
    ceql_neuron_bwd_f32(kind, (size_t)n, wf, xf, bf, df, gyf, dwf, dxf, &dbf, &ddf);
    ok &= fabs((double)dbf - c) <= tc;
    ok &= fabs((double)ddf - g) <= td;
    for (j = 0; j < n; j++) {
        e = tc * fabs((double)xf[j]) + FLT_EPSILON * fabs(c * xf[j]);
        ok &= fabs((double)dwf[j] - c * xf[j]) <= e;
        e = tc * fabs((double)wf[j]) + FLT_EPSILON * fabs(c * wf[j]);
        ok &= fabs((double)dxf[j] - c * wf[j]) <= e;
    }
    return ok;
}

/* The f32 backward ADDS (ceql.h).  (1) Outputs prefilled with nonzero
 * values receive the amounts a call from zero gives, within one float
 * rounding of the add.  (2) The f32 batch backward's sums of dw, db and
 * ddelta over the rows agree with an independent double sum of the per-row
 * references of bwd_f32_ref, within the summed per-row tolerances plus the
 * roundings of the float accumulation.  Neither compares the function with
 * itself, so a backward that overwrites instead of adding fails both. */
static void t_neuron_f32_accum(void)
{
    enum { NI = 5, NR = 6 };
    float w[NI], X[NR * NI], GY[NR];
    int j, r, kind, it, bad_p = 0, bad_s = 0, n_p = 0, n_s = 0;

    rng_seed(4242);
    for (kind = CEQL_INV; kind <= CEQL_LOG; kind++)
        for (it = 0; it < 20; it++) {
            float b = (float)(rng_sign() * rng_unit()), d = (float)(0.2 + rng_unit());
            float dw0[NI], dx0[NI], db0 = 0, dd0 = 0, dw1[NI], dx1[NI], db1, dd1;
            float sdw[NI], sdb, sdd, p;
            double rw[NI], tw[NI], rb = 0, tb = 0, rd = 0, td = 0, aw[NI], ab = 0, ad = 0;
            double c, tc, g, tg;

            for (j = 0; j < NI; j++)
                w[j] = (float)(rng_sign() * rng_unit());
            for (j = 0; j < NR * NI; j++)
                X[j] = (float)(rng_sign() * rng_unit());
            for (r = 0; r < NR; r++)
                GY[r] = (float)(rng_sign() * (0.5 + rng_unit()));

            /* (1) prefilled outputs: out == prefill + (amount from zero) */
            for (j = 0; j < NI; j++) {
                dw0[j] = dx0[j] = 0;
                dw1[j] = 0.75f + (float)j;
                dx1[j] = -1.25f - (float)j;
            }
            db1 = 2.5f;
            dd1 = -3.5f;
            ceql_neuron_bwd_f32(kind, NI, w, X, b, d, GY[0], dw0, dx0, &db0, &dd0);
            ceql_neuron_bwd_f32(kind, NI, w, X, b, d, GY[0], dw1, dx1, &db1, &dd1);
            for (j = 0; j < NI; j++) {
                p = 0.75f + (float)j;
                bad_p += !(fabs((double)dw1[j] - ((double)p + dw0[j])) <=
                           FLT_EPSILON * (fabs((double)p) + fabs((double)dw0[j])));
                p = -1.25f - (float)j;
                bad_p += !(fabs((double)dx1[j] - ((double)p + dx0[j])) <=
                           FLT_EPSILON * (fabs((double)p) + fabs((double)dx0[j])));
                n_p += 2;
            }
            bad_p += !(fabs((double)db1 - (2.5 + db0)) <= FLT_EPSILON * (2.5 + fabs((double)db0)));
            bad_p += !(fabs((double)dd1 - (-3.5 + dd0)) <= FLT_EPSILON * (3.5 + fabs((double)dd0)));
            n_p += 2;

            /* (2) batch sums against the double sum of the row references */
            for (j = 0; j < NI; j++) {
                sdw[j] = 0;
                rw[j] = tw[j] = aw[j] = 0;
            }
            sdb = sdd = 0;
            ceql_neuron_batch_bwd_f32(kind, NR, NI, w, X, b, d, GY, sdw, NULL, &sdb, &sdd);
            for (r = 0; r < NR; r++) {
                const float *x = X + r * NI;

                bwd_f32_ref(kind, NI, w, x, b, d, GY[r], &c, &tc, &g, &tg);
                for (j = 0; j < NI; j++) {
                    double e = tc * fabs((double)x[j]) + FLT_EPSILON * fabs(c * x[j]);

                    rw[j] += c * x[j];
                    tw[j] += e;
                    aw[j] += fabs(c * x[j]) + e;
                }
                rb += c;
                tb += tc;
                ab += fabs(c) + tc;
                rd += g;
                td += tg;
                ad += fabs(g) + tg;
            }
            /* each of the NR float additions rounds by <= eps/2 of a partial
             * sum, and every partial sum is <= the sum of the magnitudes */
            for (j = 0; j < NI; j++)
                bad_s += !(fabs((double)sdw[j] - rw[j]) <= tw[j] + NR * FLT_EPSILON * aw[j]);
            bad_s += !(fabs((double)sdb - rb) <= tb + NR * FLT_EPSILON * ab);
            bad_s += !(fabs((double)sdd - rd) <= td + NR * FLT_EPSILON * ad);
            n_s += NI + 2;
        }
    check(bad_p == 0, "neuron backward f32 accumulates: prefilled dw, dx, db, ddelta get the "
          "amounts of a call from zero, within one float rounding (%d of %d off)", bad_p, n_p);
    check(bad_s == 0, "f32 batch backward sums dw, db, ddelta over the rows: within the summed "
          "f32 tolerances of a double sum of per-row references (%d of %d off)", bad_s, n_s);
}

/* The f32 kind-generic forms against the named functions; the f32 batch
 * backward with dX; an invalid kind in the f32 and f64 backward; gy = 0 at
 * the singular point (ceql.h: NaN in the gradients that use the infinite
 * derivative). */
static void t_neuron_f32_extra(void)
{
    static const float P[][2] = {{0.3f, 0.4f}, {-2.5f, 0.01f}, {1e-3f, 3.0f}, {-7.0f, 0.0f},
                                 {0.0f, 2.0f}, {1e20f, 1e19f}, {-1e-20f, 3e-21f}};
    enum { NI = 5, NR = 4 };
    float w[NI], X[NR * NI], GY[NR], dw[NI] = { 0 }, dwr[NI] = { 0 }, dX[NR * NI], dXr[NR * NI];
    float db = 0, dd = 0, dbr = 0, ddr = 0;
    int i, j, r, kind, bad = 0, bad_b = 0, bad_k = 0;

    for (i = 0; i < (int)(sizeof P / sizeof P[0]); i++) {
        float u = P[i][0], d = P[i][1];

        bad += !same_f(ceql_phi_f32(CEQL_INV, u, d), ceql_inv_f32(u, d)) +
               !same_f(ceql_phi_f32(CEQL_LOG, u, d), ceql_log_f32(u, d)) +
               !same_f(ceql_phi_du_f32(CEQL_INV, u, d), ceql_inv_du_f32(u, d)) +
               !same_f(ceql_phi_du_f32(CEQL_LOG, u, d), ceql_log_du_f32(u, d)) +
               !same_f(ceql_phi_dd_f32(CEQL_INV, u, d), ceql_inv_dd_f32(u, d)) +
               !same_f(ceql_phi_dd_f32(CEQL_LOG, u, d), ceql_log_dd_f32(u, d)) +
               !isnan(ceql_phi_du_f32(2, u, d)) + !isnan(ceql_phi_dd_f32(-1, u, d)) +
               !isnan(ceql_phi_f32(5, u, d));
    }
    check(bad == 0, "ceql_phi_f32 / phi_du_f32 / phi_dd_f32 equal the named functions for both "
          "kinds and give NaN for an invalid kind (%d off)", bad);

    rng_seed(1777);
    for (kind = CEQL_INV; kind <= CEQL_LOG; kind++) {
        for (j = 0; j < NI; j++)
            w[j] = (float)(rng_sign() * rng_unit());
        for (j = 0; j < NR * NI; j++) {
            X[j] = (float)(rng_sign() * rng_unit());
            dX[j] = dXr[j] = 0.25f;
        }
        for (r = 0; r < NR; r++)
            GY[r] = (float)(rng_sign() * (0.5 + rng_unit()));
        ceql_neuron_batch_bwd_f32(kind, NR, NI, w, X, 0.2f, 0.3f, GY, dw, dX, &db, &dd);
        for (r = 0; r < NR; r++) {
            ceql_neuron_bwd_f32(kind, NI, w, X + r * NI, 0.2f, 0.3f, GY[r], dwr, dXr + r * NI,
                                &dbr, &ddr);
            bad_b += !bwd_f32_ok(kind, NI, w, X + r * NI, 0.2f, 0.3f, GY[r]);
        }
        for (j = 0; j < NI; j++)
            bad_b += !same_f(dw[j], dwr[j]);
        for (j = 0; j < NR * NI; j++)
            bad_b += !same_f(dX[j], dXr[j]) + (dX[j] == 0.25f);
        bad_b += !same_f(db, dbr) + !same_f(dd, ddr);
    }
    check(bad_b == 0, "f32 batch backward with dX: equal to the row calls (every row of dX "
          "written), each row within the f32 tolerance (%d off)", bad_b);

    {
        float gw[2] = { 0 }, gx[2] = { 0 }, gb = 0, gd = 0, wv[2] = { 1, 2 }, xv[2] = { 3, 4 };
        double hw[2] = { 0 }, hx[2] = { 0 }, hb = 0, hd = 0, wd[2] = { 1, 2 }, xd[2] = { 3, 4 };

        ceql_neuron_bwd_f32(7, 2, wv, xv, 0.5f, 1.0f, 1.0f, gw, gx, &gb, &gd);
        ceql_neuron_bwd_f64(-3, 2, wd, xd, 0.5, 1.0, 1.0, hw, hx, &hb, &hd);
        for (j = 0; j < 2; j++)
            bad_k += !isnan(gw[j]) + !isnan(gx[j]) + !isnan(hw[j]) + !isnan(hx[j]);
        bad_k += !isnan(gb) + !isnan(gd) + !isnan(hb) + !isnan(hd);
    }
    check(bad_k == 0, "invalid kind: the backward adds NaN to every gradient (f32 and f64; %d "
          "off)", bad_k);

    {
        /* u = b = 0, delta = 0, gy = 0: CEQL_INV has phi_u = +inf (db NaN,
         * ddelta += 0 * 0), CEQL_LOG has phi_d = +inf (ddelta NaN, db += 0) */
        double b1 = 0, d1 = 0, b2 = 0, d2 = 0;
        float b3 = 0, d3 = 0;

        ceql_neuron_bwd_f64(CEQL_INV, 0, NULL, NULL, 0.0, 0.0, 0.0, NULL, NULL, &b1, &d1);
        ceql_neuron_bwd_f64(CEQL_LOG, 0, NULL, NULL, 0.0, 0.0, 0.0, NULL, NULL, &b2, &d2);
        ceql_neuron_bwd_f32(CEQL_INV, 0, NULL, NULL, 0.0f, 0.0f, 0.0f, NULL, NULL, &b3, &d3);
        check(isnan(b1) && d1 == 0 && b2 == 0 && isnan(d2) && isnan(b3) && d3 == 0,
              "gy = 0 at u = 0, delta = 0 gives NaN exactly where ceql.h says (INV: db; LOG: "
              "ddelta)");
    }
}

/* The dot product order of ceql.h (index order 0..n-1, then b) on inputs
 * where the order decides the result: with x = 1 every product is exact,
 * ((1 + 2^p) - 2^p) + 1/2 = 1/2 in this order, while the reverse order
 * gives 3/2 and adding b first gives 2.  Forward and backward both use
 * that u; the results are compared bit for bit.  Then each product must be
 * rounded before it is added (ceql.c pins contraction off): with
 * w = (-1, 1 + 2^-k), x = (1, 1 + 2^-k) the rounded product drops the
 * 2^-2k term and u = 2^-(k-1), while a fused multiply-add keeps it. */
static void t_neuron_order(void)
{
    const double wd[3] = { 1.0, 0x1p53, -0x1p53 }, xd[3] = { 1.0, 1.0, 1.0 };
    const float wf[3] = { 1.0f, 0x1p24f, -0x1p24f }, xf[3] = { 1.0f, 1.0f, 1.0f };
    const double wc[2] = { -1.0, 1.0 + 0x1p-27 }, xc[2] = { 1.0, 1.0 + 0x1p-27 };
    const float wcf[2] = { -1.0f, 1.0f + 0x1p-13f }, xcf[2] = { 1.0f, 1.0f + 0x1p-13f };
    int kind, bad = 0;

    for (kind = CEQL_INV; kind <= CEQL_LOG; kind++) {
        double db = 0, dd = 0;
        float fb = 0, fd = 0;

        bad += !same_d(ceql_neuron_f64(kind, 3, wd, xd, 0.5, 0.25), ceql_phi_f64(kind, 0.5, 0.25));
        bad += !same_f(ceql_neuron_f32(kind, 3, wf, xf, 0.5f, 0.25f),
                       ceql_phi_f32(kind, 0.5f, 0.25f));
        ceql_neuron_bwd_f64(kind, 3, wd, xd, 0.5, 0.25, 1.0, NULL, NULL, &db, &dd);
        ceql_neuron_bwd_f32(kind, 3, wf, xf, 0.5f, 0.25f, 1.0f, NULL, NULL, &fb, &fd);
        bad += !same_d(db, ceql_phi_du_f64(kind, 0.5, 0.25)) +
               !same_d(dd, ceql_phi_dd_f64(kind, 0.5, 0.25)) +
               !same_f(fb, ceql_phi_du_f32(kind, 0.5f, 0.25f)) +
               !same_f(fd, ceql_phi_dd_f32(kind, 0.5f, 0.25f));
        bad += !same_d(ceql_neuron_f64(kind, 2, wc, xc, 0.0, 1.0), ceql_phi_f64(kind, 0x1p-26, 1.0));
        bad += !same_f(ceql_neuron_f32(kind, 2, wcf, xcf, 0.0f, 1.0f),
                       ceql_phi_f32(kind, 0x1p-12f, 1.0f));
    }
    check(bad == 0, "neuron dot product in index order 0..n-1, then b, each product rounded "
          "before it is added (f64 and f32, forward and backward, bit for bit; %d off)", bad);
}

static void t_neuron(void)
{
    enum { NI = 7, NR = 5 };
    double w[NI], x[NI], X[NR * NI], GY[NR];
    int kind, bad_fd = 0, bad_batch = 0, bad_acc = 0, bad_null = 0, bad_f = 0, bad_fb = 0, j, r;

    rng_seed(1001);
    for (kind = CEQL_INV; kind <= CEQL_LOG; kind++) {
        int trial;
        for (trial = 0; trial < 200; trial++) {
            double b = rng_sign() * rng_unit(), d = 0.05 + rng_unit();
            double gy = rng_sign() * (0.5 + rng_unit());
            double dw[NI], dx[NI], db = 0, dd = 0, h = 1e-6;
            double s = 0;

            for (j = 0; j < NI; j++) {
                w[j] = rng_sign() * rng_unit();
                x[j] = rng_sign() * rng_unit();
                dw[j] = dx[j] = 0;
            }
            ceql_neuron_bwd_f64(kind, NI, w, x, b, d, gy, dw, dx, &db, &dd);
            for (j = 0; j <= NI; j++) {
                double fdw, fdx, sv;
                if (j < NI) {
                    sv = w[j];
                    w[j] = sv + h;
                    fdw = ceql_neuron_f64(kind, NI, w, x, b, d);
                    w[j] = sv - h;
                    fdw -= ceql_neuron_f64(kind, NI, w, x, b, d);
                    w[j] = sv;
                    sv = x[j];
                    x[j] = sv + h;
                    fdx = ceql_neuron_f64(kind, NI, w, x, b, d);
                    x[j] = sv - h;
                    fdx -= ceql_neuron_f64(kind, NI, w, x, b, d);
                    x[j] = sv;
                    fdw *= gy / (2 * h);
                    fdx *= gy / (2 * h);
                    s += fabs(dw[j] - fdw) + fabs(dx[j] - fdx);
                } else {
                    fdw = gy * (ceql_neuron_f64(kind, NI, w, x, b + h, d) -
                                ceql_neuron_f64(kind, NI, w, x, b - h, d)) / (2 * h);
                    fdx = gy * (ceql_neuron_f64(kind, NI, w, x, b, d + h) -
                                ceql_neuron_f64(kind, NI, w, x, b, d - h)) / (2 * h);
                    s += fabs(db - fdw) + fabs(dd - fdx);
                }
            }
            /* gradients are O(1/d^2) at most; FD error ~ h^2/d^4 + eps/(h d) */
            if (!(s <= 1e-5 / (d * d * d * d)))
                bad_fd++;

            /* accumulation: a second call adds the same amounts */
            {
                double dw2[NI], db2 = 1.0, dd2 = -2.0;
                for (j = 0; j < NI; j++)
                    dw2[j] = dw[j];
                ceql_neuron_bwd_f64(kind, NI, w, x, b, d, gy, dw2, NULL, &db2, &dd2);
                for (j = 0; j < NI; j++)
                    if (fabs(dw2[j] - 2 * dw[j]) > 4 * DBL_EPSILON * fabs(dw[j]))
                        bad_acc++;
                if (fabs(db2 - (1.0 + db)) > 4 * DBL_EPSILON * (1 + fabs(db)) ||
                    fabs(dd2 - (-2.0 + dd)) > 4 * DBL_EPSILON * (2 + fabs(dd)))
                    bad_acc++;
                /* all outputs NULL: no effect, no crash */
                ceql_neuron_bwd_f64(kind, NI, w, x, b, d, gy, NULL, NULL, NULL, NULL);
                /* n = 0: u = b */
                if (!same_d(ceql_neuron_f64(kind, 0, NULL, NULL, b, d),
                            ceql_phi_f64(kind, b, d)))
                    bad_null++;
            }

            /* float neuron against the double neuron on the same inputs:
             * dot product error <= n eps_f sum|w x| (+ b), propagated by
             * |phi'(u)|, plus the stated relative error of the value */
            {
                float wf[NI], xf[NI], yf;
                double wd[NI], xd[NI], yd, sw = fabs((double)(float)b), du;
                for (j = 0; j < NI; j++) {
                    wf[j] = (float)w[j];
                    xf[j] = (float)x[j];
                    wd[j] = wf[j];
                    xd[j] = xf[j];
                    sw += fabs(wd[j] * xd[j]);
                }
                yf = ceql_neuron_f32(kind, NI, wf, xf, (float)b, (float)d);
                yd = ceql_neuron_f64(kind, NI, wd, xd, (double)(float)b, (double)(float)d);
                {
                    double u0 = 0;
                    for (j = 0; j < NI; j++)
                        u0 += wd[j] * xd[j];
                    u0 += (double)(float)b;
                    du = fabs(ceql_phi_du_f64(kind, u0, (double)(float)d));
                }
                if (!(fabs((double)yf - yd) <=
                      (NI + 1) * FLT_EPSILON * sw * du * 1.01 +
                          4 * FLT_EPSILON * fmax(fabs(yd), kind == CEQL_LOG ? 1.0 : 0.0)))
                    bad_f++;
                bad_fb += !bwd_f32_ok(kind, NI, wf, xf, (float)b, (float)d, (float)gy);
            }
        }

        /* batch == row-by-row calls, bit for bit; batch backward == sum */
        {
            double b = 0.3, d = 0.4, Y[NR], dw[NI] = { 0 }, dX[NR * NI];
            double db = 0, dd = 0, dwr[NI] = { 0 }, dbr = 0, ddr = 0;
            double dXr[NR * NI];
            for (j = 0; j < NR * NI; j++) {
                X[j] = rng_sign() * rng_unit();
                dX[j] = dXr[j] = 0.25;
            }
            for (j = 0; j < NI; j++)
                w[j] = rng_sign() * rng_unit();
            for (r = 0; r < NR; r++)
                GY[r] = rng_sign() * rng_unit();
            ceql_neuron_batch_f64(kind, NR, NI, w, X, b, d, Y);
            for (r = 0; r < NR; r++)
                if (!same_d(Y[r], ceql_neuron_f64(kind, NI, w, X + r * NI, b, d)))
                    bad_batch++;
            ceql_neuron_batch_bwd_f64(kind, NR, NI, w, X, b, d, GY, dw, dX, &db, &dd);
            for (r = 0; r < NR; r++)
                ceql_neuron_bwd_f64(kind, NI, w, X + r * NI, b, d, GY[r], dwr,
                                    dXr + r * NI, &dbr, &ddr);
            for (j = 0; j < NI; j++)
                bad_batch += !same_d(dw[j], dwr[j]);
            for (j = 0; j < NR * NI; j++)
                bad_batch += !same_d(dX[j], dXr[j]);
            bad_batch += !same_d(db, dbr) + !same_d(dd, ddr);
            /* dX may be NULL; accumulation continues on the same sums */
            ceql_neuron_batch_bwd_f64(kind, NR, NI, w, X, b, d, GY, dw, NULL, &db, &dd);
            for (r = 0; r < NR; r++)
                ceql_neuron_bwd_f64(kind, NI, w, X + r * NI, b, d, GY[r], dwr,
                                    NULL, &dbr, &ddr);
            for (j = 0; j < NI; j++)
                bad_batch += !same_d(dw[j], dwr[j]);
            bad_batch += !same_d(db, dbr) + !same_d(dd, ddr);

            /* float batch == float row calls */
            {
                float wf[NI], Xf[NR * NI], Yf[NR], GYf[NR], dwf[NI] = { 0 }, dwfr[NI] = { 0 };
                float dbf = 0, ddf = 0, dbfr = 0, ddfr = 0;
                for (j = 0; j < NI; j++)
                    wf[j] = (float)w[j];
                for (j = 0; j < NR * NI; j++)
                    Xf[j] = (float)X[j];
                for (r = 0; r < NR; r++)
                    GYf[r] = (float)GY[r];
                ceql_neuron_batch_f32(kind, NR, NI, wf, Xf, 0.3f, 0.4f, Yf);
                for (r = 0; r < NR; r++)
                    bad_batch += !same_f(Yf[r], ceql_neuron_f32(kind, NI, wf, Xf + r * NI,
                                                                0.3f, 0.4f));
                ceql_neuron_batch_bwd_f32(kind, NR, NI, wf, Xf, 0.3f, 0.4f, GYf, dwf,
                                          NULL, &dbf, &ddf);
                for (r = 0; r < NR; r++)
                    ceql_neuron_bwd_f32(kind, NI, wf, Xf + r * NI, 0.3f, 0.4f, GYf[r],
                                        dwfr, NULL, &dbfr, &ddfr);
                for (j = 0; j < NI; j++)
                    bad_batch += !same_f(dwf[j], dwfr[j]);
                bad_batch += !same_f(dbf, dbfr) + !same_f(ddf, ddfr);
            }
            /* n = 0 batch: Y = phi(b) */
            ceql_neuron_batch_f64(kind, NR, 0, NULL, NULL, b, d, Y);
            for (r = 0; r < NR; r++)
                bad_batch += !same_d(Y[r], ceql_phi_f64(kind, b, d));
        }
    }
    check(bad_fd == 0, "neuron backward (dw, dx, db, ddelta) vs finite differences "
          "of the forward, both kinds: %d of 400 off", bad_fd);
    check(bad_acc == 0 && bad_null == 0, "neuron backward accumulates; NULL outputs "
          "and n = 0 accepted (%d, %d off)", bad_acc, bad_null);
    check(bad_batch == 0, "batch forward/backward equal the row-by-row calls "
          "(f64 and f32): %d off", bad_batch);
    check(bad_f == 0, "neuron f32 vs f64 within (n+1) eps sum|w x| |phi'| + 4 eps: "
          "%d of 400 off", bad_f);
    check(bad_fb == 0, "neuron backward f32 (dw, dx, db, ddelta) vs the f64 phi', phi_d on the "
          "same inputs, both kinds: %d of 400 off", bad_fb);
    t_neuron_f32_extra();
    t_neuron_f32_accum();
    t_neuron_order();
}

/* Single-quotes s for /bin/sh ("'" becomes '\''); 0 ok, -1 too long. */
static int sh_quote(const char *s, char *out, size_t cap)
{
    size_t o = 0;

    if (cap < 3)
        return -1;
    out[o++] = '\'';
    for (; *s; s++) {
        if (o + 5 >= cap)
            return -1;
        if (*s == '\'') {
            memcpy(out + o, "'\\''", 4);
            o += 4;
        } else
            out[o++] = *s;
    }
    out[o++] = '\'';
    out[o] = 0;
    return 0;
}

/* ceql.c refuses the options that break its contract and that the compiler
 * announces with a macro: -ffast-math (gcc and clang) and
 * -ffinite-math-only (gcc and clang define __FINITE_MATH_ONLY__); the
 * plain build is the control.  -fsyntax-only writes no file.  Needs the
 * compiler and the source tree (X_TEST_CC, X_MOD_SRC from tests/run.sh). */
static void t_unsafe_math_refused(void)
{
    static const char *const flags[] = {"-ffast-math", "-ffinite-math-only", NULL};
    const char *cc = getenv("X_TEST_CC"), *src = getenv("X_MOD_SRC");
    char qi[2100], qc[2100], path[2048], cmd[4600];
    int i, ok, rc;

    if (!cc || !*cc || !src || !*src) {
        printf("略過 ceql.c 拒絕不安全的浮點選項：沒有設定 X_TEST_CC 或 X_MOD_SRC（由 tests/run.sh 提供）\n");
        return;
    }
    snprintf(path, sizeof path, "%s/ceql/include", src);
    if (sh_quote(path, qi, sizeof qi)) {
        check(0, "ceql 原始碼的路徑太長：%s", src);
        return;
    }
    snprintf(path, sizeof path, "%s/ceql/src/ceql.c", src);
    if (sh_quote(path, qc, sizeof qc)) {
        check(0, "ceql 原始碼的路徑太長：%s", src);
        return;
    }
    snprintf(cmd, sizeof cmd, "%s -std=gnu99 -fsyntax-only -I%s %s > /dev/null 2>&1", cc, qi, qc);
    rc = system(cmd);
    ok = rc == 0;
    for (i = 0; flags[i]; i++) {
        snprintf(cmd, sizeof cmd, "%s -std=gnu99 %s -fsyntax-only -I%s %s 2>&1 | grep -q 'needs IEEE arithmetic'",
                 cc, flags[i], qi, qc);
        if (system(cmd) != 0) {
            printf("     | %s：沒有被拒絕\n", flags[i]);
            ok = 0;
        }
    }
    check(ok, "ceql.c 以 %s -fsyntax-only 編譯通過（結束碼 %d），加上 -ffast-math 或 -ffinite-math-only 時以 #error 拒絕",
          cc, rc);
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    t_version();
    t_complex();
    t_ref_f64();
    t_log_circle();
    t_fd();
    t_identities();
    t_symmetry();
    t_bounds();
    t_limits();
    t_extreme_f64();
    t_extreme_f32();
    t_f32_vs_f64();
    t_contract();
    t_neg_zero_delta();
    t_duu_band_f32();
    t_neuron();
    t_unsafe_math_refused();

    printf("ceql: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
