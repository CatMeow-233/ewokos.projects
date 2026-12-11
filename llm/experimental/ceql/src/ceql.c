/*
 * ceql.c - CEQL basis: phi_inv(u; delta) = u / (u^2 + delta^2) and
 * phi_log(u; delta) = (1/2) log(u^2 + delta^2), their exact derivatives and
 * the neuron forms (see ceql.h for the formulas, properties and contracts).
 *
 * Numerical scheme (both precisions):
 *   - special inputs (NaN, delta < 0, infinities, the point (0, 0)) are
 *     handled first, as documented in ceql.h;
 *   - s = max(|u|, delta).  When s lies in a "safe range" in which every
 *     intermediate of the function (q = u^2 + delta^2, q^2 or q^3) is a
 *     normal number, the formula is evaluated directly.  Otherwise u and
 *     delta are scaled by 2^-e (frexp exponent of s, an exact operation up
 *     to the loss of bits that are negligible against s), the formula is
 *     evaluated on the scaled values (max in [0.5, 1)), and the result is
 *     scaled back by the matching power of two with ldexp (k = 1, 2, 3 for
 *     functions homogeneous of degree -1, -2, -3);  phi_log adds e*ln2.
 *   - the numerators u*delta (d/ddelta phi_inv) and u*(u^2 - 3 delta^2)
 *     (d2/du2 phi_inv) underflow when u or delta is tiny although the
 *     quotient may be representable; when such a product falls below a
 *     threshold it is recomputed from the frexp significands and the
 *     exponents are carried into the final ldexp.
 *   - delta^2 - u^2 is formed as (delta - u)(delta + u) (no cancellation of
 *     two rounded squares near |u| = delta).
 *   - phi_log near the unit circle (q in [0.5, 2]) uses log1p(q - 1) with
 *     q - 1 = (u^2 - c1) + (delta^2 - c2) + l_u + l_d assembled from the
 *     exact products (fma gives the low parts l), the low parts added one
 *     at a time (TwoSum error terms kept as a safeguard), so it keeps its
 *     relative accuracy where log q is small (log_near1_*).
 *   - d2/du2 phi_inv in float forms u^2 - 3 delta^2 in double, where it is
 *     exact whenever the exponents of u and delta differ by at most one
 *     (this includes the cancellation band |u| ~ sqrt(3) delta), so its
 *     sign is right.  The double version rounds it (see ceql.h).
 * Only the C standard library and libm are used.
 *
 * FP contraction is pinned off for this file with a pragma: the
 * error-free transformations (h = x * x, l = fma(x, x, -h); TwoSum) and
 * the documented order of the dot product and of q = u^2 + delta^2 need
 * every product and sum rounded exactly as written, and gcc in its GNU
 * modes would otherwise fuse "x * x - c" on FMA targets.  gcc honours the
 * pragma under any -ffp-contract option, and clang honours it under its
 * default (-ffp-contract=on) and under -ffp-contract=fast-honor-pragmas;
 * clang -ffp-contract=fast (also implied by -ffast-math) ignores it and
 * fuses on FMA targets, so do not build this file that way (there is no
 * macro to detect it; test_ceql checks a fused dot product and fails).
 * The file must not be built with -ffast-math or the single unsafe-math
 * options whose macros the compiler defines (refused below: gcc defines
 * __FINITE_MATH_ONLY__ = 1, __NO_SIGNED_ZEROS__ and __ASSOCIATIVE_MATH__
 * for -ffinite-math-only, -fno-signed-zeros and -fassociative-math, and
 * -funsafe-math-optimizations implies the last two; clang defines only
 * __FINITE_MATH_ONLY__, so there the other options are caught by
 * test_ceql alone), or with x87 excess precision (FLT_EVAL_METHOD must be
 * 0, as on x86-64 SSE and AArch64).
 */
#if defined(__FAST_MATH__)
#error "ceql.c needs IEEE arithmetic: do not build it with -ffast-math"
#endif
#if (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) || defined(__NO_SIGNED_ZEROS__) || \
    defined(__ASSOCIATIVE_MATH__)
#error "ceql.c needs IEEE arithmetic: do not build it with -ffinite-math-only, -fno-signed-zeros, -fassociative-math or -funsafe-math-optimizations"
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <math.h>
#include <stddef.h>

#include "ceql.h"

int ceql_api_version(void)
{
    return CEQL_API_VERSION;
}

/* input classes */
enum { C_REG = 0, C_NAN, C_BADD, C_INF, C_ZERO };

/* ================================================================== */
/* double                                                              */
/* ================================================================== */

/* safe ranges of s = max(|u|, delta) for the direct formulas */
#define D_V_LO 0x1p-450 /* values, d/ddelta phi_log: q in [2^-900, 2^901] */
#define D_V_HI 0x1p+450
#define D_1_LO 0x1p-250 /* first derivatives: q^2 in [2^-1000, 2^1002]    */
#define D_1_HI 0x1p+250
#define D_2_LO 0x1p-160 /* second derivatives: q^3 in [2^-960, 2^963]     */
#define D_2_HI 0x1p+160
/* below this a product of two factors may have lost bits to underflow
 * (the numerators u*delta and u*(u^2 - 3 delta^2)) */
#define D_P_MIN 0x1p-960

/* ln 2 split so that e * LN2_HI is exact for |e| < 2^11 (fdlibm values) */
static const double D_LN2_HI = 6.93147180369123816490e-01;
static const double D_LN2_LO = 1.90821492927058770002e-10;

static int cls_f64(double u, double d)
{
    if (isnan(u) || isnan(d))
        return C_NAN;
    if (d < 0)
        return C_BADD;
    if (isinf(u) || isinf(d))
        return C_INF;
    if (u == 0 && d == 0)
        return C_ZERO;
    return C_REG;
}

/* NaN result for class C_NAN / C_BADD (propagates a NaN input) */
static double nan_f64(double u, double d)
{
    if (isnan(u) || isnan(d))
        return u + d;
    return (double)NAN;
}

/* scale (u, d) into us, ds; returns the exponent e (0 = not scaled) */
static int scale_f64(double u, double d, double lo, double hi, double *us,
                     double *ds)
{
    double s;
    int e = 0;

    /* delta = -0.0 counts as +0.0 (ceql.h): d + 0 is +0 for either zero
     * and d otherwise, so no result carries the sign of a zero delta */
    d = d + 0.0;
    s = fabs(u) > d ? fabs(u) : d;

    if (s >= lo && s <= hi) {
        *us = u;
        *ds = d;
        return 0;
    }
    (void)frexp(s, &e);
    *us = ldexp(u, -e);
    *ds = ldexp(d, -e);
    return e;
}

double ceql_inv_f64(double u, double delta)
{
    double us, ds, r;
    int e;

    switch (cls_f64(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f64(u, delta);
    case C_INF: return copysign(0.0, u);
    case C_ZERO: return u; /* signed zero */
    default: break;
    }
    e = scale_f64(u, delta, D_V_LO, D_V_HI, &us, &ds);
    r = us / (us * us + ds * ds);
    return e ? ldexp(r, -e) : r;
}

double ceql_inv_du_f64(double u, double delta)
{
    double us, ds, q, r;
    int e;

    switch (cls_f64(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f64(u, delta);
    case C_INF: return 0.0;
    case C_ZERO: return (double)INFINITY;
    default: break;
    }
    e = scale_f64(u, delta, D_1_LO, D_1_HI, &us, &ds);
    q = us * us + ds * ds;
    r = ((ds - us) * (ds + us)) / (q * q);
    return e ? ldexp(r, -2 * e) : r;
}

double ceql_inv_dd_f64(double u, double delta)
{
    double us, ds, q, r, p;
    int e, eu, ed, ex = 0;

    switch (cls_f64(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f64(u, delta);
    case C_INF: return 0.0;
    case C_ZERO: return 0.0;
    default: break;
    }
    e = scale_f64(u, delta, D_1_LO, D_1_HI, &us, &ds);
    q = us * us + ds * ds;
    p = -2.0 * us * ds;
    if (fabs(p) < D_P_MIN && us != 0 && ds != 0) {
        /* u*delta would lose bits to underflow: multiply the significands
         * and carry the exponents into the final scaling */
        double mu = frexp(us, &eu), md = frexp(ds, &ed);
        p = -2.0 * mu * md;
        ex = eu + ed;
    }
    r = p / (q * q);
    return (e || ex) ? ldexp(r, ex - 2 * e) : r;
}

double ceql_inv_duu_f64(double u, double delta)
{
    double us, ds, q, r, p, t;
    int e, ex = 0;

    switch (cls_f64(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f64(u, delta);
    case C_INF: return 0.0;
    case C_ZERO: return u; /* signed zero */
    default: break;
    }
    e = scale_f64(u, delta, D_2_LO, D_2_HI, &us, &ds);
    q = us * us + ds * ds;
    t = us * us - 3.0 * (ds * ds);
    p = 2.0 * us * t;
    if (fabs(p) < D_P_MIN && us != 0) {
        /* tiny u: keep its significand, carry its exponent */
        p = 2.0 * frexp(us, &ex) * t;
    }
    r = p / (q * q * q);
    return (e || ex) ? ldexp(r, ex - 3 * e) : r;
}

/* TwoSum (Knuth): s + e == a + b exactly, s = fl(a + b); no ordering
 * of |a|, |b| needed. */
static double two_sum_f64(double a, double b, double *e)
{
    double s = a + b, z = s - a;

    *e = (a - (s - z)) + (b - z);
    return s;
}

/* (1/2) log(u^2 + d^2) for q = u^2 + d^2 in [0.5, 2]: log1p of t = q - 1.
 * big >= sm >= 0; h + l = x^2 exactly for both.  The main part a is
 * (h1 - 0.5) + (h2 - 0.5) when h2 >= 0.25 (both subtractions exact), else
 * (h1 - 1) + h2.  Near the circle (|q - 1| small, so h1 >= 0.5 and the two
 * terms of a nearly cancel) a is exact (Sterbenz).  Elsewhere a may round
 * once, and h1 - 1 is inexact when h1 < 0.5, but then |q - 1| >= 1/4 and
 * no cancellation follows.  The low parts are added to a one at a time,
 * ((a + l1) + l2), never rounded together first: a plain a + (l1 + l2)
 * leaves an absolute error of order eps^2, which is large relative to a
 * tiny t.  That order is what the near-circle bound needs; the error of t
 * is then a few units of t's last place.  The steps are TwoSum (Knuth)
 * and their error terms e1, e2 are added back, t = s2 + (e1 + e2), as a
 * safeguard only: where s1 + l2 could cancel, s1 = a + l1 is already
 * exact (a and l1 lie on a common grid there), so the error terms change
 * at most the last bits of t, within the same bound.  The tests cannot
 * tell them from (a + l1) + l2 and do not rely on them. */
static double log_near1_f64(double big, double sm)
{
    double h1 = big * big, l1 = fma(big, big, -h1);
    double h2 = sm * sm, l2 = fma(sm, sm, -h2);
    double a, s1, s2, e1, e2;

    if (h2 >= 0.25)
        a = (h1 - 0.5) + (h2 - 0.5);
    else
        a = (h1 - 1.0) + h2;
    s1 = two_sum_f64(a, l1, &e1);
    s2 = two_sum_f64(s1, l2, &e2);
    return 0.5 * log1p(s2 + (e1 + e2));
}

double ceql_log_f64(double u, double delta)
{
    double us, ds, q, au;
    int e;

    switch (cls_f64(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f64(u, delta);
    case C_INF: return (double)INFINITY;
    case C_ZERO: return -(double)INFINITY;
    default: break;
    }
    au = fabs(u);
    e = scale_f64(au, delta, D_V_LO, D_V_HI, &us, &ds);
    q = us * us + ds * ds;
    if (e == 0) {
        if (q >= 0.5 && q <= 2.0)
            return us >= ds ? log_near1_f64(us, ds) : log_near1_f64(ds, us);
        return 0.5 * log(q);
    }
    /* scaled: q in [0.25, 2), the e*ln2 term dominates */
    return (double)e * D_LN2_HI + ((double)e * D_LN2_LO + 0.5 * log(q));
}

double ceql_log_du_f64(double u, double delta)
{
    return ceql_inv_f64(u, delta);
}

double ceql_log_dd_f64(double u, double delta)
{
    double us, ds, r;
    int e;

    switch (cls_f64(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f64(u, delta);
    case C_INF: return 0.0;
    case C_ZERO: return (double)INFINITY;
    default: break;
    }
    e = scale_f64(u, delta, D_V_LO, D_V_HI, &us, &ds);
    r = ds / (us * us + ds * ds);
    return e ? ldexp(r, -e) : r;
}

double ceql_log_duu_f64(double u, double delta)
{
    return ceql_inv_du_f64(u, delta);
}

double ceql_phi_f64(int kind, double u, double delta)
{
    switch (kind) {
    case CEQL_INV: return ceql_inv_f64(u, delta);
    case CEQL_LOG: return ceql_log_f64(u, delta);
    default: return (double)NAN;
    }
}

double ceql_phi_du_f64(int kind, double u, double delta)
{
    switch (kind) {
    case CEQL_INV: return ceql_inv_du_f64(u, delta);
    case CEQL_LOG: return ceql_log_du_f64(u, delta);
    default: return (double)NAN;
    }
}

double ceql_phi_dd_f64(int kind, double u, double delta)
{
    switch (kind) {
    case CEQL_INV: return ceql_inv_dd_f64(u, delta);
    case CEQL_LOG: return ceql_log_dd_f64(u, delta);
    default: return (double)NAN;
    }
}

/* ================================================================== */
/* float (same scheme, float arithmetic except u^2 - 3 delta^2)       */
/* ================================================================== */

#define F_V_LO 0x1p-50f /* q in [2^-100, 2^101]   */
#define F_V_HI 0x1p+50f
#define F_1_LO 0x1p-30f /* q^2 in [2^-120, 2^122] */
#define F_1_HI 0x1p+30f
#define F_2_LO 0x1p-20f /* q^3 in [2^-120, 2^123] */
#define F_2_HI 0x1p+20f
#define F_P_MIN 0x1p-110f

/* fdlibm e_logf.c split of ln 2 */
static const float F_LN2_HI = 6.9313812256e-01f;
static const float F_LN2_LO = 9.0580006145e-06f;

static int cls_f32(float u, float d)
{
    if (isnan(u) || isnan(d))
        return C_NAN;
    if (d < 0)
        return C_BADD;
    if (isinf(u) || isinf(d))
        return C_INF;
    if (u == 0 && d == 0)
        return C_ZERO;
    return C_REG;
}

static float nan_f32(float u, float d)
{
    if (isnan(u) || isnan(d))
        return u + d;
    return NAN;
}

static int scale_f32(float u, float d, float lo, float hi, float *us,
                     float *ds)
{
    float s;
    int e = 0;

    /* delta = -0.0 counts as +0.0 (ceql.h): d + 0 is +0 for either zero
     * and d otherwise, so no result carries the sign of a zero delta */
    d = d + 0.0f;
    s = fabsf(u) > d ? fabsf(u) : d;

    if (s >= lo && s <= hi) {
        *us = u;
        *ds = d;
        return 0;
    }
    (void)frexpf(s, &e);
    *us = ldexpf(u, -e);
    *ds = ldexpf(d, -e);
    return e;
}

float ceql_inv_f32(float u, float delta)
{
    float us, ds, r;
    int e;

    switch (cls_f32(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f32(u, delta);
    case C_INF: return copysignf(0.0f, u);
    case C_ZERO: return u;
    default: break;
    }
    e = scale_f32(u, delta, F_V_LO, F_V_HI, &us, &ds);
    r = us / (us * us + ds * ds);
    return e ? ldexpf(r, -e) : r;
}

float ceql_inv_du_f32(float u, float delta)
{
    float us, ds, q, r;
    int e;

    switch (cls_f32(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f32(u, delta);
    case C_INF: return 0.0f;
    case C_ZERO: return INFINITY;
    default: break;
    }
    e = scale_f32(u, delta, F_1_LO, F_1_HI, &us, &ds);
    q = us * us + ds * ds;
    r = ((ds - us) * (ds + us)) / (q * q);
    return e ? ldexpf(r, -2 * e) : r;
}

float ceql_inv_dd_f32(float u, float delta)
{
    float us, ds, q, r, p;
    int e, eu, ed, ex = 0;

    switch (cls_f32(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f32(u, delta);
    case C_INF: return 0.0f;
    case C_ZERO: return 0.0f;
    default: break;
    }
    e = scale_f32(u, delta, F_1_LO, F_1_HI, &us, &ds);
    q = us * us + ds * ds;
    p = -2.0f * us * ds;
    if (fabsf(p) < F_P_MIN && us != 0 && ds != 0) {
        float mu = frexpf(us, &eu), md = frexpf(ds, &ed);
        p = -2.0f * mu * md;
        ex = eu + ed;
    }
    r = p / (q * q);
    return (e || ex) ? ldexpf(r, ex - 2 * e) : r;
}

float ceql_inv_duu_f32(float u, float delta)
{
    float us, ds, q, r, p, t;
    int e, ex = 0;

    switch (cls_f32(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f32(u, delta);
    case C_INF: return 0.0f;
    case C_ZERO: return u;
    default: break;
    }
    e = scale_f32(u, delta, F_2_LO, F_2_HI, &us, &ds);
    q = us * us + ds * ds;
    /* us^2 and 3 ds^2 are exact in double (48 and 50 bits); their
     * difference is exact when the exponents of us and ds differ by at
     * most one, which covers the cancellation band, else rounded once.
     * One more rounding to float: the sign of u^2 - 3 delta^2 is right. */
    t = (float)((double)us * us - 3.0 * ((double)ds * ds));
    p = 2.0f * us * t;
    if (fabsf(p) < F_P_MIN && us != 0)
        p = 2.0f * frexpf(us, &ex) * t;
    r = p / (q * q * q);
    return (e || ex) ? ldexpf(r, ex - 3 * e) : r;
}

static float two_sum_f32(float a, float b, float *e)
{
    float s = a + b, z = s - a;

    *e = (a - (s - z)) + (b - z);
    return s;
}

/* as log_near1_f64 */
static float log_near1_f32(float big, float sm)
{
    float h1 = big * big, l1 = fmaf(big, big, -h1);
    float h2 = sm * sm, l2 = fmaf(sm, sm, -h2);
    float a, s1, s2, e1, e2;

    if (h2 >= 0.25f)
        a = (h1 - 0.5f) + (h2 - 0.5f);
    else
        a = (h1 - 1.0f) + h2;
    s1 = two_sum_f32(a, l1, &e1);
    s2 = two_sum_f32(s1, l2, &e2);
    return 0.5f * log1pf(s2 + (e1 + e2));
}

float ceql_log_f32(float u, float delta)
{
    float us, ds, q, au;
    int e;

    switch (cls_f32(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f32(u, delta);
    case C_INF: return INFINITY;
    case C_ZERO: return -INFINITY;
    default: break;
    }
    au = fabsf(u);
    e = scale_f32(au, delta, F_V_LO, F_V_HI, &us, &ds);
    q = us * us + ds * ds;
    if (e == 0) {
        if (q >= 0.5f && q <= 2.0f)
            return us >= ds ? log_near1_f32(us, ds) : log_near1_f32(ds, us);
        return 0.5f * logf(q);
    }
    return (float)e * F_LN2_HI + ((float)e * F_LN2_LO + 0.5f * logf(q));
}

float ceql_log_du_f32(float u, float delta)
{
    return ceql_inv_f32(u, delta);
}

float ceql_log_dd_f32(float u, float delta)
{
    float us, ds, r;
    int e;

    switch (cls_f32(u, delta)) {
    case C_NAN:
    case C_BADD: return nan_f32(u, delta);
    case C_INF: return 0.0f;
    case C_ZERO: return INFINITY;
    default: break;
    }
    e = scale_f32(u, delta, F_V_LO, F_V_HI, &us, &ds);
    r = ds / (us * us + ds * ds);
    return e ? ldexpf(r, -e) : r;
}

float ceql_log_duu_f32(float u, float delta)
{
    return ceql_inv_du_f32(u, delta);
}

float ceql_phi_f32(int kind, float u, float delta)
{
    switch (kind) {
    case CEQL_INV: return ceql_inv_f32(u, delta);
    case CEQL_LOG: return ceql_log_f32(u, delta);
    default: return NAN;
    }
}

float ceql_phi_du_f32(int kind, float u, float delta)
{
    switch (kind) {
    case CEQL_INV: return ceql_inv_du_f32(u, delta);
    case CEQL_LOG: return ceql_log_du_f32(u, delta);
    default: return NAN;
    }
}

float ceql_phi_dd_f32(int kind, float u, float delta)
{
    switch (kind) {
    case CEQL_INV: return ceql_inv_dd_f32(u, delta);
    case CEQL_LOG: return ceql_log_dd_f32(u, delta);
    default: return NAN;
    }
}

/* ================================================================== */
/* neuron forms                                                        */
/* ================================================================== */

static double dot_f64(size_t n, const double *w, const double *x, double b)
{
    double s = 0.0;
    size_t j;

    for (j = 0; j < n; j++)
        s += w[j] * x[j];
    return s + b;
}

static float dot_f32(size_t n, const float *w, const float *x, float b)
{
    float s = 0.0f;
    size_t j;

    for (j = 0; j < n; j++)
        s += w[j] * x[j];
    return s + b;
}

double ceql_neuron_f64(int kind, size_t n, const double *w, const double *x,
                       double b, double delta)
{
    return ceql_phi_f64(kind, dot_f64(n, w, x, b), delta);
}

void ceql_neuron_bwd_f64(int kind, size_t n, const double *w, const double *x,
                         double b, double delta, double gy,
                         double *dw, double *dx, double *db, double *ddelta)
{
    double u = dot_f64(n, w, x, b);
    double c = gy * ceql_phi_du_f64(kind, u, delta);
    size_t j;

    if (dw)
        for (j = 0; j < n; j++)
            dw[j] += c * x[j];
    if (dx)
        for (j = 0; j < n; j++)
            dx[j] += c * w[j];
    if (db)
        *db += c;
    if (ddelta)
        *ddelta += gy * ceql_phi_dd_f64(kind, u, delta);
}

void ceql_neuron_batch_f64(int kind, size_t N, size_t n, const double *w,
                           const double *X, double b, double delta, double *Y)
{
    size_t r;

    for (r = 0; r < N; r++)
        Y[r] = ceql_neuron_f64(kind, n, w, n ? X + r * n : X, b, delta);
}

void ceql_neuron_batch_bwd_f64(int kind, size_t N, size_t n, const double *w,
                               const double *X, double b, double delta,
                               const double *GY, double *dw, double *dX,
                               double *db, double *ddelta)
{
    size_t r;

    for (r = 0; r < N; r++)
        ceql_neuron_bwd_f64(kind, n, w, n ? X + r * n : X, b, delta, GY[r],
                            dw, (dX && n) ? dX + r * n : dX, db, ddelta);
}

float ceql_neuron_f32(int kind, size_t n, const float *w, const float *x,
                      float b, float delta)
{
    return ceql_phi_f32(kind, dot_f32(n, w, x, b), delta);
}

void ceql_neuron_bwd_f32(int kind, size_t n, const float *w, const float *x,
                         float b, float delta, float gy,
                         float *dw, float *dx, float *db, float *ddelta)
{
    float u = dot_f32(n, w, x, b);
    float c = gy * ceql_phi_du_f32(kind, u, delta);
    size_t j;

    if (dw)
        for (j = 0; j < n; j++)
            dw[j] += c * x[j];
    if (dx)
        for (j = 0; j < n; j++)
            dx[j] += c * w[j];
    if (db)
        *db += c;
    if (ddelta)
        *ddelta += gy * ceql_phi_dd_f32(kind, u, delta);
}

void ceql_neuron_batch_f32(int kind, size_t N, size_t n, const float *w,
                           const float *X, float b, float delta, float *Y)
{
    size_t r;

    for (r = 0; r < N; r++)
        Y[r] = ceql_neuron_f32(kind, n, w, n ? X + r * n : X, b, delta);
}

void ceql_neuron_batch_bwd_f32(int kind, size_t N, size_t n, const float *w,
                               const float *X, float b, float delta,
                               const float *GY, float *dw, float *dX,
                               float *db, float *ddelta)
{
    size_t r;

    for (r = 0; r < N; r++)
        ceql_neuron_bwd_f32(kind, n, w, n ? X + r * n : X, b, delta, GY[r],
                            dw, (dX && n) ? dX + r * n : dX, db, ddelta);
}
