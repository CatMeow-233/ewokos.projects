/*
 * ceql.h - EXPERIMENTAL equation-learner basis functions regularised through
 * the complex plane ("CEQL" basis).  Not part of the stable API; may change
 * or disappear between commits.
 *
 * With u = w.x + b (a real pre-activation) and a regularisation delta >= 0,
 * the two basis functions are the real part of 1/z and log|z| at the point
 * z = u + i*delta of the upper half plane:
 *
 *   phi_inv(u; delta) = Re( 1 / (u + i*delta) ) = u / (u^2 + delta^2)
 *   phi_log(u; delta) = log | u + i*delta |    = (1/2) * log(u^2 + delta^2)
 *
 * For delta > 0 both are smooth (real-analytic) in (u, delta) everywhere;
 * as delta -> 0 they tend to 1/u and log|u| for every u != 0.  Only the
 * basis is provided here: scalar values, exact partial derivatives and the
 * neuron forms with their backward pass.  The library uses only the C
 * standard library and libm.
 *
 * ---------------------------------------------------------------------------
 * Derivatives (q = u^2 + delta^2; all exact, derived by hand)
 *
 *   phi_inv  = u / q
 *   d/du     phi_inv = (delta^2 - u^2) / q^2 = (delta - u)(delta + u) / q^2
 *   d/ddelta phi_inv = -2 u delta / q^2
 *   d2/du2   phi_inv = 2 u (u^2 - 3 delta^2) / q^3
 *
 *   phi_log  = (1/2) log q
 *   d/du     phi_log = u / q          = phi_inv            (identity)
 *   d/ddelta phi_log = delta / q
 *   d2/du2   phi_log = (delta^2 - u^2) / q^2 = d/du phi_inv (identity)
 *
 * Both are harmonic in (u, delta) (real parts of the analytic functions 1/z
 * and log z); 1/z also gives the Cauchy-Riemann relation
 *   d/du phi_inv = -d/ddelta (delta / q) = -d/ddelta (d/ddelta phi_log).
 *
 * ---------------------------------------------------------------------------
 * Documented properties (checked by tests/test_ceql.c)
 *
 *   symmetry   phi_inv(-u) = -phi_inv(u) (odd), phi_log(-u) = phi_log(u)
 *              (even); these hold bit for bit, signed zero included.
 *              d/du phi_inv and d/ddelta phi_log are even in u,
 *              d/ddelta phi_inv and d2/du2 phi_inv are odd in u.
 *   bounds     for delta > 0:  |phi_inv| <= 1 / (2 delta), with equality
 *              exactly at |u| = delta (since u^2 + delta^2 >= 2 |u| delta);
 *              phi_log >= log(delta), with equality at u = 0.
 *   limits     with r = delta / u (u != 0):
 *                phi_inv - 1/u      = -(1/u) * r^2 / (1 + r^2),
 *                                     so |phi_inv - 1/u| <= r^2 / |u|;
 *                phi_log - log|u|   = (1/2) log(1 + r^2),
 *                                     so 0 <= phi_log - log|u| <= r^2 / 2.
 *              Both errors are O((delta/u)^2) as delta -> 0.
 *
 * ---------------------------------------------------------------------------
 * Domain contract (every scalar function, f64 and f32)
 *
 *   - delta >= 0 is the domain.  delta = -0.0 counts as +0.0: every
 *     result is the same, bit for bit (also the sign of a zero result), as
 *     for delta = +0.0.  delta < 0 returns NaN (the functions are even in
 *     delta, but a negative delta is treated as a caller error, not
 *     silently folded).
 *   - Any NaN input returns NaN.
 *   - (u, delta) = (0, 0) is the only singular point.  There every function
 *     returns its limit along the line u = 0, delta -> 0+ (the values of the
 *     line u = 0 continued to delta = 0):
 *       phi_inv = 0 (with the sign of u, so the oddness holds for -0.0),
 *       d/du phi_inv = +inf, d/ddelta phi_inv = 0, d2/du2 phi_inv = 0 (sign
 *       of u), phi_log = -inf (also the true two-dimensional limit),
 *       d/du phi_log = 0 (sign of u), d/ddelta phi_log = +inf,
 *       d2/du2 phi_log = +inf.
 *   - delta = 0 with u != 0 is regular: phi_inv = 1/u, phi_log = log|u|,
 *     d/du phi_inv = -1/u^2, d/ddelta phi_inv = -0 or 0, d/ddelta phi_log = 0.
 *   - Infinite u or delta (and no NaN): the limits, i.e. phi_inv = +-0 (sign
 *     of u), phi_log = +inf, every derivative 0.
 *   - No spurious overflow or underflow: u^2 + delta^2 and its powers are
 *     never formed outside a safe range (inputs are scaled by an exact power
 *     of two first), and the numerators u*delta and u*(u^2 - 3 delta^2) are
 *     recomputed from frexp significands when they would underflow, so a
 *     result is finite and accurate whenever its mathematical value is
 *     representable; it overflows to +-inf or underflows to (a possibly
 *     subnormal) zero only when the true value does.  The sign of such an
 *     infinity is the true sign, except for ceql_inv_duu_f64 inside the
 *     cancellation band (see "Accuracy").
 *
 * Accuracy: tolerances that tests/test_ceql.c enforces (eps = DBL_EPSILON
 * for _f64, FLT_EPSILON for _f32).  _f64 is checked against a long double
 * reference (x86 80-bit or IEEE quad; skipped where long double is not
 * wider than double) for |u|, delta in [1e-300, 1e300] and on a grid of
 * extreme magnitudes down to the smallest subnormal; _f32 is checked against
 * the _f64 functions for |u|, delta in [1e-37, 1e37] and on a grid from
 * 1e-45 to FLT_MAX.
 *   phi_inv, d/ddelta phi_log           relative error <= 3 eps
 *   d/du phi_inv, d/ddelta phi_inv      relative error <= 6 eps
 *   phi_log                             error <= 3 eps * max(1, |phi_log|);
 *                                       relative error <= 3 eps near the
 *                                       unit circle u^2 + delta^2 = 1
 *                                       (q - 1 is formed from exact products,
 *                                       the low parts added one at a time;
 *                                       TwoSum error terms kept as a
 *                                       safeguard; checked with full-width
 *                                       significands)
 *   d2/du2 phi_inv                      error <= 8 eps * 2|u|(u^2 + 3 delta^2)/q^3
 *                                       (the factor u^2 - 3 delta^2 cancels
 *                                       near |u| = sqrt(3) delta).  _f32
 *                                       forms that factor in double:
 *                                       exactly where the exponents of u
 *                                       and delta differ by at most one
 *                                       (this includes the cancellation
 *                                       band), elsewhere rounded once,
 *                                       which cannot change its sign; so
 *                                       its sign is always right.  _f64
 *                                       rounds it, so where it is
 *                                       below about eps (u^2 + 3 delta^2) the
 *                                       sign may be wrong: still within the
 *                                       bound, but an overflowing result may
 *                                       then be an infinity of the wrong sign
 * A result that is subnormal or zero may in addition be off by two units of
 * the smallest subnormal (gradual underflow, one extra rounding in ldexp).
 *
 * ---------------------------------------------------------------------------
 * Neuron forms
 *
 *   y = phi_kind( w . x + b ; delta ),   kind = CEQL_INV or CEQL_LOG
 *
 *   w[n], x[n] are vectors of n inputs; the dot product is accumulated in
 *   the precision of the function (double for _f64, float for _f32) in
 *   index order 0..n-1, then b is added.  n = 0 gives u = b.  w and x may
 *   be NULL only when n = 0.
 *
 *   Backward: given gy = dL/dy, with phi_u = d phi/du and phi_d = d phi/ddelta
 *   at (u, delta), ADDS (accumulates, never overwrites):
 *     dw[j]   += gy * phi_u * x[j]      j = 0..n-1
 *     dx[j]   += gy * phi_u * w[j]      j = 0..n-1
 *     *db     += gy * phi_u
 *     *ddelta += gy * phi_d
 *   Each of dw, dx, db, ddelta may be NULL (that gradient is not wanted).
 *   At the singular point u = 0, delta = 0, phi_u (CEQL_INV) or phi_d
 *   (CEQL_LOG) is +inf (see the domain contract), so gy = 0 there gives
 *   NaN (IEEE 0 * inf) in the gradients that use it, and a batch sum with
 *   such a row is NaN: leave a masked row out of the batch rather than
 *   passing gy = 0 for it.
 *   Aliasing: the output arrays and scalars must not overlap each other or
 *   w and x; w and x may be the same array.
 *
 *   Batch versions over N rows: X[N*n] row-major (row r is X + r*n),
 *   Y[N], GY[N].  Forward writes Y[r] for every row (Y must not overlap X
 *   or w).  Backward accumulates dw, db and ddelta over all rows (sums) and
 *   dX[N*n] row by row (dX may be NULL); outputs must not overlap any input
 *   or each other.
 *
 *   An invalid kind returns NaN from the forward functions and makes the
 *   backward functions add NaN to every requested gradient.
 */
#ifndef CEQL_H
#define CEQL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CEQL_API_VERSION 1
int ceql_api_version(void);

/* basis kinds */
#define CEQL_INV 0 /* phi_inv(u; delta) = u / (u^2 + delta^2)   */
#define CEQL_LOG 1 /* phi_log(u; delta) = (1/2) log(u^2 + delta^2) */

/* ---------------- scalar functions, double ---------------- */
double ceql_inv_f64(double u, double delta);      /* phi_inv              */
double ceql_inv_du_f64(double u, double delta);   /* d/du phi_inv         */
double ceql_inv_dd_f64(double u, double delta);   /* d/ddelta phi_inv     */
double ceql_inv_duu_f64(double u, double delta);  /* d2/du2 phi_inv       */
double ceql_log_f64(double u, double delta);      /* phi_log              */
double ceql_log_du_f64(double u, double delta);   /* = ceql_inv_f64       */
double ceql_log_dd_f64(double u, double delta);   /* d/ddelta phi_log     */
double ceql_log_duu_f64(double u, double delta);  /* = ceql_inv_du_f64    */

/* kind-generic forms (NaN for an invalid kind) */
double ceql_phi_f64(int kind, double u, double delta);
double ceql_phi_du_f64(int kind, double u, double delta);
double ceql_phi_dd_f64(int kind, double u, double delta);

/* ---------------- scalar functions, float ---------------- */
float ceql_inv_f32(float u, float delta);
float ceql_inv_du_f32(float u, float delta);
float ceql_inv_dd_f32(float u, float delta);
float ceql_inv_duu_f32(float u, float delta);
float ceql_log_f32(float u, float delta);
float ceql_log_du_f32(float u, float delta);
float ceql_log_dd_f32(float u, float delta);
float ceql_log_duu_f32(float u, float delta);

float ceql_phi_f32(int kind, float u, float delta);
float ceql_phi_du_f32(int kind, float u, float delta);
float ceql_phi_dd_f32(int kind, float u, float delta);

/* ---------------- neuron forms, double ---------------- */
double ceql_neuron_f64(int kind, size_t n, const double *w, const double *x,
                       double b, double delta);
void ceql_neuron_bwd_f64(int kind, size_t n, const double *w, const double *x,
                         double b, double delta, double gy,
                         double *dw, double *dx, double *db, double *ddelta);
void ceql_neuron_batch_f64(int kind, size_t N, size_t n, const double *w,
                           const double *X, double b, double delta, double *Y);
void ceql_neuron_batch_bwd_f64(int kind, size_t N, size_t n, const double *w,
                               const double *X, double b, double delta,
                               const double *GY, double *dw, double *dX,
                               double *db, double *ddelta);

/* ---------------- neuron forms, float ---------------- */
float ceql_neuron_f32(int kind, size_t n, const float *w, const float *x,
                      float b, float delta);
void ceql_neuron_bwd_f32(int kind, size_t n, const float *w, const float *x,
                         float b, float delta, float gy,
                         float *dw, float *dx, float *db, float *ddelta);
void ceql_neuron_batch_f32(int kind, size_t N, size_t n, const float *w,
                           const float *X, float b, float delta, float *Y);
void ceql_neuron_batch_bwd_f32(int kind, size_t N, size_t n, const float *w,
                               const float *X, float b, float delta,
                               const float *GY, float *dw, float *dX,
                               float *db, float *ddelta);

#ifdef __cplusplus
}
#endif

#endif /* CEQL_H */
