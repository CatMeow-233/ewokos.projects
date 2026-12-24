/*
 * llmx_host.h - private host-side helpers shared by the "speed" sources
 * (llmx_ref.c, llmx_dev.c).  NOT an API: static inline functions only.
 *
 * The double-precision reference (llmx_ref.c) and the f32 device path
 * (llmx_dev.c) must use ONE implementation of every per-row formula that
 * runs on the host, so that "device == reference" tests compare kernels and
 * not two hand-written copies of the same algebra.  Everything here is pure
 * C99 + libm and assumes IEEE-754 semantics for infinities (exp(-inf) == 0,
 * comparisons with -INFINITY), hence the fast-math guard below.
 */
#ifndef LLMX_HOST_H
#define LLMX_HOST_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <llmx_speed.h>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "llmx speed code relies on IEEE infinities: do not build it with -ffast-math / -ffinite-math-only"
#endif

/* ------------------------------------------------------------------ */
/* Online log-sum-exp                                                  */
/* ------------------------------------------------------------------ */

/*
 * State per row: (m, s) meaning LSE = m + log(s).
 * Initial state: m = -INFINITY, s = 0 (llmx_lse_init).
 * Update with a chunk z[0..c):
 *     cm = max_i z[i]; if cm == -inf (empty chunk or all -inf): unchanged
 *     mn = max(m, cm)
 *     loc = sum_i exp(z[i] - mn)          (local accumulator)
 *     s = s * exp(m - mn) + loc;  m = mn  (exp(-inf) == 0 on the first chunk)
 * The guard on cm avoids exp(-inf - -inf) = NaN for fully masked chunks.
 * The x_lse_acc kernel implements the same rule in f32.
 */
static inline void llmx_lse_init(double *m, double *s)
{
    *m = -INFINITY;
    *s = 0.0;
}

static inline void llmx_lse_update(double *m, double *s, const double *z, size_t c)
{
    double cm = -INFINITY, mn, loc = 0.0;
    size_t i;

    for (i = 0; i < c; i++)
        if (z[i] > cm)
            cm = z[i];
    if (cm == -INFINITY)
        return;
    mn = *m > cm ? *m : cm;
    for (i = 0; i < c; i++)
        loc += exp(z[i] - mn);
    *s = *s * exp(*m - mn) + loc;
    *m = mn;
}

/* Final value of an online LSE state; -INFINITY when no finite term was
 * seen.  Used by the device path on the (mx, s) pair read back from the
 * x_lse_acc buffers (converted to double first). */
static inline double llmx_lse_final(double m, double s)
{
    return s > 0.0 ? m + log(s) : -INFINITY;
}

/* log(1 - exp(a)) for a < 0, accurate over the whole range (uses expm1
 * near 0 and log1p far from 0).  Returns -INFINITY for a == 0. */
static inline double llmx_log1mexp(double a)
{
    return a > -0.6931471805599453 ? log(-expm1(a)) : log1p(-exp(a));
}

/* ------------------------------------------------------------------ */
/* Chunked cross-entropy: per-row host step after pass 1               */
/* ------------------------------------------------------------------ */

/*
 * lse: student LSE of the row (llmx_lse_final), zy: logit of the target
 * (gathered in pass 1; the device pre-fills it with a NaN sentinel), N: rows.
 * Output: loss_n = (lse - zy) / N.  Pass 2 then uses softmax_scale with
 * (lse, coef = 1/N) and scatter_ADD of -1/N at the target.
 * Returns -1 when lse or zy is not finite (missed gather / overflow).
 */
static inline int llmx_ce_row_host(double lse, double zy, size_t N, double *loss_n)
{
    if (!isfinite(lse) || !isfinite(zy) || N == 0)
        return -1;
    *loss_n = (lse - zy) / (double)N;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Top-K + tail-bucket KL                                              */
/* ------------------------------------------------------------------ */

/*
 * Validate a teacher payload for N rows over a vocabulary of V:
 *   1 <= K <= V, V <= INT_MAX, ids/logit/logZ non-NULL,
 *   every id in [0, V) and distinct within its row,
 *   teacher logits not NaN and not +inf (-inf = zero probability allowed),
 *   logZ finite, log_ptail (if given) not NaN and not +inf,
 *   and the buckets of every row form a distribution within
 *   LLMX_TEACHER_TOL (the rules documented at llmx_topk in llmx_speed.h;
 *   computed in double, -inf entries count as 0), including: with K == V a
 *   given log_ptail has exp(log_ptail) <= LLMX_TEACHER_TOL (there is no
 *   tail; llmx_kl_row_host then drops it), and with K == V and no
 *   log_ptail the K buckets alone sum to 1 within LLMX_TEACHER_TOL.
 * Returns 0 or -1 (also on allocation failure).  msg (optional, cap bytes)
 * receives a one-line zh-TW reason naming the row; "" on success.
 */
static inline int llmx_topk_validate(const llmx_topk *t, size_t N, size_t V,
                                     char *msg, size_t cap)
{
    size_t n, i, K;
    size_t *stamp;

#define LLMX_TV_FAIL(...)                                                   \
    do {                                                                    \
        if (msg && cap)                                                     \
            snprintf(msg, cap, __VA_ARGS__);                                \
        goto bad;                                                           \
    } while (0)
    if (msg && cap)
        msg[0] = '\0';
    stamp = NULL;
    if (!t || N == 0 || V == 0 || V > (size_t)INT32_MAX)
        LLMX_TV_FAIL("老師資料是空指標，或 N、V 不合法（N=%zu V=%zu）", N, V);
    K = t->K;
    if (K == 0 || K > V || !t->ids || !t->logit || !t->logZ)
        LLMX_TV_FAIL("K 需在 [1, V]（K=%zu V=%zu），ids、logit、logZ 不可為空指標", K, V);
    if (N > SIZE_MAX / K)
        LLMX_TV_FAIL("N x K 溢位（N=%zu K=%zu）", N, K);
    stamp = (size_t *)calloc(V, sizeof(*stamp));
    if (!stamp)
        LLMX_TV_FAIL("主機記憶體不足");
    for (n = 0; n < N; n++) {
        double logZ = t->logZ[n], sum = 0.0;
        if (!isfinite(logZ))
            LLMX_TV_FAIL("第 %zu 列的 logZ 不是有限值（%g）", n, logZ);
        if (t->log_ptail && (isnan(t->log_ptail[n]) || t->log_ptail[n] == INFINITY))
            LLMX_TV_FAIL("第 %zu 列的 log_ptail 是 NaN 或 +inf", n);
        for (i = 0; i < K; i++) {
            int id = t->ids[n * K + i];
            double zt = t->logit[n * K + i], lp;
            if (id < 0 || (size_t)id >= V)
                LLMX_TV_FAIL("第 %zu 列的 id %d 超出範圍 [0, %zu)", n, id, V);
            if (stamp[id] == n + 1)
                LLMX_TV_FAIL("第 %zu 列的 id %d 重複", n, id);
            stamp[id] = n + 1;
            if (isnan(zt) || zt == INFINITY)
                LLMX_TV_FAIL("第 %zu 列 id %d 的老師 logit 是 NaN 或 +inf", n, id);
            lp = zt - logZ;             /* -inf for zt == -inf: probability 0 */
            if (lp > LLMX_TEACHER_TOL)
                LLMX_TV_FAIL("第 %zu 列 id %d 的老師 logit - logZ = %g > %g（機率大於 1）",
                             n, id, lp, LLMX_TEACHER_TOL);
            sum += exp(lp);
        }
        if (t->log_ptail) {
            double lpt = t->log_ptail[n];
            if (lpt > LLMX_TEACHER_TOL)
                LLMX_TV_FAIL("第 %zu 列的 log_ptail = %g > %g（tail 機率大於 1）",
                             n, lpt, LLMX_TEACHER_TOL);
            if (K == V && exp(lpt) > LLMX_TEACHER_TOL)
                LLMX_TV_FAIL("第 %zu 列 K == V（沒有 tail），但 tail 機率 exp(log_ptail) = %.6g > %g",
                             n, exp(lpt), LLMX_TEACHER_TOL);
            if (fabs(sum + exp(lpt) - 1.0) > LLMX_TEACHER_TOL)
                LLMX_TV_FAIL("第 %zu 列的老師機率總和不是 1（K 個 id %.6g + tail %.6g = %.6g，"
                             "容許誤差 %g）", n, sum, exp(lpt), sum + exp(lpt), LLMX_TEACHER_TOL);
        } else if (sum > 1.0 + LLMX_TEACHER_TOL) {
            LLMX_TV_FAIL("第 %zu 列 K 個 id 的老師機率總和 %.6g 大於 1（容許誤差 %g）",
                         n, sum, LLMX_TEACHER_TOL);
        } else if (K == V && fabs(sum - 1.0) > LLMX_TEACHER_TOL) {
            /* K == V without log_ptail: there is no tail to take the
             * missing mass, so the buckets themselves must add up to 1
             * (the same rule a given log_ptail = -inf gets above). */
            LLMX_TV_FAIL("第 %zu 列 K == V（沒有 tail）且沒有 log_ptail，但 K 個 id 的老師機率總和是 %.6g，"
                         "不是 1（容許誤差 %g）", n, sum, LLMX_TEACHER_TOL);
        }
    }
#undef LLMX_TV_FAIL
    free(stamp);
    return 0;
bad:
    free(stamp);
    return -1;
}

/*
 * Per-row host step of the top-K + tail-bucket KL, between pass 1 and
 * pass 2.  All arithmetic in double.
 *
 * Inputs
 *   lse       student LSE over the full row
 *   lse_tail  student LSE over the ids NOT in S (masked online LSE);
 *             -INFINITY iff the tail is empty (K == V; student logits are
 *             finite, so a non-empty tail always has positive mass)
 *   zS[K]     student logits at the teacher ids (gathered in pass 1)
 *   t, n      teacher payload and row index (validated by
 *             llmx_topk_validate): zT = t->logit + n*K, logZ = t->logZ[n],
 *             log p_T(tail) = t->log_ptail[n] or derived (see below)
 *   N         number of rows (loss and gradients are means over N)
 *
 * Definitions
 *   log p_T(i) = zT_i - logZ,  log p_S(i) = zS_i - lse     (log domain, no
 *   exp/log round trip),   log q_tail = lse_tail - lse   (never 1 - sum p_S).
 *   p_T(tail): an empty tail (lse_tail == -inf, K == V) has p_T(tail) = 0
 *   by definition, also when log_ptail is given: the tail term is dropped
 *   (llmx_topk_validate has bounded its mass by LLMX_TEACHER_TOL; this keeps
 *   rounding noise such as log(1e-16) from turning K == V into an error).
 *   Otherwise exp(log_ptail) if given, else derived as
 *   max(0, 1 - sum_i p_T(i)).
 *
 * Outputs
 *   loss_n  = ( sum_i p_T(i) (log p_T(i) - log p_S(i))
 *             + [p_T(tail) > 0] p_T(tail) (log p_T(tail) - log q_tail) ) / N
 *             (terms with p_T(i) == 0 contribute 0)
 *   r       = p_T(tail) / q_tail, only through log r = log p_T(tail) - log q_tail
 *             (r = 0 when p_T(tail) == 0)
 *   lse_eff = lse - log|1 - r|  (log|1 - r| from log r via log1p/expm1)
 *   coef    = sign(1 - r) / N   (0 when r == 1; then lse_eff = lse)
 *   val[i]  = (p_S(i) - p_T(i)) / N
 * Pass 2 then computes for every vocabulary entry u
 *   g[u] = exp(z_u - lse_eff) * coef  (= p_S(u)(1 - r)/N, the tail gradient)
 * and OVERWRITES (scatter-set) g[S_i] = val[i].  r itself is never formed,
 * so nothing overflows even when the student tail is 1e-300 of the teacher's.
 *
 * The gradient above is the exact derivative of loss_n only when the teacher
 * buckets sum to one (sum_i p_T(i) + p_T(tail) == 1); otherwise it omits a
 * term p_S(u) (sum_i p_T(i) + p_T(tail) - 1) / N, i.e. rounding level for a
 * payload built by llmx_topk_from_logits.  The teacher is NOT renormalised;
 * llmx_topk_validate bounds that inconsistency by LLMX_TEACHER_TOL (public
 * contract at llmx_topk in llmx_speed.h).
 *
 * Returns 0, or -1 when an input is not finite where it must be.
 */
static inline int llmx_kl_row_host(double lse, double lse_tail, const double *zS,
                                   const llmx_topk *t, size_t n, size_t N,
                                   double *loss_n, double *lse_eff, double *coef,
                                   double *val)
{
    size_t K = t->K, i;
    const double *zT = t->logit + n * K;
    double logZ = t->logZ[n];
    double loss = 0.0, sum_pT = 0.0, pTt, lpTt;

    if (N == 0 || !isfinite(lse) || isnan(lse_tail) || lse_tail == INFINITY)
        return -1;
    for (i = 0; i < K; i++) {
        double lpT = zT[i] - logZ, lpS = zS[i] - lse;
        double pT = exp(lpT);
        if (!isfinite(zS[i]))
            return -1;
        sum_pT += pT;
        if (pT > 0.0)
            loss += pT * (lpT - lpS);
        val[i] = (exp(lpS) - pT) / (double)N;
    }

    if (lse_tail == -INFINITY) {    /* K == V: no tail bucket (see above) */
        pTt = 0.0;
        lpTt = -INFINITY;
    } else if (t->log_ptail) {
        lpTt = t->log_ptail[n];
        pTt = exp(lpTt);
    } else {
        pTt = 1.0 - sum_pT;
        if (pTt > 0.0) {
            lpTt = log(pTt);
        } else {
            pTt = 0.0;
            lpTt = -INFINITY;
        }
    }

    *lse_eff = lse;
    *coef = 1.0 / (double)N;        /* r = 0: tail gradient p_S(u)/N */
    if (pTt > 0.0) {
        double logq, lr, l1r;
        logq = lse_tail - lse;
        lr = lpTt - logq;           /* log r */
        loss += pTt * lr;
        if (lr == 0.0) {
            *coef = 0.0;
        } else {
            l1r = lr < 0.0 ? llmx_log1mexp(lr) : lr + llmx_log1mexp(-lr);
            *lse_eff = lse - l1r;
            *coef = (lr < 0.0 ? 1.0 : -1.0) / (double)N;
        }
    }
    *loss_n = loss / (double)N;
    return isfinite(*loss_n) && isfinite(*lse_eff) ? 0 : -1;
}

#endif /* LLMX_HOST_H */
