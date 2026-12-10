/*
 * llmx_ref.c - host double-precision references of the "speed" primitives
 * (see llmx_speed.h): RMSNorm weight folding on arrays, chunked linear
 * cross-entropy, top-K + tail-bucket KL.  Pure C99 + libm, no device calls.
 *
 * These functions are the ground truth of the experimental tests.  The
 * chunked ones follow exactly the two-pass schedule of the device path
 * (llmx_dev.c) and share its per-row host formulas through llmx_host.h.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <llmx_speed.h>
#include "llmx_host.h"

int llmx_speed_api_version(void)
{
    return LLMX_SPEED_API_VERSION;
}

/* ------------------------------------------------------------------ */
/* 1. RMSNorm weight folding on arrays                                 */
/* ------------------------------------------------------------------ */

void llmx_fold_cols_f64(double *W, size_t rows, size_t cols, const double *g)
{
    size_t r, j;

    if (!W || !g)
        return;
    for (r = 0; r < rows; r++) {
        double *w = W + r * cols;
        for (j = 0; j < cols; j++)
            w[j] *= g[j];
    }
}

/* The product of two floats is exact in double (24 + 24 significand bits
 * <= 53), so (float)((double)w * g) is the correctly rounded f32 product:
 * bit-identical to an IEEE f32 multiply, independent of FMA contraction or
 * excess precision. */
void llmx_fold_cols_f32(float *W, size_t rows, size_t cols, const float *g)
{
    size_t r, j;

    if (!W || !g)
        return;
    for (r = 0; r < rows; r++) {
        float *w = W + r * cols;
        for (j = 0; j < cols; j++)
            w[j] = (float)((double)w[j] * (double)g[j]);
    }
}

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */

/* a * b without size_t overflow; 0 on overflow. */
static int mul_ok(size_t a, size_t b, size_t *out)
{
    if (b && a > SIZE_MAX / b)
        return 0;
    *out = a * b;
    return 1;
}

static int all_finite(const double *x, size_t n)
{
    size_t i;

    for (i = 0; i < n; i++)
        if (!isfinite(x[i]))
            return 0;
    return 1;
}

/* Shared size checks for the (H, W) forms: N, V, E > 0, products fit,
 * V fits an int id, H and W finite. */
static int hw_check(const double *H, const double *W, size_t N, size_t V, size_t E)
{
    size_t ne, ve, nv;

    if (!H || !W || N == 0 || V == 0 || E == 0 || V > (size_t)INT32_MAX)
        return -1;
    if (!mul_ok(N, E, &ne) || !mul_ok(V, E, &ve) || !mul_ok(N, V, &nv) ||
        !mul_ok(nv, sizeof(double), &nv) || !mul_ok(ne, sizeof(double), &ne) ||
        !mul_ok(ve, sizeof(double), &ve))
        return -1;
    if (!all_finite(H, N * E) || !all_finite(W, V * E))
        return -1;
    return 0;
}

static int targets_check(const int *y, size_t N, size_t V)
{
    size_t n;

    if (!y)
        return -1;
    for (n = 0; n < N; n++)
        if (y[n] < 0 || (size_t)y[n] >= V)
            return -1;
    return 0;
}

/* out[v] = W[v0+v] . h for v in [0, c) */
static void logits_rows(const double *h, const double *W, size_t E, size_t v0, size_t c,
                        double *out)
{
    size_t v, k;

    for (v = 0; v < c; v++) {
        const double *w = W + (v0 + v) * E;
        double a = 0.0;
        for (k = 0; k < E; k++)
            a += h[k] * w[k];
        out[v] = a;
    }
}

/* gH[N,E] += P[N,c] W[v0:v0+c, E]   (P row stride ld) */
static void acc_gH(double *gH, const double *P, size_t ld, const double *W,
                   size_t N, size_t E, size_t v0, size_t c)
{
    size_t n, v, k;

    for (n = 0; n < N; n++) {
        double *g = gH + n * E;
        for (v = 0; v < c; v++) {
            double p = P[n * ld + v];
            const double *w = W + (v0 + v) * E;
            if (p == 0.0)
                continue;
            for (k = 0; k < E; k++)
                g[k] += p * w[k];
        }
    }
}

/* gW[v0+v, E] = sum_n P[n, v] H[n, E]   (overwrites rows v0..v0+c) */
static void set_gW(double *gW, const double *P, size_t ld, const double *H,
                   size_t N, size_t E, size_t v0, size_t c)
{
    size_t n, v, k;

    for (v = 0; v < c; v++) {
        double *g = gW + (v0 + v) * E;
        for (k = 0; k < E; k++)
            g[k] = 0.0;
        for (n = 0; n < N; n++) {
            double p = P[n * ld + v];
            const double *h = H + n * E;
            if (p == 0.0)
                continue;
            for (k = 0; k < E; k++)
                g[k] += p * h[k];
        }
    }
}

/* ------------------------------------------------------------------ */
/* 2. Chunked linear cross-entropy                                     */
/* ------------------------------------------------------------------ */

int llmx_ref_ce_full(const double *H, const double *W, const int *y,
                     size_t N, size_t V, size_t E,
                     double *loss, double *gH, double *gW)
{
    double *Z, L = 0.0;
    size_t n, v;

    if (hw_check(H, W, N, V, E) || targets_check(y, N, V))
        return -1;
    Z = (double *)malloc(N * V * sizeof(*Z));
    if (!Z)
        return -1;
    for (n = 0; n < N; n++) {
        double *z = Z + n * V, m, s, lse, ln;
        logits_rows(H + n * E, W, E, 0, V, z);
        llmx_lse_init(&m, &s);
        llmx_lse_update(&m, &s, z, V);
        lse = llmx_lse_final(m, s);
        if (llmx_ce_row_host(lse, z[y[n]], N, &ln)) {
            free(Z);
            return -1;
        }
        L += ln;
        /* dL/dz = (softmax - onehot) / N, in place */
        for (v = 0; v < V; v++)
            z[v] = exp(z[v] - lse) / (double)N;
        z[y[n]] -= 1.0 / (double)N;
    }
    if (gH) {
        memset(gH, 0, N * E * sizeof(*gH));
        acc_gH(gH, Z, V, W, N, E, 0, V);
    }
    if (gW)
        set_gW(gW, Z, V, H, N, E, 0, V);
    free(Z);
    if (loss)
        *loss = L;
    return 0;
}

int llmx_ref_ce_chunked(const double *H, const double *W, const int *y,
                        size_t N, size_t V, size_t E, size_t chunk,
                        double *loss, double *gH, double *gW)
{
    double *Z = NULL, *m = NULL, *s = NULL, *zy = NULL, L = 0.0;
    size_t C, n, v, v0;
    int rc = -1;

    if (chunk == 0 || hw_check(H, W, N, V, E) || targets_check(y, N, V))
        return -1;
    C = chunk < V ? chunk : V;               /* peak logits: N x min(chunk, V) */
    Z = (double *)malloc(N * C * sizeof(*Z));
    m = (double *)malloc(N * sizeof(*m));
    s = (double *)malloc(N * sizeof(*s));
    zy = (double *)malloc(N * sizeof(*zy));
    if (!Z || !m || !s || !zy)
        goto out;
    for (n = 0; n < N; n++) {
        llmx_lse_init(&m[n], &s[n]);
        zy[n] = NAN;
    }

    /* pass 1: online LSE + gather of the target logit */
    for (v0 = 0; v0 < V; v0 += C) {
        size_t c = V - v0 < C ? V - v0 : C;
        for (n = 0; n < N; n++) {
            double *z = Z + n * C;
            logits_rows(H + n * E, W, E, v0, c, z);
            llmx_lse_update(&m[n], &s[n], z, c);
            if ((size_t)y[n] >= v0 && (size_t)y[n] < v0 + c)
                zy[n] = z[y[n] - v0];
        }
    }
    for (n = 0; n < N; n++) {
        double ln;
        m[n] = llmx_lse_final(m[n], s[n]);   /* m now holds LSE */
        if (llmx_ce_row_host(m[n], zy[n], N, &ln))
            goto out;
        L += ln;
    }

    /* pass 2: P = softmax * (1/N), P[y] -= 1/N; gH += P Wb; gWb = P^T H */
    if (gH || gW) {
        if (gH)
            memset(gH, 0, N * E * sizeof(*gH));
        for (v0 = 0; v0 < V; v0 += C) {
            size_t c = V - v0 < C ? V - v0 : C;
            for (n = 0; n < N; n++) {
                double *z = Z + n * C;
                logits_rows(H + n * E, W, E, v0, c, z);
                for (v = 0; v < c; v++)
                    z[v] = exp(z[v] - m[n]) * (1.0 / (double)N);
                if ((size_t)y[n] >= v0 && (size_t)y[n] < v0 + c)
                    z[y[n] - v0] += -1.0 / (double)N;
            }
            if (gH)
                acc_gH(gH, Z, C, W, N, E, v0, c);
            if (gW)
                set_gW(gW, Z, C, H, N, E, v0, c);
        }
    }
    if (loss)
        *loss = L;
    rc = 0;
out:
    free(Z);
    free(m);
    free(s);
    free(zy);
    return rc;
}

/* ------------------------------------------------------------------ */
/* 3. Top-K + tail-bucket KL                                           */
/* ------------------------------------------------------------------ */

typedef struct {
    double z;
    int id;
} zid;

/* larger logit first; ties: lower id first (total order, -inf allowed) */
static int zid_cmp(const void *a, const void *b)
{
    const zid *x = (const zid *)a, *y = (const zid *)b;

    if (x->z > y->z)
        return -1;
    if (x->z < y->z)
        return 1;
    return x->id < y->id ? -1 : (x->id > y->id ? 1 : 0);
}

int llmx_topk_from_logits(const double *zT, size_t N, size_t V, size_t K,
                          int *ids, double *logit, double *logZ, double *log_ptail)
{
    zid *row;
    double *tail;
    size_t n, v, i, nk;

    if (!zT || !ids || N == 0 || V == 0 || K == 0 || K > V || V > (size_t)INT32_MAX)
        return -1;
    if (!mul_ok(N, V, &nk) || !mul_ok(N, K, &nk))
        return -1;
    for (n = 0; n < N * V; n++)
        if (isnan(zT[n]) || zT[n] == INFINITY)
            return -1;
    row = (zid *)malloc(V * sizeof(*row));
    tail = (double *)malloc(V * sizeof(*tail));
    if (!row || !tail) {
        free(row);
        free(tail);
        return -1;
    }
    for (n = 0; n < N; n++) {
        const double *z = zT + n * V;
        double m, s, lz, mt, st;
        llmx_lse_init(&m, &s);
        llmx_lse_update(&m, &s, z, V);
        lz = llmx_lse_final(m, s);
        if (!isfinite(lz))
            goto bad;                       /* all -inf: no distribution */
        for (v = 0; v < V; v++) {
            row[v].z = z[v];
            row[v].id = (int)v;
        }
        qsort(row, V, sizeof(*row), zid_cmp);
        for (i = 0; i < K; i++) {
            ids[n * K + i] = row[i].id;
            if (logit)
                logit[n * K + i] = row[i].z;
        }
        /* masked LSE over the tail (the V - K entries not selected) */
        for (v = 0; v < V - K; v++)
            tail[v] = row[K + v].z;
        llmx_lse_init(&mt, &st);
        llmx_lse_update(&mt, &st, tail, V - K);
        if (logZ)
            logZ[n] = lz;
        if (log_ptail)
            log_ptail[n] = llmx_lse_final(mt, st) - lz;  /* -inf - finite = -inf */
    }
    free(row);
    free(tail);
    return 0;
bad:
    free(row);
    free(tail);
    return -1;
}

int llmx_ref_kl_tail(const double *H, const double *W, const llmx_topk *t,
                     size_t N, size_t V, size_t E, size_t chunk,
                     double *loss, double *gH, double *gW)
{
    double *Z = NULL, *m = NULL, *s = NULL, *mt = NULL, *st = NULL, *zS = NULL;
    double *lse_eff = NULL, *coef = NULL, *val = NULL, L = 0.0;
    size_t C, K, n, i, v, v0;
    int rc = -1;

    if (chunk == 0 || hw_check(H, W, N, V, E) || llmx_topk_validate(t, N, V, NULL, 0))
        return -1;
    K = t->K;
    C = chunk < V ? chunk : V;
    Z = (double *)malloc(N * C * sizeof(*Z));
    m = (double *)malloc(N * sizeof(*m));
    s = (double *)malloc(N * sizeof(*s));
    mt = (double *)malloc(N * sizeof(*mt));
    st = (double *)malloc(N * sizeof(*st));
    lse_eff = (double *)malloc(N * sizeof(*lse_eff));
    coef = (double *)malloc(N * sizeof(*coef));
    zS = (double *)malloc(N * K * sizeof(*zS));
    val = (double *)malloc(N * K * sizeof(*val));
    if (!Z || !m || !s || !mt || !st || !lse_eff || !coef || !zS || !val)
        goto out;
    for (n = 0; n < N; n++) {
        llmx_lse_init(&m[n], &s[n]);
        llmx_lse_init(&mt[n], &st[n]);
    }
    for (i = 0; i < N * K; i++)
        zS[i] = NAN;                         /* gather sentinel */

    /* pass 1: full LSE; gather zS at the ids; mask the ids; tail LSE */
    for (v0 = 0; v0 < V; v0 += C) {
        size_t c = V - v0 < C ? V - v0 : C;
        for (n = 0; n < N; n++) {
            double *z = Z + n * C;
            const int *id = t->ids + n * K;
            logits_rows(H + n * E, W, E, v0, c, z);
            llmx_lse_update(&m[n], &s[n], z, c);
            for (i = 0; i < K; i++)
                if ((size_t)id[i] >= v0 && (size_t)id[i] < v0 + c)
                    zS[n * K + i] = z[id[i] - v0];
            for (i = 0; i < K; i++)
                if ((size_t)id[i] >= v0 && (size_t)id[i] < v0 + c)
                    z[id[i] - v0] = -INFINITY;
            llmx_lse_update(&mt[n], &st[n], z, c);
        }
    }

    /* host step per row */
    for (n = 0; n < N; n++) {
        double ln;
        m[n] = llmx_lse_final(m[n], s[n]);
        mt[n] = llmx_lse_final(mt[n], st[n]);
        if (llmx_kl_row_host(m[n], mt[n], zS + n * K, t, n, N, &ln,
                             &lse_eff[n], &coef[n], val + n * K))
            goto out;
        L += ln;
    }

    /* pass 2: G = exp(z - lse_eff) * coef; G[S] = val (scatter SET) */
    if (gH || gW) {
        if (gH)
            memset(gH, 0, N * E * sizeof(*gH));
        for (v0 = 0; v0 < V; v0 += C) {
            size_t c = V - v0 < C ? V - v0 : C;
            for (n = 0; n < N; n++) {
                double *z = Z + n * C;
                const int *id = t->ids + n * K;
                logits_rows(H + n * E, W, E, v0, c, z);
                for (v = 0; v < c; v++)
                    z[v] = exp(z[v] - lse_eff[n]) * coef[n];
                for (i = 0; i < K; i++)
                    if ((size_t)id[i] >= v0 && (size_t)id[i] < v0 + c)
                        z[id[i] - v0] = val[n * K + i];
            }
            if (gH)
                acc_gH(gH, Z, C, W, N, E, v0, c);
            if (gW)
                set_gW(gW, Z, C, H, N, E, v0, c);
        }
    }
    if (loss)
        *loss = L;
    rc = 0;
out:
    free(Z);
    free(m);
    free(s);
    free(mt);
    free(st);
    free(lse_eff);
    free(coef);
    free(zS);
    free(val);
    return rc;
}

/* Explicit-logit checks shared by the *_logits forms. */
static int logits_check(const double *zS, size_t N, size_t V)
{
    size_t nv;

    if (!zS || N == 0 || V == 0 || V > (size_t)INT32_MAX || !mul_ok(N, V, &nv))
        return -1;
    return all_finite(zS, nv) ? 0 : -1;
}

int llmx_ref_kl_tail_logits(const double *zS, const llmx_topk *t, size_t N, size_t V,
                            double *loss, double *gz)
{
    double *tmp = NULL, *zk = NULL, *val = NULL, L = 0.0;
    size_t K, n, i, v;
    int rc = -1;

    if (logits_check(zS, N, V) || llmx_topk_validate(t, N, V, NULL, 0))
        return -1;
    K = t->K;
    tmp = (double *)malloc(V * sizeof(*tmp));
    zk = (double *)malloc(K * sizeof(*zk));
    val = (double *)malloc(K * sizeof(*val));
    if (!tmp || !zk || !val)
        goto out;
    for (n = 0; n < N; n++) {
        const double *z = zS + n * V;
        const int *id = t->ids + n * K;
        double m, s, lse, lse_tail, ln, lse_eff, coef;
        llmx_lse_init(&m, &s);
        llmx_lse_update(&m, &s, z, V);
        lse = llmx_lse_final(m, s);
        memcpy(tmp, z, V * sizeof(*tmp));
        for (i = 0; i < K; i++) {
            zk[i] = z[id[i]];
            tmp[id[i]] = -INFINITY;
        }
        llmx_lse_init(&m, &s);
        llmx_lse_update(&m, &s, tmp, V);
        lse_tail = llmx_lse_final(m, s);
        if (llmx_kl_row_host(lse, lse_tail, zk, t, n, N, &ln, &lse_eff, &coef, val))
            goto out;
        L += ln;
        if (gz) {
            double *g = gz + n * V;
            for (v = 0; v < V; v++)
                g[v] = exp(z[v] - lse_eff) * coef;
            for (i = 0; i < K; i++)
                g[id[i]] = val[i];
        }
    }
    if (loss)
        *loss = L;
    rc = 0;
out:
    free(tmp);
    free(zk);
    free(val);
    return rc;
}

int llmx_ref_kl_full_logits(const double *zS, const double *zT, size_t N, size_t V,
                            double *loss, double *gz)
{
    size_t n, v;
    double L = 0.0;

    if (logits_check(zS, N, V) || !zT)
        return -1;
    for (n = 0; n < N * V; n++)
        if (isnan(zT[n]) || zT[n] == INFINITY)
            return -1;
    for (n = 0; n < N; n++) {
        const double *zs = zS + n * V, *zt = zT + n * V;
        double m, s, lseS, lseT, l = 0.0;
        llmx_lse_init(&m, &s);
        llmx_lse_update(&m, &s, zs, V);
        lseS = llmx_lse_final(m, s);
        llmx_lse_init(&m, &s);
        llmx_lse_update(&m, &s, zt, V);
        lseT = llmx_lse_final(m, s);
        if (!isfinite(lseS) || !isfinite(lseT))
            return -1;
        for (v = 0; v < V; v++) {
            double lpT = zt[v] - lseT, lpS = zs[v] - lseS, pT = exp(lpT);
            if (pT > 0.0)
                l += pT * (lpT - lpS);
            if (gz)
                gz[n * V + v] = (exp(lpS) - pT) / (double)N;
        }
        L += l / (double)N;
    }
    if (!isfinite(L))
        return -1;
    if (loss)
        *loss = L;
    return 0;
}

int llmx_ref_kl_topk_renorm_logits(const double *zS, const llmx_topk *t, size_t N, size_t V,
                                   double *loss)
{
    double *zs = NULL, L = 0.0;
    size_t K, n, i;
    int rc = -1;

    if (logits_check(zS, N, V) || llmx_topk_validate(t, N, V, NULL, 0))
        return -1;
    K = t->K;
    zs = (double *)malloc(K * sizeof(*zs));
    if (!zs)
        return -1;
    for (n = 0; n < N; n++) {
        const double *zt = t->logit + n * K;
        double m, s, lT, lS, l = 0.0;
        for (i = 0; i < K; i++)
            zs[i] = zS[n * V + t->ids[n * K + i]];
        llmx_lse_init(&m, &s);
        llmx_lse_update(&m, &s, zt, K);
        lT = llmx_lse_final(m, s);
        llmx_lse_init(&m, &s);
        llmx_lse_update(&m, &s, zs, K);
        lS = llmx_lse_final(m, s);
        if (!isfinite(lT) || !isfinite(lS))
            goto out;                       /* teacher has no mass on S */
        for (i = 0; i < K; i++) {
            double lpT = zt[i] - lT, lpS = zs[i] - lS, pT = exp(lpT);
            if (pT > 0.0)
                l += pT * (lpT - lpS);
        }
        L += l / (double)N;
    }
    if (!isfinite(L))
        goto out;
    if (loss)
        *loss = L;
    rc = 0;
out:
    free(zs);
    return rc;
}
