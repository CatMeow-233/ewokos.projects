/*
 * fnet_eval.c - the float evaluator with the normative operation order of
 * fnet.h section 2, and the double reference.
 *
 * FP contraction is pinned off for this file: the separate mode must round
 * every product and every sum.  gcc fuses across statements in its GNU
 * modes (-ffp-contract=fast) on FMA targets, hence the optimize pragma;
 * clang (default -ffp-contract=on) only fuses within one expression, and
 * every product here is its own statement, plus the STDC pragma.  Do not
 * build this file with clang -ffp-contract=fast (which ignores pragmas).
 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <math.h>
#include <stddef.h>

#include "fnet.h"

/* Bucket index of one table.  The data path has no branch on x: the
 * comparison yields 0 or 1, so the index is always in [0, 2^D). */
static unsigned bucket_sep(const fnet_table *tb, const float *x)
{
    const int *gi = tb->gate_idx;
    const float *ga = tb->gate_a;
    unsigned k = 0;
    int d, e;

    for (d = 0; d < tb->depth; d++) {
        int nnz = tb->gate_nnz[d];
        float g = tb->gate_c[d];

        for (e = 0; e < nnz; e++) {
            float p = ga[e] * x[gi[e]];
            g = g + p;
        }
        k |= (unsigned)(g > 0.0f) << d;
        gi += nnz;
        ga += nnz;
    }
    return k;
}

static unsigned bucket_fma(const fnet_table *tb, const float *x)
{
    const int *gi = tb->gate_idx;
    const float *ga = tb->gate_a;
    unsigned k = 0;
    int d, e;

    for (d = 0; d < tb->depth; d++) {
        int nnz = tb->gate_nnz[d];
        float g = tb->gate_c[d];

        for (e = 0; e < nnz; e++)
            g = fmaf(ga[e], x[gi[e]], g);
        k |= (unsigned)(g > 0.0f) << d;
        gi += nnz;
        ga += nnz;
    }
    return k;
}

int fnet_bucket(const fnet_model *m, int t, const float *x, int mode)
{
    const fnet_table *tb = &m->tables[t];

    return (int)(mode == FNET_MODE_FMA ? bucket_fma(tb, x) : bucket_sep(tb, x));
}

static void eval_sep(const fnet_model *m, const float *x, float *y)
{
    int K = m->n_out, t, o, j;

    for (t = 0; t < m->n_tables; t++) {
        const fnet_table *tb = &m->tables[t];
        int S = tb->n_support;
        size_t k = bucket_sep(tb, x);
        const float *b = tb->bias + k * (size_t)K;
        const float *w = tb->weight + k * (size_t)K * (size_t)S;
        const int *sup = tb->support;

        for (o = 0; o < K; o++) {
            float s = b[o];

            for (j = 0; j < S; j++) {
                float p = w[j] * x[sup[j]];
                s = s + p;
            }
            w += S;
            if (t == 0)
                y[o] = s;
            else
                y[o] = y[o] + s;
        }
    }
}

static void eval_fma(const fnet_model *m, const float *x, float *y)
{
    int K = m->n_out, t, o, j;

    for (t = 0; t < m->n_tables; t++) {
        const fnet_table *tb = &m->tables[t];
        int S = tb->n_support;
        size_t k = bucket_fma(tb, x);
        const float *b = tb->bias + k * (size_t)K;
        const float *w = tb->weight + k * (size_t)K * (size_t)S;
        const int *sup = tb->support;

        for (o = 0; o < K; o++) {
            float s = b[o];

            for (j = 0; j < S; j++)
                s = fmaf(w[j], x[sup[j]], s);
            w += S;
            if (t == 0)
                y[o] = s;
            else
                y[o] = y[o] + s;
        }
    }
}

void fnet_eval(const fnet_model *m, const float *x, float *y, int mode)
{
    int o;

    if (m->n_tables == 0) {
        for (o = 0; o < m->n_out; o++)
            y[o] = 0.0f;
        return;
    }
    if (mode == FNET_MODE_FMA)
        eval_fma(m, x, y);
    else
        eval_sep(m, x, y);
}

void fnet_eval_ref(const fnet_model *m, const double *x, double *y)
{
    int K = m->n_out, t, o, j, d, e;

    for (o = 0; o < K; o++)
        y[o] = 0.0;
    for (t = 0; t < m->n_tables; t++) {
        const fnet_table *tb = &m->tables[t];
        const int *gi = tb->gate_idx;
        const float *ga = tb->gate_a;
        int S = tb->n_support;
        size_t k = 0;
        const float *b, *w;

        for (d = 0; d < tb->depth; d++) {
            double g = tb->gate_c[d];

            for (e = 0; e < tb->gate_nnz[d]; e++)
                g += (double)ga[e] * x[gi[e]];
            k |= (size_t)(g > 0.0) << d;
            gi += tb->gate_nnz[d];
            ga += tb->gate_nnz[d];
        }
        b = tb->bias + k * (size_t)K;
        w = tb->weight + k * (size_t)K * (size_t)S;
        for (o = 0; o < K; o++) {
            double s = b[o];

            for (j = 0; j < S; j++)
                s += (double)w[j] * x[tb->support[j]];
            w += S;
            y[o] += s;
        }
    }
}
