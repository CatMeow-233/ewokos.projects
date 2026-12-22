/*
 * x_attn_ref.h - host references for the EXPERIMENTAL kernel x_attn_split
 * (kuda/experimental/ops/x_attn_split.cu), shared by the emulator test
 * test_x_attn_emu.cpp (C++, GPU body) and the sim test test_xkernels.c
 * (C, the twin).  Plain C99 that also compiles as C++; the including test
 * must be compiled with -ffp-contract=off (both are).
 *
 *   xar_exp(x)          the documented exp, written again from the formula
 *                       in the kernel header (rounding by the 1.5 * 2^23
 *                       trick instead of rint, bit casts by memcpy)
 *   xar_attn(...)       the documented split / stream / merge order, written
 *                       as list operations (stream push, generic weighted
 *                       merge), independently of both kernel forms
 *   xar_attn_double()   exact attention in double (the ref_gqa arithmetic
 *                       of llm.c without soft cap)
 *   xar_bound()         per-element error bound of the fp32 result against
 *                       the double result (derivation below)
 *
 * Error bound (first order, then inflated).  For head h and element d let
 * s_i be the exact score, M = max s_i, w_i = exp(s_i - M), Z = sum w_i,
 * o = sum w_i v_i / Z and S = sum w_i |v_i| / Z.  The kernel's score has
 * absolute error e_i <= gamma_(4 + log2 LW) |scale| sum |k q| + u |s_i|.
 * The arguments of the exps on the chain from position i to the output are
 * differences of computed scores whose magnitudes telescope to M - s_i, so
 * their roundings add at most u (M - s_i); each of the at most
 * K = n + log2(HS) + 2 exps on the chain (n = most positions of a stream)
 * adds its relative error eps_e.  Every weight is therefore off by a factor
 * exp(theta_i) with theta_i = e_i + u (M - s_i) + K eps_e (a common factor of
 * all weights cancels in the ratio), and the two sums add a relative error
 * gamma_N with N = n + 2 log2(HS) + 6 roundings on any term's path.  An exp
 * below e^-86 is flushed to 0; it only happens on chains with
 * M - s_i >= 85, so those weights may be lost entirely:
 *
 *   |out - o| <= sum_i w_i (exp(theta_i) - 1) (|v_i| + |o|) / Z (1 + gamma_N)
 *              + gamma_N (S + |o|) + 2u |o|
 *              + sum_(M - s_i >= 85) w_i (|v_i| + |o|) / Z
 *
 * computed in double and multiplied by 1.25.  u = 2^-24; eps_e is the
 * measured relative error of xar_exp (argument), gamma_k = k u / (1 - k u).
 */
#ifndef X_ATTN_REF_H
#define X_ATTN_REF_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define XAR_NEG (-3.0e38f)

static float xar_f(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float xar_exp(float x)
{
    if (isnan(x))
        return x;
    if (x < -86.0f)
        return 0.0f;
    /* round to nearest even: |x log2 e| < 2^22 */
    float t = x * 1.44269504088896341f;
    float n = (t + 12582912.0f) - 12582912.0f;
    float r = fmaf(n, -0.693359375f, x);
    r = fmaf(n, 2.12194440e-4f, r);
    float c[6] = { 1.9875691500e-4f, 1.3981999507e-3f, 8.3334519073e-3f,
                   4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f };
    float p = c[0];
    for (int i = 1; i < 6; i++)
        p = fmaf(p, r, c[i]);
    float rr = r * r;
    float y = fmaf(p, rr, r) + 1.0f;
    int e = (int)n + 127;
    return y * xar_f((uint32_t)e << 23);
}

/* lanes per position: 8, 16 or 32 */
static int xar_lw(int hd)
{
    int nd = hd / 4;
    return nd <= 8 ? 8 : nd <= 16 ? 16 : 32;
}

typedef struct {
    float m, l;
    float *a;   /* hd floats */
} xar_state;

static void xar_push(xar_state *st, int hd, float score, const float *v)
{
    float d = score - st->m;
    float t = xar_exp(-fabsf(d));
    if (d > 0.0f) {
        st->l = fmaf(st->l, t, 1.0f);
        for (int i = 0; i < hd; i++)
            st->a[i] = fmaf(st->a[i], t, v[i]);
        st->m = score;
    } else {
        st->l = st->l + t;
        for (int i = 0; i < hd; i++)
            st->a[i] = fmaf(v[i], t, st->a[i]);
    }
}

/* lo = combine(lo, hi) */
static void xar_comb(xar_state *lo, const xar_state *hi, int hd)
{
    float M = lo->m > hi->m ? lo->m : hi->m;
    float r1 = xar_exp(lo->m - M), r2 = xar_exp(hi->m - M);
    lo->l = fmaf(hi->l, r2, lo->l * r1);
    for (int i = 0; i < hd; i++)
        lo->a[i] = fmaf(hi->a[i], r2, lo->a[i] * r1);
    lo->m = M;
}

/* generic merge of n states in index order (CTA merge and split merge) */
static void xar_merge(const xar_state *in, int n, int hd, xar_state *res)
{
    float M = in[0].m;
    for (int k = 1; k < n; k++)
        M = in[k].m > M ? in[k].m : M;
    float *r = (float *)malloc(sizeof(float) * (size_t)n);
    for (int k = 0; k < n; k++)
        r[k] = xar_exp(in[k].m - M);
    res->m = M;
    res->l = r[0] * in[0].l;
    for (int k = 1; k < n; k++)
        res->l = fmaf(r[k], in[k].l, res->l);
    for (int i = 0; i < hd; i++) {
        float A = r[0] * in[0].a[i];
        for (int k = 1; k < n; k++)
            A = fmaf(r[k], in[k].a[i], A);
        res->a[i] = A;
    }
    free(r);
}

/* butterfly score of one position for one head */
static float xar_score(const float *k, const float *q, int hd, float scale)
{
    float x[32];
    int lw = xar_lw(hd), nd = hd / 4;
    for (int i = 0; i < lw; i++) {
        x[i] = 0.0f;
        if (i < nd) {
            const float *kk = k + 4 * i, *qq = q + 4 * i;
            x[i] = fmaf(kk[3], qq[3], fmaf(kk[2], qq[2], fmaf(kk[1], qq[1], kk[0] * qq[0])));
        }
    }
    for (int o = lw / 2; o >= 1; o /= 2) {
        float y[32];
        for (int i = 0; i < lw; i++)
            y[i] = x[i] + x[i ^ o];
        memcpy(x, y, sizeof(float) * (size_t)lw);
    }
    return x[0] * scale;
}

/* the documented order; nw warps per CTA, nsplit splits */
static void xar_attn(const float *q, const float *K, const float *V, float *out,
                     int heads, int kv, int hd, int plen, float scale, int nsplit, int nw)
{
    int G = heads / kv, lw = xar_lw(hd), hs = 32 / lw, T = nw * hs;
    int chunk = (plen + nsplit - 1) / nsplit;
    size_t row = (size_t)kv * hd;
    float *buf = (float *)calloc((size_t)(T + nw + nsplit + 1) * (size_t)hd, sizeof(float));
    xar_state *str = (xar_state *)malloc(sizeof(xar_state) * (size_t)T);
    xar_state *wst = (xar_state *)malloc(sizeof(xar_state) * (size_t)nw);
    xar_state *spl = (xar_state *)malloc(sizeof(xar_state) * (size_t)nsplit);
    xar_state fin;
    for (int i = 0; i < T; i++)
        str[i].a = buf + (size_t)i * hd;
    for (int i = 0; i < nw; i++)
        wst[i].a = buf + (size_t)(T + i) * hd;
    for (int i = 0; i < nsplit; i++)
        spl[i].a = buf + (size_t)(T + nw + i) * hd;
    fin.a = buf + (size_t)(T + nw + nsplit) * hd;
    for (int kvh = 0; kvh < kv; kvh++) {
        for (int g = 0; g < G; g++) {
            const float *qh = q + (size_t)(kvh * G + g) * hd;
            for (int s = 0; s < nsplit; s++) {
                int c0 = s * chunk, c1 = c0 + chunk < plen ? c0 + chunk : plen;
                for (int t = 0; t < T; t++) {
                    str[t].m = XAR_NEG;
                    str[t].l = 0.0f;
                    memset(str[t].a, 0, sizeof(float) * (size_t)hd);
                    for (int p = c0 + t; p < c1; p += T) {
                        const float *kp = K + (size_t)p * row + (size_t)kvh * hd;
                        const float *vp = V + (size_t)p * row + (size_t)kvh * hd;
                        xar_push(&str[t], hd, xar_score(kp, qh, hd, scale), vp);
                    }
                }
                for (int w = 0; w < nw; w++) {
                    xar_state *b = &str[w * hs];
                    if (hs == 4) {
                        xar_comb(&b[0], &b[2], hd);
                        xar_comb(&b[1], &b[3], hd);
                        xar_comb(&b[0], &b[1], hd);
                    } else if (hs == 2) {
                        xar_comb(&b[0], &b[1], hd);
                    }
                    wst[w].m = b[0].m;
                    wst[w].l = b[0].l;
                    memcpy(wst[w].a, b[0].a, sizeof(float) * (size_t)hd);
                }
                xar_merge(wst, nw, hd, &spl[s]);
            }
            float *o = out + (size_t)(kvh * G + g) * hd;
            if (nsplit == 1) {
                for (int i = 0; i < hd; i++)
                    o[i] = spl[0].a[i] / spl[0].l;
            } else {
                xar_merge(spl, nsplit, hd, &fin);
                for (int i = 0; i < hd; i++)
                    o[i] = fin.a[i] / fin.l;
            }
        }
    }
    free(buf);
    free(str);
    free(wst);
    free(spl);
}

/* exact attention in double; sc (optional, heads * plen) gets the scores */
static void xar_attn_double(const float *q, const float *K, const float *V, double *out,
                            int heads, int kv, int hd, int plen, float scale)
{
    int G = heads / kv;
    double *w = (double *)malloc(sizeof(double) * (size_t)plen);
    for (int h = 0; h < heads; h++) {
        int kvh = h / G;
        double M = -INFINITY, Z = 0.0;
        for (int p = 0; p < plen; p++) {
            const float *kp = K + ((size_t)p * kv + kvh) * hd;
            double s = 0.0;
            for (int d = 0; d < hd; d++)
                s += (double)kp[d] * (double)q[(size_t)h * hd + d];
            w[p] = s * (double)scale;
            if (w[p] > M)
                M = w[p];
        }
        for (int p = 0; p < plen; p++) {
            w[p] = exp(w[p] - M);
            Z += w[p];
        }
        for (int d = 0; d < hd; d++) {
            double acc = 0.0;
            for (int p = 0; p < plen; p++)
                acc += w[p] * (double)V[((size_t)p * kv + kvh) * hd + d];
            out[(size_t)h * hd + d] = acc / Z;
        }
    }
    free(w);
}

static double xar_gamma(double k)
{
    double u = ldexp(1.0, -24);
    return k * u / (1.0 - k * u);
}

/* per-element bound (see the header); eps_e: relative error of xar_exp */
static void xar_bound(const float *q, const float *K, const float *V, const double *ref,
                      double *bound, int heads, int kv, int hd, int plen, float scale,
                      int nsplit, int nw, double eps_e)
{
    int G = heads / kv, lw = xar_lw(hd), hs = 32 / lw, T = nw * hs;
    int chunk = (plen + nsplit - 1) / nsplit;
    int n = (chunk + T - 1) / T;
    int lhs = hs == 4 ? 2 : hs == 2 ? 1 : 0, llw = lw == 8 ? 3 : lw == 16 ? 4 : 5;
    double u = ldexp(1.0, -24);
    double gN = xar_gamma((double)(n + 2 * lhs + 6));
    double gS = xar_gamma((double)(4 + llw));
    double Kexp = (double)(n + lhs + 2);
    double *s = (double *)malloc(sizeof(double) * (size_t)plen);
    double *e = (double *)malloc(sizeof(double) * (size_t)plen);
    for (int h = 0; h < heads; h++) {
        int kvh = h / G;
        double M = -INFINITY, Z = 0.0;
        for (int p = 0; p < plen; p++) {
            const float *kp = K + ((size_t)p * kv + kvh) * hd;
            double x = 0.0, ax = 0.0;
            for (int d = 0; d < hd; d++) {
                double t = (double)kp[d] * (double)q[(size_t)h * hd + d];
                x += t;
                ax += fabs(t);
            }
            s[p] = x * (double)scale;
            e[p] = gS * fabs((double)scale) * ax + u * fabs(s[p]);
            if (s[p] > M)
                M = s[p];
        }
        for (int p = 0; p < plen; p++)
            Z += exp(s[p] - M);
        for (int d = 0; d < hd; d++) {
            double o = ref[(size_t)h * hd + d], b1 = 0.0, S = 0.0, lost = 0.0;
            for (int p = 0; p < plen; p++) {
                double w = exp(s[p] - M) / Z;
                double v = fabs((double)V[((size_t)p * kv + kvh) * hd + d]);
                double th = e[p] + u * (M - s[p]) + Kexp * eps_e;
                b1 += w * expm1(th) * (v + fabs(o));
                S += w * v;
                if (M - s[p] >= 85.0)
                    lost += w * (v + fabs(o));
            }
            bound[(size_t)h * hd + d] =
                1.25 * (b1 * (1.0 + gN) + gN * (S + fabs(o)) + 2.0 * u * fabs(o) + lost) + 1e-37;
        }
    }
    free(s);
    free(e);
}

/* magnitude scale of element d of head h: sum_i w_i |v_i| / Z (for the
 * scale-relative error the tests report) */
static void xar_scale(const float *q, const float *K, const float *V, double *mag,
                      int heads, int kv, int hd, int plen, float scale)
{
    int G = heads / kv;
    double *w = (double *)malloc(sizeof(double) * (size_t)plen);
    for (int h = 0; h < heads; h++) {
        int kvh = h / G;
        double M = -INFINITY, Z = 0.0;
        for (int p = 0; p < plen; p++) {
            const float *kp = K + ((size_t)p * kv + kvh) * hd;
            double x = 0.0;
            for (int d = 0; d < hd; d++)
                x += (double)kp[d] * (double)q[(size_t)h * hd + d];
            w[p] = x * (double)scale;
            if (w[p] > M)
                M = w[p];
        }
        for (int p = 0; p < plen; p++) {
            w[p] = exp(w[p] - M);
            Z += w[p];
        }
        for (int d = 0; d < hd; d++) {
            double S = 0.0;
            for (int p = 0; p < plen; p++)
                S += w[p] * fabs((double)V[((size_t)p * kv + kvh) * hd + d]);
            mag[(size_t)h * hd + d] = S / Z;
        }
    }
    free(w);
}

#endif /* X_ATTN_REF_H */
