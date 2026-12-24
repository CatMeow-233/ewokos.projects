/*
 * x_ce_p1.h - documented operation order of the EXPERIMENTAL fused CE
 * pass-1 kernels x_ce_p1_tile.cu and x_lse_fold.cu (ops_x), as plain C.
 * Included by those two kernel files (their C twins call these functions)
 * and by the emulator test tests/test_x_ce_p1_emu.cpp (which compares the
 * GPU bodies with them bit for bit).  Not a kernel file, so it is not
 * listed in the manifest.  Plain float arithmetic only; the files that
 * include it are compiled without contraction freedom (C twins: -std=c99,
 * emulator: -ffp-contract=off; the GPU bodies spell every operation with the
 * _rn intrinsics), so each line below is one rounded IEEE operation.
 *
 * Tile partials (x_ce_p1_tile).  The logits of one row r inside one 32-column
 * tile t are z[0..nv-1] (nv = the in-range columns, 1..32).  The GPU tile
 * gives column pair (2l, 2l+1) to lane l = 0..15 of a half warp, so:
 *
 *   per lane:   vm[l] = -inf; for c in {2l, 2l+1}, c < nv: if (z[c] > vm[l]) vm[l] = z[c]
 *   tree:       for d = 8, 4, 2, 1: for l < d: if (vm[l+d] > vm[l]) vm[l] = vm[l+d]
 *               tm = vm[0]
 *   per lane:   vs[l] = 0, vf[l] = 0; for c as above:
 *                   vs[l] = vs[l] + expf(z[c] - tm);  vf[l] = vf[l] + (z[c] - z[c])
 *   tree:       for d = 8, 4, 2, 1: for l < d: vs[l] = vs[l] + vs[l+d]; vf[l] = vf[l] + vf[l+d]
 *               ts = vs[0], tf = vf[0]
 *
 * tf is +0 when every z is finite and NaN otherwise (inf - inf and NaN - NaN
 * are NaN), so the row flag never overflows (the ones-column check of the
 * unfused schedule sums the logits and also rejects rows whose finite sum
 * passes FLT_MAX; this one does not).  tm and ts are meaningless for a
 * flagged row.
 *
 * Fold (x_lse_fold).  The online-LSE combine of two states (m, s), with
 * -inf meaning "empty":
 *
 *   comb(a, b) = b.m == -inf ? a : a.m == -inf ? b :
 *                (m = max(a.m, b.m),  s = a.s * expf(a.m - m) + b.s * expf(b.m - m))
 *
 * (max: b.m > a.m ? b.m : a.m).  For one row with T tile partials, 256
 * lanes: lane j folds st[j] = comb(st[j], P[t]) and f[j] = f[j] + Pf[t] for
 * t = j, j + 256, ... in order, starting from (-inf, 0) and +0; then
 * for d = 128, 64, ..., 1: for j < d: st[j] = comb(st[j], st[j+d]),
 * f[j] = f[j] + f[j+d]; finally the running state of the row becomes
 * comb((mx, s), st[0]) and fin = fin + f[0].  comb(a, (-inf, x)) = a keeps the
 * x_lse_acc rule "a chunk whose max is -inf leaves the state unchanged".
 */
#ifndef KUDA_X_CE_P1_H
#define KUDA_X_CE_P1_H

#include <math.h>

#define XCP_TW    32    /* tile width (columns) of x_ce_p1_tile */
#define XCP_LANES 16    /* lanes per tile row (2 columns each) */
#define XLF_LANES 256   /* threads per row of x_lse_fold */

/* The reference functions are host code (C twins and emulator tests only):
 * a device compile (nvcc, clang -x cuda) of a kernel file never sees them. */
#if defined(KUDA_SIM) || defined(KUDA_EMU)

/* partials of one row of one tile, z[0..nv-1], 1 <= nv <= XCP_TW */
static inline void xcp_row_ref(const float *z, int nv, float *tm, float *ts, float *tf)
{
    float vm[XCP_LANES], vs[XCP_LANES], vf[XCP_LANES], m;
    int l, j, d;

    for (l = 0; l < XCP_LANES; l++) {
        vm[l] = -INFINITY;
        for (j = 0; j < 2; j++) {
            int c = 2 * l + j;
            if (c < nv && z[c] > vm[l])
                vm[l] = z[c];
        }
    }
    for (d = XCP_LANES / 2; d > 0; d >>= 1)
        for (l = 0; l < d; l++)
            if (vm[l + d] > vm[l])
                vm[l] = vm[l + d];
    m = vm[0];
    for (l = 0; l < XCP_LANES; l++) {
        vs[l] = 0.0f;
        vf[l] = 0.0f;
        for (j = 0; j < 2; j++) {
            int c = 2 * l + j;
            if (c < nv) {
                float e = expf(z[c] - m), zz = z[c] - z[c];
                vs[l] = vs[l] + e;
                vf[l] = vf[l] + zz;
            }
        }
    }
    for (d = XCP_LANES / 2; d > 0; d >>= 1)
        for (l = 0; l < d; l++) {
            vs[l] = vs[l] + vs[l + d];
            vf[l] = vf[l] + vf[l + d];
        }
    *tm = m;
    *ts = vs[0];
    *tf = vf[0];
}

/* (am, as) = comb((am, as), (bm, bs)) */
static inline void xlf_comb_ref(float *am, float *as, float bm, float bs)
{
    float m, x, y;

    if (bm == -INFINITY)
        return;
    if (*am == -INFINITY) {
        *am = bm;
        *as = bs;
        return;
    }
    m = bm > *am ? bm : *am;
    x = *as * expf(*am - m);
    y = bs * expf(bm - m);
    *as = x + y;
    *am = m;
}

/* fold of one row: Pm, Ps, Pf are the row's T partials; the state
 * (mx, s, fin) of the row is updated in place */
static inline void xlf_row_ref(const float *Pm, const float *Ps, const float *Pf, int T, float *mx,
                        float *s, float *fin)
{
    float sm[XLF_LANES], ss[XLF_LANES], sf[XLF_LANES];
    int j, t, d;

    for (j = 0; j < XLF_LANES; j++) {
        sm[j] = -INFINITY;
        ss[j] = 0.0f;
        sf[j] = 0.0f;
        for (t = j; t < T; t += XLF_LANES) {
            xlf_comb_ref(&sm[j], &ss[j], Pm[t], Ps[t]);
            sf[j] = sf[j] + Pf[t];
        }
    }
    for (d = XLF_LANES / 2; d > 0; d >>= 1)
        for (j = 0; j < d; j++) {
            xlf_comb_ref(&sm[j], &ss[j], sm[j + d], ss[j + d]);
            sf[j] = sf[j] + sf[j + d];
        }
    xlf_comb_ref(mx, s, sm[0], ss[0]);
    *fin = *fin + sf[0];
}

#endif /* KUDA_SIM || KUDA_EMU */

#endif /* KUDA_X_CE_P1_H */
