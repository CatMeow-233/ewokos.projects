/*
 * test_x_ce_p1_emu.cpp - the GPU bodies of x_ce_p1_tile.cu and x_lse_fold.cu
 * in the SIMT emulator, against the documented operation order of
 * x_ce_p1.h, compared BIT FOR BIT:
 *
 *   logits   z = fmaf over k ascending from +0 (the rule of x_gemm_tile.h,
 *            i.e. what x_gemm_nt computes on the card under contraction);
 *   tile     xcp_row_ref on each row's in-range columns of each 32-wide tile;
 *   fold     xlf_row_ref (256 lanes, strided fold, fixed tree, combine into
 *            the running state).
 *
 * Checked per case: the partial table (maxima and sums of rows without a
 * non-finite logit; the flag of every row: +0 or NaN), the target logit zy
 * (written only for targets inside the chunk), the stored logits when Z is
 * given (none written when Z is NULL), the folded state (mx, s, fin) and
 * guard floats behind every output.  Shapes are ragged (M, N, K not
 * multiples of 64 / 32 / 16, sizes 1, K = 0, a chunk offset), with
 * non-finite inputs, all-equal logits (ties in the max tree) and
 * T > 256 partials per row for the fold.  Grids: one CTA per tile / row and
 * a smaller grid-stride grid; several CTA orders, interleavings and
 * preemption.  A launch with block 128 must write nothing.
 * A sensitivity check: a plain left-to-right tile sum must differ from the
 * documented tree in at least one case, so the bitwise comparison can see
 * an order change.
 */
#include "emu_test.h"

#include "../x_ce_p1_tile.cu"
#include "../x_lse_fold.cu"

#include <string>
#include <vector>

static uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static float bitsf(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static const uint32_t SENT = 0x7fc0beefu;   /* untouched-output sentinel */
static const size_t GUARD = 5;

static float *gbuf(size_t n)
{
    float *p = (float *)emu::galloc((n + GUARD) * 4);
    for (size_t i = 0; i < n + GUARD; i++)
        p[i] = bitsf(SENT);
    return p;
}

enum { V_RAND, V_NONFINITE, V_EQUAL };

struct pcase {
    int M, N, K, off, vals;
};

static emu::Result launch_tile(const float *A, const float *B, float *Z, int M, int N, int K,
                               const int *y, int off, float *P, float *zy, unsigned grid,
                               unsigned block, uint64_t seed)
{
    emu::Config c;
    c.grid = dim3(grid);
    c.block = dim3(block);
    c.seed = seed;
    c.raw_shared = false;
    c.resident = 1 + (int)(seed % 3);
    c.preempt_ppm = (seed & 1) ? 2000 : 0;
    c.name = "x_ce_p1_tile";
    return emu::launch(c, x_ce_p1_tile, A, B, Z, M, N, K, y, off, P, zy);
}

static emu::Result launch_fold(const float *P, int rows, int T, float *mx, float *s, float *fin,
                               unsigned grid, unsigned block, uint64_t seed)
{
    emu::Config c;
    c.grid = dim3(grid);
    c.block = dim3(block);
    c.seed = seed;
    c.raw_shared = false;
    c.resident = 1 + (int)(seed % 3);
    c.preempt_ppm = (seed & 1) ? 2000 : 0;
    c.name = "x_lse_fold";
    return emu::launch(c, x_lse_fold, P, rows, T, mx, s, fin);
}

static bool same(const float *a, const float *b, size_t n, std::string *why, const char *what)
{
    for (size_t i = 0; i < n; i++)
        if (fbits(a[i]) != fbits(b[i])) {
            if (why && why->empty()) {
                char t[160];
                snprintf(t, sizeof t, "%s 第 %zu 個 %08x，應為 %08x", what, i, fbits(a[i]),
                         fbits(b[i]));
                *why = t;
            }
            return false;
        }
    return true;
}

static int g_order_seen;   /* cases where a left-to-right sum differs from the tree */

static void one_case(const pcase &g)
{
    const int M = g.M, N = g.N, K = g.K, off = g.off;
    const int T = (N + XCP_TW - 1) / XCP_TW;
    const size_t nA = (size_t)M * K, nB = (size_t)N * K, nZ = (size_t)M * N, nP = (size_t)3 * M * T;
    EmuRng r(7919u * (unsigned)M + 131u * (unsigned)N + (unsigned)K + 17u * (unsigned)g.vals);
    float *A = (float *)emu::galloc((nA ? nA : 1) * 4), *B = (float *)emu::galloc((nB ? nB : 1) * 4);
    int *y = (int *)emu::galloc((size_t)M * sizeof(int));
    for (size_t i = 0; i < nA; i++)
        A[i] = g.vals == V_EQUAL ? 0.0f : r.normal();
    for (size_t i = 0; i < nB; i++)
        B[i] = g.vals == V_EQUAL ? (i % 2 ? -1.0f : 1.0f) : r.normal();
    if (g.vals == V_NONFINITE && nA > 2 && nB > 2) {
        A[(size_t)(r.u32() % (unsigned)M) * K + r.u32() % (unsigned)K] = INFINITY;
        B[r.u32() % nB] = bitsf(0x7fc00000u);
    }
    for (int m = 0; m < M; m++)   /* about half the targets inside [off, off + N) */
        y[m] = (r.u32() & 1) ? off + (int)(r.u32() % (unsigned)N) : off + N + (int)(r.u32() % 7);

    /* host reference */
    std::vector<float> Zr(nZ), Pr(nP), zyr((size_t)M, bitsf(SENT));
    std::vector<uint8_t> flag((size_t)M, 0);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++)
                acc = std::fmaf(A[(size_t)m * K + k], B[(size_t)n * K + k], acc);
            Zr[(size_t)m * N + n] = acc;
            if (!std::isfinite(acc))
                flag[m] = 1;
        }
    for (int m = 0; m < M; m++) {
        for (int t = 0; t < T; t++) {
            int nv = N - t * XCP_TW < XCP_TW ? N - t * XCP_TW : XCP_TW;
            const float *z = &Zr[(size_t)m * N + (size_t)t * XCP_TW];
            float tm, ts, tf, plain = 0.0f;
            xcp_row_ref(z, nv, &tm, &ts, &tf);
            Pr[(size_t)m * T + t] = tm;
            Pr[(size_t)M * T + (size_t)m * T + t] = ts;
            Pr[(size_t)2 * M * T + (size_t)m * T + t] = tf;
            for (int c = 0; c < nv; c++)
                plain = plain + expf(z[c] - tm);
            if (!flag[m] && fbits(plain) != fbits(ts))
                g_order_seen++;
        }
        if (y[m] - off >= 0 && y[m] - off < N)
            zyr[(size_t)m] = Zr[(size_t)m * N + (y[m] - off)];
    }

    const unsigned tiles = (unsigned)(((M + 63) / 64) * T);
    const unsigned grids[2] = {tiles, tiles > 3 ? 3u : 1u};
    static const char *const gname[2] = {"每個分塊一個 CTA", "較小的 grid（grid-stride）"};
    char tag[96];
    snprintf(tag, sizeof tag, "M=%d N=%d K=%d off=%d%s", M, N, K, off,
             g.vals == V_NONFINITE ? "（含 inf、NaN）" : g.vals == V_EQUAL ? "（logits 全部相等）" : "");
    for (int gi = 0; gi < 2; gi++)
        for (int store = 0; store < 2; store++) {
            float *Z = gbuf(nZ), *P = gbuf(nP), *zy = gbuf((size_t)M);
            emu::Result res = launch_tile(A, B, store ? Z : nullptr, M, N, K, y, off, P, zy, grids[gi], 256,
                                          37u * (unsigned)gi + (unsigned)store + (unsigned)K);
            std::string why;
            bool ok = res.ok;
            if (!res.ok)
                why = res.msg;
            for (int m = 0; ok && m < M; m++) {
                for (int t = 0; t < T; t++) {
                    size_t at = (size_t)m * T + t, mt = (size_t)M * T;
                    float tf = P[2 * mt + at], wf = Pr[2 * mt + at];
                    bool fok = (std::isnan(tf) && std::isnan(wf)) || fbits(tf) == fbits(wf);
                    if (!fok) {
                        ok = false;
                        why = "旗標不同";
                    } else if (!std::isnan(wf) && (fbits(P[at]) != fbits(Pr[at]) ||
                                                   fbits(P[mt + at]) != fbits(Pr[mt + at]))) {
                        ok = false;
                        char t2[120];
                        snprintf(t2, sizeof t2, "第 %d 列第 %d 塊：max %08x/%08x sum %08x/%08x", m, t,
                                 fbits(P[at]), fbits(Pr[at]), fbits(P[mt + at]), fbits(Pr[mt + at]));
                        why = t2;
                    }
                }
            }
            ok = ok && same(zy, zyr.data(), (size_t)M, &why, "zy");
            if (store)
                ok = ok && same(Z, Zr.data(), nZ, &why, "Z");
            else
                for (size_t i = 0; ok && i < nZ; i++)
                    ok = fbits(Z[i]) == SENT;
            for (size_t i = 0; ok && i < GUARD; i++)
                ok = fbits(Z[nZ + i]) == SENT && fbits(P[nP + i]) == SENT && fbits(zy[(size_t)M + i]) == SENT;
            emu_check(ok, "x_ce_p1_tile %s，%s，%s：和 x_ce_p1.h 的順序逐位元相同%s%s", tag, gname[gi],
                      store ? "存 logits" : "Z = NULL", ok ? "" : "；", why.c_str());
            emu::gfree(Z);
            emu::gfree(P);
            emu::gfree(zy);
        }
    {
        /* block 128: documented no-op */
        float *P = gbuf(nP), *zy = gbuf((size_t)M);
        emu::Result res = launch_tile(A, B, nullptr, M, N, K, y, off, P, zy, tiles, 128, 3);
        bool ok = res.ok;
        for (size_t i = 0; ok && i < nP + GUARD; i++)
            ok = fbits(P[i]) == SENT;
        for (size_t i = 0; ok && i < (size_t)M + GUARD; i++)
            ok = fbits(zy[i]) == SENT;
        emu_check(ok, "x_ce_p1_tile %s，block 128：什麼都不寫", tag);
        emu::gfree(P);
        emu::gfree(zy);
    }

    /* the fold of the reference table into a running state */
    {
        std::vector<float> mxr((size_t)M), sr((size_t)M), fr((size_t)M);
        float *P = gbuf(nP), *mx = gbuf((size_t)M), *s = gbuf((size_t)M), *fin = gbuf((size_t)M);
        memcpy(P, Pr.data(), nP * 4);
        for (int m = 0; m < M; m++) {
            /* half the rows start from a previous chunk's state */
            mxr[m] = (m % 2) ? -INFINITY : 3.0f * r.normal();
            sr[m] = (m % 2) ? 0.0f : 1.0f + (float)(r.u32() % 100);
            fr[m] = 0.0f;
            mx[m] = mxr[m];
            s[m] = sr[m];
            fin[m] = fr[m];
        }
        for (int m = 0; m < M; m++)
            xlf_row_ref(&Pr[(size_t)m * T], &Pr[(size_t)M * T + (size_t)m * T],
                        &Pr[(size_t)2 * M * T + (size_t)m * T], T, &mxr[m], &sr[m], &fr[m]);
        emu::Result res = launch_fold(P, M, T, mx, s, fin, M > 2 ? 2u : 1u, 256, 11u + (unsigned)M);
        std::string why;
        bool ok = res.ok;
        if (!res.ok)
            why = res.msg;
        for (int m = 0; ok && m < M; m++) {
            bool fok = (std::isnan(fin[m]) && std::isnan(fr[m])) || fbits(fin[m]) == fbits(fr[m]);
            if (!fok || (!std::isnan(fr[m]) && (fbits(mx[m]) != fbits(mxr[m]) || fbits(s[m]) != fbits(sr[m])))) {
                ok = false;
                char t2[120];
                snprintf(t2, sizeof t2, "第 %d 列：mx %08x/%08x s %08x/%08x", m, fbits(mx[m]), fbits(mxr[m]),
                         fbits(s[m]), fbits(sr[m]));
                why = t2;
            }
        }
        for (size_t i = 0; ok && i < GUARD; i++)
            ok = fbits(mx[(size_t)M + i]) == SENT && fbits(s[(size_t)M + i]) == SENT &&
                 fbits(fin[(size_t)M + i]) == SENT;
        emu_check(ok, "x_lse_fold %s（T=%d）：和 xlf_row_ref 逐位元相同%s%s", tag, T, ok ? "" : "；", why.c_str());
        emu::gfree(P);
        emu::gfree(mx);
        emu::gfree(s);
        emu::gfree(fin);
    }
    emu::gfree(A);
    emu::gfree(B);
    emu::gfree(y);
}

static const pcase g_cases[] = {
    {1, 1, 1, 0, V_RAND},       {64, 32, 16, 0, V_RAND},    {67, 45, 37, 5, V_RAND},
    {3, 129, 33, 1000, V_RAND}, {5, 70, 0, 0, V_RAND},      {9, 40, 23, 0, V_NONFINITE},
    {66, 33, 4, 2, V_EQUAL},    {2, 8300, 3, 0, V_RAND},    {130, 31, 17, 7, V_NONFINITE},
};

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "-v") == 0)
        g_emu_verbose = 1;
    for (const pcase &g : g_cases)
        one_case(g);
    emu_check(g_order_seen > 0, "靈敏度：由左到右的分塊總和至少在一個分塊和規定的樹狀順序不同（%d 個）",
              g_order_seen);
    return emu_summary("x_ce_p1_emu");
}
