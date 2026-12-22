/*
 * test_x_mv_emu.cpp - the GPU bodies of x_q4k_mv.cu and x_q6k_mv.cu in the
 * SIMT emulator (kuda/experimental/emu), against
 *
 *   1. an independent host implementation of the documented operation order
 *      (scalar, per row and per lane digit; integer sums in int64 with a
 *      check of the int32 bounds the kernel files state): bit identity, for
 *      K in {2048, 4096, 8192, 14336}, ks in {1, 2, 4}, several random CTA
 *      orders (resident CTAs, interleaving, preemption) and grids smaller
 *      than the tile count (persistent loop, cached and uncached digits);
 *   2. a double-precision reference, within the derived bound
 *        B = sum_b (h_b/2) sum|P| + gamma_5 sum|M||x|
 *            + gamma_n [sum_k |P_k| (|x_k| + 16843008.5 h_b)
 *                       + (1 + gamma_5) sum_k |M_k||x_k|] + eta,
 *      n = nb + 16, h_b = 2^-e_b the fixed-point step of super-block b,
 *      w_k = P_k - M_k (Q4_K: P = d s q, M = dmin m; Q6_K: P = w, M = 0).
 *      Derivation: the first term is the rounding of x to the step (half a
 *      step per element, exact otherwise: x * 2^e is a power-of-two
 *      scaling), the second the 32-element float sums of the Q4_K min term
 *      (depth 5).  Every later rounding (int to float, the products, fma,
 *      the item, lane and split sums: at most n per term) is bounded by
 *      gamma_n times the sum of the magnitudes of the lane terms; with the
 *      four balanced digits of X, sum_t 256^t |D_t(X)| <= |X| + 16843008
 *      (256^3 |D_3| <= |X| + 128 (1 + 256 + 65536), |D_t| <= 128), and
 *      h |X| <= |x| + h/2.  eta = 1e-37 covers underflow of tiny products.
 *      The plain form gamma_K sum|w x| + sum_b max(m_b / LIM, 2^-126) / 2
 *      sum|w| with LIM = 2^29 (h_b <= max(m_b / 2^29, 2^-126): the step
 *      stops shrinking below m_b = 2^-97) is checked as well, also on x
 *      where every super-block is that small;
 *   3. the stable q4k_gemvr / q6k_gemvr GPU bodies under emulation, within
 *      the sum of both derived bounds (the stable one as in
 *      test_emu_stable.cpp), reported as the largest ratio; on normal x
 *      only: when every value of a super-block is below about 2^-99 the
 *      stable kernels' float scale LIM / m overflows and they are far off
 *      their own bound (absolute error about 1e-30; upstream code, not
 *      changed here);
 *   4. the fused argmax over matrix 0 (amx, fin): the token equals the
 *      argmax_f32 rule applied to the kernel's own y, and amx[0], amx[1]
 *      are reset;
 *   5. non-finite x (NaN, +inf, -inf in one super-block): every row NaN,
 *      in the GPU body and in the host order (cvt.rni: NaN -> 0,
 *      saturating).
 *
 * Mutants (runtime-selected under X_MV_MUTANTS, absent from real builds),
 * each must be caught: digit words swapped, wrong odd-sub-block scale, lane
 * reduction order, split order, min term dropped, exponent one too large
 * (digit overflow), no wait on the stage, no __syncwarp before the refill,
 * no __syncwarp after quantization, missing x16 of the high nibbles, the
 * Q6_K bias MMA dropped, every Q6_K B fragment live, no __syncthreads
 * before the fused-argmax ticket.  Half of the launches run with the
 * emulator's ticket adversary (park_ppm).
 *
 * Compiled by kuda/experimental/emu/emu_build.sh (C++17, -ffp-contract=off,
 * -DKUDA_EMU).  This file checks the default ring (per-lane cp.async);
 * test_x_mv_bulk_emu.cpp includes it with X_MV_CPASYNC = 0 (cp.async.bulk
 * with mbarriers) and a shorter sweep.
 */
#define KUDA_EMU_STABLE 1
#define X_MV_MUTANTS 1
#include "emu_test.h"
#include "x_gpu.h"

int g_x_mv_mut = 0;

#include "../x_q4k_mv.cu"
#include "../x_q6k_mv.cu"

#include "stable_mma.h"
#include "stable/q4k_gemv.cu"
#include "stable/q6k_gemv.cu"

#include <time.h>

#ifndef XMV_TEST_NAME
#define XMV_TEST_NAME "x_mv_emu"
#define XMV_FULL 1
#endif

enum { KQ4 = 0, KQ6 = 1 };

static double now_s()
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static float h2f_host(uint16_t h)
{
    return __half2float(__ushort_as_half(h));
}

static uint32_t fb(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}
static float bf(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* ------------------------------------------------------------------ data */

static uint16_t rand_half(EmuRng &r, int e_lo, int e_hi)
{
    unsigned e = (unsigned)(e_lo + (int)(r.u32() % (unsigned)(e_hi - e_lo + 1)));
    return (uint16_t)((e << 10) | (r.u32() & 0x3ffu) | ((r.u32() & 7) == 0 ? 0x8000u : 0u));
}

static size_t gbytes(int kern) { return kern == KQ4 ? 2304 : 3360; }

static void fill_w(int kern, uint8_t *W, int groups, int nb, EmuRng &r)
{
    size_t gb = gbytes(kern), n = (size_t)groups * nb * gb;
    for (size_t i = 0; i < n; i++)
        W[i] = (uint8_t)r.u32();
    for (int g = 0; g < groups; g++)
        for (int b = 0; b < nb; b++) {
            uint8_t *G = W + ((size_t)g * nb + b) * gb;
            for (int row = 0; row < 16; row++) {
                if (kern == KQ4) {
                    uint16_t d = rand_half(r, 6, 8), dm = rand_half(r, 6, 8);
                    G[row * 16] = (uint8_t)d;
                    G[row * 16 + 1] = (uint8_t)(d >> 8);
                    G[row * 16 + 2] = (uint8_t)dm;
                    G[row * 16 + 3] = (uint8_t)(dm >> 8);
                } else {
                    uint16_t d = rand_half(r, 6, 8);
                    G[256 + row * 2] = (uint8_t)d;
                    G[257 + row * 2] = (uint8_t)(d >> 8);
                }
            }
        }
}

/* x: N(0,1) with super-block scales 2^-6 .. 2^6, exact zeros, one all-zero
 * super-block, one tiny one (subnormal and near-subnormal values) and one
 * with values near 2^40 */
/* g_xmode != 0 replaces x (see main): 1 all N(0,1) 2^-125, 2 all
 * N(0,1) 2^-110 (every super-block below the 2^-97 clamp of the step),
 * 3 one NaN, 4 one +inf, 5 one -inf (in super-block 1) */
static int g_xmode = 0;

static void fill_x(float *x, int K, EmuRng &r)
{
    if (g_xmode) {
        for (int k = 0; k < K; k++) {
            float v = r.normal();
            x[k] = g_xmode == 1 ? v * 0x1p-125f : g_xmode == 2 ? v * 0x1p-110f : v;
        }
        if (g_xmode >= 3)
            x[(K > 256 ? 256 : 0) + 77] = g_xmode == 3 ? NAN : g_xmode == 4 ? INFINITY : -INFINITY;
        return;
    }
    for (int k = 0; k < K; k++) {
        float v = r.normal();
        int b = k / 256;
        int c = b % 5;
        if (c == 1)
            v *= 64.0f;
        else if (c == 2)
            v *= 1.0f / 64.0f;
        else if (c == 3)
            v *= 0x1p40f;
        if ((r.u32() & 63) == 0)
            v = 0.0f;
        if (b == 4 % (K / 256 > 0 ? K / 256 : 1))
            v = 0.0f;
        if (b == 6 % (K / 256 > 0 ? K / 256 : 1) && b != 4 % (K / 256 > 0 ? K / 256 : 1))
            v = (r.u32() & 1) ? v * 0x1p-130f : v * 0x1p-120f;
        x[k] = v;
    }
}

/* ------------------------------------------- host: the documented order */

/* digits of one super-block (as the kernel quantizes it) */
struct QBlock {
    int X[256];
    int D[4][256];
    float h;          /* 2^-e */
    float S[8];       /* Q4_K min sums */
};

static void quant_block(const float *xb, QBlock &q)
{
    uint32_t m = 0;
    for (int i = 0; i < 256; i++)
        m = std::max(m, fb(xb[i]) & 0x7fffffffu);
    int e = 156 - (int)(m >> 23);
    e = e < 126 ? e : 126;
    float qs = bf((uint32_t)(e + 127) << 23);
    /* NaN or infinity in the block: the step is NaN (x_mv_ring.h) */
    q.h = m >= 0x7f800000u ? bf(0x7fc00000u) : bf((uint32_t)(127 - e) << 23);
    for (int i = 0; i < 256; i++) {
        float p = xb[i] * qs;                 /* exact: power-of-two scaling */
        /* cvt.rni.s32.f32: round half to even, NaN -> 0, saturating */
        if (std::isnan(p))
            q.X[i] = 0;
        else if (p >= 2147483647.0f)
            q.X[i] = 2147483647;
        else if (p <= -2147483648.0f)
            q.X[i] = (int)0x80000000u;
        else
            q.X[i] = (int)nearbyintf(p);
        uint32_t a = ((uint32_t)q.X[i] + 0x80808080u) ^ 0x80808080u;
        for (int n = 0; n < 4; n++)
            q.D[n][i] = (int)(int8_t)(uint8_t)(a >> (8 * n));
    }
    for (int j = 0; j < 8; j++) {
        float p[4];
        for (int t = 0; t < 4; t++) {
            const float *v = xb + j * 32 + t * 8;
            p[t] = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
        }
        q.S[j] = (p[0] + p[1]) + (p[2] + p[3]);
    }
}

static int g_ovf = 0;   /* int32 bound of the kernel violated (should never happen) */
static inline void chk32(long long v)
{
    if (v > 2147483647LL || v < -2147483648LL)
        g_ovf++;
}

static void q4_scale_min(const uint8_t *sc, int j, int *s, int *m)
{
    if (j < 4) {
        *s = sc[j] & 63;
        *m = sc[j + 4] & 63;
    } else {
        *s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        *m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

static inline uint8_t q4_byte(const uint8_t *G, int gr, int j, int l)
{
    int half = gr >> 3, lane = (gr & 7) * 4 + l / 8;
    return G[256 + (j / 2) * 512 + half * 256 + lane * 8 + (l & 7)];
}

/* lane-t contribution of one row and one super-block (Q4_K) */
static float q4_item(const uint8_t *G, int gr, const QBlock &q, int t)
{
    const uint8_t *hd = G + gr * 16;
    long long ae = 0, ao = 0;
    for (int p = 0; p < 4; p++) {
        int s_e, m_e, s_o, m_o;
        q4_scale_min(hd + 4, 2 * p, &s_e, &m_e);
        q4_scale_min(hd + 4, 2 * p + 1, &s_o, &m_o);
        long long ce = 0, co = 0;
        for (int l = 0; l < 32; l++) {
            uint8_t b = q4_byte(G, gr, 2 * p, l);
            ce += (long long)(b & 15) * q.D[t][(2 * p) * 32 + l];
            co += (long long)(b & 0xf0) * q.D[t][(2 * p + 1) * 32 + l];
        }
        chk32(ce);
        chk32(co);
        ae += s_e * ce;
        chk32(ae);
        ao += s_o * co;
        chk32(ao);
    }
    chk32(16 * ae);
    long long P = 16 * ae + ao;
    chk32(P);
    static const float pw[4] = {0x1p-4f, 0x1p4f, 0x1p12f, 0x1p20f};
    float sc = q.h * pw[t];
    float d = h2f_host((uint16_t)(hd[0] | (hd[1] << 8)));
    float dm = h2f_host((uint16_t)(hd[2] | (hd[3] << 8)));
    float term = (d * sc) * (float)(int)P;
    int sa, ma, sb2, mb;
    q4_scale_min(hd + 4, 2 * t, &sa, &ma);
    q4_scale_min(hd + 4, 2 * t + 1, &sb2, &mb);
    float mt = fmaf((float)mb, q.S[2 * t + 1], (float)ma * q.S[2 * t]);
    return fmaf(-dm, mt, term);
}

static inline int q6_code(const uint8_t *G, int gr, int nh, int s, int l)
{
    int half = gr >> 3, lane = (gr & 7) * 4 + (l >> 3);
    int off = lane * 8 + (l & 7);
    uint8_t ql = G[288 + (nh * 2 + (s & 1)) * 512 + half * 256 + off];
    uint8_t qh = G[2336 + nh * 512 + half * 256 + off];
    int v = (s >> 1) ? (ql >> 4) : (ql & 15);
    return v | (((qh >> (2 * s)) & 3) << 4);
}

static float q6_item(const uint8_t *G, int gr, const QBlock &q, int t)
{
    int grp = t >> 1, dl = 2 * (t & 1);
    long long lo = 0, hi = 0;
    for (int nh = 0; nh < 2; nh++)
        for (int s = 0; s < 4; s++) {
            int sig = nh * 4 + s;
            int sc = (int8_t)G[gr * 16 + nh * 8 + 2 * s + grp];
            long long c0 = 0, c1 = 0;
            for (int l = 16 * grp; l < 16 * grp + 16; l++) {
                int u = q6_code(G, gr, nh, s, l);
                c0 += (long long)(u - 32) * q.D[dl][sig * 32 + l];
                c1 += (long long)(u - 32) * q.D[dl + 1][sig * 32 + l];
            }
            chk32(c0);
            chk32(c1);
            lo += sc * c0;
            hi += sc * c1;
            chk32(lo);
            chk32(hi);
        }
    float pw = (t & 1) ? 65536.0f : 1.0f;
    float sc = q.h * pw;
    float d = h2f_host((uint16_t)(G[256 + gr * 2] | (G[257 + gr * 2] << 8)));
    float f = fmaf((float)(int)hi, 256.0f, (float)(int)lo);
    return (d * sc) * f;
}

/* y for one matrix, ks splits, in the kernel's order */
static void host_mv(int kern, const uint8_t *W, const float *x, int N, int K, int ks,
                    float *y)
{
    int nb = K / 256;
    std::vector<QBlock> qb((size_t)nb);
    for (int b = 0; b < nb; b++)
        quant_block(x + b * 256, qb[(size_t)b]);
    size_t gb = gbytes(kern);
    for (int row = 0; row < N; row++) {
        int rg = row >> 4, gr = row & 15;
        float v = 0;
        for (int s = 0; s < ks; s++) {
            int slo = (int)((long long)s * nb / ks), shi = (int)((long long)(s + 1) * nb / ks);
            float ra[4] = {0, 0, 0, 0};
            for (int b = slo; b < shi; b++) {
                const uint8_t *G = W + ((size_t)rg * nb + b) * gb;
                for (int t = 0; t < 4; t++)
                    ra[t] = ra[t] + (kern == KQ4 ? q4_item(G, gr, qb[(size_t)b], t)
                                                 : q6_item(G, gr, qb[(size_t)b], t));
            }
            float R = (ra[0] + ra[1]) + (ra[2] + ra[3]);
            v = s == 0 ? R : v + R;
        }
        y[row] = v;
    }
}

/* ----------------------------------------------- double reference, bound */

struct RowRef {
    double ref = 0;      /* sum w x */
    double bound = 0;    /* derived bound B */
    double plain = 0;    /* gamma_K sum|w x| + sum_b max(m_b/2^29, 2^-126)/2 sum|w| */
    double stab = 0;     /* stable kernel's derived bound (test_emu_stable) */
};

static double gamma_n(double n)
{
    double u = 0x1p-24;
    return n * u / (1.0 - n * u);
}

static void ref_rows(int kern, const uint8_t *W, const float *x, int N, int K,
                     std::vector<RowRef> &out)
{
    int nb = K / 256;
    size_t gb = gbytes(kern);
    double gn = gamma_n(nb + 16.0), g5 = gamma_n(5), gk = gamma_n((double)K);
    double gs = gamma_n(K + 32.0);
    double lim_s = kern == KQ4 ? (double)T4_LIM : (double)T6_LIM;
    out.assign((size_t)N, RowRef());
    for (int row = 0; row < N; row++) {
        int rg = row >> 4, gr = row & 15;
        RowRef &o = out[(size_t)row];
        double quant = 0, pm = 0, mx = 0, pxh = 0, plain_w = 0, plain_wx = 0;
        double st_abs = 0, st_q = 0, st_l = 0;
        for (int b = 0; b < nb; b++) {
            const uint8_t *G = W + ((size_t)rg * nb + b) * gb;
            QBlock q;
            quant_block(x + b * 256, q);
            double h = q.h, mb = 0;
            for (int i = 0; i < 256; i++)
                mb = std::max(mb, std::fabs((double)x[b * 256 + i]));
            double sp = 0, sw = 0;
            for (int i = 0; i < 256; i++) {
                double P, M;
                if (kern == KQ4) {
                    int j = i / 32, l = i % 32, s, m;
                    q4_scale_min(G + gr * 16 + 4, j, &s, &m);
                    uint8_t byte = q4_byte(G, gr, j, l);
                    int v = (j & 1) ? (byte >> 4) : (byte & 15);
                    double d = h2f_host((uint16_t)(G[gr * 16] | (G[gr * 16 + 1] << 8)));
                    double dm = h2f_host((uint16_t)(G[gr * 16 + 2] | (G[gr * 16 + 3] << 8)));
                    P = d * s * v;
                    M = dm * m;
                } else {
                    int nh = i / 128, s = (i / 32) & 3, l = i % 32;
                    int sc = (int8_t)G[gr * 16 + nh * 8 + 2 * s + l / 16];
                    double d = h2f_host((uint16_t)(G[256 + gr * 2] | (G[257 + gr * 2] << 8)));
                    P = d * sc * (q6_code(G, gr, nh, s, l) - 32);
                    M = 0;
                }
                double xv = x[b * 256 + i];
                o.ref += (P - M) * xv;
                sp += std::fabs(P);
                sw += std::fabs(P - M);
                pxh += std::fabs(P) * (std::fabs(xv) + 16843008.5 * h);
                pm += std::fabs(M) * std::fabs(xv);
                plain_wx += std::fabs((P - M) * xv);
                st_abs += (std::fabs(P) + std::fabs(M)) * std::fabs(xv);
            }
            quant += h / 2 * sp;
            /* the step is clamped at 2^-126 (e <= 126): h_b <= max(m_b / 2^29, 2^-126) */
            plain_w += std::max(mb / 0x1p29, 0x1p-126) / 2.0 * sw;
            mx += mb;
            st_q += mb * sp / (2.0 * lim_s);
            st_l += 2.0 * 0x1p-24 * mb * sp;
        }
        (void)mx;
        o.bound = quant + g5 * pm + gn * (pxh + (1 + g5) * pm) + 1e-37;
        o.plain = gk * plain_wx + plain_w;
        o.stab = gs * st_abs + (1 + gs) * st_q + st_l;
    }
}

/* --------------------------------------------------------------- launch */

struct Case {
    int kern;
    int N[3];
    int K, ks, grid;
};

static emu::Result run_kernel(const Case &c, const uint8_t *const *W, float *const *y,
                              const float *x, uint64_t seed, int row0, unsigned long long *amx,
                              int fin)
{
    emu::Config cfg;
    cfg.grid = dim3((unsigned)c.grid);
    cfg.block = dim3(128);
    cfg.seed = seed;
    cfg.raw_shared = false;
    cfg.resident = 1 + (int)(seed % 4);
    cfg.preempt_ppm = (seed % 3 == 0) ? 2000 : 0;
    cfg.park_ppm = (seed % 2) ? 1000000u : 0u;   /* ticket adversary */
    cfg.name = c.kern == KQ4 ? "x_q4k_mv" : "x_q6k_mv";
    if (c.kern == KQ4)
        return emu::launch(cfg, x_q4k_mv, W[0], y[0], c.N[0], W[1], y[1], c.N[1], W[2], y[2],
                           c.N[2], x, c.K, c.ks, row0, amx, fin);
    return emu::launch(cfg, x_q6k_mv, W[0], y[0], c.N[0], W[1], y[1], c.N[1], W[2], y[2],
                       c.N[2], x, c.K, c.ks, row0, amx, fin);
}

struct Bufs {
    const uint8_t *W[3] = {nullptr, nullptr, nullptr};
    float *y[3] = {nullptr, nullptr, nullptr};
    std::vector<float> hy[3];
    std::vector<RowRef> ref[3];
    float *x = nullptr;
};

static void make_bufs(const Case &c, uint64_t seed, Bufs &B, bool refs)
{
    EmuRng r(seed);
    int nb = c.K / 256;
    B.x = (float *)emu::galloc((size_t)c.K * 4);
    fill_x(B.x, c.K, r);
    for (int m = 0; m < 3; m++) {
        if (c.N[m] <= 0)
            continue;
        int groups = (c.N[m] + 15) / 16;
        size_t wb = (size_t)groups * nb * gbytes(c.kern);
        uint8_t *W = (uint8_t *)emu::galloc(wb > 0 ? wb : 16);
        fill_w(c.kern, W, groups, nb, r);
        B.W[m] = W;
        B.y[m] = (float *)emu::galloc((size_t)c.N[m] * 4);
        B.hy[m].resize((size_t)c.N[m]);
        host_mv(c.kern, W, B.x, c.N[m], c.K, c.ks, B.hy[m].data());
        if (refs)
            ref_rows(c.kern, W, B.x, c.N[m], c.K, B.ref[m]);
    }
}

static void free_bufs(Bufs &B)
{
    for (int m = 0; m < 3; m++) {
        if (B.W[m])
            emu::gfree((void *)B.W[m]);
        if (B.y[m])
            emu::gfree(B.y[m]);
        B.W[m] = nullptr;
        B.y[m] = nullptr;
    }
    emu::gfree(B.x);
    B.x = nullptr;
}

/* bit identity of every matrix for nseeds CTA orders; also the bounds once */
static int check_case(const Case &c, uint64_t seed, int nseeds, bool report, double *worst,
                      double *worst_plain)
{
    Bufs B;
    make_bufs(c, seed, B, worst != nullptr);
    const char *kn = c.kern == KQ4 ? "x_q4k_mv" : "x_q6k_mv";
    int ok = 1, firstbad = -1;
    std::string why;
    for (int s = 0; s < nseeds && ok; s++) {
        for (int m = 0; m < 3; m++)
            if (B.y[m])
                memset(B.y[m], 0xff, (size_t)c.N[m] * 4);
        emu::Result r = run_kernel(c, B.W, B.y, B.x, seed * 7919u + (uint64_t)s, 0, nullptr, 0);
        if (!r.ok) {
            ok = 0;
            why = r.msg;
            break;
        }
        for (int m = 0; m < 3 && ok; m++)
            for (int i = 0; i < c.N[m]; i++)
                if (fb(B.y[m][i]) != fb(B.hy[m][(size_t)i]) &&
                    !(std::isnan(B.y[m][i]) && std::isnan(B.hy[m][(size_t)i]))) {
                    ok = 0;
                    firstbad = i;
                    char buf[200];
                    snprintf(buf, sizeof buf, "矩陣 %d 第 %d 列：核心 %a，主機 %a（CTA 順序 %d）", m, i,
                             (double)B.y[m][i], (double)B.hy[m][(size_t)i], s);
                    why = buf;
                    break;
                }
    }
    (void)firstbad;
    if (report)
        emu_check(ok, "%s N=%d/%d/%d K=%d ks=%d grid=%d：GPU 本體與主機的文件順序逐位元相同（%d 種 CTA 順序）%s%s", kn,
                  c.N[0], c.N[1], c.N[2], c.K, c.ks, c.grid, nseeds, ok ? "" : "；", why.c_str());
    if (ok && worst) {
        int bad = 0;
        for (int m = 0; m < 3; m++)
            for (int i = 0; i < c.N[m]; i++) {
                const RowRef &o = B.ref[m][(size_t)i];
                double err = std::fabs((double)B.y[m][i] - o.ref);
                double q = err / o.bound, qp = err / o.plain;
                if (!(q <= 1.0) || !(qp <= 1.0))
                    bad++;
                *worst = std::max(*worst, q);
                *worst_plain = std::max(*worst_plain, qp);
            }
        if (bad)
            ok = 0;
        if (report)
            emu_check(bad == 0, "%s N=%d K=%d ks=%d：對雙精度參考都在推導的誤差界與簡單形式之內（%d 個超出）", kn, c.N[0],
                      c.K, c.ks, bad);
    }
    free_bufs(B);
    return ok;
}

/* ------------------------------------------- against the stable kernels */

static void stable_geometry(int kern, int N, emu::Config &c)
{
    int groups = (N + 15) / 16;
    int warps = groups < 512 ? groups : 512;
    c.block = dim3(512);
    c.grid = dim3((unsigned)((warps * 32 + 511) / 512));
    if (kern == KQ6 && groups >= 144 && groups <= 256) {
        int gpb = 8, ks = 2, nb = (groups + gpb - 1) / gpb;
        c.grid = dim3((unsigned)((nb + ks - 1) / ks), (unsigned)ks);
    }
}

static void vs_stable(int kern, int N, int K, int ks, uint64_t seed)
{
    Case c = {kern, {N, 0, 0}, K, ks, 5};
    Bufs B;
    make_bufs(c, seed, B, true);
    float *ys = (float *)emu::galloc((size_t)N * 4);
    emu::Config cfg;
    stable_geometry(kern, N, cfg);
    cfg.seed = seed;
    cfg.name = kern == KQ4 ? "q4k_gemvr" : "q6k_gemvr";
    emu::Result rs = kern == KQ4 ? emu::launch(cfg, q4k_gemvr, B.W[0], (const float *)B.x, ys, N, K)
                                 : emu::launch(cfg, q6k_gemvr, B.W[0], (const float *)B.x, ys, N, K);
    emu::Result rx = run_kernel(c, B.W, B.y, B.x, seed, 0, nullptr, 0);
    double worst = 0, worst_s = 0;
    int bad = 0;
    for (int i = 0; rs.ok && rx.ok && i < N; i++) {
        const RowRef &o = B.ref[0][(size_t)i];
        double d = std::fabs((double)B.y[0][i] - (double)ys[i]);
        double q = d / (o.bound + o.stab);
        if (!(q <= 1.0))
            bad++;
        worst = std::max(worst, q);
        worst_s = std::max(worst_s, std::fabs((double)ys[i] - o.ref) / o.stab);
    }
    emu_check(rs.ok && rx.ok && bad == 0,
              "%s 對穩定版 %s（兩者都在模擬器上）N=%d K=%d：相差在兩個推導誤差界之和以內（%d 個超出，最大比值 %.3g；穩定版對雙精度參考的比值 %.3g）%s%s",
              kern == KQ4 ? "x_q4k_mv" : "x_q6k_mv", kern == KQ4 ? "q4k_gemvr" : "q6k_gemvr", N, K, bad, worst,
              worst_s, rs.ok ? "" : rs.msg.c_str(), rx.ok ? "" : rx.msg.c_str());
    emu::gfree(ys);
    free_bufs(B);
}

/* --------------------------------------------------------- fused argmax */

static int argmax_rule(const float *v, int n, int base)
{
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    for (int i = 0; i < n; i++)
        if (v[i] > bv || (v[i] == bv && base + i < bi)) {
            bv = v[i];
            bi = base + i;
        }
    return bi == 0x7fffffff ? 0 : bi;
}

static int fused_argmax(int kern, int ks, uint64_t seed, bool report = true)
{
    /* rows with planted ties: copy a few row blocks so equal logits appear */
    Case c = {kern, {80, 0, 0}, 1024, ks, 3};
    Bufs B;
    EmuRng r(seed);
    int nb = c.K / 256;
    B.x = (float *)emu::galloc((size_t)c.K * 4);
    fill_x(B.x, c.K, r);
    int groups = 5;
    size_t gb = gbytes(kern);
    uint8_t *W = (uint8_t *)emu::galloc((size_t)groups * nb * gb);
    fill_w(kern, W, groups, nb, r);
    /* group 3 = group 1: rows 48.. equal rows 16.., the lower index wins */
    memcpy(W + (size_t)3 * nb * gb, W + (size_t)1 * nb * gb, (size_t)nb * gb);
    B.W[0] = W;
    B.y[0] = (float *)emu::galloc(80 * 4);
    unsigned long long *amx = (unsigned long long *)emu::galloc(4 * 8, 0);
    int ok = 1;
    std::string why;
    for (int s = 0; s < 6 && ok; s++) {
        int row0 = s == 5 ? 1000000 : 0;
        emu::Result res = run_kernel(c, B.W, B.y, B.x, seed + s, row0, amx, 1);
        if (!res.ok) {
            ok = 0;
            why = res.msg;
            break;
        }
        int want = argmax_rule(B.y[0], 80, row0);
        int got = (int)(uint32_t)amx[2];
        if (got != want || amx[0] != 0 || amx[1] != 0) {
            ok = 0;
            char buf[160];
            snprintf(buf, sizeof buf, "token %d（應為 %d），amx[0]=%llx amx[1]=%llu", got, want,
                     (unsigned long long)amx[0], (unsigned long long)amx[1]);
            why = buf;
        }
    }
    /* two chunks (fin = 0 then 1) give the argmax of both */
    if (ok) {
        Case c2 = c;
        c2.N[0] = 48;
        float *ya = B.y[0];
        emu::Result r1 = run_kernel(c2, B.W, B.y, B.x, seed + 11, 0, amx, 0);
        std::vector<float> first(ya, ya + 48);
        const uint8_t *W2[3] = {W + (size_t)3 * nb * gb, nullptr, nullptr};
        Case c3 = c;
        c3.N[0] = 32;
        emu::Result r2 = run_kernel(c3, W2, B.y, B.x, seed + 12, 48, amx, 1);
        std::vector<float> all(first);
        all.insert(all.end(), ya, ya + 32);
        int want = argmax_rule(all.data(), 80, 0);
        ok = r1.ok && r2.ok && (int)(uint32_t)amx[2] == want && amx[0] == 0;
        if (!ok)
            why = "兩段（fin=0、fin=1）的結果不對";
    }
    if (report)
        emu_check(ok, "%s ks=%d 合併 argmax：token 等於 argmax_f32 規則套在核心自己的 y 上，amx[0]、amx[1] 歸零%s%s",
                  kern == KQ4 ? "x_q4k_mv" : "x_q6k_mv", ks, ok ? "" : "；", why.c_str());
    emu::gfree(amx);
    free_bufs(B);
    return ok;
}

/* ------------------------------------------------------------- mutants */

static const char *g_mname[] = {
    "",                          "數字字組前後對調",       "奇數子區塊用錯縮放",
    "lane 加總順序改變",          "分段加總順序顛倒",       "去掉最小值項",
    "指數大一（數字溢位）",       "不等待 stage",           "補充前沒有 __syncwarp",
    "量化後沒有 __syncwarp",      "高半位元組少了 ×16",      "Q6_K 少了偏移的 MMA",
    "Q6_K 每個 B 片段都當成有效", "抽號前沒有 __syncthreads（合併 argmax）",
};

int main(int argc, char **argv)
{
    g_emu_verbose = argc > 1 && !strcmp(argv[1], "-v");
    double t0 = now_s();
#if XMV_FULL
    static const int Ks[] = {2048, 4096, 8192, 14336};
    const int nk = 4;
#else
    static const int Ks[] = {2048, 4096};
    const int nk = 2;
#endif
    static const int kss[] = {1, 2, 4};
    for (int kern = 0; kern < 2; kern++) {
        double worst = 0, worst_plain = 0;
        for (int ki = 0; ki < nk; ki++)
            for (int ks : kss) {
                int K = Ks[ki];
                /* 9 (5 for the long K) groups, the last partial, on 2
                 * CTAs: persistent tiles; the smaller K run more CTA
                 * orders */
                Case c = {kern, {K <= 4096 ? 141 : 77, 0, 0}, K, ks, 2};
                int nseeds = K <= 2048 ? 50 : K <= 4096 ? 12 : 4;
#if !XMV_FULL
                nseeds = 6;
#endif
                check_case(c, 100u * (unsigned)K + (unsigned)ks + 31u * (unsigned)kern, nseeds, true, &worst,
                           &worst_plain);
            }
        emu_check(worst <= 1.0 && worst_plain <= 1.0,
                  "%s：對雙精度參考最大 誤差/推導誤差界 = %.3g，誤差/簡單形式 = %.3g",
                  kern == KQ4 ? "x_q4k_mv" : "x_q6k_mv", worst, worst_plain);
        /* three matrices, odd sizes, a grid larger than the tiles, K = 256 */
        Case c3 = {kern, {40, 17, 70}, 768, 4, 9};
        check_case(c3, 555u + (unsigned)kern, 8, true, nullptr, nullptr);
        Case c4 = {kern, {33, 0, 0}, 256, 4, 1};
        check_case(c4, 556u + (unsigned)kern, 8, true, nullptr, nullptr);
        Case c5 = {kern, {64, 64, 0}, 1024, 2, 64};
        check_case(c5, 557u + (unsigned)kern, 8, true, nullptr, nullptr);
    }
    /* every super-block tiny (below the 2^-97 clamp): bit identity, the
     * derived bound and the plain form with the clamp */
    for (int mode = 1; mode <= 2; mode++)
        for (int kern = 0; kern < 2; kern++) {
            g_xmode = mode;
            double w = 0, wp = 0;
            Case c = {kern, {32, 0, 0}, 1024, 2, 2};
            check_case(c, 610u + (unsigned)(mode * 2 + kern), 3, true, &w, &wp);
            emu_check(w <= 1.0 && wp <= 1.0, "%s 全部 x × 2^%d：誤差/推導誤差界 = %.3g，誤差/簡單形式 = %.3g",
                      kern == KQ4 ? "x_q4k_mv" : "x_q6k_mv", mode == 1 ? -125 : -110, w, wp);
        }
    /* non-finite x: every row NaN, as the host order says */
    for (int mode = 3; mode <= 5; mode++)
        for (int kern = 0; kern < 2; kern++) {
            g_xmode = mode;
            Case c = {kern, {48, 0, 0}, 1024, 2, 2};
            Bufs B;
            make_bufs(c, 620u + (unsigned)(mode * 2 + kern), B, false);
            emu::Result r = run_kernel(c, B.W, B.y, B.x, 77u + (unsigned)mode, 0, nullptr, 0);
            int nan = 0, hnan = 0;
            for (int i = 0; i < 48; i++) {
                nan += std::isnan(B.y[0][i]) != 0;
                hnan += std::isnan(B.hy[0][(size_t)i]) != 0;
            }
            emu_check(r.ok && nan == 48 && hnan == 48, "%s x 含 %s：48 列全部是 NaN（主機文件順序 %d 列）%s",
                      kern == KQ4 ? "x_q4k_mv" : "x_q6k_mv", mode == 3 ? "NaN" : mode == 4 ? "+inf" : "-inf",
                      hnan, r.ok ? "" : r.msg.c_str());
            free_bufs(B);
        }
    g_xmode = 0;
    /* vs_stable uses normal x only: the stable kernels are far off when a
     * super-block's max|x| is below about 2^-99 (their float scale LIM/m
     * overflows), see the note at the top */
    vs_stable(KQ4, 64, 2048, 4, 901);
    vs_stable(KQ6, 64, 2048, 4, 902);
    vs_stable(KQ4, 48, 4096, 1, 903);
    vs_stable(KQ6, 48, 4096, 2, 904);
    for (int kern = 0; kern < 2; kern++)
        for (int ks : kss)
            fused_argmax(kern, ks, 1234u + (unsigned)(kern * 10 + ks));
    EMU_CHECK(g_ovf == 0, "主機參考裡沒有任何整數和超出 int32（%d 次）：核心檔寫的界成立", g_ovf);

    /* mutants: each must make some check fail */
#if XMV_FULL
    for (g_x_mv_mut = 1; g_x_mv_mut <= 12; g_x_mv_mut++) {
        int kerns[2] = {KQ4, KQ6};
        int caught = 0;
        for (int kern : kerns) {
            if ((g_x_mv_mut == 2 || g_x_mv_mut == 5 || g_x_mv_mut == 10) && kern == KQ6)
                continue;
            if ((g_x_mv_mut == 11 || g_x_mv_mut == 12) && kern == KQ4)
                continue;
            /* split order: at K = 4096 three of the four splits hold a
             * 2^40-scaled super-block, so their sum order shows */
            Case c = {kern, {141, 0, 0}, g_x_mv_mut == 4 ? 4096 : 2048, g_x_mv_mut == 4 ? 4 : 2, 2};
            double w = 0, wp = 0;
            int ok = check_case(c, 4242u + (unsigned)g_x_mv_mut, 3, false, &w, &wp);
            caught += !ok;
        }
        EMU_CHECK(caught > 0, "變異「%s」被抓到", g_mname[g_x_mv_mut]);
    }
    /* 13: the fused-argmax ticket without the barrier after the warps'
     * atomicMax (ticket adversary of run_kernel) */
    {
        g_x_mv_mut = 13;
        int caught = 0;
        for (int kern = 0; kern < 2; kern++)
            for (int ks : kss)
                for (uint64_t s = 0; s < 4; s++)
                    caught += !fused_argmax(kern, ks, 7000u + 97u * s + (unsigned)(kern * 10 + ks), false);
        EMU_CHECK(caught > 0, "變異「%s」被抓到（%d 次）", g_mname[13], caught);
    }
    g_x_mv_mut = 0;
#endif
    printf("模擬器耗時：%.1f 秒（CPU 上的模擬時間，不是顯卡的速度）\n", now_s() - t0);
    return emu_summary(XMV_TEST_NAME);
}
