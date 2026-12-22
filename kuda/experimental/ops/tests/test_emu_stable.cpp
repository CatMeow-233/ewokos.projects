/*
 * test_emu_stable.cpp - calibration of the SIMT emulator against the stable
 * packed GEMV kernels q4k_gemvr and q6k_gemvr (kuda/libs/kuda/ops, GPU body
 * as nvcc compiles it, inline-asm MMA macros replaced by x_gpu.h calls).
 *
 * The stable bodies were written and checked on the card upstream; here
 * they run under emulation on random packed weights and must stay inside a
 * derived error bound against a double-precision reference, as must their
 * lane-0 C twins (q4kr_row_dot / q6kr_row_dot).  This calibrates the
 * emulator (fragment layouts of the u4.s4, u8.s8 and s8.s8 MMA, shuffles,
 * barriers, __byte_perm, __float2int_rn) on code it was not written for.
 * It does not claim bit identity with the card: nvcc may contract the float
 * expressions of these stable bodies, the emulator does not.
 *
 * Mutants (each must be detected by the same checks): A fragments with
 * registers 1 and 2 swapped, A of the s8.s8 MMA read as unsigned, a wrong
 * C-fragment column order.
 *
 * Bound per output element (n = K + 32, u = 2^-24, gamma_n = n u / (1 - n u)):
 *   |y - ref| <= gamma_n * sum_k (|P_k| + |M_k|) |x_k|
 *                + sum_b (m_b / (2 LIM)) (1 + gamma_n) sum_{k in b} |P_k|
 *                + 2 u sum_b m_b sum_{k in b} |P_k|
 * where w_k = P_k - M_k (Q4_K: P = d s q, M = dmin m; Q6_K: P = w, M = 0),
 * m_b = max |x| of super-block b and LIM the fixed-point limit of the
 * kernel.  The first term covers every float rounding of a sum of positive
 * and negative parts, the second the rounding of x to fixed point (half a
 * step of m_b / LIM), the third the float scaling of the four radix-256
 * lane partials.  Printed per kernel: the largest err / bound, and the
 * largest err against the plain form gamma_K sum|w x| + sum_b
 * m_b / (2 LIM) sum |w|.  The plain form is also checked (emulated body
 * against the double reference, and against the twin with twice the plain
 * form); it is not derived for the min terms of Q4_K, so a failure there
 * says the form is too tight, not necessarily that the body is wrong.
 */
#define KUDA_EMU_STABLE 1
#include "emu_test.h"
#include "x_gpu.h"

#include <time.h>

/* 0 = the PTX layout; 1..3 = mutants of the MMA macros below */
static int g_mut = 0;

static inline void emu_mma_mut(int kind, int c[4], const uint32_t a_in[4], const uint32_t b[2],
                               const int z4[4])
{
    uint32_t a[4] = {a_in[0], a_in[1], a_in[2], a_in[3]};
    if (g_mut == 1) {
        a[1] = a_in[2];
        a[2] = a_in[1];
    }
    if (g_mut == 2 && kind == emu::MMA_S8S8_16832)
        kind = emu::MMA_U8S8_16832; /* wrong signedness of A (the int8 scales) */
    emu::mma(kind, c, a, b, z4);
    if (g_mut == 3) {
        int t = c[0];
        c[0] = c[1];
        c[1] = t;
    }
}

#define EMU_STABLE_MMA(kind, d, a, b, c) emu_mma_mut((kind), (d), (a), (b), (c))
#include "stable_mma.h"
#include "stable/q4k_gemv.cu"
#include "stable/q6k_gemv.cu"

static double now_s()
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static uint16_t rand_half(EmuRng &r, int e_lo, int e_hi)
{
    unsigned e = (unsigned)(e_lo + (int)(r.u32() % (unsigned)(e_hi - e_lo + 1)));
    return (uint16_t)((e << 10) | (r.u32() & 0x3ffu));
}

static double half_d(uint16_t h)
{
    return (double)__half2float(__ushort_as_half(h));
}

/* ggml get_scale_min_k4 */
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

struct RowRef {
    double ref = 0;     /* sum w x in double */
    double absum = 0;   /* sum (|P| + |M|) |x| */
    double plain = 0;   /* sum |w x| */
    double quant_p = 0; /* sum_b m_b / (2 LIM) sum |P| */
    double lane_p = 0;  /* sum_b 2 u m_b sum |P| */
    double quant_w = 0; /* sum_b m_b / (2 LIM) sum |w| (plain form) */
};

static void block_terms(RowRef &o, double mb, double sp, double sw, double lim)
{
    o.quant_p += mb * sp / (2.0 * lim);
    o.lane_p += 2.0 * 0x1p-24 * mb * sp;
    o.quant_w += mb * sw / (2.0 * lim);
}

static double max_abs(const float *x, int n)
{
    double m = 0;
    for (int k = 0; k < n; k++)
        m = std::max(m, std::fabs((double)x[k]));
    return m;
}

/* Q4_K packed (upload layout [group][super-block][16 headers][quants]) */
static void q4_ref(const uint8_t *W, const float *x, int N, int K, std::vector<RowRef> &out)
{
    int nb = K / 256;
    out.assign((size_t)N, RowRef());
    for (int row = 0; row < N; row++) {
        int rg = row >> 4, gr = row & 15, half = gr >> 3;
        RowRef &o = out[(size_t)row];
        for (int b = 0; b < nb; b++) {
            const uint8_t *G = W + ((size_t)rg * nb + b) * 2304;
            const uint8_t *blk = G + gr * 16;
            double d = half_d((uint16_t)(blk[0] | (blk[1] << 8)));
            double dmin = half_d((uint16_t)(blk[2] | (blk[3] << 8)));
            double sp = 0, sw = 0;
            for (int j = 0; j < 8; j++) {
                int s, m;
                q4_scale_min(blk + 4, j, &s, &m);
                for (int l = 0; l < 32; l++) {
                    int lane = (gr & 7) * 4 + l / 8;
                    uint8_t q = G[256 + (j / 2) * 512 + half * 256 + lane * 8 + (l & 7)];
                    int v = (j & 1) ? (q >> 4) : (q & 15);
                    double P = d * s * v, M = dmin * m, w = P - M;
                    double xv = x[b * 256 + j * 32 + l];
                    o.ref += w * xv;
                    o.absum += (std::fabs(P) + std::fabs(M)) * std::fabs(xv);
                    o.plain += std::fabs(w * xv);
                    sp += std::fabs(P);
                    sw += std::fabs(w);
                }
            }
            block_terms(o, max_abs(x + b * 256, 256), sp, sw, (double)T4_LIM);
        }
    }
}

/* Q6_K packed ([group][super-block][16 x 16 scales][16 d][quants]) */
static void q6_ref(const uint8_t *W, const float *x, int N, int K, std::vector<RowRef> &out)
{
    int nb = K / 256;
    out.assign((size_t)N, RowRef());
    for (int row = 0; row < N; row++) {
        int rg = row >> 4, gr = row & 15, half = gr >> 3;
        RowRef &o = out[(size_t)row];
        for (int b = 0; b < nb; b++) {
            const uint8_t *G = W + ((size_t)rg * nb + b) * 3360;
            double d = half_d((uint16_t)(G[256 + gr * 2] | (G[257 + gr * 2] << 8)));
            double sp = 0;
            for (int nh = 0; nh < 2; nh++)
                for (int slot = 0; slot < 4; slot++)
                    for (int l = 0; l < 32; l++) {
                        int sc = (int8_t)G[gr * 16 + nh * 8 + l / 16 + 2 * slot];
                        int off = ((gr & 7) * 4 + (l >> 3)) * 8 + (l & 7);
                        uint8_t ql = G[288 + (nh * 2 + (slot & 1)) * 512 + half * 256 + off];
                        uint8_t qh = G[2336 + nh * 512 + half * 256 + off];
                        int v = ((slot >> 1) ? (ql >> 4) : (ql & 15)) | (((qh >> (2 * slot)) & 3) << 4);
                        double w = d * sc * (v - 32);
                        double xv = x[b * 256 + nh * 128 + slot * 32 + l];
                        o.ref += w * xv;
                        o.absum += std::fabs(w * xv);
                        o.plain += std::fabs(w * xv);
                        sp += std::fabs(w);
                    }
            block_terms(o, max_abs(x + b * 256, 256), sp, sp, (double)T6_LIM);
        }
    }
}

static double gamma_n(double n)
{
    double u = 0x1p-24;
    return n * u / (1.0 - n * u);
}

static void rate(const std::vector<RowRef> &ref, const float *y, int N, int K, double &worst, int &bad,
                 double *tplain)
{
    double g = gamma_n(K + 32.0), gk = gamma_n((double)K);
    for (int i = 0; i < N; i++) {
        const RowRef &o = ref[(size_t)i];
        double err = std::fabs((double)y[i] - o.ref);
        double bound = g * o.absum + (1.0 + g) * o.quant_p + o.lane_p;
        double r = bound > 0 ? err / bound : (err > 0 ? 1e30 : 0);
        if (!(r <= 1.0))
            bad++;
        worst = std::max(worst, r);
        if (tplain) {
            double bp = gk * o.plain + o.quant_w;
            *tplain = std::max(*tplain, bp > 0 ? err / bp : 0);
        }
    }
}

enum { KQ4 = 0, KQ6 = 1 };

/* stable launch geometry of w_gemv (llm.c): warps = min(ceil(N/16), 512),
 * block 512; Q6_K with 144..256 groups and aligned pointers: 2-D split ks=2 */
static void geometry(int kern, int N, emu::Config &c)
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

/* Runs one shape; returns 1 when emulation and twin both stay in the bound. */
static int run_case(int kern, int N, int K, uint64_t seed, int nseeds, bool report, double *t_emu)
{
    const char *kn = kern == KQ4 ? "q4k_gemvr" : "q6k_gemvr";
    int nb = K / 256, groups = (N + 15) / 16;
    size_t gb = kern == KQ4 ? 2304 : 3360;
    size_t wbytes = (size_t)groups * (size_t)nb * gb;
    uint8_t *W = (uint8_t *)emu::galloc(wbytes);
    float *x = (float *)emu::galloc((size_t)K * 4);
    float *y = (float *)emu::galloc((size_t)N * 4);
    float *y0 = (float *)malloc((size_t)N * 4);
    EmuRng r(seed);
    for (size_t i = 0; i < wbytes; i++)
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
    /* x: mostly N(0,1), some super-blocks scaled up or down by 2^+-6 and a
     * few exact zeros, so m_b varies across blocks */
    for (int k = 0; k < K; k++) {
        float v = r.normal();
        int b = k / 256;
        if (b % 3 == 1)
            v *= 64.0f;
        else if (b % 3 == 2)
            v *= 1.0f / 64.0f;
        if ((r.u32() & 63) == 0)
            v = 0.0f;
        x[k] = v;
    }
    std::vector<RowRef> ref;
    if (kern == KQ4)
        q4_ref(W, x, N, K, ref);
    else
        q6_ref(W, x, N, K, ref);
    /* twins */
    std::vector<float> tw((size_t)N);
    for (int i = 0; i < N; i++)
        tw[(size_t)i] = kern == KQ4 ? q4kr_row_dot(W, x, i, nb) : q6kr_row_dot(W, x, i, nb);
    int ok = 1;
    double wt = 0, we = 0, tplain = 0, wvt = 0;
    int bt = 0, be = 0, bvt = 0;
    rate(ref, tw.data(), N, K, wt, bt, nullptr);
    emu::Config c;
    geometry(kern, N, c);
    c.name = kn;
    for (int s = 0; s < nseeds; s++) {
        c.seed = seed * 1000 + (uint64_t)s;
        double t0 = now_s();
        emu::Result res = kern == KQ4 ? emu::launch(c, q4k_gemvr, (const uint8_t *)W, (const float *)x, y, N, K)
                                      : emu::launch(c, q6k_gemvr, (const uint8_t *)W, (const float *)x, y, N, K);
        double dt = now_s() - t0;
        if (t_emu)
            *t_emu = dt;
        if (!res.ok) {
            if (report)
                emu_check(0, "%s N=%d K=%d 種子 %llu：%s", kn, N, K, (unsigned long long)c.seed, res.msg.c_str());
            ok = 0;
            break;
        }
        rate(ref, y, N, K, we, be, &tplain);
        /* against the twin: gamma_K sum|w x| + sum_b m_b / (2 LIM) sum|w|, twice
         * (both sides carry their own rounding) */
        for (int i = 0; i < N; i++) {
            const RowRef &o = ref[(size_t)i];
            double bplain = 2.0 * (gamma_n((double)K) * o.plain + o.quant_w);
            double d = std::fabs((double)y[i] - (double)tw[(size_t)i]);
            double q = bplain > 0 ? d / bplain : (d > 0 ? 1e30 : 0);
            if (!(q <= 1.0))
                bvt++;
            wvt = std::max(wvt, q);
        }
        if (s == 0) {
            memcpy(y0, y, (size_t)N * 4);
        } else if (memcmp(y0, y, (size_t)N * 4) != 0) {
            if (report)
                emu_check(0, "%s N=%d K=%d：不同的 CTA 順序（種子 %llu）結果不同（沒有 atomic 的核心應該逐位元相同）", kn, N,
                          K, (unsigned long long)c.seed);
            ok = 0;
        }
    }
    if (report) {
        emu_check(bt == 0, "%s 的 C 對應版本（lane 0 純量）N=%d K=%d：%d 個元素超出誤差界，最大 誤差/誤差界 = %.3g", kn, N, K,
                  bt, wt);
        emu_check(ok && be == 0,
                  "%s 的 GPU 本體在模擬器上 N=%d K=%d（grid %u×%u，block 512，%d 種 CTA 順序）：%d 個元素超出誤差界，最大 誤差/誤差界 = %.3g（簡單形式 γ_K·Σ|wx| + Σ m_b/(2·LIM)·Σ|w| 的比值 %.3g）",
                  kn, N, K, c.grid.x, c.grid.y, nseeds, be, we, tplain);
        emu_check(ok && bvt == 0 && tplain <= 1.0,
                  "%s N=%d K=%d：模擬器上的 GPU 本體與 C 對應版本相差在 2·(γ_K·Σ|wx| + Σ m_b/(2·LIM)·Σ|w|) 之內（%d 個元素超出，最大比值 %.3g），對雙精度參考也在簡單形式之內（比值 %.3g）",
                  kn, N, K, bvt, wvt, tplain);
    }
    ok = ok && bt == 0 && be == 0 && bvt == 0;
    emu::gfree(W);
    emu::gfree(x);
    emu::gfree(y);
    free(y0);
    return ok;
}

int main(int argc, char **argv)
{
    g_emu_verbose = argc > 1 && !strcmp(argv[1], "-v");
    static const int shapes[][2] = {{16, 256}, {40, 512}, {64, 768}, {128, 2048}, {33, 1024}};
    for (int kern = 0; kern < 2; kern++)
        for (const auto &sh : shapes)
            run_case(kern, sh[0], sh[1], 11u + (unsigned)sh[0] + (unsigned)sh[1], 3, true, nullptr);
    /* 2-D split-K geometry of q6k_gemvr (144..256 groups) at a smaller K */
    run_case(KQ6, 2304, 256, 77u, 2, true, nullptr);

    /* mutants of the MMA emulation: every one must break the bound */
    static const char *mname[] = {"", "A 片段的暫存器 1 與 2 對調", "s8.s8 的 A 當成無號",
                                  "C 片段的兩欄對調"};
    for (g_mut = 1; g_mut <= 3; g_mut++) {
        int k4 = run_case(KQ4, 64, 512, 5u, 1, false, nullptr);
        int k6 = run_case(KQ6, 64, 512, 5u, 1, false, nullptr);
        if (g_mut == 2)
            EMU_CHECK(!k6, "變異「%s」：q6k_gemvr 超出誤差界（被抓到）", mname[g_mut]);
        else
            EMU_CHECK(!k4 && !k6, "變異「%s」：q4k_gemvr 與 q6k_gemvr 都超出誤差界（被抓到；q4k %s、q6k %s）",
                      mname[g_mut], k4 ? "沒抓到" : "抓到", k6 ? "沒抓到" : "抓到");
    }
    g_mut = 0;

    /* speed: a 4096 x 4096 GEMV of each kind */
    for (int kern = 0; kern < 2; kern++) {
        double t = 0;
        run_case(kern, 4096, 4096, 4242u, 1, true, &t);
        printf("模擬器耗時：%s 4096×4096 一次 %.2f 秒（CPU 上的模擬時間，不是顯卡的速度）\n",
               kern == KQ4 ? "q4k_gemvr" : "q6k_gemvr", t);
        EMU_CHECK(t < 60.0, "%s 4096×4096 在模擬器上 60 秒內跑完（%.2f 秒）", kern == KQ4 ? "q4k_gemvr" : "q6k_gemvr", t);
    }
    return emu_summary("emu_stable");
}
