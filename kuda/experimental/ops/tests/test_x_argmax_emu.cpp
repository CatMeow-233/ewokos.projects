/*
 * test_x_argmax_emu.cpp - the GPU body of x_argmax.cu in the SIMT emulator,
 * against
 *   1. a host copy of the rule of argmax_f32.cu's GPU body (bv = -FLT_MAX,
 *      bi = INT_MAX; take v when v > bv or v == bv && i < bi; 0 when
 *      nothing was taken), and
 *   2. the stable argmax_f32 GPU body itself, run in the emulator (one CTA
 *      of 1024 threads, as llm.c launches it),
 * for vocabularies 32000, 128256 and 151936 and small n, with planted ties
 * (also between -0 and +0), NaN, -inf, +inf, -FLT_MAX, all-NaN / all -inf
 * inputs, misaligned x (scalar path) and several random CTA orders with
 * interleaving and preemption.  Index identity is required.  Consecutive
 * launches on the same ws check the reset (graph replay).
 *
 * Two of three launches run with the emulator's ticket adversary
 * (park_ppm), which parks a CTA right after a global atomic until nothing
 * else can run.
 *
 * Mutants (runtime-selected under X_AM_MUTANTS): -0 not merged with +0,
 * ties keep the highest index, -inf allowed, the first CTA publishes, the
 * ticket drawn before the CTA's own atomicMax.
 */
#define KUDA_EMU_STABLE 1
#define X_AM_MUTANTS 1
#include "emu_test.h"
#include "x_gpu.h"

int g_x_am_mut = 0;

#include "../x_argmax.cu"
#include "stable/argmax_f32.cu"

#include <float.h>

static float bf(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int rule(const float *v, int n)
{
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    for (int i = 0; i < n; i++)
        if (v[i] > bv || (v[i] == bv && i < bi)) {
            bv = v[i];
            bi = i;
        }
    return bi == 0x7fffffff ? 0 : bi;
}

enum { P_PLAIN, P_TIES, P_ZERO, P_NAN, P_NINF, P_ALLNAN, P_ALLNINF, P_FMAX, P_INF, P_NPAT };
static const char *pname[] = {"一般", "相同值", "±0", "NaN", "-inf", "全部 NaN", "全部 -inf", "-FLT_MAX",
                              "+inf"};

static void fill(float *x, int n, int pat, EmuRng &r)
{
    for (int i = 0; i < n; i++)
        x[i] = r.normal() * 4.0f;
    int m = n / 7 + 1;
    switch (pat) {
    case P_TIES: {
        /* a few maxima of equal value, plus many equal smaller ones */
        float top = 30.0f + (float)(r.u32() % 4);
        for (int k = 0; k < 5; k++)
            x[r.u32() % (unsigned)n] = top;
        for (int k = 0; k < m; k++)
            x[r.u32() % (unsigned)n] = 1.0f;
        break;
    }
    case P_ZERO:
        for (int i = 0; i < n; i++)
            x[i] = -fabsf(x[i]) - 1.0f;
        for (int k = 0; k < 6; k++)
            x[r.u32() % (unsigned)n] = (k & 1) ? 0.0f : -0.0f;
        break;
    case P_NAN:
        for (int k = 0; k < m; k++)
            x[r.u32() % (unsigned)n] = bf(0x7fc00000u | (r.u32() & 0x3fffffu) | ((r.u32() & 1) << 31));
        x[0] = bf(0x7fc00001u);
        break;
    case P_NINF:
        for (int i = 0; i < n; i++)
            x[i] = (r.u32() & 3) ? -INFINITY : -1e30f;
        break;
    case P_ALLNAN:
        for (int i = 0; i < n; i++)
            x[i] = bf(0x7f800001u + (r.u32() & 0xffffu));
        break;
    case P_ALLNINF:
        for (int i = 0; i < n; i++)
            x[i] = (r.u32() & 1) ? -INFINITY : bf(0xffc00000u);
        break;
    case P_FMAX:
        for (int i = 0; i < n; i++)
            x[i] = (r.u32() & 1) ? -INFINITY : -FLT_MAX;
        break;
    case P_INF:
        for (int k = 0; k < 3; k++)
            x[r.u32() % (unsigned)n] = INFINITY;
        break;
    default:
        break;
    }
}

static emu::Result run_x(const float *x, int n, int *out, unsigned long long *ws, int grid,
                         uint64_t seed)
{
    emu::Config c;
    c.grid = dim3((unsigned)grid);
    c.block = dim3(256);
    c.seed = seed;
    c.raw_shared = false;
    c.resident = 1 + (int)(seed % 5);
    c.preempt_ppm = (seed & 1) ? 3000 : 0;
    c.park_ppm = (seed % 3) ? 1000000u : 0u;   /* ticket adversary */
    c.name = "x_argmax";
    return emu::launch(c, x_argmax, x, n, out, ws);
}

static int run_stable(const float *x, int n, int *out)
{
    emu::Config c;
    c.grid = dim3(1);
    c.block = dim3(1024);
    c.seed = 5;
    c.name = "argmax_f32";
    emu::Result r = emu::launch(c, argmax_f32, x, n, out);
    return r.ok;
}

/* returns 1 when every case matched */
static int sweep(bool report, int nseeds_big)
{
    static const int ns[] = {32000, 128256, 151936, 1, 3, 4, 5, 257, 1023, 4097};
    int all = 1;
    float *buf = (float *)emu::galloc((size_t)151936 * 4 + 16);
    int *out = (int *)emu::galloc(16);
    int *outs = (int *)emu::galloc(16);
    unsigned long long *ws = (unsigned long long *)emu::galloc(16, 0);
    for (int ni = 0; ni < (int)(sizeof ns / sizeof ns[0]); ni++) {
        int n = ns[ni];
        for (int pat = 0; pat < P_NPAT; pat++) {
            /* the mutant sweeps use the small sizes only; the large
             * vocabularies run the value patterns that occur in logits */
            if (n > 5000 && !report)
                continue;
            if (n > 40000 && pat != P_PLAIN && pat != P_TIES && pat != P_ZERO && pat != P_NAN)
                continue;
            EmuRng r(1000u * (unsigned)n + (unsigned)pat);
            /* aligned (float4 path) and misaligned by one float (scalar) */
            for (int mis = 0; mis < 2; mis++) {
                float *x = buf + mis;
                if (mis && n > 40000 && pat != P_PLAIN)
                    continue;
                fill(x, n, pat, r);
                int want = rule(x, n);
                int st = -1;
                int st_ok = run_stable(x, n, outs);
                st = *outs;
                int seeds = n > 5000 ? nseeds_big : 4;
                int ok = st_ok && st == want;
                std::string why;
                if (!ok)
                    why = "穩定版 argmax_f32 本體和規則不一致";
                for (int s = 0; s < seeds && ok; s++) {
                    /* up to 70 CTAs, at most a few more than there are
                     * 256-element chunks (idle CTAs still take a ticket) */
                    int gmax = n / 256 + 3 < 70 ? n / 256 + 3 : 70;
                    int grid = (int)(1 + (r.u32() % (unsigned)gmax));
                    *out = -7;
                    emu::Result res = run_x(x, n, out, ws, grid, 77u * (unsigned)n + (unsigned)s);
                    if (!res.ok) {
                        ok = 0;
                        why = res.msg;
                    } else if (*out != want || ws[0] != 0 || ws[1] != 0) {
                        ok = 0;
                        char b[160];
                        snprintf(b, sizeof b, "得到 %d，應為 %d（grid %d，ws %llx/%llu）", *out, want, grid,
                                 (unsigned long long)ws[0], (unsigned long long)ws[1]);
                        why = b;
                        ws[0] = ws[1] = 0;
                    }
                }
                if (report)
                    emu_check(ok, "x_argmax n=%d（%s%s）：索引和 argmax_f32 規則、模擬器上的 argmax_f32 本體都相同（%d 種 grid 與 CTA 順序）%s%s",
                              n, pname[pat], mis ? "，x 沒對齊 16 位元組" : "", seeds, ok ? "" : "；", why.c_str());
                all &= ok;
            }
        }
    }
    emu::gfree(buf);
    emu::gfree(out);
    emu::gfree(outs);
    emu::gfree(ws);
    return all;
}

int main(int argc, char **argv)
{
    g_emu_verbose = argc > 1 && !strcmp(argv[1], "-v");
    sweep(true, 3);

    /* n <= 0 and the reset: 0 out, ws stays clean */
    {
        int *out = (int *)emu::galloc(16);
        unsigned long long *ws = (unsigned long long *)emu::galloc(16, 0);
        float *x = (float *)emu::galloc(16);
        x[0] = 1.0f;
        *out = 9;
        emu::Result r = run_x(x, 0, out, ws, 3, 1);
        EMU_CHECK(r.ok && *out == 0 && ws[0] == 0 && ws[1] == 0, "x_argmax n=0：輸出 0，ws 保持歸零");
        emu::gfree(out);
        emu::gfree(ws);
        emu::gfree(x);
    }

    static const char *mn[] = {"", "-0 沒有當成 +0", "相同值留下最大索引", "-inf 可以被選", "第一個 CTA 就公布結果",
                               "先抽號再 atomicMax"};
    for (g_x_am_mut = 1; g_x_am_mut <= 5; g_x_am_mut++) {
        int ok = sweep(false, 3);
        EMU_CHECK(!ok, "變異「%s」被抓到", mn[g_x_am_mut]);
    }
    g_x_am_mut = 0;
    return emu_summary("x_argmax_emu");
}
