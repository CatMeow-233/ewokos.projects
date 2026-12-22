/*
 * test_x_attn_emu.cpp - emulator test of the GPU body of x_attn_split
 * (kuda/experimental/ops/x_attn_split.cu).
 *
 *   1. xa_exp, the kernel's own exp: bit-identical to the independent
 *      xar_exp of x_attn_ref.h on a dense sample of [-87.5, 0] (every 61st
 *      float bit pattern, about 18 million points) plus the special values;
 *      its error against exp() in double over [-86, 0] is measured and
 *      printed (XA_EXP_ALL=1 in the environment: every float of the range).
 *   2. The GPU body in the emulator against xar_attn (the documented order,
 *      written independently): bit identity for G = 1..8, hd = 64, 80, 96,
 *      128 (and 4..60 for the 8- and 16-lane layouts), 1..8 warps, 1..64
 *      splits, contexts of 1 to 8192 positions, empty splits; plus the
 *      derived error bound against attention in double (x_attn_ref.h).
 *   3. The merge ticket: random CTA orders with 1..8 resident CTAs and
 *      preemption, all bit-identical; the ticket adversary (park_ppm: the
 *      drawing CTA's other threads wait until nothing else can run) on a
 *      NaN-filled record area; repeated launches on the same
 *      workspace (graph replay: the counters are back to 0 after every
 *      launch, the next launch is correct without a memset); the plen read
 *      from device memory (plen_dev).
 *   4. Very large scores (|score| up to about 1e18): no NaN, bit identity,
 *      and the one-hot limit gives the V row of the best position exactly.
 *   5. Invalid shapes write nothing.
 *
 * Mutants (compile with -DXA_MUTANT=n; each must make this test fail):
 * 1 counter not reset, 2 merge from the merging CTA's own record, 3
 * ascending butterfly, 4 positions of a pair swapped, 5 ticket off by one,
 * 6 exp coefficient changed, 7 missing barrier before the CTA merge, 9 split
 * end not clamped to plen, 10 stream combine operands swapped, 11 missing
 * __syncthreads between the record stores and the ticket (needs the ticket
 * adversary of section 3: sequentially consistent memory and random
 * scheduling alone essentially never expose it).
 *
 * Optional argument: a directory (module-test convention, ignored) or -v.
 */
#include "emu_test.h"
#include "../x_attn_split.cu"
#include "x_attn_ref.h"

#include <math.h>
#include <stdlib.h>
#include <vector>

static double g_eps_e = 0.0;   /* measured relative error of the exp, x2 */

/* ---- 1. exp ---------------------------------------------------------------- */
static double ulps(float y, double e)
{
    if (e == 0.0)
        return y == 0.0f ? 0.0 : INFINITY;
    int ex;
    frexp(e, &ex);
    double ulp = ldexp(1.0, ex - 24);   /* ulp of a float in [2^(ex-1), 2^ex) */
    return fabs((double)y - e) / ulp;
}

static void test_exp()
{
    const int all = getenv("XA_EXP_ALL") && getenv("XA_EXP_ALL")[0] == '1';
    const uint32_t step = all ? 1u : 61u;
    /* negative floats: bit patterns 0x80000000 (-0) .. bits(-87.5) */
    uint32_t top;
    float lim = -87.5f;
    memcpy(&top, &lim, 4);
    unsigned long long n = 0, diff = 0, nr = 0;
    double maxu = 0.0, maxrel = 0.0;
    float worst = 0.0f;
    for (uint32_t b = 0x80000000u; b <= top; b += step) {
        float x;
        memcpy(&x, &b, 4);
        float y = xa_exp(x), z = xar_exp(x);
        uint32_t yb, zb;
        memcpy(&yb, &y, 4);
        memcpy(&zb, &z, 4);
        n++;
        diff += yb != zb;
        if (x >= -86.0f) {
            double e = exp((double)x);
            double u = ulps(y, e), r = fabs((double)y - e) / e;
            nr++;
            if (u > maxu) {
                maxu = u;
                worst = x;
            }
            if (r > maxrel)
                maxrel = r;
        }
        if (top - b < step)
            break;
    }
    EMU_CHECK(diff == 0, "xa_exp 與獨立寫的 xar_exp 逐位元相同（%llu 個點，每 %u 個位元樣式取一個，%llu 個不同）",
              n, step, diff);
    printf("      xa_exp 對 double exp 的誤差，[-86, 0] 內 %llu 個點：最多 %.3f ulp（x = %a），相對 %.3e\n",
           nr, maxu, (double)worst, maxrel);
    EMU_CHECK(maxu <= 2.0, "xa_exp 在 [-86, 0] 的誤差不超過 2 ulp（量到 %.3f ulp）", maxu);
    g_eps_e = 2.0 * maxrel;
    if (g_eps_e < ldexp(1.0, -23))
        g_eps_e = ldexp(1.0, -23);
    float nanv = NAN;
    EMU_CHECK(xa_exp(0.0f) == 1.0f && xa_exp(-0.0f) == 1.0f && xa_exp(-86.0001f) == 0.0f &&
                  xa_exp(-INFINITY) == 0.0f && isnan(xa_exp(nanv)) && xa_exp(-86.0f) > 0.0f,
              "xa_exp 特殊值：exp(±0) = 1、x < -86 與 -inf 給 0、NaN 給 NaN、exp(-86) > 0");
    /* monotone and normal (no subnormal output) over the sample */
    int mono = 1, normal = 1;
    float prev = 1.0f;
    for (uint32_t b = 0x80000000u; b <= top; b += 997u) {
        float x;
        memcpy(&x, &b, 4);
        float y = xa_exp(x);
        mono &= y <= prev;
        prev = y;
        normal &= y == 0.0f || fabsf(y) >= 1.17549435e-38f;
        if (top - b < 997u)
            break;
    }
    EMU_CHECK(mono && normal, "xa_exp 在取樣點上單調不增，輸出不是 0 就是正規數（沒有次正規數）");
}

/* ---- 2. kernel cases ------------------------------------------------------- */
struct Case {
    int kv, G, hd, plen, nsplit, nw;
    float qmul;          /* scale of q (large scores) */
    int seeds;           /* emulator seeds (CTA orders) */
    int resident;
    unsigned preempt;
    uint64_t data_seed;
    unsigned park = 0;   /* ticket adversary (emu::Config::park_ppm) */
};

static size_t ws_bytes(int kv, int G, int hd, int nsplit)
{
    size_t R = (size_t)G * hd + (size_t)((2 * G + 3) & ~3);
    return 4 * ((size_t)((kv + 3) & ~3) + (size_t)kv * nsplit * R);
}

struct Bufs {
    float *q, *K, *V, *out, *ws;
    int *pd;
    size_t nq, nkv;
};

static void fill(Bufs &b, const Case &c)
{
    EmuRng rng(c.data_seed);
    int heads = c.kv * c.G;
    for (size_t i = 0; i < b.nq; i++)
        b.q[i] = rng.normal() * c.qmul;
    for (size_t i = 0; i < b.nkv; i++) {
        b.K[i] = rng.normal();
        b.V[i] = rng.normal() * (i % 13 == 0 ? 8.0f : 1.0f);
    }
    (void)heads;
}

static Bufs alloc(const Case &c, size_t ws_extra_splits = 0)
{
    Bufs b;
    int heads = c.kv * c.G;
    b.nq = (size_t)heads * c.hd;
    b.nkv = (size_t)c.plen * c.kv * c.hd;
    b.q = (float *)emu::galloc(b.nq * 4);
    b.K = (float *)emu::galloc(b.nkv * 4);
    b.V = (float *)emu::galloc(b.nkv * 4);
    b.out = (float *)emu::galloc(b.nq * 4);
    int ns = c.nsplit > (int)ws_extra_splits ? c.nsplit : (int)ws_extra_splits;
    b.ws = (float *)emu::galloc(ws_bytes(c.kv, c.G, c.hd, ns), 0);
    b.pd = (int *)emu::galloc(4, 0);
    fill(b, c);
    return b;
}

static void release(Bufs &b)
{
    emu::gfree(b.q);
    emu::gfree(b.K);
    emu::gfree(b.V);
    emu::gfree(b.out);
    emu::gfree(b.ws);
    emu::gfree(b.pd);
}

static emu::Result run(const Case &c, Bufs &b, uint64_t seed, int plen_arg, const int *pd)
{
    emu::Config cfg;
    cfg.grid = dim3((unsigned)(c.kv * c.nsplit));
    cfg.block = dim3((unsigned)(32 * c.nw));
    cfg.seed = seed;
    cfg.resident = c.resident;
    cfg.preempt_ppm = c.preempt;
    cfg.park_ppm = c.park;
    cfg.name = "x_attn_split";
    memset(b.out, 0xff, b.nq * 4);
    int heads = c.kv * c.G;
    float scale = 1.0f / sqrtf((float)c.hd);
    return emu::launch(cfg, x_attn_split, (const float *)b.q, (const float *)b.K,
                       (const float *)b.V, b.out, heads, c.kv, c.hd, plen_arg, 9999, scale,
                       b.ws, c.nsplit, pd);
}

static int counters_zero(const Bufs &b, int kv)
{
    const unsigned *cnt = (const unsigned *)(const void *)b.ws;
    int ok = 1;
    for (int i = 0; i < kv; i++)
        ok &= cnt[i] == 0;
    return ok;
}

/* statistics of the error against double */
static double g_max_ratio = 0.0, g_max_rel_scale = 0.0;

/* compare with the reference; returns 1 when all bits agree and the bound holds */
static int check_case(const Case &c, Bufs &b, const char *tag, int check_bound = 1)
{
    int heads = c.kv * c.G;
    float scale = 1.0f / sqrtf((float)c.hd);
    std::vector<float> ref(b.nq);
    xar_attn(b.q, b.K, b.V, ref.data(), heads, c.kv, c.hd, c.plen, scale, c.nsplit, c.nw);
    size_t bad = 0, nan = 0;
    for (size_t i = 0; i < b.nq; i++) {
        uint32_t x, y;
        memcpy(&x, &b.out[i], 4);
        memcpy(&y, &ref[i], 4);
        bad += x != y;
        nan += isnan(b.out[i]);
    }
    int ok = EMU_CHECK(bad == 0 && nan == 0,
                       "%s：kv %d、G %d、hd %d、plen %d、%d 段、%d warp：與文件順序的主機實作逐位元相同（%zu 個不同，%zu 個 NaN）",
                       tag, c.kv, c.G, c.hd, c.plen, c.nsplit, c.nw, bad, nan);
    if (!check_bound)
        return ok;
    std::vector<double> dref(b.nq), bnd(b.nq), mag(b.nq);
    xar_attn_double(b.q, b.K, b.V, dref.data(), heads, c.kv, c.hd, c.plen, scale);
    xar_bound(b.q, b.K, b.V, dref.data(), bnd.data(), heads, c.kv, c.hd, c.plen, scale, c.nsplit,
              c.nw, g_eps_e);
    xar_scale(b.q, b.K, b.V, mag.data(), heads, c.kv, c.hd, c.plen, scale);
    double worst = 0.0, wrel = 0.0;
    for (size_t i = 0; i < b.nq; i++) {
        double e = fabs((double)b.out[i] - dref[i]);
        double r = e / bnd[i];
        if (r > worst)
            worst = r;
        if (mag[i] > 0 && e / mag[i] > wrel)
            wrel = e / mag[i];
    }
    if (worst > g_max_ratio)
        g_max_ratio = worst;
    if (c.qmul <= 1.0f && wrel > g_max_rel_scale)
        g_max_rel_scale = wrel;
    ok &= EMU_CHECK(worst <= 1.0, "%s：對 double 的誤差在推導的界內（最大 誤差/界 = %.3e，誤差/Σw|v| = %.3e）", tag,
                    worst, wrel);
    return ok;
}

static void one(const Case &c, const char *tag)
{
    Bufs b = alloc(c);
    emu::Result r = run(c, b, c.data_seed * 7 + 1, c.plen, nullptr);
    if (emu_expect_ok(r, tag)) {
        check_case(c, b, tag);
        EMU_CHECK(counters_zero(b, c.kv), "%s：發射後計數器都回到 0", tag);
    }
    std::string why;
    EMU_CHECK(emu::canaries_ok(&why), "%s：沒有越界寫入（%s）", tag, why.c_str());
    release(b);
}

static void test_matrix()
{
    EmuRng rng(2024);
    static const int hds[4] = { 64, 80, 96, 128 };
    int n = 0;
    for (int G = 1; G <= 8; G++) {
        for (int hi = 0; hi < 4; hi++) {
            for (int rep = 0; rep < 2; rep++) {
                Case c;
                c.kv = 1 + (int)(rng.u32() % 3);
                c.G = G;
                c.hd = hds[hi];
                c.plen = 1 + (int)(rng.u32() % (rep ? 300u : 40u));
                c.nsplit = 1 + (int)(rng.u32() % (rep ? 12u : 5u));
                c.nw = 1 + (int)(rng.u32() % 8u);
                c.qmul = 1.0f;
                c.seeds = 1;
                c.resident = 1 + (int)(rng.u32() % 4u);
                c.preempt = 0;
                c.data_seed = 100 + (uint64_t)n;
                one(c, "形狀");
                n++;
            }
        }
    }
    /* the 8- and 16-lane layouts (hd <= 64) and odd sizes */
    static const int small[6] = { 4, 16, 32, 36, 48, 60 };
    for (int i = 0; i < 6; i++) {
        Case c = { 2, 1 + i % 8, small[i], 50 + 17 * i, 1 + i % 4, 1 + (i * 3) % 8, 1.0f, 1, 2, 0,
                   (uint64_t)(300 + i) };
        one(c, "小 hd");
    }
}

/* every plen 1..40 with 8 splits (many empty splits), and 64 splits */
static void test_plen_sweep()
{
    int all = 1;
    for (int plen = 1; plen <= 40; plen++) {
        for (int v = 0; v < 2; v++) {
            Case c = { 1, 4, v ? 128 : 64, plen, v ? 64 : 8, v ? 1 : 2, 1.0f, 1, 3, 0,
                       (uint64_t)(500 + plen * 2 + v) };
            Bufs b = alloc(c);
            emu::Result r = run(c, b, 77 + (uint64_t)plen, plen, nullptr);
            int heads = c.kv * c.G;
            std::vector<float> ref(b.nq);
            xar_attn(b.q, b.K, b.V, ref.data(), heads, c.kv, c.hd, c.plen, 1.0f / sqrtf((float)c.hd),
                     c.nsplit, c.nw);
            all &= r.ok && memcmp(ref.data(), b.out, b.nq * 4) == 0 && counters_zero(b, c.kv);
            release(b);
        }
    }
    EMU_CHECK(all, "plen 1..40（8 段 hd 64 與 64 段 hd 128，含空的段）全部逐位元相同、計數器歸零");
}

static void test_long()
{
    Case cs[] = {
        { 1, 4, 128, 1024, 42, 8, 1.0f, 1, 4, 0, 900 },
        { 1, 8, 64, 4096, 64, 4, 1.0f, 1, 8, 0, 901 },
        { 1, 1, 128, 8192, 16, 8, 1.0f, 1, 8, 0, 902 },
        { 2, 5, 96, 2049, 21, 8, 1.0f, 1, 6, 0, 903 },
        { 1, 3, 80, 8192, 64, 8, 1.0f, 1, 8, 0, 904 },
    };
    for (const Case &c : cs)
        one(c, "長上下文");
}

/* ---- 3. ticket ----------------------------------------------------------- */
static void test_orders()
{
    Case c = { 2, 3, 96, 777, 13, 4, 1.0f, 1, 1, 0, 1234 };
    Bufs b = alloc(c);
    std::vector<float> first(b.nq);
    int same = 1, okr = 1, zero = 1;
    for (int s = 0; s < 24; s++) {
        c.resident = 1 + s % 8;
        c.preempt = s % 3 == 0 ? 0u : s % 3 == 1 ? 2000u : 50000u;
        emu::Result r = run(c, b, 4000u + (uint64_t)s, c.plen, nullptr);
        okr &= r.ok;
        if (s == 0) {
            memcpy(first.data(), b.out, b.nq * 4);
            check_case(c, b, "CTA 順序（種子 0）");
        }
        same &= memcmp(first.data(), b.out, b.nq * 4) == 0;
        zero &= counters_zero(b, c.kv);
    }
    EMU_CHECK(okr && same && zero,
              "24 個種子（隨機 CTA 順序、1..8 個 CTA 交錯、隨機搶先）結果逐位元相同，計數器每次歸零");
    release(b);
    /* G = 8, hd = 128, 1-warp CTAs, many splits: more CTAs than resident slots */
    Case d = { 1, 8, 128, 333, 40, 1, 1.0f, 1, 8, 20000, 1235 };
    Bufs e = alloc(d);
    int same2 = 1;
    std::vector<float> f0(e.nq);
    for (int s = 0; s < 8; s++) {
        emu::Result r = run(d, e, 9000u + (uint64_t)s, d.plen, nullptr);
        same2 &= r.ok;
        if (s == 0) {
            memcpy(f0.data(), e.out, e.nq * 4);
            check_case(d, e, "CTA 順序 G 8");
        }
        same2 &= memcmp(f0.data(), e.out, e.nq * 4) == 0 && counters_zero(e, d.kv);
    }
    EMU_CHECK(same2, "G 8、40 段、8 個種子逐位元相同");
    release(e);
}

/* Ticket adversary: after the ticket atomic the drawing CTA's other threads
 * are parked until nothing else can run, so the last CTA of the KV head
 * merges while the parked CTA is as far behind as the protocol allows.  The
 * record area is filled with NaN before every launch: a record read before
 * all of its threads stored it shows up as a NaN or a wrong bit.  Mutant 11
 * (no __syncthreads between the record stores and the ticket) fails here. */
static void test_ticket_adversary()
{
    Case cs[] = {
        { 2, 3, 96, 777, 13, 4, 1.0f, 1, 2, 0, 1301 },
        { 1, 4, 64, 500, 8, 8, 1.0f, 1, 4, 0, 1302 },
        { 3, 2, 128, 300, 5, 2, 1.0f, 1, 8, 0, 1303 },
        { 1, 8, 80, 640, 20, 1, 1.0f, 1, 3, 0, 1304 },
    };
    int all = 1;
    uint64_t parks = 0;
    for (Case c : cs) {
        Bufs b = alloc(c);
        const int heads = c.kv * c.G;
        std::vector<float> ref(b.nq);
        xar_attn(b.q, b.K, b.V, ref.data(), heads, c.kv, c.hd, c.plen, 1.0f / sqrtf((float)c.hd),
                 c.nsplit, c.nw);
        const size_t cntb = 4 * (size_t)((c.kv + 3) & ~3);
        const size_t wsb = ws_bytes(c.kv, c.G, c.hd, c.nsplit);
        for (int s = 0; s < 6; s++) {
            c.park = s % 3 == 2 ? 300000u : 1000000u;
            c.preempt = s & 1 ? 3000u : 0u;
            memset((char *)b.ws + cntb, 0xff, wsb - cntb);   /* records: NaN */
            emu::Result r = run(c, b, 7100u + (uint64_t)s * 13u, c.plen, nullptr);
            parks += r.parks;
            int ok = r.ok && memcmp(ref.data(), b.out, b.nq * 4) == 0 && counters_zero(b, c.kv);
            if (!ok && g_emu_verbose)
                printf("      對手排程失敗：kv %d G %d hd %d %d 段 種子 %d（%s）\n", c.kv, c.G, c.hd,
                       c.nsplit, s, r.msg.c_str());
            all &= ok;
        }
        release(b);
    }
    EMU_CHECK(parks > 0, "ticket 對手排程確實停住了 CTA（%llu 次）", (unsigned long long)parks);
    EMU_CHECK(all, "ticket 對手排程（抽號後同 CTA 其他執行緒停住到其他 CTA 都結束或阻塞；紀錄區先填 NaN）：4 種形狀 × 6 個種子逐位元相同、計數器歸零");
}

/* repeated launches on one workspace: plen and the split count change, the
 * workspace is never cleared (graph replay relies on the reset) */
static void test_replay()
{
    Case c = { 3, 2, 64, 1000, 64, 4, 1.0f, 1, 4, 3000, 77 };
    Bufs b = alloc(c, 64);
    static const int plens[6] = { 1000, 999, 1000, 17, 640, 1000 };
    static const int splits[6] = { 64, 64, 64, 9, 1, 33 };
    int all = 1;
    for (int i = 0; i < 6; i++) {
        Case d = c;
        d.plen = plens[i];
        d.nsplit = splits[i];
        emu::Result r = run(d, b, 31 + (uint64_t)i, d.plen, nullptr);
        int heads = d.kv * d.G;
        std::vector<float> ref(b.nq);
        xar_attn(b.q, b.K, b.V, ref.data(), heads, d.kv, d.hd, d.plen, 1.0f / sqrtf((float)d.hd),
                 d.nsplit, d.nw);
        int ok = r.ok && memcmp(ref.data(), b.out, b.nq * 4) == 0 && counters_zero(b, d.kv);
        EMU_CHECK(ok, "重播 %d：plen %d、%d 段，同一個工作區不清除，結果逐位元相同、計數器歸零", i, d.plen,
                  d.nsplit);
        all &= ok;
    }
    (void)all;
    /* plen from device memory: the plen argument is wrong on purpose */
    *b.pd = 700;
    emu::Result r = run(c, b, 5, 3, b.pd);
    int heads = c.kv * c.G;
    std::vector<float> ref(b.nq);
    xar_attn(b.q, b.K, b.V, ref.data(), heads, c.kv, c.hd, 700, 1.0f / sqrtf((float)c.hd), c.nsplit,
             c.nw);
    EMU_CHECK(r.ok && memcmp(ref.data(), b.out, b.nq * 4) == 0 && counters_zero(b, c.kv),
              "plen_dev：位置從裝置記憶體讀（700，參數給 3），結果與 plen 700 的主機實作逐位元相同");
    release(b);
}

/* ---- 4. large scores ------------------------------------------------------ */
static void test_large()
{
    static const float muls[5] = { 30.0f, 300.0f, 3.0e4f, 1.0e9f, 1.0e18f };
    for (int i = 0; i < 5; i++) {
        Case c = { 1, 4, 128, 300, 7, 4, muls[i], 1, 3, 0, (uint64_t)(700 + i) };
        Bufs b = alloc(c);
        emu::Result r = run(c, b, 3, c.plen, nullptr);
        char tag[64];
        snprintf(tag, sizeof tag, "大分數（q × %g）", (double)muls[i]);
        if (emu_expect_ok(r, tag)) {
            /* the bound is only informative while the score error is small */
            check_case(c, b, tag, muls[i] <= 300.0f);
            if (muls[i] >= 3.0e4f) {
                /* one-hot: the best position's V row, exactly, when the
                 * score gap is far above the score error */
                int heads = c.kv * c.G, exact = 1, tested = 0;
                float scale = 1.0f / sqrtf((float)c.hd);
                for (int h = 0; h < heads; h++) {
                    double b1 = -INFINITY, b2 = -INFINITY, ax = 0.0;
                    int arg = 0;
                    for (int p = 0; p < c.plen; p++) {
                        double s = 0.0, a = 0.0;
                        for (int d = 0; d < c.hd; d++) {
                            double t = (double)b.K[(size_t)p * c.hd + d] * b.q[(size_t)h * c.hd + d];
                            s += t;
                            a += fabs(t);
                        }
                        s *= scale;
                        if (a * scale > ax)
                            ax = a * scale;
                        if (s > b1) {
                            b2 = b1;
                            b1 = s;
                            arg = p;
                        } else if (s > b2) {
                            b2 = s;
                        }
                    }
                    if (b1 - b2 < 200.0 + 1e-5 * ax)
                        continue;
                    tested++;
                    exact &= memcmp(b.out + (size_t)h * c.hd, b.V + (size_t)arg * c.hd, (size_t)c.hd * 4) == 0;
                }
                EMU_CHECK(exact, "%s：分數差距遠大於誤差的 %d 個頭，輸出正好是最高分位置的 V 列", tag, tested);
            }
        }
        release(b);
    }
}

/* ---- 5. refusal ------------------------------------------------------------ */
static void test_refuse()
{
    struct { int heads, kv, hd, nsplit, grid, block; const char *what; } bad[] = {
        { 9, 1, 64, 1, 1, 128, "G 9" },
        { 6, 4, 64, 1, 4, 128, "heads 不是 kv 的倍數" },
        { 4, 1, 132, 1, 1, 128, "hd 132" },
        { 4, 1, 66, 1, 1, 128, "hd 不是 4 的倍數" },
        { 4, 1, 64, 65, 65, 128, "65 段" },
        { 4, 1, 64, 4, 3, 128, "grid 與段數不符" },
        { 4, 1, 64, 1, 1, 288, "9 個 warp" },
        { 4, 1, 64, 1, 1, 100, "block 不是 32 的倍數" },
    };
    int all = 1;
    for (auto &t : bad) {
        int hd = t.hd;
        size_t nq = (size_t)t.heads * hd, nkv = (size_t)8 * t.kv * hd;
        float *q = (float *)emu::galloc(nq * 4, 0), *K = (float *)emu::galloc(nkv * 4, 0);
        float *V = (float *)emu::galloc(nkv * 4, 0), *out = (float *)emu::galloc(nq * 4);
        float *ws = (float *)emu::galloc(1 << 16, 0);
        emu::Config cfg;
        cfg.grid = dim3((unsigned)t.grid);
        cfg.block = dim3((unsigned)t.block);
        cfg.name = "x_attn_split";
        emu::Result r = emu::launch(cfg, x_attn_split, (const float *)q, (const float *)K,
                                    (const float *)V, out, t.heads, t.kv, hd, 8, 8, 0.125f, ws,
                                    t.nsplit, (const int *)nullptr);
        int untouched = 1;
        for (size_t i = 0; i < nq; i++) {
            uint32_t u;
            memcpy(&u, &out[i], 4);
            untouched &= u == 0xffffffffu;
        }
        all &= r.ok && untouched;
        if (!(r.ok && untouched))
            printf("      拒絕失敗：%s（%s）\n", t.what, r.msg.c_str());
        emu::gfree(q);
        emu::gfree(K);
        emu::gfree(V);
        emu::gfree(out);
        emu::gfree(ws);
    }
    EMU_CHECK(all, "不支援的形狀（G 9、heads 不整除、hd 132 或不是 4 的倍數、65 段、grid 不符、9 個 warp、block 不是 32 的倍數）一個值都不寫");
}

int main(int argc, char **argv)
{
    g_emu_verbose = argc > 1 && !strcmp(argv[1], "-v");
    test_exp();
    test_matrix();
    test_plen_sweep();
    test_long();
    test_orders();
    test_ticket_adversary();
    test_replay();
    test_large();
    test_refuse();
    printf("      對 double：最大 誤差/界 = %.3e；常態資料的最大 誤差/Σw|v| = %.3e\n", g_max_ratio,
           g_max_rel_scale);
    return emu_summary("x_attn_emu");
}
