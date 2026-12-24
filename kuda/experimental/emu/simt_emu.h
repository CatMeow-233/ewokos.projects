/*
 * simt_emu.h - host SIMT emulator for the GPU bodies of ops_x kernels.
 *
 * Header only, C++17, compiled with the host C++ compiler and
 * -ffp-contract=off.  It runs the real GPU body of a .cu file (the code
 * under #ifndef KUDA_SIM): every CUDA thread is a fiber with its own stack,
 * the CTAs of a launch run in a seeded random order (optionally several at
 * once), and the scheduler picks the next runnable thread at random.  The
 * primitives of ../ops/x_gpu.h and the CUDA names listed there are emulated
 * with the meaning they have on the device:
 *
 *   __syncthreads, __syncwarp    barriers (CTA epoch / warp epoch)
 *   warp collectives             all lanes of the mask must arrive at the
 *                                same kind of collective with the same mask
 *   mma.sync                     exact integer products (mma_emu.h)
 *   cp.async                     destination poisoned and marked pending at
 *                                issue, copied at wait_group
 *   cp.async.bulk + mbarrier     destination pending until a try_wait on
 *                                the barrier lands the copy; a reader must
 *                                have observed the phase completion
 *   atomics, fences              read-modify-write on one OS thread, with
 *                                optional random preemption before each;
 *                                optional ticket adversary (park_ppm)
 *   float intrinsics (_rn)       strict IEEE single operations
 *
 * What is checked (an error stops the launch and is returned in Result):
 *   - shared memory: bounds of the declared array and alignment for every
 *     access width; reads of bytes never written (uninitialised); reads of
 *     bytes whose asynchronous copy has not completed; data races between
 *     threads that no barrier orders (read after write, write after read,
 *     write after write: a missing __syncthreads or __syncwarp); more than
 *     48 KB of shared memory per CTA; plain access to an mbarrier object;
 *   - global memory through x_ldg / x_ld / x_st / atomics / cp.async: the
 *     access must lie inside one allocation made with emu::galloc (or
 *     emu::gregister) and be aligned to its width; allocations end at a
 *     PROT_NONE page (a raw read past the end faults) and carry canary bytes
 *     before the start and in the tail slack (checked after the launch);
 *   - barrier divergence (threads exited while others wait), collective
 *     mismatches, collectives naming exited lanes, deadlocks.
 *
 * Ticket adversary (Config::park_ppm): after a global atomic read-modify-
 * write, the threads of the issuing CTA may be parked: they do not run
 * again until no other thread of the launch can run (every other CTA has
 * exited or is blocked, and no CTA waits for a free slot).  In half of the
 * parks (chosen at random) the issuer itself keeps running, in the other
 * half it is parked with its siblings.  This makes "a sibling warp had not
 * stored its part when the ticket was drawn" a deterministic schedule
 * instead of a rare one:
 * a last-CTA merge then reads the parked CTA's unfinished records; likewise
 * "the ticket was drawn before the CTA's own atomic contribution".  It needs
 * at least two resident CTAs.  Result::parks counts the parks.
 *
 * Not modelled: inter-CTA spinning (a CTA never waits for another CTA's
 * progress; only one-shot tickets such as "last CTA merges" are supported),
 * global-memory races between threads (random interleaving only), memory
 * consistency weaker than sequential, instruction timing.
 *
 * Shared memory in new kernels must be declared with X_SHARED (x_gpu.h):
 * a raw __shared__ does not compile under the emulator.  The stable kernels
 * of kuda/libs/kuda/ops (raw __shared__) are emulated with KUDA_EMU_STABLE
 * defined before including this header: __shared__ then means a static
 * array (unchecked), and only one CTA may be resident at a time.
 *
 * Use (see kuda/experimental/README.md 5.7):
 *     #include "simt_emu.h"
 *     #include "../ops/x_mykernel.cu"
 *     emu::Config cfg; cfg.grid = dim3(n); cfg.block = dim3(256); cfg.seed = s;
 *     emu::Result r = emu::launch(cfg, x_mykernel, dev_ptr, n);
 */
#ifndef KUDA_SIMT_EMU_H
#define KUDA_SIMT_EMU_H

#ifndef __cplusplus
#error "simt_emu.h is C++ (compile the test with the host C++ compiler)"
#endif
#if __cplusplus < 201703L
#error "simt_emu.h needs C++17 (-std=c++17)"
#endif

#ifndef KUDA_EMU
#define KUDA_EMU 1
#endif
#ifdef KUDA_EMU_STABLE
#define KUDA_EMU_RAW_SHARED true
#else
#define KUDA_EMU_RAW_SHARED false
#endif

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <math.h>
#include <float.h>
#include <cmath>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <algorithm>
#include <type_traits>
#include <sys/mman.h>
#include <unistd.h>

#include "mma_emu.h"

#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error "simt_emu.h needs FLT_EVAL_METHOD == 0 (float arithmetic in float)"
#endif

#if defined(__x86_64__) && defined(__ELF__) && !defined(EMU_UCONTEXT)
#define EMU_ASM_SWITCH 1
#else
#include <ucontext.h>
#endif

/* ------------------------------------------------------------------------ */
/* CUDA vector types and launch dimensions                                   */
/* ------------------------------------------------------------------------ */
struct alignas(8) int2 { int x, y; };
struct int3 { int x, y, z; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct uint3 { unsigned x, y, z; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(4) uchar4 { unsigned char x, y, z, w; };
struct alignas(4) char4 { signed char x, y, z, w; };
struct alignas(16) longlong2 { long long x, y; };
struct alignas(16) ulonglong2 { unsigned long long x, y; };
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
static inline int2 make_int2(int x, int y) { return int2{x, y}; }
static inline int3 make_int3(int x, int y, int z) { return int3{x, y, z}; }
static inline int4 make_int4(int x, int y, int z, int w) { return int4{x, y, z, w}; }
static inline uint2 make_uint2(unsigned x, unsigned y) { return uint2{x, y}; }
static inline uint3 make_uint3(unsigned x, unsigned y, unsigned z) { return uint3{x, y, z}; }
static inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w)
{
    return uint4{x, y, z, w};
}
static inline float2 make_float2(float x, float y) { return float2{x, y}; }
static inline float3 make_float3(float x, float y, float z) { return float3{x, y, z}; }
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
static inline uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z,
                                 unsigned char w)
{
    return uchar4{x, y, z, w};
}

namespace emu {

/* ------------------------------------------------------------------------ */
/* errors                                                                    */
/* ------------------------------------------------------------------------ */
enum Err {
    E_NONE = 0,
    E_SHARED_OOB,       /* outside the declared shared array */
    E_SHARED_MISALIGN,  /* shared access not aligned to its width */
    E_SHARED_UNINIT,    /* read of shared bytes never written */
    E_SHARED_PENDING,   /* read of an asynchronous copy not yet complete */
    E_RACE,             /* two threads not ordered by a barrier */
    E_SHARED_LIMIT,     /* more than the shared limit per CTA */
    E_GLOBAL_OOB,       /* not inside one emulator allocation */
    E_GLOBAL_MISALIGN,  /* global access not aligned to its width */
    E_CANARY,           /* bytes around an allocation were overwritten */
    E_BARRIER,          /* barrier divergence */
    E_COLLECTIVE,       /* warp collective mismatch or missing lane */
    E_DEADLOCK,         /* no thread can make progress */
    E_MBAR,             /* mbarrier misuse */
    E_ASYNC,            /* cp.async / bulk copy misuse */
    E_USAGE             /* bad launch configuration */
};

static inline const char *err_name(int e)
{
    static const char *n[] = {"無",           "共享記憶體越界",   "共享記憶體未對齊",
                              "讀了未初始化的共享記憶體", "非同步複製尚未完成就讀取",
                              "資料競爭（缺少同步）", "共享記憶體超過上限",
                              "全域記憶體越界",     "全域記憶體未對齊",
                              "配置前後的保護位元組被改寫", "barrier 分歧",
                              "warp 集體操作不一致", "死結",
                              "mbarrier 用法錯誤",  "非同步複製用法錯誤",
                              "發射設定錯誤"};
    return (e >= 0 && e <= E_USAGE) ? n[e] : "?";
}

struct Config {
    dim3 grid, block;
    uint64_t seed = 1;          /* CTA order, thread interleaving, preemption */
    int resident = 1;           /* CTAs that run interleaved (1..8) */
    unsigned preempt_ppm = 0;   /* preemption probability per access, 1e-6 */
    unsigned park_ppm = 0;      /* ticket adversary: probability, 1e-6, that a
                                 * global atomic parks the issuer's CTA */
    bool in_order = false;      /* CTAs in index order, threads round robin */
    size_t dyn_shared = 0;      /* dynamic shared bytes */
    size_t shared_limit = 48 * 1024; /* static + dynamic per CTA */
    size_t stack_bytes = 64 * 1024;  /* per thread fiber stack */
    bool exited_barrier_ok = false;  /* allow __syncthreads after some exited */
    /* raw __shared__ (KUDA_EMU_STABLE) is one static array for all CTAs, so
     * only one CTA may be resident; set false for a kernel that uses only
     * X_SHARED when the test is compiled with KUDA_EMU_STABLE */
    bool raw_shared = KUDA_EMU_RAW_SHARED;
    const char *name = "kernel";
};

struct Result {
    bool ok = true;
    int err = E_NONE;
    std::string msg;
    uint64_t switches = 0;
    uint64_t ctas = 0;
    uint64_t parks = 0;         /* ticket adversary parks (park_ppm) */
};

/* ------------------------------------------------------------------------ */
/* random numbers (splitmix64)                                               */
/* ------------------------------------------------------------------------ */
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 1) : s(seed) {}
    uint64_t next()
    {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); }
};

/* ------------------------------------------------------------------------ */
/* context switch                                                            */
/* ------------------------------------------------------------------------ */
#ifdef EMU_ASM_SWITCH
extern "C" void emu_ctx_switch(void **save_sp, void *to_sp);
extern "C" void emu_ctx_entry(void);
__asm__(".text\n"
        ".weak emu_ctx_switch\n"
        ".type emu_ctx_switch,@function\n"
        "emu_ctx_switch:\n"
        "  pushq %rbp\n  pushq %rbx\n  pushq %r12\n  pushq %r13\n  pushq %r14\n  pushq %r15\n"
        "  subq $8, %rsp\n"
        "  stmxcsr (%rsp)\n  fnstcw 4(%rsp)\n"
        "  movq %rsp, (%rdi)\n"
        "  movq %rsi, %rsp\n"
        "  ldmxcsr (%rsp)\n  fldcw 4(%rsp)\n"
        "  addq $8, %rsp\n"
        "  popq %r15\n  popq %r14\n  popq %r13\n  popq %r12\n  popq %rbx\n  popq %rbp\n"
        "  ret\n"
        ".size emu_ctx_switch, .-emu_ctx_switch\n"
        ".weak emu_ctx_entry\n"
        ".type emu_ctx_entry,@function\n"
        "emu_ctx_entry:\n"
        "  movq %r12, %rdi\n"
        "  callq *%r13\n"
        "  ud2\n"
        ".size emu_ctx_entry, .-emu_ctx_entry\n");
#endif

struct Cta;
struct Fiber;
struct Launch;

inline Fiber *g_cur = nullptr;   /* running thread (nullptr on the host) */
inline Launch *g_launch = nullptr;

enum { F_READY = 1, F_RUN, F_BAR, F_COLL, F_DONE };
enum { MAX_RES = 8, MAX_MBAR = 32 };

struct CpPend {
    uint32_t off;
    const void *src;
    uint8_t n, nsrc;
    uint32_t group;
};

struct Fiber {
    void *sp = nullptr;
#ifndef EMU_ASM_SWITCH
    ucontext_t uc;
#endif
    char *map = nullptr;   /* stack mapping (guard page at the bottom) */
    size_t map_len = 0;
    uint3 tid{0, 0, 0};
    int lin = 0, warp = 0, lane = 0;
    Cta *cta = nullptr;
    int state = 0;
    int ridx = -1;          /* index in the ready list */
    std::vector<CpPend> cpa;
    uint32_t cp_group = 1;  /* group of copies issued now (not committed) */
    /* vector clock (once the CTA uses an mbarrier): entry t < nthr is the
     * latest tick of thread t ordered before this thread; entry nthr + i is
     * the number of phases of mbarrier i this thread has seen complete */
    std::vector<uint32_t> vc;
    int bar_ret = 0;
};

/* shadow state of one shared byte */
enum { S_UNINIT = 0, S_VALID, S_PEND_CP, S_PEND_BULK, S_MBAR };
enum : uint16_t { T_NONE = 0xffff, T_BULK = 0xfffe };
enum { MAX_RD = 4 };
struct Rd {
    uint16_t t, pad;
    uint32_t tick, wep;   /* tick and own-warp epoch of the thread's last read */
};
struct Sh {
    uint8_t st, atomic, mb, nr; /* nr: readers kept (MAX_RD + 1: more) */
    uint16_t wt, pad;           /* last writer */
    uint32_t wc, ww, wh;        /* CTA epoch, writer-warp epoch, tick of the write */
    uint32_t rc;                /* CTA epoch of the reads below */
    uint32_t rwm, rhmax, rwmax; /* all readers: warp mask, max tick, max warp epoch */
    uint32_t rlm;               /* all readers: union of their lane bits */
    Rd r[MAX_RD];
};

struct Mbar {
    uint32_t off = 0;
    uint32_t count = 0, pending = 0;
    int64_t tx = 0;
    uint32_t phase = 0;
    uint16_t init_t = 0;
    uint32_t init_c = 0, init_w = 0;
    struct Copy {
        uint32_t off;
        const void *src;
        uint32_t n;
    };
    std::vector<Copy> copies;
    std::vector<uint32_t> acc, snap; /* release ticks per thread */
};

struct Warp {
    uint32_t members = 0, exited = 0, waiting = 0;
    uint8_t kind[32];
    uint32_t mask[32];
    uint32_t in[32][10];
    uint32_t out[32][4];
};

struct Cta {
    int slot = 0;
    bool active = false;
    uint64_t gen = 0;
    uint3 bid{0, 0, 0};
    int nthr = 0, live = 0, at_bar = 0, exited = 0;
    uint32_t cep = 1;                /* CTA barrier epoch */
    std::vector<uint32_t> wep;       /* warp epochs (__syncwarp) */
    std::vector<Warp> warps;
    std::vector<Fiber *> th;
    unsigned char *arena = nullptr;  /* shared memory */
    Sh *sh = nullptr;
    size_t cap = 0, used = 0, dyn_off = 0, dyn_size = 0, hiwater = 0;
    Mbar mb[MAX_MBAR];
    int nmb = 0;
    int bar_acc = 0;                 /* __syncthreads_count/or/and */
    bool hb = false;                 /* vector clocks in use (mbarriers) */
};

struct Launch {
    Config cfg;
    unsigned nthr = 0, nwarp = 0;
    void (*thunk)(void *) = nullptr;
    void *obj = nullptr;
    Rng rng;
    std::vector<Fiber *> ready;
    Cta cta[MAX_RES];
    void *sched_sp = nullptr;
#ifndef EMU_ASM_SWITCH
    ucontext_t sched_uc;
#endif
    bool abort = false;
    Result res;
    uint64_t gen = 0;
    uint64_t spin = 0;
    uint32_t tick = 1;               /* logical clock of releases */
    /* ticket adversary: while park is set, the threads of that CTA except
     * park_by (nullptr: none) are not scheduled (see park_ppm) */
    Cta *park = nullptr;
    uint64_t park_gen = 0;
    Fiber *park_by = nullptr;
};

inline std::vector<Fiber *> g_pool;     /* reusable fibers (stacks) */
inline uint64_t g_gen = 0;              /* CTA generation counter */

[[noreturn]] void fail_switch();

/* Records the first error.  Inside a thread the launch stops; on the host
 * the program stops. */
[[noreturn]] [[gnu::format(printf, 2, 3)]] inline void fail(int e, const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (!g_launch || !g_cur) {
        fprintf(stderr, "模擬器錯誤（%s）：%s\n", err_name(e), buf);
        abort();
    }
    Launch *L = g_launch;
    if (!L->abort) {
        char where[256];
        Fiber *f = g_cur;
        snprintf(where, sizeof where, "%s，CTA (%u,%u,%u) 執行緒 (%u,%u,%u)：", L->cfg.name,
                 f->cta->bid.x, f->cta->bid.y, f->cta->bid.z, f->tid.x, f->tid.y, f->tid.z);
        L->res.ok = false;
        L->res.err = e;
        L->res.msg = std::string(err_name(e)) + "：" + where + buf;
        L->abort = true;
    }
    fail_switch();
}

/* ------------------------------------------------------------------------ */
/* scheduling                                                                */
/* ------------------------------------------------------------------------ */
inline void ctx_to_sched(Fiber *f)
{
    Launch *L = g_launch;
    g_cur = nullptr;
    L->res.switches++;
#ifdef EMU_ASM_SWITCH
    emu_ctx_switch(&f->sp, L->sched_sp);
#else
    swapcontext(&f->uc, &L->sched_uc);
#endif
}

[[noreturn]] inline void fail_switch()
{
    Fiber *f = g_cur;
    f->state = F_DONE;
    ctx_to_sched(f);
    abort(); /* never resumed */
}

inline void make_ready(Fiber *f)
{
    Launch *L = g_launch;
    f->state = F_READY;
    f->ridx = (int)L->ready.size();
    L->ready.push_back(f);
}

/* The running thread gives up the processor and stays runnable. */
inline void yield_now()
{
    Fiber *f = g_cur;
    make_ready(f);
    ctx_to_sched(f);
}

/* Random preemption point (atomics, global and shared accesses, fences). */
inline void preempt_point()
{
    Launch *L = g_launch;
    if (L && g_cur && L->cfg.preempt_ppm && L->rng.below(1000000u) < L->cfg.preempt_ppm)
        yield_now();
}

inline void block_now()
{
    ctx_to_sched(g_cur);
}

inline void progress() { g_launch->spin = 0; }

/* ------------------------------------------------------------------------ */
/* ordering (race detection)                                                 */
/* ------------------------------------------------------------------------ */
/* Is an access of thread t (CTA epoch ec, warp epoch ew, tick et) ordered
 * before the running thread f?  By program order, a __syncthreads since,
 * a __syncwarp of the same warp over all its live lanes since (the warp
 * epoch), or through vector clocks: an mbarrier phase f observed whose
 * arrivals came after it, or a partial-mask __syncwarp that both t and f
 * (directly or through a chain) took part in. */
inline bool ordered_t(const Cta *c, uint16_t t, uint32_t ec, uint32_t ew, uint32_t et, const Fiber *f)
{
    if (t == (uint16_t)f->lin || c->cep > ec)
        return true;
    if (t >= c->nthr)
        return false;
    if (c->th[t]->warp == f->warp && c->wep[(size_t)f->warp] > ew)
        return true;
    return !f->vc.empty() && f->vc[t] >= et;
}

/* a byte a bulk copy wrote during phase s.ww of mbarrier s.mb: f has seen
 * that phase complete (itself, or through a barrier / mbarrier chain) */
inline bool bulk_seen(const Cta *c, const Sh &s, const Fiber *f)
{
    return !f->vc.empty() && f->vc[(size_t)c->nthr + s.mb] > s.ww;
}

/* the readers of a byte since the last __syncthreads are all ordered
 * before f (up to MAX_RD readers exactly; beyond that every thread of the
 * readers' warps whose lane is in the readers' lane union must be ordered
 * after the latest read) */
inline bool readers_ordered(const Cta *c, const Sh &s, const Fiber *f)
{
    if (s.nr == 0 || c->cep > s.rc)
        return true;
    if (s.nr <= MAX_RD) {
        for (int i = 0; i < s.nr; i++)
            if (!ordered_t(c, s.r[i].t, s.rc, s.r[i].wep, s.r[i].tick, f))
                return false;
        return true;
    }
    for (uint32_t m = s.rwm; m; m &= m - 1) {
        int w = __builtin_ctz(m);
        if (w == f->warp && c->wep[(size_t)w] > s.rwmax)
            continue;
        if (f->vc.empty())
            return false;
        for (int t = w * 32; t < w * 32 + 32 && t < c->nthr; t++)
            if (t != f->lin && ((s.rlm >> (t & 31)) & 1) && f->vc[(size_t)t] < s.rhmax)
                return false;
    }
    return true;
}

inline void sh_read(Cta *c, size_t off, size_t n, bool atomic)
{
    Fiber *f = g_cur;
    uint32_t tick = g_launch->tick, wbit = 1u << (f->warp & 31), wep = c->wep[(size_t)f->warp];
    for (size_t i = 0; i < n; i++) {
        Sh &s = c->sh[off + i];
        switch (s.st) {
        case S_VALID: break;
        case S_UNINIT:
            fail(E_SHARED_UNINIT, "位元組 %zu 還沒有被寫過就被讀取", off + i);
        case S_PEND_CP:
            fail(E_SHARED_PENDING, "位元組 %zu 的 cp.async 還沒完成（缺少 x_cp_async_wait 或 __syncthreads）",
                 off + i);
        case S_PEND_BULK:
            fail(E_SHARED_PENDING, "位元組 %zu 的 bulk 複製還沒完成（還沒等到 mbarrier）", off + i);
        default:
            fail(E_MBAR, "位元組 %zu 屬於 mbarrier 物件，不能直接讀寫", off + i);
        }
        if (s.wt == T_BULK) {
            if (!bulk_seen(c, s, f))
                fail(E_RACE, "位元組 %zu 是 bulk 複製的資料，這個執行緒沒有等到那個 mbarrier 階段完成",
                     off + i);
        } else if (!(atomic && s.atomic) && !ordered_t(c, s.wt, s.wc, s.ww, s.wh, f)) {
            fail(E_RACE, "位元組 %zu 由執行緒 %u 寫入，讀取前沒有 __syncthreads（或同一 warp 的 __syncwarp、mbarrier）",
                 off + i, (unsigned)s.wt);
        }
        if (s.nr == 0 || s.rc != c->cep) {
            s.nr = 0;
            s.rc = c->cep;
            s.rwm = 0;
            s.rlm = 0;
            s.rhmax = 0;
            s.rwmax = 0;
        }
        s.rwm |= wbit;
        s.rlm |= 1u << (f->lane & 31);
        s.rhmax = tick;
        if (wep > s.rwmax)
            s.rwmax = wep;
        if (s.nr <= MAX_RD) {
            int k = 0;
            while (k < s.nr && s.r[k].t != (uint16_t)f->lin)
                k++;
            if (k < s.nr) {
                s.r[k].tick = tick;
                s.r[k].wep = wep;
            } else if (s.nr < MAX_RD) {
                s.r[s.nr].t = (uint16_t)f->lin;
                s.r[s.nr].tick = tick;
                s.r[s.nr].wep = wep;
                s.nr++;
            } else {
                s.nr = MAX_RD + 1;
            }
        }
    }
}

inline void sh_write(Cta *c, size_t off, size_t n, bool atomic, int newst)
{
    Fiber *f = g_cur;
    uint32_t tick = g_launch->tick;
    for (size_t i = 0; i < n; i++) {
        Sh &s = c->sh[off + i];
        if (s.st == S_PEND_CP || s.st == S_PEND_BULK)
            fail(E_RACE, "寫入位元組 %zu，但它的非同步複製還沒完成", off + i);
        if (s.st == S_MBAR && newst != S_MBAR)
            fail(E_MBAR, "位元組 %zu 屬於 mbarrier 物件，不能直接讀寫", off + i);
        if (s.st == S_VALID) {
            if (s.wt == T_BULK) {
                if (!bulk_seen(c, s, f))
                    fail(E_RACE, "寫入位元組 %zu：它的 bulk 複製在這個執行緒看到的階段之後才完成", off + i);
            } else if (!(atomic && s.atomic) && !ordered_t(c, s.wt, s.wc, s.ww, s.wh, f)) {
                fail(E_RACE, "位元組 %zu 已由執行緒 %u 寫入，兩次寫入之間沒有 __syncthreads", off + i,
                     (unsigned)s.wt);
            }
        }
        if (!atomic && !readers_ordered(c, s, f))
            fail(E_RACE, "寫入位元組 %zu 之前，別的執行緒讀了它，中間沒有 __syncthreads（或 __syncwarp、mbarrier）",
                 off + i);
        s.st = (uint8_t)newst;
        s.atomic = atomic;
        s.wt = (uint16_t)f->lin;
        s.wc = c->cep;
        s.ww = c->wep[(size_t)f->warp];
        s.wh = tick;
        s.nr = 0;
    }
}

/* ------------------------------------------------------------------------ */
/* shared memory                                                             */
/* ------------------------------------------------------------------------ */
struct sraw {
    Cta *c;
    int64_t off;
    uint32_t lo, hi;
};

inline Cta *cur_cta()
{
    if (!g_cur)
        fail(E_USAGE, "共享記憶體只能在核心裡使用");
    return g_cur->cta;
}

inline void sh_check(const sraw &p, size_t n, size_t al, const char *what)
{
    if (p.c != g_cur->cta)
        fail(E_USAGE, "共享記憶體指標屬於別的 CTA");
    if (p.off < (int64_t)p.lo || p.off + (int64_t)n > (int64_t)p.hi)
        fail(E_SHARED_OOB, "%s %zu 位元組，位移 %lld，陣列範圍 [%u, %u)", what, n, (long long)p.off, p.lo,
             p.hi);
    if (al > 1 && (p.off % (int64_t)al) != 0)
        fail(E_SHARED_MISALIGN, "%s %zu 位元組，位移 %lld 沒有對齊到 %zu", what, n, (long long)p.off, al);
}

template <class T> struct sptr;

template <class T> struct sref {
    sraw p;
    using V = typename std::remove_const<T>::type;
    V load() const
    {
        preempt_point();
        sh_check(p, sizeof(T), alignof(T), "讀取");
        sh_read(p.c, (size_t)p.off, sizeof(T), false);
        V v;
        memcpy((void *)&v, p.c->arena + p.off, sizeof(T));
        return v;
    }
    void store(const V &v) const
    {
        static_assert(!std::is_const<T>::value, "寫入 const 共享記憶體");
        preempt_point();
        sh_check(p, sizeof(T), alignof(T), "寫入");
        sh_write(p.c, (size_t)p.off, sizeof(T), false, S_VALID);
        memcpy(p.c->arena + p.off, (const void *)&v, sizeof(T));
    }
    operator V() const { return load(); }
    V get() const { return load(); }
    const sref &operator=(const V &v) const
    {
        store(v);
        return *this;
    }
    const sref &operator=(const sref &o) const
    {
        store(o.load());
        return *this;
    }
    template <class U> const sref &operator+=(const U &u) const { V v = load(); v += u; store(v); return *this; }
    template <class U> const sref &operator-=(const U &u) const { V v = load(); v -= u; store(v); return *this; }
    template <class U> const sref &operator*=(const U &u) const { V v = load(); v *= u; store(v); return *this; }
    template <class U> const sref &operator|=(const U &u) const { V v = load(); v |= u; store(v); return *this; }
    template <class U> const sref &operator&=(const U &u) const { V v = load(); v &= u; store(v); return *this; }
    template <class U> const sref &operator^=(const U &u) const { V v = load(); v ^= u; store(v); return *this; }
    template <class U> const sref &operator<<=(const U &u) const { V v = load(); v <<= u; store(v); return *this; }
    template <class U> const sref &operator>>=(const U &u) const { V v = load(); v >>= u; store(v); return *this; }
    const sref &operator++() const { V v = load(); ++v; store(v); return *this; }
    const sref &operator--() const { V v = load(); --v; store(v); return *this; }
    V operator++(int) const { V v = load(); V o = v; ++v; store(v); return o; }
    V operator--(int) const { V v = load(); V o = v; --v; store(v); return o; }
    sptr<T> operator&() const { return sptr<T>(p); }
};

template <class T> struct sptr {
    sraw p;
    sptr() : p{nullptr, 0, 0, 0} {}
    explicit sptr(const sraw &r) : p(r) {}
    template <class U, class = typename std::enable_if<std::is_convertible<U *, T *>::value>::type>
    sptr(const sptr<U> &o) : p(o.p) {}
    sref<T> operator*() const { return sref<T>{p}; }
    sref<T> operator[](long long i) const
    {
        sraw q = p;
        q.off += i * (int64_t)sizeof(T);
        return sref<T>{q};
    }
    sptr operator+(long long i) const
    {
        sraw q = p;
        q.off += i * (int64_t)sizeof(T);
        return sptr(q);
    }
    sptr operator-(long long i) const { return *this + (-i); }
    long long operator-(const sptr &o) const { return (p.off - o.p.off) / (int64_t)sizeof(T); }
    sptr &operator+=(long long i) { p.off += i * (int64_t)sizeof(T); return *this; }
    sptr &operator-=(long long i) { p.off -= i * (int64_t)sizeof(T); return *this; }
    sptr &operator++() { p.off += sizeof(T); return *this; }
    sptr &operator--() { p.off -= sizeof(T); return *this; }
    sptr operator++(int) { sptr o = *this; p.off += sizeof(T); return o; }
    bool operator==(const sptr &o) const { return p.c == o.p.c && p.off == o.p.off; }
    bool operator!=(const sptr &o) const { return !(*this == o); }
    bool operator<(const sptr &o) const { return p.off < o.p.off; }
    const sraw &raw() const { return p; }
};

template <class T> struct sarray {
    sraw p;
    long long n;
    sref<T> operator[](long long i) const
    {
        if (i < 0 || i >= n)
            fail(E_SHARED_OOB, "索引 %lld 超出共享陣列（%lld 個元素）", i, n);
        sraw q = p;
        q.off += i * (int64_t)sizeof(T);
        return sref<T>{q};
    }
    operator sptr<T>() const { return sptr<T>(p); }
    template <class U, class = typename std::enable_if<std::is_convertible<T *, U *>::value>::type>
    operator sptr<U>() const { return sptr<U>(p); }
    sptr<T> operator+(long long i) const { return sptr<T>(p) + i; }
    sref<T> operator*() const { return (*this)[0]; }
};

template <class U, class T> inline sptr<U> scast(const sptr<T> &q) { return sptr<U>(q.p); }
template <class U, class T> inline sptr<U> scast(const sarray<T> &q) { return sptr<U>(q.p); }

inline size_t sh_alloc(Cta *c, size_t bytes, const char *what)
{
    size_t off = (c->used + 15) & ~(size_t)15;
    if (off + bytes > g_launch->cfg.shared_limit || off + bytes > c->cap)
        fail(E_SHARED_LIMIT, "%s 要 %zu 位元組，這個 CTA 已經用了 %zu，上限 %zu（B1 沒有 kuFuncSetAttribute，靜態加動態最多 48 KB）",
             what, bytes, off, g_launch->cfg.shared_limit);
    c->used = off + bytes;
    if (c->used > c->hiwater)
        c->hiwater = c->used;
    return off;
}

/* One static object per X_SHARED declaration: the array of each resident
 * CTA is allocated from that CTA's arena on the first execution of the
 * declaration in that CTA. */
struct shared_site {
    uint64_t gen[MAX_RES] = {0};
    uint32_t off[MAX_RES] = {0};
    template <class T> sarray<T> get(long long n)
    {
        Cta *c = cur_cta();
        size_t bytes = (size_t)n * sizeof(T);
        if (n <= 0)
            fail(E_USAGE, "X_SHARED 的元素個數要是正數（%lld）", n);
        if (gen[c->slot] != c->gen) {
            off[c->slot] = (uint32_t)sh_alloc(c, bytes, "X_SHARED");
            gen[c->slot] = c->gen;
        }
        sarray<T> a;
        a.p = sraw{c, (int64_t)off[c->slot], off[c->slot], (uint32_t)(off[c->slot] + bytes)};
        a.n = n;
        return a;
    }
};

template <class T> inline sarray<T> shared_dynamic()
{
    Cta *c = cur_cta();
    sarray<T> a;
    a.p = sraw{c, (int64_t)c->dyn_off, (uint32_t)c->dyn_off, (uint32_t)(c->dyn_off + c->dyn_size)};
    a.n = (long long)(c->dyn_size / sizeof(T));
    return a;
}

/* ------------------------------------------------------------------------ */
/* global memory                                                             */
/* ------------------------------------------------------------------------ */
struct Alloc {
    uintptr_t lo, hi;      /* the usable bytes */
    char *map;             /* mapping, nullptr for registered memory */
    size_t map_len;
    uintptr_t slack_hi;    /* end of the tail slack (guard page) */
};
inline std::vector<Alloc> g_allocs;   /* sorted by lo */
inline size_t g_alloc_hit = 0;
enum : unsigned char { CANARY = 0xa5, POISON = 0xff };

inline long find_alloc(uintptr_t a)
{
    if (g_alloc_hit < g_allocs.size() && a >= g_allocs[g_alloc_hit].lo &&
        a < g_allocs[g_alloc_hit].hi)
        return (long)g_alloc_hit;
    size_t lo = 0, hi = g_allocs.size();
    while (lo < hi) {
        size_t m = (lo + hi) / 2;
        if (g_allocs[m].lo <= a)
            lo = m + 1;
        else
            hi = m;
    }
    if (lo == 0)
        return -1;
    const Alloc &al = g_allocs[lo - 1];
    if (a >= al.lo && a < al.hi) {
        g_alloc_hit = lo - 1;
        return (long)(lo - 1);
    }
    return -1;
}

inline void insert_alloc(const Alloc &a)
{
    auto it = std::lower_bound(g_allocs.begin(), g_allocs.end(), a,
                               [](const Alloc &x, const Alloc &y) { return x.lo < y.lo; });
    g_allocs.insert(it, a);
    g_alloc_hit = 0;
}

/* Device-memory stand-in: bytes usable, the 16-byte aligned block ends just
 * before a PROT_NONE page; canary bytes before it (in the same page) and in
 * the tail slack.  fill: POISON (0xff) by default. */
inline void *galloc(size_t bytes, int fill = POISON)
{
    size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    size_t body = (bytes + 15) & ~(size_t)15;
    if (body == 0)
        body = 16;
    size_t data_pages = (body + 64 + pg - 1) / pg; /* at least 64 canary bytes */
    size_t len = (data_pages + 1) * pg;
    char *m = (char *)mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        fprintf(stderr, "模擬器：配置 %zu 位元組失敗\n", bytes);
        abort();
    }
    char *guard = m + data_pages * pg;
    mprotect(guard, pg, PROT_NONE);
    char *p = guard - body;
    memset(m, CANARY, (size_t)(p - m));
    memset(p, fill, bytes);
    memset(p + bytes, CANARY, body - bytes);
    insert_alloc(Alloc{(uintptr_t)p, (uintptr_t)p + bytes, m, len, (uintptr_t)guard});
    return p;
}

inline void gfree(void *p)
{
    for (size_t i = 0; i < g_allocs.size(); i++)
        if (g_allocs[i].lo == (uintptr_t)p) {
            if (g_allocs[i].map)
                munmap(g_allocs[i].map, g_allocs[i].map_len);
            g_allocs.erase(g_allocs.begin() + (long)i);
            g_alloc_hit = 0;
            return;
        }
}

/* Lets kernels access host memory the test owns (no guard page). */
inline void gregister(const void *p, size_t bytes)
{
    insert_alloc(Alloc{(uintptr_t)p, (uintptr_t)p + bytes, nullptr, 0, (uintptr_t)p + bytes});
}
inline void gunregister(const void *p) { gfree(const_cast<void *>(p)); }

/* canary bytes of every allocation intact? */
inline bool canaries_ok(std::string *why)
{
    for (const Alloc &a : g_allocs) {
        if (!a.map)
            continue;
        for (const unsigned char *q = (const unsigned char *)a.map; q < (const unsigned char *)a.lo; q++)
            if (*q != CANARY) {
                if (why) {
                    char b[160];
                    snprintf(b, sizeof b, "配置 %p 之前第 %ld 個位元組被改寫", (void *)a.lo,
                             (long)((const unsigned char *)a.lo - q));
                    *why = b;
                }
                return false;
            }
        for (const unsigned char *q = (const unsigned char *)a.hi; q < (const unsigned char *)a.slack_hi; q++)
            if (*q != CANARY) {
                if (why) {
                    char b[160];
                    snprintf(b, sizeof b, "配置 %p 結尾之後第 %ld 個位元組被改寫", (void *)a.lo,
                             (long)(q - (const unsigned char *)a.hi));
                    *why = b;
                }
                return false;
            }
    }
    return true;
}

inline void g_check(const void *p, size_t n, size_t al, const char *what)
{
    uintptr_t a = (uintptr_t)p;
    long i = find_alloc(a);
    if (i < 0 || a + n > g_allocs[(size_t)i].hi)
        fail(E_GLOBAL_OOB, "%s %zu 位元組，位址 %p 不在任何一塊配置之內", what, n, p);
    if (al > 1 && (a % al) != 0)
        fail(E_GLOBAL_MISALIGN, "%s %zu 位元組，位址 %p 沒有對齊到 %zu", what, n, p, al);
}

template <class T> inline T gload(const T *p)
{
    preempt_point();
    g_check(p, sizeof(T), alignof(T), "全域讀取");
    typename std::remove_const<T>::type v;
    memcpy((void *)&v, (const void *)p, sizeof(T));
    return v;
}
template <class T> inline void gstore(T *p, const T &v)
{
    preempt_point();
    g_check(p, sizeof(T), alignof(T), "全域寫入");
    memcpy((void *)p, (const void *)&v, sizeof(T));
}

inline void prefetch_l2(const void *p, unsigned bytes)
{
    if (bytes == 0 || (bytes & 15) != 0)
        fail(E_ASYNC, "x_prefetch_l2 的大小要是 16 的正整數倍（%u）", bytes);
    g_check(p, bytes, 16, "x_prefetch_l2");
}

/* ------------------------------------------------------------------------ */
/* barriers                                                                  */
/* ------------------------------------------------------------------------ */
inline void check_no_coll_on_me(const char *what)
{
    Fiber *f = g_cur;
    Warp &w = f->cta->warps[(size_t)f->warp];
    for (uint32_t m = w.waiting; m; m &= m - 1) {
        int l = __builtin_ctz(m);
        if ((w.mask[l] >> f->lane) & 1)
            fail(E_COLLECTIVE, "lane %d 在等 warp 集體操作（遮罩 0x%08x），這個 lane 卻先到了 %s", l, w.mask[l],
                 what);
    }
}

inline void vc_join_all(Cta *c, const std::vector<Fiber *> &who)
{
    Launch *L = g_launch;
    std::vector<uint32_t> nv(who[0]->vc.size(), 0);
    for (const Fiber *t : who)
        for (size_t k = 0; k < nv.size(); k++)
            nv[k] = std::max(nv[k], t->vc[k]);
    for (const Fiber *t : who)
        nv[(size_t)t->lin] = L->tick;
    L->tick++;
    for (Fiber *t : who)
        t->vc = nv;
    (void)c;
}

inline void release_bar(Cta *c)
{
    if (c->hb) { /* __syncthreads also orders what threads learned from mbarriers */
        std::vector<Fiber *> who;
        for (Fiber *t : c->th)
            if (t->state == F_BAR)
                who.push_back(t);
        vc_join_all(c, who);
    }
    c->cep++;
    c->at_bar = 0;
    for (Fiber *t : c->th)
        if (t->state == F_BAR) {
            t->bar_ret = c->bar_acc;
            make_ready(t);
        }
    progress();
}

inline int syncthreads_acc(int mode, int pred)
{
    Fiber *f = g_cur;
    Cta *c = f->cta;
    check_no_coll_on_me("__syncthreads");
    if (c->at_bar == 0)
        c->bar_acc = mode == 2 ? 1 : 0;
    if (mode == 0 || mode == 1)
        c->bar_acc += pred != 0;
    else
        c->bar_acc = c->bar_acc && pred;
    f->state = F_BAR;
    c->at_bar++;
    if (c->at_bar == c->live) {
        if (c->exited && !g_launch->cfg.exited_barrier_ok)
            fail(E_BARRIER, "有 %d 個執行緒已經結束，其餘 %d 個在 __syncthreads 等待", c->exited, c->live);
        release_bar(c);
        ctx_to_sched(f); /* everybody, the caller included, is runnable again */
        return f->bar_ret;
    }
    block_now();
    return f->bar_ret;
}

/* ------------------------------------------------------------------------ */
/* warp collectives                                                          */
/* ------------------------------------------------------------------------ */
enum {
    K_SHFL_IDX = 1, K_SHFL_UP, K_SHFL_DOWN, K_SHFL_XOR, K_VOTE, K_SYNCWARP,
    K_MMA_U4S4 = 16, K_MMA_U8S8, K_MMA_S8S8
};

inline void hb_enable(Cta *c);

inline void coll_compute(Cta *c, Warp &w, int kind, uint32_t mask, int wi)
{
    if (kind >= K_MMA_U4S4) {
        uint32_t a[32][4], b[32][2];
        int32_t cc[32][4], d[32][4];
        for (int l = 0; l < 32; l++) {
            memcpy(a[l], &w.in[l][0], 16);
            memcpy(b[l], &w.in[l][4], 8);
            memcpy(cc[l], &w.in[l][6], 16);
        }
        mma_warp(kind == K_MMA_U4S4 ? MMA_U4S4_16864 : kind == K_MMA_U8S8 ? MMA_U8S8_16832 : MMA_S8S8_16832,
                 a, b, cc, d);
        for (int l = 0; l < 32; l++)
            memcpy(w.out[l], d[l], 16);
        return;
    }
    if (kind == K_SYNCWARP) {
        /* Over every lane of the warp (none exited): the warp epoch orders
         * all earlier accesses of the warp.  A partial mask, also one that
         * leaves out only exited lanes, orders only the accesses of the
         * lanes in the mask (as on the device), so it goes through the
         * vector clocks instead. */
        if (mask == w.members)
            c->wep[(size_t)wi]++;
        else
            hb_enable(c);
        if (c->hb) { /* release and acquire among the lanes of the mask */
            std::vector<Fiber *> who;
            for (uint32_t m = mask; m; m &= m - 1)
                who.push_back(c->th[(size_t)(wi * 32 + __builtin_ctz(m))]);
            vc_join_all(c, who);
        }
        return;
    }
    if (kind == K_VOTE) {
        uint32_t b = 0;
        for (uint32_t m = mask; m; m &= m - 1) {
            int l = __builtin_ctz(m);
            if (w.in[l][0])
                b |= 1u << l;
        }
        for (uint32_t m = mask; m; m &= m - 1)
            w.out[__builtin_ctz(m)][0] = b;
        return;
    }
    for (uint32_t m = mask; m; m &= m - 1) {
        int l = __builtin_ctz(m);
        int width = (int)w.in[l][3], s = (int)w.in[l][2];
        int base = l & ~(width - 1), src = l;
        switch (kind) {
        case K_SHFL_IDX: src = base + (s & (width - 1)); break;
        case K_SHFL_UP: src = l - s >= base ? l - s : l; break;
        case K_SHFL_DOWN: src = l + s < base + width ? l + s : l; break;
        case K_SHFL_XOR: src = (l ^ s) < base + width ? (l ^ s) : l; break;
        }
        if (src < 0 || src > 31 || !((mask >> src) & 1))
            fail(E_COLLECTIVE, "lane %d 的 shuffle 讀取 lane %d，它不在遮罩 0x%08x 裡（結果沒有定義）", l, src, mask);
        w.out[l][0] = w.in[src][0];
        w.out[l][1] = w.in[src][1];
    }
}

inline void collective(int kind, uint32_t mask, const uint32_t *in, int nin, uint32_t *out, int nout,
                       const char *what)
{
    Fiber *f = g_cur;
    if (!f)
        fail(E_USAGE, "%s 只能在核心裡使用", what);
    Cta *c = f->cta;
    Warp &w = c->warps[(size_t)f->warp];
    int me = f->lane;
    if (!((mask >> me) & 1))
        fail(E_COLLECTIVE, "%s 的遮罩 0x%08x 不含呼叫的 lane %d", what, mask, me);
    if (mask & ~w.members)
        fail(E_COLLECTIVE, "%s 的遮罩 0x%08x 含有不存在的 lane（這個 warp 只有 0x%08x）", what, mask, w.members);
    if (mask & w.exited)
        fail(E_COLLECTIVE, "%s 的遮罩 0x%08x 含有已經結束的 lane（0x%08x）", what, mask, mask & w.exited);
    if (kind >= K_MMA_U4S4 && mask != 0xffffffffu)
        fail(E_COLLECTIVE, "mma.sync 要整個 warp 的 32 個 lane 一起執行");
    for (uint32_t m = w.waiting; m; m &= m - 1) {
        int l = __builtin_ctz(m);
        bool overlap = ((mask >> l) & 1) || ((w.mask[l] >> me) & 1);
        if (overlap && (w.kind[l] != kind || w.mask[l] != mask))
            fail(E_COLLECTIVE, "lane %d 在等另一種 warp 集體操作（種類 %d，遮罩 0x%08x），lane %d 卻到了 %s（遮罩 0x%08x）",
                 l, w.kind[l], w.mask[l], me, what, mask);
    }
    w.kind[me] = (uint8_t)kind;
    w.mask[me] = mask;
    memset(w.in[me], 0, sizeof w.in[me]);
    memcpy(w.in[me], in, (size_t)nin * 4);
    w.waiting |= 1u << me;
    if ((w.waiting & mask) == mask) {
        coll_compute(c, w, kind, mask, f->warp);
        w.waiting &= ~mask;
        for (uint32_t m = mask & ~(1u << me); m; m &= m - 1)
            make_ready(c->th[(size_t)(f->warp * 32 + __builtin_ctz(m))]);
        progress();
        memcpy(out, w.out[me], (size_t)nout * 4);
        return;
    }
    f->state = F_COLL;
    block_now();
    memcpy(out, w.out[me], (size_t)nout * 4);
}

template <class T> inline T shfl_any(int kind, uint32_t mask, T v, int s, int width, const char *what)
{
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "shuffle 4 or 8 bytes");
    if (width <= 0 || width > 32 || (width & (width - 1)))
        fail(E_COLLECTIVE, "%s 的 width %d 不是 1..32 的 2 的次方", what, width);
    uint32_t in[4] = {0, 0, (uint32_t)s, (uint32_t)width}, out[2];
    memcpy(in, &v, sizeof(T));
    collective(kind, mask, in, 4, out, 2, what);
    T r;
    memcpy(&r, out, sizeof(T));
    return r;
}

inline void mma(int kind, int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4])
{
    uint32_t in[10], out[4];
    memcpy(in, a, 16);
    memcpy(in + 4, b, 8);
    memcpy(in + 6, c, 16);
    int k = kind == MMA_U4S4_16864 ? K_MMA_U4S4 : kind == MMA_U8S8_16832 ? K_MMA_U8S8 : K_MMA_S8S8;
    collective(k, 0xffffffffu, in, 10, out, 4, "mma.sync");
    memcpy(d, out, 16);
}

/* ------------------------------------------------------------------------ */
/* cp.async                                                                  */
/* ------------------------------------------------------------------------ */
inline void cp_async(const sraw &d, const void *src, int n, int nsrc)
{
    Fiber *f = g_cur;
    preempt_point();
    if (nsrc < 0 || nsrc > n)
        fail(E_ASYNC, "cp.async 的來源大小 %d 要在 0..%d 之間", nsrc, n);
    sh_check(d, (size_t)n, (size_t)n, "cp.async 目的");
    if (nsrc > 0)
        g_check(src, (size_t)nsrc, (size_t)n, "cp.async 來源");
    else if (((uintptr_t)src % (uintptr_t)n) != 0)
        fail(E_GLOBAL_MISALIGN, "cp.async 來源 %p 沒有對齊到 %d", src, n);
    sh_write(d.c, (size_t)d.off, (size_t)n, false, S_PEND_CP);
    memset(d.c->arena + d.off, POISON, (size_t)n);
    f->cpa.push_back(CpPend{(uint32_t)d.off, src, (uint8_t)n, (uint8_t)nsrc, f->cp_group});
}

inline void cp_async_commit() { g_cur->cp_group++; }

inline void cp_async_wait(int n)
{
    Fiber *f = g_cur;
    Cta *c = f->cta;
    preempt_point();
    /* committed groups are < cp_group; complete those <= newest - n */
    uint32_t newest = f->cp_group - 1;
    uint32_t upto = newest >= (uint32_t)n ? newest - (uint32_t)n : 0;
    size_t k = 0;
    for (size_t i = 0; i < f->cpa.size(); i++) {
        CpPend &p = f->cpa[i];
        if (p.group <= upto) {
            for (int b = 0; b < p.n; b++) {
                Sh &s = c->sh[p.off + (size_t)b];
                s.st = S_VALID;
                s.atomic = 0;
                s.wt = (uint16_t)f->lin;
                s.wc = c->cep;
                s.ww = c->wep[(size_t)f->warp];
                s.wh = g_launch->tick;
                s.nr = 0;
            }
            if (p.nsrc)
                memcpy(c->arena + p.off, p.src, p.nsrc);
            memset(c->arena + p.off + p.nsrc, 0, (size_t)(p.n - p.nsrc));
        } else {
            f->cpa[k++] = p;
        }
    }
    f->cpa.resize(k);
}

/* ------------------------------------------------------------------------ */
/* mbarrier and bulk copies                                                  */
/* ------------------------------------------------------------------------ */
inline Mbar *mbar_find(const sraw &b, const char *what, bool may_create)
{
    Cta *c = g_cur->cta;
    sh_check(b, 8, 8, what);
    for (int i = 0; i < c->nmb; i++)
        if (c->mb[i].off == (uint32_t)b.off)
            return &c->mb[i];
    if (!may_create)
        fail(E_MBAR, "%s：位移 %lld 的 mbarrier 沒有初始化", what, (long long)b.off);
    if (c->nmb >= MAX_MBAR)
        fail(E_MBAR, "一個 CTA 最多 %d 個 mbarrier", MAX_MBAR);
    Mbar *m = &c->mb[c->nmb++];
    *m = Mbar();
    m->off = (uint32_t)b.off;
    return m;
}

inline int mbar_index(const Mbar *m) { return (int)(m - g_cur->cta->mb); }

inline void hb_enable(Cta *c)
{
    if (c->hb)
        return;
    c->hb = true;
    for (Fiber *t : c->th)
        t->vc.assign((size_t)c->nthr + MAX_MBAR, 0);
}

inline void mbar_use_check(const Mbar *m, const char *what)
{
    Fiber *f = g_cur;
    if (!ordered_t(f->cta, m->init_t, m->init_c, m->init_w, 0xffffffffu, f))
        fail(E_RACE, "%s：mbarrier 由執行緒 %u 初始化，使用前沒有 __syncthreads", what, (unsigned)m->init_t);
}

inline void mbar_init(const sraw &b, unsigned count)
{
    Fiber *f = g_cur;
    Cta *c = f->cta;
    preempt_point();
    if (count == 0 || count > (1u << 20) - 1)
        fail(E_MBAR, "mbarrier 的到達數 %u 要在 1..2^20-1", count);
    Mbar *m = mbar_find(b, "x_mbar_init", true);
    if (!m->copies.empty())
        fail(E_MBAR, "重新初始化的 mbarrier 還有 bulk 複製沒完成");
    sh_write(c, (size_t)b.off, 8, false, S_MBAR);
    hb_enable(c);
    m->count = m->pending = count;
    m->tx = 0;
    m->phase = 0;
    m->acc.clear();
    m->snap.clear();
    m->init_t = (uint16_t)f->lin;
    m->init_c = c->cep;
    m->init_w = c->wep[(size_t)f->warp];
    for (Fiber *t : c->th)
        t->vc[(size_t)c->nthr + (size_t)mbar_index(m)] = 0;
}

inline void mbar_land(Cta *c, Mbar *m)
{
    int idx = (int)(m - c->mb);
    for (const Mbar::Copy &k : m->copies) {
        memcpy(c->arena + k.off, k.src, k.n);
        for (uint32_t i = 0; i < k.n; i++) {
            Sh &s = c->sh[k.off + i];
            s.st = S_VALID;
            s.atomic = 0;
            s.wt = T_BULK;
            s.mb = (uint8_t)idx;
            s.ww = m->phase;
            s.nr = 0;
        }
        m->tx -= k.n;
    }
    m->copies.clear();
}

inline void mbar_try_complete(Mbar *m)
{
    if (m->pending == 0 && m->tx == 0 && m->copies.empty()) {
        m->phase++;
        m->pending = m->count;
        m->snap = m->acc;
        progress();
    }
}

inline uint64_t mbar_arrive(const sraw &b, unsigned tx, bool arrive)
{
    preempt_point();
    Mbar *m = mbar_find(b, arrive ? "x_mbar_arrive" : "x_mbar_expect_tx", false);
    mbar_use_check(m, arrive ? "x_mbar_arrive" : "x_mbar_expect_tx");
    if (tx > (1u << 20) - 1)
        fail(E_MBAR, "expect_tx %u 超過 2^20-1", tx);
    if (arrive && m->pending == 0 && !m->copies.empty()) {
        /* the copies of the finished arrivals may complete now */
        mbar_land(g_cur->cta, m);
        if (m->tx < 0)
            fail(E_MBAR, "bulk 複製完成的位元組比 expect_tx 宣告的多 %lld", (long long)-m->tx);
        mbar_try_complete(m);
    }
    m->tx += tx;
    uint64_t st = m->phase;
    if (arrive) {
        if (m->pending == 0)
            fail(E_MBAR, "mbarrier 這個階段的到達數已經用完（%u），又有執行緒到達", m->count);
        Launch *L = g_launch;
        Fiber *f = g_cur;
        /* release: everything this thread knows, up to now */
        f->vc[(size_t)f->lin] = L->tick;
        m->acc.resize(f->vc.size(), 0);
        for (size_t k = 0; k < f->vc.size(); k++)
            m->acc[k] = std::max(m->acc[k], f->vc[k]);
        L->tick++;
        m->pending--;
        progress();
        if (m->tx <= 0 || m->copies.empty())
            mbar_try_complete(m);
    }
    return st;
}

inline void bulk_g2s(const sraw &d, const void *src, unsigned bytes, const sraw &b)
{
    Cta *c = g_cur->cta;
    preempt_point();
    if (bytes == 0 || (bytes & 15) != 0)
        fail(E_ASYNC, "bulk 複製的大小要是 16 的正整數倍（%u）", bytes);
    Mbar *m = mbar_find(b, "x_bulk_g2s", false);
    mbar_use_check(m, "x_bulk_g2s");
    sh_check(d, bytes, 16, "bulk 複製目的");
    g_check(src, bytes, 16, "bulk 複製來源");
    sh_write(c, (size_t)d.off, bytes, false, S_PEND_BULK);
    memset(c->arena + d.off, POISON, bytes);
    m->copies.push_back(Mbar::Copy{(uint32_t)d.off, src, bytes});
}

inline int mbar_try_wait(const sraw &b, unsigned parity)
{
    Fiber *f = g_cur;
    Cta *c = f->cta;
    preempt_point();
    Mbar *m = mbar_find(b, "x_mbar_try_wait_parity", false);
    mbar_use_check(m, "x_mbar_try_wait_parity");
    if (!m->copies.empty()) {
        mbar_land(c, m);
        if (m->tx < 0)
            fail(E_MBAR, "bulk 複製完成的位元組比 expect_tx 宣告的多 %lld", (long long)-m->tx);
        mbar_try_complete(m);
    }
    if ((m->phase & 1u) != (parity & 1u)) {
        size_t i = (size_t)c->nthr + (size_t)mbar_index(m);
        for (size_t k = 0; k < m->snap.size(); k++)
            f->vc[k] = std::max(f->vc[k], m->snap[k]);
        if (f->vc[i] < m->phase)
            f->vc[i] = m->phase;
        progress();
        return 1;
    }
    Launch *L = g_launch;
    if (L->park == c)
        L->park = nullptr; /* a thread of the parked CTA spins: end the park */
    if (++L->spin > 200000u + 64u * L->nthr * (unsigned)L->cfg.resident)
        fail(E_DEADLOCK, "mbarrier（位移 %u）的階段一直沒有完成：還差 %u 個到達、%lld 個位元組", m->off, m->pending,
             (long long)m->tx);
    yield_now();
    return 0;
}

/* ------------------------------------------------------------------------ */
/* atomics                                                                   */
/* ------------------------------------------------------------------------ */
inline float ftz(float v) { return std::fpclassify(v) == FP_SUBNORMAL ? copysignf(0.0f, v) : v; }

template <class T, class F> inline T g_atomic(T *p, F op)
{
    preempt_point();
    g_check(p, sizeof(T), sizeof(T), "全域 atomic");
    T old;
    memcpy(&old, p, sizeof(T));
    T nv = op(old);
    memcpy(p, &nv, sizeof(T));
    Launch *L = g_launch;
    if (L && g_cur && L->cfg.park_ppm && !L->cfg.in_order && !L->park &&
        L->rng.below(1000000u) < L->cfg.park_ppm) {
        L->park = g_cur->cta;
        L->park_gen = g_cur->cta->gen;
        /* half of the parks hold the issuer too (a ticket drawn before the
         * CTA's own contribution is published), half let it run on */
        L->park_by = L->rng.below(2u) ? g_cur : nullptr;
        L->res.parks++;
        if (!L->park_by)
            yield_now(); /* the issuer stops here too */
    }
    return old;
}

template <class T, class F> inline T s_atomic(const sptr<T> &q, F op)
{
    preempt_point();
    sh_check(q.p, sizeof(T), sizeof(T), "共享 atomic");
    sh_read(q.p.c, (size_t)q.p.off, sizeof(T), true);
    T old;
    memcpy(&old, q.p.c->arena + q.p.off, sizeof(T));
    T nv = op(old);
    sh_write(q.p.c, (size_t)q.p.off, sizeof(T), true, S_VALID);
    memcpy(q.p.c->arena + q.p.off, &nv, sizeof(T));
    return old;
}

/* ------------------------------------------------------------------------ */
/* launch                                                                    */
/* ------------------------------------------------------------------------ */
inline void fiber_main(Fiber *f);

extern "C" inline void emu_fiber_entry(void *arg) { fiber_main((Fiber *)arg); }

#ifndef EMU_ASM_SWITCH
inline void uc_entry(unsigned lo, unsigned hi)
{
    fiber_main((Fiber *)(((uintptr_t)hi << 32) | (uintptr_t)lo));
}
#endif

inline void fiber_prepare(Fiber *f)
{
    char *top = f->map + f->map_len;
#ifdef EMU_ASM_SWITCH
    uintptr_t t = ((uintptr_t)top) & ~(uintptr_t)15;
    uint64_t *sp = (uint64_t *)t;
    *--sp = (uint64_t)(uintptr_t)&emu_ctx_entry;  /* ret: rsp is 16-aligned after it */
    *--sp = 0;                              /* rbp */
    *--sp = 0;                              /* rbx */
    *--sp = (uint64_t)(uintptr_t)f;         /* r12: argument */
    *--sp = (uint64_t)(uintptr_t)&emu_fiber_entry; /* r13: function */
    *--sp = 0;                              /* r14 */
    *--sp = 0;                              /* r15 */
    uint32_t mx;
    uint16_t cw;
    __asm__ volatile("stmxcsr %0" : "=m"(mx));
    __asm__ volatile("fnstcw %0" : "=m"(cw));
    *--sp = ((uint64_t)cw << 32) | mx;
    f->sp = sp;
#else
    getcontext(&f->uc);
    f->uc.uc_stack.ss_sp = f->map + (size_t)sysconf(_SC_PAGESIZE);
    f->uc.uc_stack.ss_size = f->map_len - (size_t)sysconf(_SC_PAGESIZE);
    f->uc.uc_link = nullptr;
    uintptr_t a = (uintptr_t)f;
    makecontext(&f->uc, (void (*)())uc_entry, 2, (unsigned)(a & 0xffffffffu), (unsigned)(a >> 32));
    (void)top;
#endif
}

inline Fiber *fiber_get(size_t i, size_t stack)
{
    while (g_pool.size() <= i)
        g_pool.push_back(new Fiber());
    Fiber *f = g_pool[i];
    size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    size_t want = ((stack + pg - 1) / pg + 1) * pg;
    if (f->map_len != want) {
        if (f->map)
            munmap(f->map, f->map_len);
        f->map = (char *)mmap(nullptr, want, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (f->map == MAP_FAILED) {
            fprintf(stderr, "模擬器：配置執行緒堆疊失敗\n");
            abort();
        }
        mprotect(f->map, pg, PROT_NONE);
        f->map_len = want;
    }
    return f;
}

inline void cta_admit(Launch *L, int slot, unsigned id)
{
    Cta &c = L->cta[slot];
    const Config &g = L->cfg;
    c.slot = slot;
    c.active = true;
    c.gen = ++g_gen;
    c.bid = uint3{id % g.grid.x, (id / g.grid.x) % g.grid.y, id / (g.grid.x * g.grid.y)};
    c.nthr = (int)L->nthr;
    c.live = (int)L->nthr;
    c.at_bar = 0;
    c.exited = 0;
    c.cep = 1;
    c.wep.assign(L->nwarp, 1);
    c.warps.assign(L->nwarp, Warp());
    for (unsigned w = 0; w < L->nwarp; w++) {
        unsigned n = L->nthr - w * 32 < 32 ? L->nthr - w * 32 : 32;
        c.warps[w].members = n == 32 ? 0xffffffffu : ((1u << n) - 1u);
    }
    if (!c.arena) {
        c.cap = ((g.shared_limit ? g.shared_limit : 64) + 63) & ~(size_t)63;
        c.arena = (unsigned char *)aligned_alloc(64, c.cap);
        c.sh = (Sh *)calloc(c.cap, sizeof(Sh)); /* zero: S_UNINIT */
        if (!c.arena || !c.sh) {
            fprintf(stderr, "模擬器：配置共享記憶體的影子狀態失敗\n");
            abort();
        }
        memset(c.arena, POISON, c.cap);
        c.hiwater = 0;
    }
    memset(c.arena, POISON, c.hiwater);
    memset(c.sh, 0, c.hiwater * sizeof(Sh));
    c.hiwater = 0;
    c.used = 0;
    c.dyn_off = 0;
    c.dyn_size = 0;
    if (g.dyn_shared) {
        c.dyn_size = g.dyn_shared;
        c.used = c.dyn_size;
        c.hiwater = c.used;
    }
    c.nmb = 0;
    c.hb = false;
    c.th.resize(L->nthr);
    for (unsigned t = 0; t < L->nthr; t++) {
        Fiber *f = fiber_get((size_t)slot * L->nthr + t, g.stack_bytes);
        c.th[t] = f;
        f->tid = uint3{t % g.block.x, (t / g.block.x) % g.block.y, t / (g.block.x * g.block.y)};
        f->lin = (int)t;
        f->warp = (int)(t / 32);
        f->lane = (int)(t % 32);
        f->cta = &c;
        f->cpa.clear();
        f->cp_group = 1;
        f->vc.clear();
        f->bar_ret = 0;
        fiber_prepare(f);
        make_ready(f);
    }
}

inline void fiber_exit(Fiber *f)
{
    Cta *c = f->cta;
    Warp &w = c->warps[(size_t)f->warp];
    for (uint32_t m = w.waiting; m; m &= m - 1) {
        int l = __builtin_ctz(m);
        if ((w.mask[l] >> f->lane) & 1)
            fail(E_COLLECTIVE, "lane %d 在等 warp 集體操作（遮罩 0x%08x），lane %d 卻已經結束", l, w.mask[l], f->lane);
    }
    w.exited |= 1u << f->lane;
    c->live--;
    c->exited++;
    progress();
    if (c->live > 0 && c->at_bar == c->live) {
        if (!g_launch->cfg.exited_barrier_ok)
            fail(E_BARRIER, "有 %d 個執行緒已經結束，其餘 %d 個在 __syncthreads 等待", c->exited, c->live);
        release_bar(c);
    }
    f->state = F_DONE;
    ctx_to_sched(f);
}

inline void fiber_main(Fiber *f)
{
    g_launch->thunk(g_launch->obj);
    fiber_exit(f);
    abort();
}

inline bool fp_selfcheck()
{
    /* (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 rounds (tie to even) to 1 + 2^-11 */
    volatile float a = 1.0f + 0x1p-12f, c = -(1.0f + 0x1p-11f);
    float x = a, y = a, z = c;
    float sep = x * y + z;            /* rounded product: 0 */
    float fus = fmaf(x, y, z);        /* exact: 2^-24 */
    return sep == 0.0f && fus == 0x1p-24f;
}

inline bool is_parked(const Launch *L, const Fiber *f)
{
    return f->cta == L->park && f != L->park_by && f->cta->gen == L->park_gen;
}

/* A random ready thread outside the parked CTA (park_by, when set, counts
 * as outside); when there is none the park ends and any ready thread is
 * taken.  Called only after the admission of new CTAs, so "none" means
 * every other CTA has exited or is blocked and no CTA waits for a slot. */
inline size_t pick_unparked(Launch *L)
{
    const uint32_t n = (uint32_t)L->ready.size();
    for (int t = 0; t < 16; t++) {
        size_t k = L->rng.below(n);
        if (!is_parked(L, L->ready[k]))
            return k;
    }
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < n; i++)
        cnt += !is_parked(L, L->ready[i]);
    if (cnt == 0) {
        L->park = nullptr;
        return L->rng.below(n);
    }
    uint32_t r = L->rng.below(cnt);
    for (uint32_t i = 0; i < n; i++)
        if (!is_parked(L, L->ready[i]) && r-- == 0)
            return i;
    return 0; /* not reached */
}

inline void sched_run(Launch *L, unsigned ncta)
{
    std::vector<unsigned> order(ncta);
    for (unsigned i = 0; i < ncta; i++)
        order[i] = i;
    if (!L->cfg.in_order)
        for (unsigned i = ncta; i > 1; i--)
            std::swap(order[i - 1], order[L->rng.below(i)]);
    unsigned next = 0;
    int res = L->cfg.resident;
    size_t rr = 0;
    for (;;) {
        if (L->abort)
            return;
        int nact = 0;
        for (int s = 0; s < res; s++) {
            Cta &c = L->cta[s];
            if (c.active && c.live == 0)
                c.active = false;
            if (!c.active && next < ncta) {
                cta_admit(L, s, order[next++]);
                L->res.ctas++;
            }
            nact += c.active;
        }
        if (nact == 0)
            return;
        if (L->ready.empty()) {
            int nbar = 0, ncoll = 0;
            for (int s = 0; s < res; s++)
                for (Fiber *t : L->cta[s].th)
                    if (L->cta[s].active) {
                        nbar += t->state == F_BAR;
                        ncoll += t->state == F_COLL;
                    }
            L->res.ok = false;
            L->res.err = E_DEADLOCK;
            char b[256];
            snprintf(b, sizeof b, "%s：沒有可以執行的執行緒（%d 個在 __syncthreads，%d 個在 warp 集體操作；常見原因：只有部分執行緒走到 barrier 或集體操作）",
                     L->cfg.name, nbar, ncoll);
            L->res.msg = std::string(err_name(E_DEADLOCK)) + "：" + b;
            L->abort = true;
            return;
        }
        size_t k;
        if (L->cfg.in_order)
            k = rr++ % L->ready.size();
        else if (L->park)
            k = pick_unparked(L);
        else
            k = L->rng.below((uint32_t)L->ready.size());
        Fiber *f = L->ready[k];
        L->ready[k] = L->ready.back();
        L->ready[k]->ridx = (int)k;
        L->ready.pop_back();
        f->state = F_RUN;
        g_cur = f;
#ifdef EMU_ASM_SWITCH
        emu_ctx_switch(&L->sched_sp, f->sp);
#else
        swapcontext(&L->sched_uc, &f->uc);
#endif
        g_cur = nullptr;
    }
}

template <class F> inline void thunk_of(void *o) { (*(F *)o)(); }

inline Result run(const Config &cfg, void (*thunk)(void *), void *obj)
{
    Result bad;
    bad.ok = false;
    bad.err = E_USAGE;
    if (g_launch) {
        bad.msg = "發射設定錯誤：核心裡不能再發射核心";
        return bad;
    }
    if (!fp_selfcheck()) {
        bad.msg = "發射設定錯誤：浮點運算被合併成 FMA；模擬器測試要用 -ffp-contract=off 編譯";
        return bad;
    }
    unsigned long long nthr = (unsigned long long)cfg.block.x * cfg.block.y * cfg.block.z;
    unsigned long long ncta = (unsigned long long)cfg.grid.x * cfg.grid.y * cfg.grid.z;
    char b[256];
    if (nthr == 0 || nthr > 1024 || cfg.block.z > 64 || ncta == 0 || ncta > 0x7fffffffull ||
        cfg.resident < 1 || cfg.resident > MAX_RES || (cfg.raw_shared && cfg.resident != 1) ||
        cfg.dyn_shared > cfg.shared_limit || cfg.shared_limit > 96 * 1024) {
        snprintf(b, sizeof b,
                 "發射設定錯誤：block %llu 個執行緒（1..1024）、grid %llu 個 CTA、resident %d（1..%d；raw_shared 時只能 1）、dyn_shared %zu",
                 nthr, ncta, cfg.resident, (int)MAX_RES, cfg.dyn_shared);
        bad.msg = b;
        return bad;
    }
    std::string why;
    if (!canaries_ok(&why)) {
        bad.err = E_CANARY;
        bad.msg = std::string(err_name(E_CANARY)) + "（發射之前）：" + why;
        return bad;
    }
    Launch *L = new Launch();
    L->cfg = cfg;
    L->nthr = (unsigned)nthr;
    L->nwarp = (unsigned)((nthr + 31) / 32);
    L->thunk = thunk;
    L->obj = obj;
    L->rng = Rng(cfg.seed * 0x2545f4914f6cdd1dull + 0x632be59bd9b4e019ull);
    for (int s = 0; s < MAX_RES; s++)
        L->cta[s].active = false;
    g_launch = L;
    sched_run(L, (unsigned)ncta);
    g_launch = nullptr;
    g_cur = nullptr;
    Result r = L->res;
    for (int s = 0; s < MAX_RES; s++) {
        free(L->cta[s].arena);
        free(L->cta[s].sh);
    }
    delete L;
    if (r.ok && !canaries_ok(&why)) {
        r.ok = false;
        r.err = E_CANARY;
        r.msg = std::string(err_name(E_CANARY)) + "：" + cfg.name + "：" + why;
    }
    return r;
}

/* Runs kernel k on cfg.grid x cfg.block with the given arguments (converted
 * to the kernel's parameter types, as kuLaunchKernel does). */
template <class... P, class... A> inline Result launch(const Config &cfg, void (*k)(P...), A &&...a)
{
    static_assert(sizeof...(P) == sizeof...(A), "argument count differs from the kernel's");
    std::tuple<P...> args(static_cast<P>(a)...);
    auto call = [&]() { std::apply(k, args); };
    return run(cfg, &thunk_of<decltype(call)>, &call);
}

} /* namespace emu */

/* ------------------------------------------------------------------------ */
/* CUDA names                                                                */
/* ------------------------------------------------------------------------ */
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#ifdef KUDA_EMU_STABLE
#define __shared__ static
#else
#define __shared__ use_X_SHARED_from_x_gpu_h_for_shared_memory
#endif
#define threadIdx (emu::g_cur->tid)
#define blockIdx (emu::g_cur->cta->bid)
#define blockDim (emu::g_launch->cfg.block)
#define gridDim (emu::g_launch->cfg.grid)
#define warpSize 32

static inline void __syncthreads(void) { emu::syncthreads_acc(0, 0); }
static inline int __syncthreads_count(int p) { return emu::syncthreads_acc(1, p); }
static inline int __syncthreads_or(int p) { return emu::syncthreads_acc(1, p) != 0; }
static inline int __syncthreads_and(int p) { return emu::syncthreads_acc(2, p); }
static inline void __syncwarp(unsigned m = 0xffffffffu)
{
    uint32_t in[1] = {0}, out[1];
    emu::collective(emu::K_SYNCWARP, m, in, 1, out, 1, "__syncwarp");
}
static inline void __threadfence(void) { emu::preempt_point(); }
static inline void __threadfence_block(void) { emu::preempt_point(); }
static inline void __threadfence_system(void) { emu::preempt_point(); }
static inline unsigned __activemask(void)
{
    emu::Fiber *f = emu::g_cur;
    const emu::Warp &w = f->cta->warps[(size_t)f->warp];
    return w.members & ~w.exited;
}

#define EMU_SHFL(name, kind)                                                              \
    static inline int name(unsigned m, int v, int s, int w = 32)                          \
    {                                                                                     \
        return emu::shfl_any(kind, m, v, s, w, #name);                                    \
    }                                                                                     \
    static inline unsigned name(unsigned m, unsigned v, int s, int w = 32)                \
    {                                                                                     \
        return emu::shfl_any(kind, m, v, s, w, #name);                                    \
    }                                                                                     \
    static inline float name(unsigned m, float v, int s, int w = 32)                      \
    {                                                                                     \
        return emu::shfl_any(kind, m, v, s, w, #name);                                    \
    }                                                                                     \
    static inline long long name(unsigned m, long long v, int s, int w = 32)              \
    {                                                                                     \
        return emu::shfl_any(kind, m, v, s, w, #name);                                    \
    }                                                                                     \
    static inline unsigned long long name(unsigned m, unsigned long long v, int s, int w = 32) \
    {                                                                                     \
        return emu::shfl_any(kind, m, v, s, w, #name);                                    \
    }                                                                                     \
    static inline double name(unsigned m, double v, int s, int w = 32)                    \
    {                                                                                     \
        return emu::shfl_any(kind, m, v, s, w, #name);                                    \
    }
EMU_SHFL(__shfl_sync, emu::K_SHFL_IDX)
EMU_SHFL(__shfl_up_sync, emu::K_SHFL_UP)
EMU_SHFL(__shfl_down_sync, emu::K_SHFL_DOWN)
EMU_SHFL(__shfl_xor_sync, emu::K_SHFL_XOR)
#undef EMU_SHFL

static inline unsigned __ballot_sync(unsigned m, int p)
{
    uint32_t in[1] = {(uint32_t)(p != 0)}, out[1];
    emu::collective(emu::K_VOTE, m, in, 1, out, 1, "__ballot_sync");
    return out[0];
}
static inline int __any_sync(unsigned m, int p) { return __ballot_sync(m, p) != 0; }
static inline int __all_sync(unsigned m, int p) { return __ballot_sync(m, p) == m; }

/* global atomics */
#define EMU_ATOM(name, T, expr)                                                         \
    static inline T name(T *p, T v)                                                     \
    {                                                                                   \
        return emu::g_atomic(p, [&](T o) -> T { (void)o; return (T)(expr); });                   \
    }                                                                                   \
    static inline T name(emu::sptr<T> p, T v)                                           \
    {                                                                                   \
        return emu::s_atomic(p, [&](T o) -> T { (void)o; return (T)(expr); });                   \
    }
#define EMU_ATOM_INT(name, expr)                                                        \
    EMU_ATOM(name, int, expr) EMU_ATOM(name, unsigned, expr)                            \
    EMU_ATOM(name, unsigned long long, expr)
EMU_ATOM_INT(atomicAdd, o + v)
EMU_ATOM(atomicSub, int, o - v)
EMU_ATOM(atomicSub, unsigned, o - v)
EMU_ATOM_INT(atomicMax, o > v ? o : v)
EMU_ATOM(atomicMax, long long, o > v ? o : v)
EMU_ATOM_INT(atomicMin, o < v ? o : v)
EMU_ATOM(atomicMin, long long, o < v ? o : v)
EMU_ATOM_INT(atomicExch, v)
EMU_ATOM(atomicExch, float, v)
EMU_ATOM_INT(atomicAnd, o & v)
EMU_ATOM_INT(atomicOr, o | v)
EMU_ATOM_INT(atomicXor, o ^ v)
/* device float atomicAdd flushes subnormal inputs and results (FTZ.RN) */
EMU_ATOM(atomicAdd, float, emu::ftz(emu::ftz(o) + emu::ftz(v)))
#undef EMU_ATOM_INT
#undef EMU_ATOM
#define EMU_CAS(T)                                                                      \
    static inline T atomicCAS(T *p, T c, T v)                                           \
    {                                                                                   \
        return emu::g_atomic(p, [&](T o) -> T { return o == c ? v : o; });              \
    }                                                                                   \
    static inline T atomicCAS(emu::sptr<T> p, T c, T v)                                 \
    {                                                                                   \
        return emu::s_atomic(p, [&](T o) -> T { return o == c ? v : o; });              \
    }
EMU_CAS(int)
EMU_CAS(unsigned)
EMU_CAS(unsigned long long)
#undef EMU_CAS

template <class T> static inline T __ldg(const T *p) { return emu::gload(p); }

/* float intrinsics: strict IEEE single (the file must be compiled with
 * -ffp-contract=off; emu::run checks it) */
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __frcp_rn(float a) { return 1.0f / a; }
static inline float __fsqrt_rn(float a) { return sqrtf(a); }
static inline int __float2int_rn(float a)
{
    if (a != a)
        return 0;
    double r = std::nearbyint((double)a);
    if (r >= 2147483647.0)
        return 2147483647;
    if (r <= -2147483648.0)
        return (int)0x80000000u;
    return (int)r;
}
static inline unsigned __float2uint_rn(float a)
{
    if (a != a)
        return 0;
    double r = std::nearbyint((double)a);
    if (r <= 0.0)
        return 0;
    if (r >= 4294967295.0)
        return 0xffffffffu;
    return (unsigned)r;
}
static inline int __float2int_rz(float a)
{
    if (a != a)
        return 0;
    double r = std::trunc((double)a);
    if (r >= 2147483647.0)
        return 2147483647;
    if (r <= -2147483648.0)
        return (int)0x80000000u;
    return (int)r;
}
static inline float __int2float_rn(int a) { return (float)a; }
static inline float __uint2float_rn(unsigned a) { return (float)a; }
static inline unsigned __float_as_uint(float f)
{
    unsigned u;
    memcpy(&u, &f, 4);
    return u;
}
static inline float __uint_as_float(unsigned u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline int __float_as_int(float f) { return (int)__float_as_uint(f); }
static inline float __int_as_float(int u) { return __uint_as_float((unsigned)u); }
static inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s)
{
    unsigned long long v = ((unsigned long long)y << 32) | x;
    unsigned r = 0;
    for (int i = 0; i < 4; i++) {
        unsigned sel = (s >> (4 * i)) & 0xfu;
        unsigned b = (unsigned)(v >> (8 * (sel & 7u))) & 0xffu;
        if (sel & 8u) /* prmt default mode: replicate the sign bit */
            b = (b & 0x80u) ? 0xffu : 0u;
        r |= b << (8 * i);
    }
    return r;
}
static inline int __popc(unsigned a) { return __builtin_popcount(a); }
static inline int __popcll(unsigned long long a) { return __builtin_popcountll(a); }
static inline int __clz(int a) { return a ? __builtin_clz((unsigned)a) : 32; }
static inline int __clzll(long long a) { return a ? __builtin_clzll((unsigned long long)a) : 64; }
static inline int __ffs(int a) { return __builtin_ffs(a); }
static inline unsigned __brev(unsigned a)
{
    unsigned r = 0;
    for (int i = 0; i < 32; i++)
        r |= ((a >> i) & 1u) << (31 - i);
    return r;
}
static inline unsigned __umulhi(unsigned a, unsigned b)
{
    return (unsigned)(((unsigned long long)a * b) >> 32);
}
static inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned s)
{
    unsigned long long v = ((unsigned long long)hi << 32) | lo;
    return (unsigned)((v << (s & 31)) >> 32);
}
static inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned s)
{
    unsigned long long v = ((unsigned long long)hi << 32) | lo;
    return (unsigned)(v >> (s & 31));
}
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
static inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
static inline long long min(long long a, long long b) { return a < b ? a : b; }
static inline long long max(long long a, long long b) { return a > b ? a : b; }

#endif /* KUDA_SIMT_EMU_H */
