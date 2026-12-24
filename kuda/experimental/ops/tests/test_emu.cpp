/*
 * test_emu.cpp - tests of the SIMT emulator itself (kuda/experimental/emu):
 * the primitives of x_gpu.h must have their device meaning, and every check
 * the emulator promises must fire on a kernel that breaks the rule (each
 * "mutant" kernel below must be caught, its correct twin must pass).
 *
 *   1. MMA fragments: hand-computed examples of the PTX ISA layouts for
 *      m16n8k32 u8.s8 / s8.s8 and m16n8k64 u4.s4 (literal register values),
 *      and random matrices distributed with an inverse mapping written
 *      independently of mma_emu.h; mutated fragments must fail.
 *   2. Warp collectives: shuffles (idx, up, down, xor, widths 32/16/8) and
 *      ballot against a host model of the CUDA rules.
 *   3. Atomics under random CTA order and preemption: an atomic ticket
 *      counter and a "last CTA merges in index order" reduction give the
 *      same result for 100 seeds; a non-atomic counter and an arrival-order
 *      merge (mutants) do not.
 *   4. Detection: missing __syncthreads (read after write, write after
 *      read), missing __syncwarp, uninitialised shared memory, cp.async
 *      read before its wait or without a barrier, bulk copies read before
 *      the mbarrier wait, mbarrier used before the barrier after its init,
 *      expect_tx mismatches, a full/empty mbarrier pipeline and the same
 *      pipeline without the empty wait, shared and global out-of-bounds and
 *      misaligned accesses of widths 1, 2, 4, 8 and 16, raw reads past an
 *      allocation (guard page, in a child process), raw writes before and
 *      after it (canaries), more than 48 KB of shared memory, barrier
 *      divergence, collective mismatches, random interleaving of global
 *      accesses without a barrier.
 *   5. Float and integer intrinsics: __fmaf_rn exactness, __float2int_rn,
 *      __byte_perm (with sign replication), FTZ of float atomicAdd.
 */
#include "simt_emu.h"
#include "x_gpu.h"
#include "emu_test.h"

#include <sys/wait.h>
#include <signal.h>
#include <limits.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- 1. MMA ----------------------------------------------------------------- */
/* in: 10 words per lane (a0..a3 b0 b1 c0..c3); out: 4 words per lane */
__global__ void k_mma(int kind, const uint32_t *in, int *out)
{
    int l = (int)threadIdx.x;
    uint32_t a[4], b[2];
    int c[4], d[4];
    for (int i = 0; i < 4; i++)
        a[i] = x_ldg(in + l * 10 + i);
    for (int i = 0; i < 2; i++)
        b[i] = x_ldg(in + l * 10 + 4 + i);
    for (int i = 0; i < 4; i++)
        c[i] = (int)x_ldg(in + l * 10 + 6 + i);
    if (kind == 0)
        x_mma_u8s8_16832(d, a, b, c);
    else if (kind == 1)
        x_mma_s8s8_16832(d, a, b, c);
    else
        x_mma_u4s4_16864(d, a, b, c);
    for (int i = 0; i < 4; i++)
        x_st(out + l * 4 + i, d[i]);
}

/* ---- 2. collectives ---------------------------------------------------------- */
__global__ void k_shfl(const int *in, int *out)
{
    int l = (int)(threadIdx.x & 31), w = (int)(threadIdx.x >> 5);
    int v = x_ldg(in + threadIdx.x);
    int s = (int)((threadIdx.x * 7u + 3u) & 31u);
    int width = w == 0 ? 32 : w == 1 ? 16 : 8;
    int *o = out + threadIdx.x * 6;
    x_st(o + 0, __shfl_sync(0xffffffffu, v, s, width));
    x_st(o + 1, __shfl_up_sync(0xffffffffu, v, 3, width));
    x_st(o + 2, __shfl_down_sync(0xffffffffu, v, 5, width));
    x_st(o + 3, __shfl_xor_sync(0xffffffffu, v, 6, width));
    x_st(o + 4, (int)__ballot_sync(0xffffffffu, (v & 1) != 0));
    float f = __shfl_xor_sync(0xffffffffu, (float)v * 0.5f, 1);
    x_st(o + 5, (int)(f * 2.0f));
    (void)l;
}

/* ---- 3. atomics ------------------------------------------------------------ */
__global__ void k_ticket(unsigned *ctr, unsigned *tickets, int racy)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned t;
    if (!racy) {
        t = atomicAdd(ctr, 1u);
    } else { /* mutant: read-modify-write without an atomic */
        t = x_ld(ctr);
        __threadfence();
        x_st(ctr, t + 1u);
    }
    x_st(tickets + i, t);
}

/* Each CTA reduces 256 values (tree in shared memory), the last CTA to
 * finish adds the partials in index order and resets the ticket.  The
 * mutant adds the partials in arrival order instead. */
__global__ void k_lastcta(const float *x, float *part, unsigned *done, float *out, int arrival)
{
    X_SHARED(float, s, 256);
    X_SHARED(unsigned, last, 1);
    int t = (int)threadIdx.x;
    s[t] = x_ldg(x + blockIdx.x * 256 + t);
    __syncthreads();
    for (int h = 128; h; h >>= 1) {
        if (t < h)
            s[t] = __fadd_rn(s[t], s[t + h]);
        __syncthreads();
    }
    if (t == 0) {
        float v = s[0];
        if (!arrival) {
            x_st(part + blockIdx.x, v);
        }
        __threadfence();
        unsigned k = atomicAdd(done, 1u);
        if (arrival)
            x_st(part + k, v);
        __threadfence();
        if (arrival)
            k = atomicAdd(done + 1, 1u);
        last[0] = k == gridDim.x - 1;
    }
    __syncthreads();
    if (last[0] && t == 0) {
        float a = 0.0f;
        for (unsigned b = 0; b < gridDim.x; b++)
            a = __fadd_rn(a, x_ld(part + b));
        x_st(out, a);
        x_st(done, 0u);
        x_st(done + 1, 0u);
    }
}

/* ---- 4. detection ---------------------------------------------------------- */
__global__ void k_sync(int variant, const float *in, float *out)
{
    X_SHARED(float, s, 256);
    int t = (int)threadIdx.x;
    if (variant >= 3) { /* initialised first: the race reads stale data */
        s[t] = 0.0f;
        __syncthreads();
        variant -= 2;
    }
    s[t] = x_ldg(in + t);
    if (variant != 1)
        __syncthreads();
    float v = s[255 - t];
    if (variant != 2)
        __syncthreads();
    s[t] = __fmul_rn(v, 2.0f);
    __syncthreads();
    x_st(out + t, (float)s[(t + 1) & 255]);
}

__global__ void k_uninit(float *out)
{
    X_SHARED(float, s, 256);
    int t = (int)threadIdx.x;
    if (t < 128)
        s[t] = (float)t;
    __syncthreads();
    x_st(out + t, (float)s[255 - t]);
}

__global__ void k_warp(int variant, int *out)
{
    X_SHARED(int, s, 32);
    int l = (int)threadIdx.x;
    if (l == 0)
        s[0] = 42;
    if (variant == 0)
        __syncwarp();
    x_st(out + l, (int)s[0]);
}

/* Partial-mask __syncwarp: it orders only the lanes in its mask.
 *   0  lanes 0..3 sync (0xF), lane 1 reads lane 0's write: ordered
 *   1  lane 0 writes, lanes 1..3 sync (0xE), lane 1 reads: race
 *   2  lane 0 writes, lanes 0 and 2 sync (0x5), lane 1 reads: race
 *   3  lanes 0..2 read, lanes 0 and 1 sync (0x3), lane 0 overwrites
 *      (lane 2's read is not ordered): race
 * (s[0] is written and a __syncthreads passed before each variant)
 *   4  lanes 0..7 read (more readers than the shadow keeps), lanes 0..7
 *      sync (0xFF), lane 0 overwrites: ordered
 *   5  as 4, but only lanes 0..6 sync (0x7F): lane 7's read is not
 *      ordered: race */
__global__ void k_warp_part(int variant, int *out)
{
    X_SHARED(int, s, 32);
    int l = (int)threadIdx.x;
    int v = -1;
    /* s[0] is valid before the test, so a read that comes first is not an
     * uninitialised read: every outcome of a race is E_RACE */
    if (l == 0)
        s[0] = 1;
    __syncthreads();
    if (variant >= 3) {
        int nr = variant == 3 ? 3 : 8;
        unsigned m = variant == 3 ? 0x3u : variant == 4 ? 0xFFu : 0x7Fu;
        if (l < nr)
            v = s[0];
        if ((m >> l) & 1u)
            __syncwarp(m);
        if (l == 0)
            s[0] = 2;
    } else {
        if (l == 0)
            s[0] = 42;
        if (variant == 0 && l < 4)
            __syncwarp(0xFu);
        if (variant == 1 && l >= 1 && l < 4)
            __syncwarp(0xEu);
        if (variant == 2 && (l == 0 || l == 2))
            __syncwarp(0x5u);
        if (l == 1)
            v = s[0];
    }
    x_st(out + l, v);
}

__global__ void k_cp(int variant, const uint4 *src, uint4 *out)
{
    X_SHARED(uint4, s, 512);
    int t = (int)threadIdx.x;
    s[t] = make_uint4(0u, 0u, 0u, 0u);
    s[256 + t] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    if (variant == 5) { /* source 4 bytes off */
        x_cp_async16(&s[t], (const char *)(src + t) + 4);
        x_cp_async_wait_all();
        return;
    }
    if (variant == 6) { /* destination past the array */
        x_cp_async16(&s[0] + 512 + t, src + t);
        x_cp_async_wait_all();
        return;
    }
    if (variant == 4) { /* zero fill: 4 of 16 bytes copied */
        x_cp_async16_zfill(&s[t], src + t, 4);
        x_cp_async_wait_all();
        x_st(out + t, (uint4)s[t]);
        return;
    }
    x_cp_async16(&s[t], src + t);
    x_cp_async_commit();
    x_cp_async16(&s[256 + t], src + 256 + t);
    x_cp_async_commit();
    if (variant == 1) {
        x_st(out + t, (uint4)s[t]); /* before any wait */
        return;
    }
    x_cp_async_wait<1>();
    x_st(out + t, (uint4)s[t]); /* own copy, group 1 complete */
    if (variant == 2) {
        x_st(out + 256 + t, (uint4)s[256 + t]); /* group 2 still pending */
        return;
    }
    x_cp_async_wait<0>();
    if (variant != 3)
        __syncthreads();
    x_st(out + 256 + t, (uint4)s[511 - t]); /* another thread's copy */
}

__global__ void k_bulk(int variant, const uint4 *src, uint4 *out)
{
    X_SHARED(uint4, s, 256);
    X_SHARED(uint64_t, bar, 1);
    int t = (int)threadIdx.x;
    if (t == 0)
        x_mbar_init(&bar[0], 1);
    if (variant != 2)
        __syncthreads();
    if (variant == 5 && t == 1) {
        uint64_t v = bar[0]; /* plain read of the mbarrier object */
        (void)v;
    }
    if (t == 0) {
        unsigned expect = variant == 3 ? 4096u : variant == 4 ? 2048u : 4096u;
        unsigned bytes = variant == 3 ? 2048u : variant == 6 ? 4008u : 4096u;
        x_mbar_arrive_expect_tx(&bar[0], expect);
        x_bulk_g2s(&s[0], src, bytes, &bar[0]);
    }
    if (variant == 1) {
        x_st(out + t, (uint4)s[255 - t]); /* before the wait */
        return;
    }
    x_mbar_wait_parity(&bar[0], 0);
    x_st(out + t, (uint4)s[255 - t]);
}

/* Producer thread 0 streams n chunks of 1 KB through two slots (full and
 * empty mbarriers); 96 consumer threads (warps 1..3) sum one element of
 * each chunk.  Mutant (variant 1): the producer does not wait for the
 * empty barrier before refilling a slot. */
__global__ void k_pipe(int variant, const uint4 *src, int n, float *out)
{
    X_SHARED(uint4, ring, 128);
    X_SHARED(uint64_t, full, 2);
    X_SHARED(uint64_t, empty, 2);
    int t = (int)threadIdx.x;
    if (t == 0) {
        x_mbar_init(&full[0], 1);
        x_mbar_init(&full[1], 1);
        x_mbar_init(&empty[0], 96);
        x_mbar_init(&empty[1], 96);
    }
    __syncthreads();
    if (t == 0) {
        for (int i = 0; i < n; i++) {
            int slot = i & 1;
            if (i >= 2 && variant == 0)
                x_mbar_wait_parity(&empty[slot], (unsigned)(((i >> 1) - 1) & 1));
            x_mbar_arrive_expect_tx(&full[slot], 1024);
            x_bulk_g2s(&ring[slot * 64], src + i * 64, 1024, &full[slot]);
        }
    } else if (t >= 32) {
        int c = t - 32;
        float sum = 0.0f;
        for (int i = 0; i < n; i++) {
            int slot = i & 1;
            x_mbar_wait_parity(&full[slot], (unsigned)((i >> 1) & 1));
            uint4 v = ring[slot * 64 + (c & 63)];
            sum = __fadd_rn(sum, __uint_as_float(v.x));
            x_mbar_arrive(&empty[slot]);
        }
        x_st(out + c, sum);
    }
}

/* one access of width w at byte offset off of a 64-byte shared array */
__global__ void k_sh_width(int w, int off, int write, unsigned *out)
{
    X_SHARED(unsigned char, b, 64);
    for (int i = 0; i < 64; i++)
        b[i] = (unsigned char)i;
    X_SPTR(unsigned char) p = &b[0] + off;
    unsigned r = 0;
    switch (w) {
    case 1:
        if (write) *p = 7; else r = *p;
        break;
    case 2:
        if (write) *X_SCAST(uint16_t, p) = 7; else r = *X_SCAST(uint16_t, p);
        break;
    case 4:
        if (write) *X_SCAST(uint32_t, p) = 7u; else r = *X_SCAST(uint32_t, p);
        break;
    case 8: {
        if (write) {
            *X_SCAST(uint2, p) = make_uint2(7u, 7u);
        } else {
            uint2 v = *X_SCAST(uint2, p);
            r = v.x ^ v.y;
        }
        break;
    }
    default: {
        if (write) {
            *X_SCAST(uint4, p) = make_uint4(7u, 7u, 7u, 7u);
        } else {
            uint4 v = *X_SCAST(uint4, p);
            r = v.x ^ v.w;
        }
        break;
    }
    }
    x_st(out, r);
}

__global__ void k_g_width(int w, const unsigned char *g, long long off, int write, unsigned *out)
{
    const unsigned char *p = g + off;
    unsigned r = 0;
    switch (w) {
    case 1:
        if (write) x_st((unsigned char *)p, (unsigned char)1); else r = x_ldg(p);
        break;
    case 2:
        if (write) x_st((uint16_t *)p, (uint16_t)1); else r = x_ldg((const uint16_t *)p);
        break;
    case 4:
        if (write) x_st((uint32_t *)p, 1u); else r = x_ldg((const uint32_t *)p);
        break;
    case 8:
        if (write) x_st((uint2 *)p, make_uint2(1u, 1u)); else r = x_ldg((const uint2 *)p).x;
        break;
    default:
        if (write) x_st((uint4 *)p, make_uint4(1u, 1u, 1u, 1u)); else r = x_ldg((const uint4 *)p).x;
        break;
    }
    x_st(out, r);
}

/* raw accesses (no wrapper): only the guard page and the canaries see them */
__global__ void k_raw(int mode, unsigned char *g, int n, unsigned *out)
{
    unsigned r = 0;
    if (mode == 0)
        r = g[n - 1];      /* last byte: fine */
    else if (mode == 1)
        r = g[n];          /* first byte past the end: guard page */
    else if (mode == 2)
        g[-1] = 1;         /* before the start: canary */
    else
        g[n] = 1;          /* tail slack (n not a multiple of 16): canary */
    x_st(out, r);
}

__global__ void k_big(int variant, float *out)
{
    int t = (int)threadIdx.x;
    if (variant == 0) {
        X_SHARED(float, a, 12288); /* exactly 48 KB */
        a[t] = 1.0f;
        __syncthreads();
        x_st(out + t, (float)a[(t + 1) & 255]);
    } else if (variant == 1) {
        X_SHARED(float, a, 12289); /* 48 KB + 4 bytes */
        a[t] = 1.0f;
    } else if (variant == 2) {
        X_SHARED(float, a, 8192);  /* 32 KB */
        X_SHARED(float, b, 5120);  /* + 20 KB */
        a[t] = 1.0f;
        b[t] = 1.0f;
    } else { /* with dyn_shared */
        X_SHARED_DYN(float, d);
        X_SHARED(float, a, 8192);
        d[t] = 1.0f;
        a[t] = 2.0f;
        __syncthreads();
        x_st(out + t, __fadd_rn((float)d[(t + 1) & 255], (float)a[(t + 3) & 255]));
    }
}

__global__ void k_div(int variant, float *out)
{
    X_SHARED(float, s, 256);
    int t = (int)threadIdx.x;
    if (t >= 128)
        return;
    s[t] = 1.0f;
    if (variant == 1)
        __syncthreads();
    x_st(out + t, (float)s[t]);
}

__global__ void k_coll(int variant, int *out)
{
    int l = (int)threadIdx.x;
    int v = l;
    if (variant == 0) {
        if (l < 16)
            v = __shfl_xor_sync(0x0000ffffu, v, 1);
    } else if (variant == 1) {
        if (l < 16)
            v = __shfl_xor_sync(0xffffffffu, v, 1);
    } else if (variant == 2) {
        if (l < 16)
            v = __shfl_xor_sync(0xffffffffu, v, 1);
        else
            v = (int)__ballot_sync(0xffffffffu, v & 1);
    } else if (variant == 3) {
        if (l < 31) {
            uint32_t a[4] = {0, 0, 0, 0}, b[2] = {0, 0};
            int c[4] = {0, 0, 0, 0}, d[4];
            x_mma_u8s8_16832(d, a, b, c);
            v = d[0];
        }
    } else {
        if (l < 16)
            v = __shfl_xor_sync(0x0000ffffu, v, 16);
    }
    x_st(out + l, v);
}

/* thread 0 publishes a value in global memory, the others read it without
 * (variant 1) or with (variant 0) a barrier in between */
__global__ void k_globrace(int variant, int *g, int *out)
{
    int t = (int)threadIdx.x;
    if (t == 0)
        x_st(g + blockIdx.x, 1);
    if (variant == 0)
        __syncthreads();
    x_st(out + blockIdx.x * blockDim.x + t, x_ld(g + blockIdx.x));
}

/* the remaining x_gpu.h functions and CUDA names, with their results */
__global__ void k_misc(const uint4 *src, uint4 *out, int *cnt)
{
    X_SHARED(uint4, s, 256);
    X_SHARED(uint64_t, bar, 1);
    int t = (int)threadIdx.x;
    x_griddep_wait();
    uint64_t pol = x_policy_evict_first();
    uint4 h = x_ld_hint(src + t, pol);
    x_prefetch_l2(src, 4096);
    if (t == 0)
        x_mbar_init(&bar[0], 32); /* 32 plain arrivals, bytes declared apart */
    __syncthreads();
    if (t == 0) {
        x_mbar_expect_tx(&bar[0], 4096);
        x_bulk_g2s(&s[0], src, 4096, &bar[0]);
    }
    if (t < 32)
        x_mbar_arrive(&bar[0]);
    x_mbar_wait_parity(&bar[0], 0);
    uint4 v = s[255 - t];
    x_st(out + t, make_uint4(v.x, h.y, v.z, h.w));
    int c = __syncthreads_count(t % 3 == 0);
    int o = __syncthreads_or(t == 77);
    int a = __syncthreads_and(t < 1000);
    int z = __syncthreads_and(t != 5);
    unsigned am = __activemask();
    int any = __any_sync(0xffffffffu, (t & 31) == 7), all = __all_sync(0xffffffffu, (t & 31) < 32);
    if (t == 0) {
        x_st(cnt + 0, c);
        x_st(cnt + 1, o);
        x_st(cnt + 2, a);
        x_st(cnt + 3, z);
        x_st(cnt + 4, (int)am);
        x_st(cnt + 5, any + 2 * all);
    }
    x_griddep_launch();
}

__global__ void k_ftz(float *acc, float v)
{
    atomicAdd(acc, v);
}

#ifdef __cplusplus
}
#endif

/* ============================================================================ */

static emu::Config cfg1(unsigned grid, unsigned block, uint64_t seed = 1, const char *name = "test")
{
    emu::Config c;
    c.grid = dim3(grid);
    c.block = dim3(block);
    c.seed = seed;
    c.name = name;
    return c;
}

/* Inverse fragment mapping, written from the PTX ISA tables independently of
 * mma_emu.h: for an element of A (m, k), B (k, n) or C (m, n), the lane, the
 * register and the element index within it.  E elements per register. */
struct Loc {
    int lane, reg, j;
};
static Loc loc_a(int K, int m, int k)
{
    int E = K == 64 ? 8 : 4, halfk = K / 2;
    int hi = k >= halfk, kk = k - hi * halfk;
    return Loc{(m & 7) * 4 + kk / E, (m >> 3) + 2 * hi, kk % E};
}
static Loc loc_b(int K, int k, int n)
{
    int E = K == 64 ? 8 : 4, halfk = K / 2;
    int hi = k >= halfk, kk = k - hi * halfk;
    return Loc{n * 4 + kk / E, hi, kk % E};
}
static Loc loc_c(int m, int n)
{
    return Loc{(m & 7) * 4 + n / 2, (m >> 3) * 2 + (n & 1), 0};
}

static void put(uint32_t *word, int j, int bits, int v)
{
    uint32_t m = (1u << bits) - 1u;
    *word = (*word & ~(m << (j * bits))) | (((uint32_t)v & m) << (j * bits));
}

/* runs k_mma once: frag = 32 x 10 words, d = 32 x 4 */
static emu::Result run_mma(int kind, const uint32_t *frag, int *d)
{
    uint32_t *gi = (uint32_t *)emu::galloc(32 * 10 * 4);
    int *go = (int *)emu::galloc(32 * 4 * 4);
    memcpy(gi, frag, 32 * 10 * 4);
    emu::Result r = emu::launch(cfg1(1, 32, 1, "k_mma"), k_mma, kind, (const uint32_t *)gi, go);
    memcpy(d, go, 32 * 4 * 4);
    emu::gfree(gi);
    emu::gfree(go);
    return r;
}

static void test_mma_hand()
{
    uint32_t f[32 * 10];
    int d[32 * 4];
    /* m16n8k32 u8.s8, PTX ISA layout:
     *  lane 0 a0 = A[0][0..3] = 1,2,3,4 ; lane 0 b0 = B[0..3][0] = 1,3,2,-1
     *      -> D[0][0] = 1 + 6 + 6 - 4 = 9 (lane 0, d0), plus c0 = 10 -> 19
     *  lane 1 a2 = A[0][20..23] = 1,1,1,1 ; lane 5 b1 = B[20..23][1] = -128 x4
     *      -> D[0][1] = -512 (lane 0, d1), plus c1 = 20 -> -492
     *  lane 0 a1 = A[8][0] = 255 (u8), with B[0][0] = 1
     *      -> D[8][0] = 255 (lane 0, d2), plus c2 = 30 -> 285 */
    memset(f, 0, sizeof f);
    f[0 * 10 + 0] = 0x04030201u;
    f[0 * 10 + 4] = 0xff020301u;
    f[1 * 10 + 2] = 0x01010101u;
    f[5 * 10 + 5] = 0x80808080u;
    f[0 * 10 + 1] = 0x000000ffu;
    f[0 * 10 + 6] = 10;
    f[0 * 10 + 7] = 20;
    f[0 * 10 + 8] = 30;
    emu::Result r = run_mma(0, f, d);
    int zero_rest = 1;
    for (int i = 3; i < 128; i++)
        zero_rest &= d[i] == 0;
    EMU_CHECK(r.ok && d[0] == 19 && d[1] == -492 && d[2] == 285 && zero_rest,
              "mma m16n8k32 u8.s8 手算例子：lane 0 的 d = {19, -492, 285, 0}（實際 {%d, %d, %d, %d}），其餘為 0",
              d[0], d[1], d[2], d[3]);
    /* s8.s8: A[8][0] = 0xff is -1 -> D[8][0] = -1 + 30 = 29 */
    r = run_mma(1, f, d);
    EMU_CHECK(r.ok && d[0] == 19 && d[1] == -492 && d[2] == 29,
              "mma m16n8k32 s8.s8 手算例子：lane 0 的 d = {19, -492, 29}（實際 {%d, %d, %d}）", d[0], d[1], d[2]);
    /* m16n8k64 u4.s4:
     *  lane 0 a0 = A[0][0] = 1, A[0][1] = 2 ; lane 0 b0 = B[0][0] = 3, B[1][0] = -1
     *      -> D[0][0] = 3 - 2 = 1 (lane 0, d0)
     *  lane 3 a3 = A[8][56..63], nibble 7 = 8 -> A[8][63] = 8 (u4)
     *  lane 31 b1 = B[56..63][7], nibble 7 = 8 -> B[63][7] = -8 (s4)
     *      -> D[8][7] = -64 (lane 3, d3)
     *  lane 2 a0 = A[0][16..23] = 15 x8 ; lane 2 b0 = B[16..23][0] = 7 x8
     *      -> adds 8 * 105 = 840 to D[0][0] -> 841 */
    memset(f, 0, sizeof f);
    f[0 * 10 + 0] = 0x00000021u;
    f[0 * 10 + 4] = 0x000000f3u;
    f[3 * 10 + 3] = 0x80000000u;
    f[31 * 10 + 5] = 0x80000000u;
    f[2 * 10 + 0] = 0xffffffffu;
    f[2 * 10 + 4] = 0x77777777u;
    r = run_mma(2, f, d);
    zero_rest = 1;
    for (int i = 1; i < 128; i++)
        zero_rest &= (i == 3 * 4 + 3) ? 1 : d[i] == 0;
    EMU_CHECK(r.ok && d[0] == 841 && d[3 * 4 + 3] == -64 && zero_rest,
              "mma m16n8k64 u4.s4 手算例子：lane 0 d0 = 841、lane 3 d3 = -64（實際 %d、%d），其餘為 0", d[0], d[15]);
    /* accumulator wraps modulo 2^32 (no .satfinite) */
    memset(f, 0, sizeof f);
    f[0 * 10 + 0] = 0x000000ffu;
    f[0 * 10 + 4] = 0x0000007fu;
    f[0 * 10 + 6] = 0x7fffffff;
    r = run_mma(0, f, d);
    EMU_CHECK(r.ok && d[0] == (int)(0x7fffffffu + 255u * 127u),
              "mma 累加超過 2^31 時取模 2^32（沒有 .satfinite）：%d", d[0]);
}

/* random matrices, fragments by the inverse mapping, D = A B + C in int64 */
static int mma_random(int kind, uint64_t seed, int mut)
{
    int K = kind == 2 ? 64 : 32, bits = kind == 2 ? 4 : 8;
    int asg = kind == 1, lo_a = asg ? -(1 << (bits - 1)) : 0, span_a = 1 << bits;
    EmuRng r(seed);
    static int A[16][64], B[64][8], C[16][8];
    uint32_t f[32 * 10];
    int d[32 * 4];
    memset(f, 0, sizeof f);
    for (int m = 0; m < 16; m++)
        for (int k = 0; k < K; k++) {
            A[m][k] = lo_a + (int)(r.u32() % (unsigned)span_a);
            Loc q = loc_a(K, m, k);
            put(&f[q.lane * 10 + q.reg], q.j, bits, A[m][k]);
        }
    for (int k = 0; k < K; k++)
        for (int n = 0; n < 8; n++) {
            B[k][n] = -(1 << (bits - 1)) + (int)(r.u32() % (1u << bits));
            Loc q = loc_b(K, k, n);
            put(&f[q.lane * 10 + 4 + q.reg], q.j, bits, B[k][n]);
        }
    for (int m = 0; m < 16; m++)
        for (int n = 0; n < 8; n++) {
            C[m][n] = (int)(r.u32() & 0xffffff) - 0x800000;
            Loc q = loc_c(m, n);
            f[q.lane * 10 + 6 + q.reg] = (uint32_t)C[m][n];
        }
    if (mut == 1) /* B registers of lanes 0 and 4 exchanged */
        for (int i = 0; i < 2; i++)
            std::swap(f[0 * 10 + 4 + i], f[4 * 10 + 4 + i]);
    if (mut == 2) /* a0 and a1 of every lane exchanged */
        for (int l = 0; l < 32; l++)
            std::swap(f[l * 10 + 0], f[l * 10 + 1]);
    emu::Result res = run_mma(kind, f, d);
    if (!res.ok)
        return 0;
    for (int m = 0; m < 16; m++)
        for (int n = 0; n < 8; n++) {
            long long acc = C[m][n];
            for (int k = 0; k < K; k++)
                acc += (long long)A[m][k] * B[k][n];
            Loc q = loc_c(m, n);
            if (d[q.lane * 4 + q.reg] != (int)acc)
                return 0;
        }
    return 1;
}

static void test_mma_random()
{
    static const char *kn[] = {"m16n8k32 u8.s8", "m16n8k32 s8.s8", "m16n8k64 u4.s4"};
    for (int kind = 0; kind < 3; kind++) {
        int ok = 1;
        for (int s = 0; s < 20; s++)
            ok &= mma_random(kind, 100u + (unsigned)s, 0);
        EMU_CHECK(ok, "mma %s：20 組隨機矩陣（片段照 PTX ISA 的反向對應擺放）D = A·B + C 完全相同", kn[kind]);
        EMU_CHECK(!mma_random(kind, 7u, 1), "mma %s 變異（lane 0 與 lane 4 的 B 暫存器對調）被抓到", kn[kind]);
        EMU_CHECK(!mma_random(kind, 7u, 2), "mma %s 變異（每個 lane 的 a0、a1 對調）被抓到", kn[kind]);
    }
}

static void test_shfl()
{
    const int NT = 96;
    int *in = (int *)emu::galloc(NT * 4), *out = (int *)emu::galloc(NT * 6 * 4);
    EmuRng r(3);
    for (int i = 0; i < NT; i++)
        in[i] = (int)(r.u32() & 0xffff);
    emu::Result res = emu::launch(cfg1(1, NT, 5, "k_shfl"), k_shfl, (const int *)in, out);
    emu_expect_ok(res, "shuffle 與 ballot");
    int bad = 0;
    for (int t = 0; t < NT; t++) {
        int w = t >> 5, l = t & 31, width = w == 0 ? 32 : w == 1 ? 16 : 8;
        int base = l - l % width, s = (int)(((unsigned)t * 7u + 3u) & 31u);
        int e_idx = in[w * 32 + base + s % width];
        int e_up = l - 3 >= base ? in[t - 3] : in[t];
        int e_down = l + 5 < base + width ? in[t + 5] : in[t];
        int xl = l ^ 6;
        int e_xor = xl < base + width ? in[w * 32 + xl] : in[t];
        unsigned bal = 0;
        for (int k = 0; k < 32; k++)
            bal |= (unsigned)(in[w * 32 + k] & 1) << k;
        int e_f = in[w * 32 + (l ^ 1)];
        const int *o = out + t * 6;
        bad += o[0] != e_idx || o[1] != e_up || o[2] != e_down || o[3] != e_xor || (unsigned)o[4] != bal ||
               o[5] != e_f;
    }
    EMU_CHECK(bad == 0, "__shfl_sync / _up / _down / _xor（width 32、16、8）與 __ballot_sync 符合 CUDA 的規則（%d 個執行緒不符）",
              bad);
}

static void test_atomics()
{
    const unsigned G = 8, B = 128, N = G * B;
    unsigned *ctr = (unsigned *)emu::galloc(4, 0), *tk = (unsigned *)emu::galloc(N * 4);
    int same = 1, racy_differs = 0;
    for (int s = 0; s < 100; s++) {
        *ctr = 0;
        emu::Config c = cfg1(G, B, 1000u + (unsigned)s, "k_ticket");
        c.resident = 4;
        c.preempt_ppm = 200000;
        emu::Result r = emu::launch(c, k_ticket, ctr, tk, 0);
        std::vector<unsigned> v(tk, tk + N);
        std::sort(v.begin(), v.end());
        int perm = 1;
        for (unsigned i = 0; i < N; i++)
            perm &= v[i] == i;
        same &= r.ok && *ctr == N && perm;
        *ctr = 0;
        r = emu::launch(c, k_ticket, ctr, tk, 1);
        racy_differs |= r.ok && *ctr != N;
    }
    EMU_CHECK(same, "atomic 計數器：100 個種子（隨機 CTA 順序、4 個 CTA 交錯、隨機搶先）都得到 %u，號碼是 0..%u 的排列", N,
              N - 1);
    EMU_CHECK(racy_differs, "變異（不用 atomic 的讀改寫）：至少一個種子少算（被抓到）");

    const unsigned GB = 16;
    float *x = (float *)emu::galloc(GB * 256 * 4), *part = (float *)emu::galloc(GB * 4);
    unsigned *done = (unsigned *)emu::galloc(8, 0);
    float *out = (float *)emu::galloc(4);
    EmuRng rr(9);
    for (unsigned i = 0; i < GB * 256; i++)
        x[i] = rr.normal() * (i % 7 == 0 ? 1000.0f : 1.0f);
    float first = 0.0f, mfirst = 0.0f;
    int lsame = 1, mdiff = 0, reset = 1;
    for (int s = 0; s < 100; s++) {
        emu::Config c = cfg1(GB, 256, 50u + (unsigned)s, "k_lastcta");
        c.resident = 3;
        c.preempt_ppm = 2000;
        emu::Result r = emu::launch(c, k_lastcta, (const float *)x, part, done, out, 0);
        if (s == 0)
            first = *out;
        lsame &= r.ok && memcmp(out, &first, 4) == 0;
        reset &= done[0] == 0 && done[1] == 0;
        r = emu::launch(c, k_lastcta, (const float *)x, part, done, out, 1);
        if (s == 0)
            mfirst = *out;
        mdiff |= r.ok && memcmp(out, &mfirst, 4) != 0;
    }
    EMU_CHECK(lsame && reset, "最後一個 CTA 依索引順序合併：100 個種子結果逐位元相同（%a），計數器都歸零", (double)first);
    EMU_CHECK(mdiff, "變異（依抵達順序合併）：不同種子的結果不同（被抓到）");
    emu::gfree(ctr);
    emu::gfree(tk);
    emu::gfree(x);
    emu::gfree(part);
    emu::gfree(done);
    emu::gfree(out);
}

static void test_detect_shared()
{
    float *in = (float *)emu::galloc(256 * 4), *out = (float *)emu::galloc(256 * 4);
    for (int i = 0; i < 256; i++)
        in[i] = (float)i;
    emu::Result r = emu::launch(cfg1(1, 256, 3, "k_sync"), k_sync, 0, (const float *)in, out);
    int vals = 1;
    for (int t = 0; t < 256; t++)
        vals &= out[t] == 2.0f * (float)(255 - ((t + 1) & 255));
    EMU_CHECK(r.ok && vals, "有兩個 __syncthreads 的共享記憶體交換：沒有錯誤，值正確");
    emu_expect_err2(emu::launch(cfg1(1, 256, 3, "k_sync"), k_sync, 1, (const float *)in, out), emu::E_RACE,
                    emu::E_SHARED_UNINIT, "變異：寫入之後讀別人的元素前少了 __syncthreads");
    emu_expect_err(emu::launch(cfg1(1, 256, 3, "k_sync"), k_sync, 3, (const float *)in, out), emu::E_RACE,
                   "變異：陣列先清成 0，之後寫入、讀別人的元素前少了 __syncthreads");
    emu_expect_err(emu::launch(cfg1(1, 256, 3, "k_sync"), k_sync, 2, (const float *)in, out), emu::E_RACE,
                   "變異：別人讀完之前就覆寫（少了第二個 __syncthreads）");
    emu_expect_err(emu::launch(cfg1(1, 256, 3, "k_uninit"), k_uninit, out), emu::E_SHARED_UNINIT,
                   "變異：讀了沒有寫過的共享記憶體");
    int *iout = (int *)emu::galloc(32 * 4);
    emu_expect_ok(emu::launch(cfg1(1, 32, 3, "k_warp"), k_warp, 0, iout), "lane 0 寫、__syncwarp、其他 lane 讀");
    emu_expect_err2(emu::launch(cfg1(1, 32, 3, "k_warp"), k_warp, 1, iout), emu::E_RACE, emu::E_SHARED_UNINIT,
                    "變異：同一個 warp 裡少了 __syncwarp");
    /* a partial-mask __syncwarp orders only the lanes in its mask */
    for (int s = 0; s < 20; s++) {
        unsigned sd = 300u + (unsigned)s;
        emu::Result q[6];
        int ok = 1;
        for (int v = 0; v < 6; v++) {
            q[v] = emu::launch(cfg1(1, 32, sd, "k_warp_part"), k_warp_part, v, iout);
            ok &= v == 0 || v == 4 ? q[v].ok : !q[v].ok && q[v].err == emu::E_RACE;
        }
        if (!ok)
            for (int v = 0; v < 6; v++)
                printf("     k_warp_part 變異 %d：ok %d err %d %s\n", v, (int)q[v].ok, (int)q[v].err,
                       q[v].ok ? "" : q[v].msg.c_str());
        if (!ok || s == 19) {
            EMU_CHECK(ok, "部分遮罩的 __syncwarp 只排序遮罩裡的 lane（20 個種子；寫入者或讀取者不在遮罩裡是競爭，"
                          "遮罩含雙方才算排序，讀取者超過 4 個時也一樣；停在種子 %d）", s);
            break;
        }
    }
    emu::gfree(iout);
    /* random thread order: the race is found for every seed, not by luck */
    int all = 1, nrace = 0;
    int *iw = (int *)emu::galloc(32 * 4);
    for (int s = 0; s < 20; s++) {
        emu::Result q = emu::launch(cfg1(1, 256, 100u + (unsigned)s, "k_sync"), k_sync, 1, (const float *)in, out);
        all &= !q.ok && (q.err == emu::E_RACE || q.err == emu::E_SHARED_UNINIT);
        q = emu::launch(cfg1(1, 256, 100u + (unsigned)s, "k_sync"), k_sync, 3, (const float *)in, out);
        all &= !q.ok && q.err == emu::E_RACE;
        nrace += !q.ok && q.err == emu::E_RACE;
        q = emu::launch(cfg1(1, 32, 100u + (unsigned)s, "k_warp"), k_warp, 1, iw);
        all &= !q.ok && (q.err == emu::E_RACE || q.err == emu::E_SHARED_UNINIT);
    }
    EMU_CHECK(all && nrace == 20,
              "少了 __syncthreads／__syncwarp 的三個變異在 20 個種子下都被抓到（先清成 0 的那個每次都是競爭：%d 次；偵測不靠執行順序的運氣）",
              nrace);
    emu::gfree(iw);
    emu::gfree(in);
    emu::gfree(out);
}

static void test_detect_async()
{
    uint4 *src = (uint4 *)emu::galloc(512 * 16), *out = (uint4 *)emu::galloc(512 * 16);
    for (int i = 0; i < 512; i++)
        src[i] = make_uint4((unsigned)i, (unsigned)i * 3u, (unsigned)i * 5u, 0xabcd0000u + (unsigned)i);
    emu::Result r = emu::launch(cfg1(1, 256, 4, "k_cp"), k_cp, 0, (const uint4 *)src, out);
    int vals = 1;
    for (int t = 0; t < 256; t++)
        vals &= out[t].x == (unsigned)t && out[256 + t].w == 0xabcd0000u + (unsigned)(511 - t);
    EMU_CHECK(r.ok && vals, "cp.async 兩組：wait_group 1 後讀自己的、wait_group 0 加 __syncthreads 後讀別人的：沒有錯誤，值正確");
    emu_expect_err(emu::launch(cfg1(1, 256, 4, "k_cp"), k_cp, 1, (const uint4 *)src, out), emu::E_SHARED_PENDING,
                   "變異：cp.async 還沒 wait 就讀");
    emu_expect_err(emu::launch(cfg1(1, 256, 4, "k_cp"), k_cp, 2, (const uint4 *)src, out), emu::E_SHARED_PENDING,
                   "變異：wait_group 1 之後讀第二組（還在進行中）");
    emu_expect_err2(emu::launch(cfg1(1, 256, 4, "k_cp"), k_cp, 3, (const uint4 *)src, out), emu::E_RACE,
                    emu::E_SHARED_PENDING, "變異：wait_group 0 之後沒有 __syncthreads 就讀別的執行緒複製的資料");
    r = emu::launch(cfg1(1, 256, 4, "k_cp"), k_cp, 4, (const uint4 *)src, out);
    vals = 1;
    for (int t = 0; t < 256; t++)
        vals &= out[t].x == (unsigned)t && out[t].y == 0 && out[t].z == 0 && out[t].w == 0;
    EMU_CHECK(r.ok && vals, "cp.async zfill：只複製 4 個位元組，其餘 12 個補 0");
    emu_expect_err(emu::launch(cfg1(1, 256, 4, "k_cp"), k_cp, 5, (const uint4 *)src, out), emu::E_GLOBAL_MISALIGN,
                   "變異：cp.async 16 位元組的來源沒有對齊 16");
    emu_expect_err(emu::launch(cfg1(1, 256, 4, "k_cp"), k_cp, 6, (const uint4 *)src, out), emu::E_SHARED_OOB,
                   "變異：cp.async 的目的超出共享陣列");

    r = emu::launch(cfg1(1, 256, 4, "k_bulk"), k_bulk, 0, (const uint4 *)src, out);
    vals = 1;
    for (int t = 0; t < 256; t++)
        vals &= out[t].x == (unsigned)(255 - t);
    EMU_CHECK(r.ok && vals, "bulk 複製 + mbarrier（expect_tx 4096）：等到階段完成後讀，沒有錯誤，值正確");
    emu_expect_err2(emu::launch(cfg1(1, 256, 4, "k_bulk"), k_bulk, 1, (const uint4 *)src, out),
                    emu::E_SHARED_PENDING, emu::E_SHARED_UNINIT, "變異：bulk 複製還沒等 mbarrier 就讀");
    emu_expect_err2(emu::launch(cfg1(1, 256, 4, "k_bulk"), k_bulk, 2, (const uint4 *)src, out), emu::E_RACE,
                    emu::E_MBAR, "變異：mbarrier 初始化之後沒有 __syncthreads 就被別的執行緒使用（或在初始化之前）");
    emu_expect_err(emu::launch(cfg1(1, 256, 4, "k_bulk"), k_bulk, 3, (const uint4 *)src, out), emu::E_DEADLOCK,
                   "變異：expect_tx 4096 但只複製 2048（階段永遠不會完成）");
    emu_expect_err(emu::launch(cfg1(1, 256, 4, "k_bulk"), k_bulk, 4, (const uint4 *)src, out), emu::E_MBAR,
                   "變異：expect_tx 2048 但複製 4096");
    emu_expect_err(emu::launch(cfg1(1, 256, 4, "k_bulk"), k_bulk, 5, (const uint4 *)src, out), emu::E_MBAR,
                   "變異：直接讀 mbarrier 物件");
    emu_expect_err(emu::launch(cfg1(1, 256, 4, "k_bulk"), k_bulk, 6, (const uint4 *)src, out), emu::E_ASYNC,
                   "變異：bulk 複製 4008 位元組（不是 16 的倍數）");

    const int NCH = 12;
    uint4 *ps = (uint4 *)emu::galloc(NCH * 64 * 16);
    float *po = (float *)emu::galloc(96 * 4);
    for (int i = 0; i < NCH * 64; i++)
        ps[i] = make_uint4(__float_as_uint((float)(i % 64) + 0.25f * (float)(i / 64)), 0u, 0u, 0u);
    int pok = 1, pval = 1, mcaught = 1, nrc = 0;
    for (int s = 0; s < 10; s++) {
        emu::Config c = cfg1(1, 128, 700u + (unsigned)s, "k_pipe");
        c.preempt_ppm = 50000;
        emu::Result q = emu::launch(c, k_pipe, 0, (const uint4 *)ps, NCH, po);
        pok &= q.ok;
        if (!q.ok && s == 0)
            printf("      %s\n", q.msg.c_str());
        for (int cc = 0; cc < 96; cc++) {
            float e = 0.0f;
            for (int i = 0; i < NCH; i++)
                e += (float)(cc & 63) + 0.25f * (float)i;
            pval &= po[cc] == e;
        }
        q = emu::launch(c, k_pipe, 1, (const uint4 *)ps, NCH, po);
        mcaught &= !q.ok && (q.err == emu::E_RACE || q.err == emu::E_SHARED_PENDING);
        nrc += !q.ok && q.err == emu::E_RACE;
        if (q.ok || (q.err != emu::E_RACE && q.err != emu::E_SHARED_PENDING))
            printf("      變異沒有被抓到（種子 %d）：%s\n", s, q.ok ? "沒有錯誤" : q.msg.c_str());
    }
    EMU_CHECK(pok && pval, "full/empty 兩組 mbarrier 的雙槽管線（1 個生產者、96 個消費者、12 塊、10 個種子）：沒有錯誤，值正確");
    EMU_CHECK(mcaught, "變異：生產者沒有等 empty 就覆寫槽：10 個種子都被抓到（%d 次是競爭，其餘是讀到未完成的複製）", nrc);
    emu::gfree(ps);
    emu::gfree(po);
    emu::gfree(src);
    emu::gfree(out);
}

static void test_detect_bounds()
{
    unsigned *o = (unsigned *)emu::galloc(4);
    static const int widths[] = {1, 2, 4, 8, 16};
    for (int wi = 0; wi < 5; wi++) {
        int w = widths[wi];
        for (int wr = 0; wr < 2; wr++) {
            const char *rw = wr ? "寫" : "讀";
            char what[160];
            snprintf(what, sizeof what, "共享記憶體%s %d 位元組、位移 16（對齊、在範圍內）", rw, w);
            emu_expect_ok(emu::launch(cfg1(1, 1, 1, "k_sh_width"), k_sh_width, w, 16, wr, o), what);
            snprintf(what, sizeof what, "變異：共享記憶體%s %d 位元組、位移 %d（超出 64 位元組的陣列）", rw, w, 64 - w + (w > 1 ? w : 1));
            emu_expect_err(emu::launch(cfg1(1, 1, 1, "k_sh_width"), k_sh_width, w, 64 - w + (w > 1 ? w : 1), wr, o),
                           emu::E_SHARED_OOB, what);
            snprintf(what, sizeof what, "變異：共享記憶體%s %d 位元組、位移 -%d（在陣列之前）", rw, w, w);
            emu_expect_err(emu::launch(cfg1(1, 1, 1, "k_sh_width"), k_sh_width, w, -w, wr, o), emu::E_SHARED_OOB, what);
            if (w > 1) {
                snprintf(what, sizeof what, "變異：共享記憶體%s %d 位元組、位移 %d（沒有對齊）", rw, w, 16 + w / 2);
                emu_expect_err(emu::launch(cfg1(1, 1, 1, "k_sh_width"), k_sh_width, w, 16 + w / 2, wr, o),
                               emu::E_SHARED_MISALIGN, what);
            }
        }
    }
    unsigned char *g = (unsigned char *)emu::galloc(64);
    memset(g, 1, 64);
    for (int wi = 0; wi < 5; wi++) {
        int w = widths[wi];
        for (int wr = 0; wr < 2; wr++) {
            const char *rw = wr ? "寫" : "讀";
            char what[160];
            snprintf(what, sizeof what, "全域記憶體%s %d 位元組、位移 %d（最後一個對齊的位置）", rw, w, 64 - w);
            emu_expect_ok(emu::launch(cfg1(1, 1, 1, "k_g_width"), k_g_width, w, (const unsigned char *)g,
                                      (long long)(64 - w), wr, o),
                          what);
            snprintf(what, sizeof what, "變異：全域記憶體%s %d 位元組、位移 64（剛好超過結尾）", rw, w);
            emu_expect_err(emu::launch(cfg1(1, 1, 1, "k_g_width"), k_g_width, w, (const unsigned char *)g, 64LL, wr, o),
                           emu::E_GLOBAL_OOB, what);
            snprintf(what, sizeof what, "變異：全域記憶體%s %d 位元組、位移 -%d（在配置之前）", rw, w, w);
            emu_expect_err(emu::launch(cfg1(1, 1, 1, "k_g_width"), k_g_width, w, (const unsigned char *)g,
                                       (long long)-w, wr, o),
                           emu::E_GLOBAL_OOB, what);
            if (w > 1) {
                snprintf(what, sizeof what, "變異：全域記憶體%s %d 位元組、位移 %d（沒有對齊）", rw, w, w / 2);
                emu_expect_err(emu::launch(cfg1(1, 1, 1, "k_g_width"), k_g_width, w, (const unsigned char *)g,
                                           (long long)(w / 2), wr, o),
                               emu::E_GLOBAL_MISALIGN, what);
            }
        }
    }
    emu::gfree(g);

    /* raw accesses: guard page (child process) and canaries */
    unsigned char *rg = (unsigned char *)emu::galloc(4096);
    int st_ok = -1, st_bad = -1;
    for (int mode = 0; mode < 2; mode++) {
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            emu::Result q = emu::launch(cfg1(1, 1, 1, "k_raw"), k_raw, mode, rg, 4096, o);
            _exit(q.ok ? 0 : 3);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        (mode == 0 ? st_ok : st_bad) = status;
    }
    EMU_CHECK(WIFEXITED(st_ok) && WEXITSTATUS(st_ok) == 0, "直接讀配置的最後一個位元組：正常結束");
    EMU_CHECK(WIFSIGNALED(st_bad) && (WTERMSIG(st_bad) == SIGSEGV || WTERMSIG(st_bad) == SIGBUS),
              "變異：直接讀配置結尾之後的第一個位元組：碰到保護頁而被訊號中止（子行程）");
    emu_expect_err(emu::launch(cfg1(1, 1, 1, "k_raw"), k_raw, 2, rg, 4096, o), emu::E_CANARY,
                   "變異：直接寫配置之前的位元組（保護位元組）");
    emu::gfree(rg);
    unsigned char *rs = (unsigned char *)emu::galloc(10);
    emu_expect_err(emu::launch(cfg1(1, 1, 1, "k_raw"), k_raw, 3, rs, 10, o), emu::E_CANARY,
                   "變異：直接寫 10 位元組配置的第 10 個位元組（結尾的空隙）");
    emu::gfree(rs);
    emu::gfree(o);
}

static void test_detect_misc()
{
    float *out = (float *)emu::galloc(256 * 4);
    emu_expect_ok(emu::launch(cfg1(1, 256, 1, "k_big"), k_big, 0, out), "共享記憶體正好 48 KB");
    emu_expect_err(emu::launch(cfg1(1, 256, 1, "k_big"), k_big, 1, out), emu::E_SHARED_LIMIT,
                   "變異：共享記憶體 48 KB + 4 位元組");
    emu_expect_err(emu::launch(cfg1(1, 256, 1, "k_big"), k_big, 2, out), emu::E_SHARED_LIMIT,
                   "變異：兩個陣列 32 KB + 20 KB");
    emu::Config c = cfg1(1, 256, 1, "k_big");
    c.dyn_shared = 16 * 1024;
    emu::Result r = emu::launch(c, k_big, 3, out);
    EMU_CHECK(r.ok && out[0] == 3.0f, "動態 16 KB 加靜態 32 KB（共 48 KB）：沒有錯誤，值正確");
    c.dyn_shared = 16 * 1024 + 16;
    emu_expect_err(emu::launch(c, k_big, 3, out), emu::E_SHARED_LIMIT, "變異：動態 16 KB + 16 位元組加靜態 32 KB");

    emu_expect_ok(emu::launch(cfg1(1, 256, 1, "k_div"), k_div, 0, out), "一半執行緒提早結束、沒有 barrier");
    emu_expect_err(emu::launch(cfg1(1, 256, 1, "k_div"), k_div, 1, out), emu::E_BARRIER,
                   "變異：一半執行緒結束後，其餘的執行緒呼叫 __syncthreads");
    int *io = (int *)emu::galloc(32 * 4);
    r = emu::launch(cfg1(1, 32, 1, "k_coll"), k_coll, 0, io);
    EMU_CHECK(r.ok && io[0] == 1 && io[1] == 0 && io[15] == 14 && io[16] == 16,
              "部分遮罩 0x0000ffff 的 shuffle 只在 lane 0..15 之間交換");
    emu_expect_err(emu::launch(cfg1(1, 32, 1, "k_coll"), k_coll, 1, io), emu::E_COLLECTIVE,
                   "變異：遮罩是整個 warp，只有 lane 0..15 呼叫 shuffle");
    emu_expect_err(emu::launch(cfg1(1, 32, 1, "k_coll"), k_coll, 2, io), emu::E_COLLECTIVE,
                   "變異：同一個遮罩，一半 lane 做 shuffle、一半做 ballot");
    emu_expect_err(emu::launch(cfg1(1, 32, 1, "k_coll"), k_coll, 3, io), emu::E_COLLECTIVE,
                   "變異：mma.sync 只有 31 個 lane 執行");
    emu_expect_err(emu::launch(cfg1(1, 32, 1, "k_coll"), k_coll, 4, io), emu::E_COLLECTIVE,
                   "變異：遮罩 0x0000ffff 的 shuffle 讀遮罩外的 lane");
    emu::gfree(io);

    /* random interleaving between synchronisation points (global memory) */
    const unsigned G = 4, B = 64;
    int *g = (int *)emu::galloc(G * 4, 0), *o = (int *)emu::galloc(G * B * 4);
    int seen0 = 0, seen1 = 0, sync_all1 = 1;
    for (int s = 0; s < 20; s++) {
        memset(g, 0, G * 4);
        emu::Config q = cfg1(G, B, 300u + (unsigned)s, "k_globrace");
        q.preempt_ppm = 100000;
        emu::Result rr = emu::launch(q, k_globrace, 1, g, o);
        for (unsigned i = 0; rr.ok && i < G * B; i++) {
            seen0 |= o[i] == 0;
            seen1 |= o[i] == 1;
        }
        memset(g, 0, G * 4);
        rr = emu::launch(q, k_globrace, 0, g, o);
        for (unsigned i = 0; i < G * B; i++)
            sync_all1 &= rr.ok && o[i] == 1;
    }
    EMU_CHECK(seen0 && seen1, "全域記憶體少了 __syncthreads：隨機交錯讓讀到的值有 0 也有 1（被抓到）");
    EMU_CHECK(sync_all1, "有 __syncthreads 時 20 個種子都讀到 1");
    emu::gfree(g);
    emu::gfree(o);
    emu::gfree(out);
}

static void test_misc()
{
    uint4 *src = (uint4 *)emu::galloc(256 * 16), *out = (uint4 *)emu::galloc(256 * 16);
    int *cnt = (int *)emu::galloc(6 * 4);
    for (int i = 0; i < 256; i++)
        src[i] = make_uint4((unsigned)i, (unsigned)i + 1000u, (unsigned)i * 7u, (unsigned)i + 9u);
    emu::Result r = emu::launch(cfg1(1, 256, 8, "k_misc"), k_misc, (const uint4 *)src, out, cnt);
    int vals = 1;
    for (int t = 0; t < 256; t++)
        vals &= out[t].x == (unsigned)(255 - t) && out[t].y == (unsigned)t + 1000u &&
                out[t].z == (unsigned)(255 - t) * 7u && out[t].w == (unsigned)t + 9u;
    EMU_CHECK(r.ok && vals, "x_ld_hint、x_prefetch_l2、x_griddep_*、x_mbar_expect_tx 加 32 次 x_mbar_arrive 的 bulk 複製：值正確%s%s",
              r.ok ? "" : "；", r.msg.c_str());
    EMU_CHECK(r.ok && cnt[0] == 86 && cnt[1] == 1 && cnt[2] == 1 && cnt[3] == 0 && (unsigned)cnt[4] == 0xffffffffu &&
                  cnt[5] == 3,
              "__syncthreads_count／_or／_and、__activemask、__any_sync、__all_sync（%d %d %d %d 0x%x %d）", cnt[0],
              cnt[1], cnt[2], cnt[3], (unsigned)cnt[4], cnt[5]);
    emu::gfree(src);
    emu::gfree(out);
    emu::gfree(cnt);
}

static void test_intrinsics()
{
    int ok = __float2int_rn(2.5f) == 2 && __float2int_rn(3.5f) == 4 && __float2int_rn(-2.5f) == -2 &&
             __float2int_rn(NAN) == 0 && __float2int_rn(3e9f) == INT_MAX && __float2int_rn(-3e9f) == INT_MIN &&
             __float2uint_rn(-1.0f) == 0u && __float2uint_rn(5e9f) == 0xffffffffu;
    EMU_CHECK(ok, "__float2int_rn / __float2uint_rn：偶數捨入、NaN 為 0、超出範圍飽和");
    EMU_CHECK(__byte_perm(0x33221100u, 0x77665544u, 0x7531u) == 0x77553311u &&
                  __byte_perm(0x0000807fu, 0u, 0x0098u) == 0x7f7fff00u,
              "__byte_perm（含選擇子第 3 位元的符號複製）");
    volatile float a = 1.0f + 0x1p-12f, c = -(1.0f + 0x1p-11f);
    EMU_CHECK(__fmaf_rn(a, a, c) == 0x1p-24f && __fadd_rn(__fmul_rn(a, a), c) == 0.0f,
              "__fmaf_rn 只捨入一次、__fmul_rn 加 __fadd_rn 捨入兩次");
    float *acc = (float *)emu::galloc(4);
    *acc = 0.0f;
    emu::Result r = emu::launch(cfg1(1, 1, 1, "k_ftz"), k_ftz, acc, 1e-40f);
    float a1 = *acc;
    *acc = 1.0f;
    r = emu::launch(cfg1(1, 1, 1, "k_ftz"), k_ftz, acc, 0.5f);
    EMU_CHECK(r.ok && a1 == 0.0f && *acc == 1.5f, "float atomicAdd 和裝置一樣把次正規數清成 0（ATOMG.E.ADD.F32.FTZ.RN）");
    emu::gfree(acc);
    EMU_CHECK(x_h2f(0x3c00) == 1.0f && x_h2f(0x0001) == 0x1p-24f && x_h2f(0xfbff) == -65504.0f &&
                  x_f2h_rn(65520.0f) == 0x7c00 && x_f2h_rn(65519.0f) == 0x7bff &&
                  x_f2h_rn(1.0f + 0x1p-11f) == 0x3c00 && x_f2h_rn(1.0f + 3 * 0x1p-11f) == 0x3c02 &&
                  x_f2h_rn(0x1p-25f) == 0x0000 && x_f2h_rn(3 * 0x1p-26f) == 0x0001 &&
                  x_f2h_rn(-0.0f) == 0x8000,
              "x_h2f／x_f2h_rn：手算的例子（含次正規數與偶數捨入）");
    int rt = 1;
    for (unsigned h = 0; h < 65536; h++)
        if ((h & 0x7c00) != 0x7c00 || (h & 0x3ff) == 0)
            rt &= x_f2h_rn(x_h2f((unsigned short)h)) == h;
    EMU_CHECK(rt, "x_f2h_rn(x_h2f(h)) == h：所有不是 NaN 的 65536 個半精度值");
}

int main(int argc, char **argv)
{
    g_emu_verbose = argc > 1 && !strcmp(argv[1], "-v");
    test_mma_hand();
    test_mma_random();
    test_shfl();
    test_atomics();
    test_detect_shared();
    test_detect_async();
    test_detect_bounds();
    test_detect_misc();
    test_misc();
    test_intrinsics();
    return emu_summary("emu");
}
