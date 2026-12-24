/*
 * x_mv_ring.h - shared shell of the EXPERIMENTAL packed GEMV kernels
 * x_q4k_mv.cu and x_q6k_mv.cu (ops_x), plus the order key of the exact
 * argmax (x_argmax.cu and the head epilogue of both GEMVs), plus the
 * multi-column shell of x_q4k_gemm.cu and x_q6k_gemm.cu (end of file; the
 * digit slots they read come from x_xquant.cu).
 *
 * Included by the kernel files after x_common.h.  The argmax key below and
 * the check tags of the multi-column sim twins are plain C (used by the C
 * twins); everything else is the GPU body part (#ifndef KUDA_SIM) and
 * needs x_gpu.h.
 *
 * ---- argmax order key --------------------------------------------------
 * key(v, i) = (ord(v) << 32) | (0xffffffff - i) for a candidate, 0 for none.
 * A candidate is every v that is not NaN and not -inf; -0 counts as +0;
 * ord() is the order-preserving map of the float bits to uint32
 * (negative: ~bits, else bits | 0x80000000).  The largest key is the
 * largest value and, among equal values, the lowest index, which is exactly
 * the result of argmax_f32.cu's GPU body (start bv = -FLT_MAX, bi = INT_MAX;
 * take v when v > bv or v == bv && i < bi; out = bi, or 0 when nothing was
 * taken).  Every candidate key is >= 0x00800000 << 32 > 0, so 0 means
 * "no candidate" and decodes to token 0.
 *
 * ---- GPU shell -----------------------------------------------------------
 * Launch: 1-D grid, blockDim.x a multiple of 32.  The first XMV_NW (4) warps
 * of a CTA are workers; further warps take part in the barriers only (so a
 * forced 256- or 512-thread geometry still works).  ks (1, 2 or 4; clamped
 * to the worker count) warps share one 16-row group, each a contiguous
 * slice [slo, shi) of the K super-blocks: slo = split * nb / ks.  A tile is
 * XMV_NW / ks groups; CTA c handles tiles c, c + gridDim.x, ... (persistent
 * grid-stride loop).  Groups of up to three matrices (same x and K) are
 * concatenated: group indices 0..G0-1 are matrix 0, then 1, then 2.
 *
 * Per warp the weight stream (tile by tile, super-block by super-block)
 * flows through a ring of XMV_S stages in shared memory; stage s holds one
 * group-super-block of weights and, when it must be quantized, the 256 x
 * values of that super-block.  Two copy engines, chosen at compile time:
 *   X_MV_CPASYNC = 1   (default) cp.async 16 B per lane (LDGSTS.BYPASS.128),
 *                      commit / wait_group, __syncwarp;
 *   X_MV_CPASYNC = 0   cp.async.bulk (lane 0 issues, mbarrier with
 *                      expect_tx, consumers wait on the phase parity).
 * nvcc 13.5 for sm_120: the cp.async form is the smaller code (Q4_K 1248
 * against 1472 instructions, 108 against 124 registers; Q6_K 1256 against
 * 1456, 118 against 122 registers; item loop 346 against 431 and 431
 * against 515) and has no CALL; the bulk form carries a cold
 * CALL.ABS.NOINC fallback per copy (the shared::cluster destination
 * check).  Shared memory is the same up to the 64 bytes of mbarriers.
 * A stage is refilled (item i + XMV_S) right after the warp has read item i
 * into registers, so the copy overlaps the arithmetic of item i.  The
 * prologue copies the weights of the first two items, then executes
 * griddepcontrol.wait, then copies their x (so under programmatic dependent
 * launch the weight stream starts before the previous kernel ends);
 * griddepcontrol.launch_dependents follows a warp's last weight copy.
 * Without PDL both are no-ops.
 *
 * x is quantized per super-block in the warp (no CTA table): with
 * mb = max |x| of the super-block, E the exponent field of mb and
 * e = min(156 - E, 126), X = rn_int(x * 2^e) exactly (the scaling by a power
 * of two is exact), |X| <= 2^30, step h = 2^-e <= max(mb / 2^29, 2^-126)
 * (the clamp at 126 only matters for mb < 2^-97, where the step stays
 * 2^-126 instead of shrinking with mb).  Non-finite x: when the super-block
 * holds a NaN or an infinity (E = 255) the step is stored as NaN, so every
 * output row that uses the super-block is NaN (for +-inf as well; the
 * stable kernels give other values there).  X is written as
 * four balanced radix-256 digits D_n = s8(byte n of ((X + 0x80808080) ^
 * 0x80808080)), X = sum_n D_n 256^n exactly, into a digit slot of the warp:
 * row (n, t) (t = lane & 3) holds, for the 8 sub-blocks j, the digits of
 * X[32 j + 8 t + 0..7] as two words (the k order of the m16n8k32 B
 * fragment).  Rows are XMV_DROW = 80 bytes (64 + 16 padding against bank
 * conflicts; the padding of rows 0..2 holds the Q4_K min sums and the
 * step).  When the warp's slice has at most NSLOT super-blocks, the
 * slots persist across tiles and x is quantized on the warp's first tile
 * only; otherwise two slots alternate and every item quantizes.
 *
 * Split combine: each worker warp's per-row partials go to shared memory,
 * one __syncthreads, then the split-0 warp of the group sums them in split
 * order (((R0 + R1) + R2) + R3) and stores y.  With ks = 1, R0 is stored.
 */
#ifndef KUDA_X_MV_RING_H
#define KUDA_X_MV_RING_H

/* ---- argmax key (C and GPU) -------------------------------------------- */
#if defined(KUDA_SIM)
static inline unsigned xam_fbits(float v)
{
    union {
        float f;
        unsigned u;
    } c;
    c.f = v;
    return c.u;
}
#define XAM_STATIC static inline
#else
#define xam_fbits(v) __float_as_uint(v)
#define XAM_STATIC static __device__ __forceinline__
#endif

XAM_STATIC unsigned long long xam_key(float v, int i)
{
    unsigned u = xam_fbits(v);
    unsigned a = u & 0x7fffffffu;
    if (a > 0x7f800000u || u == 0xff800000u) /* NaN, -inf: never taken */
        return 0ull;
    if (a == 0u)
        u = 0u;                                /* -0 == +0 */
    unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)o << 32) | (unsigned long long)(0xffffffffu - (unsigned)i);
}
XAM_STATIC int xam_token(unsigned long long k)
{
    return k ? (int)(0xffffffffu - (unsigned)(k & 0xffffffffull)) : 0;
}

/* ---- sim twins of the multi-column kernels (C) ------------------------
 * The C twins of x_q4k_gemm / x_q6k_gemm compute from x, not from the
 * digits, so on the sim the digit slots carry a check tag instead: the
 * twin of x_xquant writes, per slot (t, b), the step 2^-e of the GPU body
 * (the same rule as xmv_quant, NaN for a non-finite super-block) at word
 * XGM_SIM_STEP and a hash of the bits of the 256 x values at word
 * XGM_SIM_HASH; the twins of the GEMMs recompute both from x and give NaN
 * for every row of a column whose slots do not match.  So a digit buffer
 * that x_xquant did not write for the same x, T and K (a wrong pointer, a
 * missing launch, a grid that leaves items out) fails the end-to-end tests
 * on the sim.  Offsets in 32-bit words of a 1280-byte slot. */
#if defined(KUDA_SIM)
#define XGM_SIM_DIG 1280
#define XGM_SIM_HASH 0
#define XGM_SIM_STEP 56
static inline unsigned xgm_sim_step(const float *xb)
{
    unsigned m = 0;
    for (int i = 0; i < 256; i++) {
        unsigned a = xam_fbits(xb[i]) & 0x7fffffffu;
        m = a > m ? a : m;
    }
    int e = 156 - (int)(m >> 23);
    e = e < 126 ? e : 126;
    return m >= 0x7f800000u ? 0x7fc00000u : (unsigned)(127 - e) << 23;
}
static inline unsigned xgm_sim_hash(const float *xb)
{
    unsigned h = 2166136261u;
    for (int i = 0; i < 256; i++)
        h = (h ^ xam_fbits(xb[i])) * 16777619u;
    return h;
}
static inline unsigned xgm_sim_rd(const uint8_t *p)
{
    return (unsigned)p[0] | (unsigned)p[1] << 8 | (unsigned)p[2] << 16 | (unsigned)p[3] << 24;
}
static inline void xgm_sim_wr(uint8_t *p, unsigned v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}
/* 1 when every slot of column t holds the tag of x column t */
static inline int xgm_sim_col_ok(const uint8_t *dig, const float *x, int t, int K)
{
    int nb = K > 0 ? K / 256 : 0;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)t * (size_t)K + (size_t)b * 256;
        const uint8_t *s = dig + ((size_t)t * nb + b) * XGM_SIM_DIG;
        if (!dig || xgm_sim_rd(s + 4 * XGM_SIM_STEP) != xgm_sim_step(xb) ||
            xgm_sim_rd(s + 4 * XGM_SIM_HASH) != xgm_sim_hash(xb))
            return 0;
    }
    return 1;
}
#endif /* KUDA_SIM */

#ifndef KUDA_SIM
/* ======================== GPU shell ===================================== */

#define XMV_NW 4            /* worker warps per CTA */
#define XMV_S 2             /* ring stages per warp */
#if XMV_S != 2
#error "x_q4k_mv / x_q6k_mv select the stage with ci & 1: XMV_S must be 2"
#endif
#define XMV_XB 1024         /* x bytes of one super-block */
#define XMV_DROW 80         /* bytes per digit row (n, t) */
#define XMV_DIG (16 * XMV_DROW)   /* bytes of one digit slot */
/* float offsets inside a slot, in the 16 padding bytes of rows 0..2:
 * S_j (Q4_K min sums) at XMV_SUM(j), the step 2^-e at XMV_STEP */
#define XMV_SUM(j) (((j) >> 2) * (XMV_DROW / 4) + 16 + ((j) & 3))
#define XMV_STEP (2 * (XMV_DROW / 4) + 16)

#ifndef X_MV_CPASYNC
#define X_MV_CPASYNC 1
#endif

/* Mutation hooks for the emulator tests (never defined in a real build). */
#if defined(KUDA_EMU) && defined(X_MV_MUTANTS)
extern int g_x_mv_mut;
#define X_MV_MUT(n) (g_x_mv_mut == (n))
#else
#define X_MV_MUT(n) 0
#endif

#define XMV_DEV static __device__ __forceinline__

/* nvcc: at most 512 threads per CTA (caps the registers at 128, so a
 * forced 512-thread geometry still launches); other compilers: nothing */
#if defined(__NVCC__)
#define XMV_BOUNDS __launch_bounds__(512)
#else
#define XMV_BOUNDS
#endif

/* schedule of one CTA */
struct xmv_sched {
    int G0, G1, Gt;         /* groups of matrix 0, 0+1, all */
    int nb;                 /* super-blocks per row */
    int ks, gtile, tiles;   /* splits, groups per tile, tiles */
    int wid, lane, worker;  /* warp, lane, worker warp? */
    int split, gi;          /* split of the warp, group within a tile */
    int slo, shi, L;        /* the warp's super-block slice */
    int cache;              /* digit slots persist across tiles */
    int nitems;             /* items of the warp over all its tiles */
};

XMV_DEV void xmv_plan(xmv_sched &S, int N0, int N1, int N2, int K, int ks, int nslot)
{
    S.G0 = N0 > 0 ? (N0 + 15) >> 4 : 0;
    S.G1 = S.G0 + (N1 > 0 ? (N1 + 15) >> 4 : 0);
    S.Gt = S.G1 + (N2 > 0 ? (N2 + 15) >> 4 : 0);
    S.nb = K > 0 ? K >> 8 : 0;
    int nw = (int)(blockDim.x >> 5);
    int nwk = nw >= 4 ? 4 : nw >= 2 ? 2 : 1;
    ks = ks >= 4 ? 4 : ks >= 2 ? 2 : 1;
    while (ks > nwk)
        ks >>= 1;
    S.ks = ks;
    S.gtile = nwk / ks;
    S.tiles = (S.Gt + S.gtile - 1) / S.gtile;
    S.wid = (int)(threadIdx.x >> 5);
    S.lane = (int)(threadIdx.x & 31);
    S.worker = S.wid < nwk;
    S.split = S.wid % ks;
    S.gi = S.wid / ks;
    S.slo = (int)((long long)S.split * S.nb / ks);
    S.shi = (int)((long long)(S.split + 1) * S.nb / ks);
    S.L = S.shi - S.slo;
    S.cache = S.L <= nslot;
    /* tiles t = blockIdx.x + k * gridDim.x with t * gtile + gi < Gt */
    int nt = 0;
    if (S.worker && S.L > 0 && S.Gt > S.gi) {
        int tmax = (S.Gt - S.gi + S.gtile - 1) / S.gtile;     /* t < tmax */
        if ((int)blockIdx.x < tmax)
            nt = (tmax - 1 - (int)blockIdx.x) / (int)gridDim.x + 1;
    }
    S.nitems = nt * S.L;
}

/* matrix and local group of a global group index */
XMV_DEV const uint8_t *xmv_mat(const xmv_sched &S, int gl, const uint8_t *W0,
                               const uint8_t *W1, const uint8_t *W2, int &lg, int &m)
{
    if (gl < S.G0) {
        lg = gl;
        m = 0;
        return W0;
    }
    if (gl < S.G1) {
        lg = gl - S.G0;
        m = 1;
        return W1;
    }
    lg = gl - S.G1;
    m = 2;
    return W2;
}

/* issue cursor of a warp (item order: tile by tile, slo..shi-1): the next
 * item's weight and x addresses, items left in its tile, items left in all */
struct xmv_cursor {
    const uint8_t *w;
    const float *xp;
    int left, n, tile, first;
};

/* points the cursor at super-block slo of tile `tile` */
XMV_DEV void xmv_seek(xmv_cursor &C, const xmv_sched &S, int tile, const uint8_t *W0,
                      const uint8_t *W1, const uint8_t *W2, const float *x, unsigned wb)
{
    int lg, m;
    const uint8_t *W = xmv_mat(S, tile * S.gtile + S.gi, W0, W1, W2, lg, m);
    C.tile = tile;
    C.first = tile == (int)blockIdx.x;
    C.left = S.L;
    C.w = W + ((long long)lg * S.nb + S.slo) * (long long)wb;
    C.xp = x + (long long)S.slo * 256;
}

XMV_DEV void xmv_cursor_init(xmv_cursor &C, const xmv_sched &S, const uint8_t *W0,
                             const uint8_t *W1, const uint8_t *W2, const float *x, unsigned wb)
{
    C.n = S.nitems;
    if (C.n > 0)
        xmv_seek(C, S, (int)blockIdx.x, W0, W1, W2, x, wb);
}

/* Copies the weights of one item into a stage (wb bytes from wsrc); in the
 * bulk form it also arms the stage's mbarrier for the x bytes when withx. */
XMV_DEV void xmv_copy_w(X_SPTR(uint4) stg, X_SPTR(uint64_t) bar, const uint8_t *wsrc,
                        unsigned wb, int withx, int lane)
{
#if X_MV_CPASYNC
    (void)bar;
    (void)withx;
    /* wb is a compile-time constant at every call: fixed trip counts, the
     * last round predicated (Q4_K 144 chunks = 4.5 rounds, Q6_K 210 = 6.6) */
#pragma unroll
    for (int r = 0; r < (int)((wb / 16 + 31) / 32); r++) {
        int i = r * 32 + lane;
        if (i < (int)(wb / 16))
            x_cp_async16(stg + i, wsrc + 16 * i);
    }
#else
    if (lane == 0) {
        x_mbar_arrive_expect_tx(bar, wb + (withx ? (unsigned)XMV_XB : 0u));
        x_bulk_g2s(stg, wsrc, wb, bar);
    }
#endif
}

/* Copies the 1024 x bytes of one item behind its weights. */
XMV_DEV void xmv_copy_x(X_SPTR(uint4) stg, X_SPTR(uint64_t) bar, const float *xsrc,
                        unsigned wb, int lane)
{
#if X_MV_CPASYNC
    (void)bar;
#pragma unroll
    for (int r = 0; r < XMV_XB / 512; r++)
        x_cp_async16(stg + (int)(wb / 16) + r * 32 + lane, xsrc + 4 * (r * 32 + lane));
#else
    if (lane == 0)
        x_bulk_g2s(stg + (int)(wb >> 4), xsrc, (unsigned)XMV_XB, bar);
#endif
}

/* Moves the cursor past one item; after the warp's last weight load it
 * signals programmatic dependents (griddepcontrol.launch_dependents, a
 * no-op without PDL). */
XMV_DEV void xmv_advance(xmv_cursor &C, const xmv_sched &S, const uint8_t *W0,
                         const uint8_t *W1, const uint8_t *W2, const float *x, unsigned wb)
{
    C.n--;
    C.w += wb;
    C.xp += 256;
    if (--C.left == 0 && C.n > 0)
        xmv_seek(C, S, C.tile + (int)gridDim.x, W0, W1, W2, x, wb);
    if (C.n == 0)
        x_griddep_launch();
}

/* x is copied unless the digits are cached and this is not the warp's
 * first tile */
XMV_DEV const float *xmv_xsrc(const xmv_cursor &C, const xmv_sched &S)
{
    return (!S.cache || C.first) ? C.xp : (const float *)0;
}

/* Fills both stages: the weights first, then griddepcontrol.wait (a no-op
 * without PDL: x and every later write wait for the previous kernel), then
 * the x parts.  Every thread of the CTA calls it once. */
XMV_DEV void xmv_prologue(xmv_cursor &C, const xmv_sched &S, X_SPTR(uint4) sg0,
                          X_SPTR(uint64_t) bar0, X_SPTR(uint4) sg1, X_SPTR(uint64_t) bar1,
                          const uint8_t *W0, const uint8_t *W1, const uint8_t *W2,
                          const float *x, unsigned wb)
{
    const float *xa = 0, *xb = 0;
    if (C.n > 0) {
        xa = xmv_xsrc(C, S);
        xmv_copy_w(sg0, bar0, C.w, wb, xa != 0, S.lane);
        xmv_advance(C, S, W0, W1, W2, x, wb);
    }
    if (C.n > 0) {
        xb = xmv_xsrc(C, S);
        xmv_copy_w(sg1, bar1, C.w, wb, xb != 0, S.lane);
        xmv_advance(C, S, W0, W1, W2, x, wb);
    }
    if (S.nitems == 0)
        x_griddep_launch();
    x_griddep_wait();
    if (xa)
        xmv_copy_x(sg0, bar0, xa, wb, S.lane);
#if X_MV_CPASYNC
    x_cp_async_commit();
#endif
    if (xb)
        xmv_copy_x(sg1, bar1, xb, wb, S.lane);
#if X_MV_CPASYNC
    x_cp_async_commit();
#endif
}

/* Issues the next item of the warp (if any) into stage `stg`. */
XMV_DEV void xmv_issue(xmv_cursor &C, const xmv_sched &S, X_SPTR(uint4) stg,
                       X_SPTR(uint64_t) bar, const uint8_t *W0, const uint8_t *W1,
                       const uint8_t *W2, const float *x, unsigned wb)
{
    if (C.n > 0) {
        const float *xs = xmv_xsrc(C, S);
        xmv_copy_w(stg, bar, C.w, wb, xs != 0, S.lane);
        if (xs)
            xmv_copy_x(stg, bar, xs, wb, S.lane);
        xmv_advance(C, S, W0, W1, W2, x, wb);
    }
#if X_MV_CPASYNC
    x_cp_async_commit();   /* empty groups keep the wait count uniform */
#endif
}

/* Waits until the item in stage `st` (consumed with parity `ph`) landed. */
XMV_DEV void xmv_wait(X_SPTR(uint64_t) bar, unsigned ph)
{
#if X_MV_CPASYNC
    (void)bar;
    (void)ph;
    if (!X_MV_MUT(7))
        x_cp_async_wait<XMV_S - 1>();
    __syncwarp();
#else
    if (!X_MV_MUT(7))
        x_mbar_wait_parity(bar, ph);
#endif
}

/* Quantizes the 256 x values of a stage (xs: 64 float4) into digit slot
 * `dig` (16 rows of XMV_DROW bytes), as described at the top.  Returns the
 * step 2^-e of the super-block.  When sums != 0, also stores the eight
 * 32-element sums S_j = (p(4j) + p(4j+1)) + (p(4j+2) + p(4j+3)) with
 * p(L) = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)) over the lane's
 * eight values, at XMV_SUM(j) of the slot's floats `slf`; the step always
 * at XMV_STEP. */
XMV_DEV void xmv_quant(X_SPTR(float4) xs, X_SPTR(uint2) dig, X_SPTR(float) slf,
                       int lane, int sums)
{
    float4 va = xs[2 * lane], vb = xs[2 * lane + 1];
    float v[8] = { va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w };
    unsigned m = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        unsigned a = __float_as_uint(v[i]) & 0x7fffffffu;
        m = a > m ? a : m;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        unsigned a = __shfl_xor_sync(0xffffffffu, m, o);
        m = a > m ? a : m;
    }
    int e = 156 - (int)(m >> 23);
    if (X_MV_MUT(6))
        e++;
    e = e < 126 ? e : 126;
    float qs = __uint_as_float((unsigned)(e + 127) << 23);   /* 2^e */
    /* 2^-e; a NaN or an infinity in the super-block (exponent field 255)
     * makes the step NaN, so every output row becomes NaN */
    float h = m >= 0x7f800000u ? __uint_as_float(0x7fc00000u)
                               : __uint_as_float((unsigned)(127 - e) << 23);
    unsigned a[8];
#pragma unroll
    for (int i = 0; i < 8; i++)
        a[i] = ((unsigned)__float2int_rn(__fmul_rn(v[i], qs)) + 0x80808080u) ^ 0x80808080u;
    /* 4x4 byte transposes: plane n word = byte n of a[0..3] (a[4..7]) */
    unsigned p[2][4];
#pragma unroll
    for (int hlf = 0; hlf < 2; hlf++) {
        unsigned t0 = __byte_perm(a[4 * hlf + 0], a[4 * hlf + 1], 0x5140u);
        unsigned t1 = __byte_perm(a[4 * hlf + 0], a[4 * hlf + 1], 0x7362u);
        unsigned t2 = __byte_perm(a[4 * hlf + 2], a[4 * hlf + 3], 0x5140u);
        unsigned t3 = __byte_perm(a[4 * hlf + 2], a[4 * hlf + 3], 0x7362u);
        p[hlf][0] = __byte_perm(t0, t2, 0x5410u);
        p[hlf][1] = __byte_perm(t0, t2, 0x7632u);
        p[hlf][2] = __byte_perm(t1, t3, 0x5410u);
        p[hlf][3] = __byte_perm(t1, t3, 0x7632u);
    }
    int t = lane & 3, j = lane >> 2;
#pragma unroll
    for (int n = 0; n < 4; n++) {
        uint2 wv = X_MV_MUT(1) ? make_uint2(p[1][n], p[0][n]) : make_uint2(p[0][n], p[1][n]);
        dig[(n * 4 + t) * (XMV_DROW / 8) + j] = wv;
    }
    if (sums) {
        float s = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[1]), __fadd_rn(v[2], v[3])),
                            __fadd_rn(__fadd_rn(v[4], v[5]), __fadd_rn(v[6], v[7])));
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
        if (t == 0)
            slf[XMV_SUM(j)] = s;
    }
    if (lane == 0)
        slf[XMV_STEP] = h;
    if (!X_MV_MUT(9))
        __syncwarp();
}

/* 64-bit warp max of argmax keys (two 32-bit shuffles per step) */
XMV_DEV unsigned long long xmv_kmax(unsigned long long k)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        unsigned hi = __shfl_xor_sync(0xffffffffu, (unsigned)(k >> 32), o);
        unsigned lo = __shfl_xor_sync(0xffffffffu, (unsigned)k, o);
        unsigned long long q = ((unsigned long long)hi << 32) | lo;
        k = q > k ? q : k;
    }
    return k;
}

/* After the last tile of a CTA: when this launch finishes the fused argmax
 * (fin != 0), the last CTA to arrive decodes the key into amx[2] and resets
 * amx[0] (key) and amx[1] (ticket) for the next launch.  Every thread of the
 * CTA calls it. */
XMV_DEV void xmv_finish(unsigned long long *amx, int fin)
{
    if (!amx || !fin)
        return;
    __threadfence();
    if (!X_MV_MUT(13))  /* every warp's atomicMax is done before the ticket */
        __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long n = atomicAdd(&amx[1], 1ull);
        if (n == (unsigned long long)gridDim.x - 1ull) {
            __threadfence();
            unsigned long long k = atomicMax(&amx[0], 0ull);   /* atomic read */
            atomicExch(&amx[2], (unsigned long long)(unsigned)xam_token(k));
            atomicExch(&amx[0], 0ull);
            atomicExch(&amx[1], 0ull);
        }
    }
}

/* Split combine and store of one tile.  r0/r1: the warp's rows g and g+8
 * (all four lanes of a quad hold the same value).  part: 2 * XMV_NW * 16
 * floats; buf: tile parity.  amx: fused argmax of matrix 0 (row0 + row).
 * Every thread of the CTA calls it once per tile (it contains the tile's
 * __syncthreads when ks > 1). */
XMV_DEV void xmv_store(const xmv_sched &S, int tile, int buf, float r0, float r1,
                       X_SPTR(float) part, float *y0, int N0, float *y1, int N1,
                       float *y2, int N2, int row0, unsigned long long *amx)
{
    int gl = tile * S.gtile + S.gi;
    int live = S.worker && gl < S.Gt;
    int lg = 0, m = 0;
    if (live) {
        if (gl < S.G0) {
            lg = gl;
        } else if (gl < S.G1) {
            lg = gl - S.G0;
            m = 1;
        } else {
            lg = gl - S.G1;
            m = 2;
        }
    }
    float *y = m == 0 ? y0 : m == 1 ? y1 : y2;
    int N = m == 0 ? N0 : m == 1 ? N1 : N2;
    float v = 0.0f;
    int row = -1;
    if (S.ks == 1) {
        /* lanes 0..15 carry rows 0..15: row r < 8 is r0 of lane 4r, row
         * r >= 8 is r1 of lane 4(r - 8) */
        float a = __shfl_sync(0xffffffffu, r0, (S.lane & 7) * 4);
        float b = __shfl_sync(0xffffffffu, r1, (S.lane & 7) * 4);
        v = S.lane < 8 ? a : b;
        if (live && S.lane < 16)
            row = lg * 16 + S.lane;
    } else {
        int t = S.lane & 3, g = S.lane >> 2;
        if (S.worker && t == 0) {
            part[(buf * XMV_NW + S.wid) * 16 + g] = live ? r0 : 0.0f;
            part[(buf * XMV_NW + S.wid) * 16 + g + 8] = live ? r1 : 0.0f;
        }
        __syncthreads();
        if (live && S.split == 0 && S.lane < 16) {
            v = part[(buf * XMV_NW + S.wid) * 16 + S.lane];
            if (X_MV_MUT(4)) {
                for (int s = S.ks - 1; s >= 1; s--)
                    v = __fadd_rn(v, part[(buf * XMV_NW + S.wid + s) * 16 + S.lane]);
            } else {
                for (int s = 1; s < S.ks; s++)
                    v = __fadd_rn(v, part[(buf * XMV_NW + S.wid + s) * 16 + S.lane]);
            }
            row = lg * 16 + S.lane;
        }
    }
    int ok = row >= 0 && row < N;
    if (ok)
        x_st(y + row, v);
    if (amx && S.worker && (S.ks == 1 || S.split == 0)) {
        /* whole warp: rows of matrix 0 only */
        unsigned long long k = (ok && m == 0) ? xam_key(v, row0 + row) : 0ull;
        k = xmv_kmax(k);
        if (S.lane == 0 && k)
            atomicMax(&amx[0], k);
    }
}


/* ======================== multi-column shell ============================
 * Shared by x_q4k_gemm.cu and x_q6k_gemm.cu: Y[t] = W X[t] for T columns
 * of x against one packed matrix, with the digits of every column already
 * written by x_xquant.cu (one XMV_DIG slot per column and super-block,
 * slot (t, b) at dig + (t * nb + b) * XMV_DIG, the same bytes xmv_quant
 * writes into a warp's slot, padding zero).
 *
 * Schedule: the groups, tiles, splits and slices of xmv_plan (one matrix),
 * times ceil(T / XGM_TB) token blocks.  A unit is (tile, token block),
 * u = tile * ntb + tb; CTA c takes units c, c + gridDim.x, ... so CTAs
 * with neighbouring indices read the same weight tile at about the same
 * time (the tile is read from DRAM about once and then from L2; an
 * estimate, 待 RTX 5090 實測).  A warp's items are its units' super-blocks
 * in order; the weights of an item flow through the same two-stage ring as
 * in the GEMVs (cp.async 16 B per lane only, no x part), are read into
 * registers once and used for all XGM_TB columns of the unit, whose B
 * fragments the lanes load from the digit slots (global, L1/L2).
 * Every column runs exactly the per-item arithmetic of the single-column
 * kernel and the same lane and split sums, so column t of the result is
 * bit for bit the x_q4k_mv / x_q6k_mv result for x column t at the same ks
 * (checked by tests/test_x_gemm_emu.cpp).  Columns t >= T of the last
 * block read column T - 1 and are not stored.
 *
 * Q6_K zero-point terms: x_q6k_mv adds the -32 of every 6-bit code with an
 * s8.s8 MMA of a constant -32 A against B, i.e. -32 times the column sums
 * of B, which depend on the digits only.  x_xquant stores them once per
 * slot, as the negated sums of the 16 digits of plane c & 3 of
 * X[32 s + 16 (c >> 2) + 0..15] for sub-block s and MMA column c (the live
 * B entries of that column), int16 pairs (columns 2 u, 2 u + 1) in the
 * padding of rows 4..11: word XGM_ZB(u, s).  x_q6k_gemm loads the pair of
 * its lane (u = lane & 3) and multiplies by 32; integer addition is exact,
 * so the accumulator is the one of x_q6k_mv's MMA, bit for bit, with half
 * the MMAs.  |sum| <= 16 * 128, so the int16 holds it. */
#define XGM_TB 8            /* columns per unit */
#define XGM_ZB(u, s) ((4 + 2 * (u) + ((s) >> 2)) * (XMV_DROW / 4) + 16 + ((s) & 3))

/* nvcc: exactly 128 threads (four worker warps), so the column
 * accumulators of a lane may use up to 255 registers; other compilers:
 * nothing */
#if defined(__NVCC__)
#define XGM_BOUNDS __launch_bounds__(128)
#else
#define XGM_BOUNDS
#endif

struct xgm_sched {
    int ntb, units;         /* token blocks, units */
    int n;                  /* items of the warp */
};

XMV_DEV void xgm_plan(xgm_sched &U, const xmv_sched &S, int T)
{
    U.ntb = T > 0 ? (T + XGM_TB - 1) / XGM_TB : 0;
    U.units = S.tiles * U.ntb;
    int nu = 0;
    if (S.worker && S.L > 0 && S.Gt > S.gi && U.ntb > 0) {
        int tmax = (S.Gt - S.gi + S.gtile - 1) / S.gtile;     /* tile < tmax */
        int umax = tmax * U.ntb;                              /* u < umax */
        if ((int)blockIdx.x < umax)
            nu = (umax - 1 - (int)blockIdx.x) / (int)gridDim.x + 1;
    }
    U.n = nu * S.L;
}

/* issue cursor: the next item's unit and super-block */
struct xgm_cursor {
    int u, sb, n;
};

/* copies item (C.u, C.sb) into stage `stg` and moves past it; after the
 * warp's last weight copy it signals programmatic dependents */
XMV_DEV void xgm_issue(xgm_cursor &C, const xmv_sched &S, const xgm_sched &U,
                       X_SPTR(uint4) stg, const uint8_t *W, unsigned wb)
{
    if (C.n > 0) {
        int gl = (C.u / U.ntb) * S.gtile + S.gi;
        const uint8_t *src = W + ((long long)gl * S.nb + C.sb) * (long long)wb;
#pragma unroll
        for (int r = 0; r < (int)((wb / 16 + 31) / 32); r++) {
            int i = r * 32 + S.lane;
            if (i < (int)(wb / 16))
                x_cp_async16(stg + i, src + 16 * i);
        }
        C.n--;
        if (++C.sb == S.shi) {
            C.sb = S.slo;
            C.u += (int)gridDim.x;
        }
        if (C.n == 0)
            x_griddep_launch();
    }
    x_cp_async_commit();   /* empty groups keep the wait count uniform */
}

/* both stages, then griddepcontrol.wait: the digits (written by the
 * previous kernel) are read only after it */
XMV_DEV void xgm_prologue(xgm_cursor &C, const xmv_sched &S, const xgm_sched &U,
                          X_SPTR(uint4) sg0, X_SPTR(uint4) sg1, const uint8_t *W, unsigned wb)
{
    C.u = (int)blockIdx.x;
    C.sb = S.slo;
    C.n = U.n;
    xgm_issue(C, S, U, sg0, W, wb);
    xgm_issue(C, S, U, sg1, W, wb);
    if (U.n == 0)
        x_griddep_launch();
    x_griddep_wait();
}

/* sum of the four s8 bytes of w */
XMV_DEV int xgm_s8sum(unsigned w)
{
    return ((int)(w << 24) >> 24) + ((int)(w << 16) >> 24) + ((int)(w << 8) >> 24) +
           ((int)w >> 24);
}

/* the digit slot of column t (clamped to T - 1), super-block sb */
XMV_DEV const uint8_t *xgm_slot(const uint8_t *dig, int t, int T, int nb, int sb)
{
    t = t < T ? t : T - 1;
    return dig + ((long long)t * nb + sb) * (long long)XMV_DIG;
}

#endif /* !KUDA_SIM */
#endif /* KUDA_X_MV_RING_H */
