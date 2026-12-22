/*
 * x_attn_split.cu - EXPERIMENTAL (ops_x): split-position GQA decode attention
 * over the engine's fp32 KV cache, with a last-CTA merge.  Kind (b): a GPU
 * body (#ifndef KUDA_SIM) plus a C twin (#else) that follows the same
 * operation order, so the two give the same bits.
 *
 * Operation (one decode step, no soft cap, no window), for every query head
 * h = kvh * G + g (G = heads / kv_heads, the engine's h * kv / heads map):
 *
 *   out[h, :] = sum_p softmax_p(scale * <q[h, :], K[p, kvh, :]>) * V[p, kvh, :]
 *
 * over the positions p = 0 .. plen-1.  Cache layout as in the stable
 * attention_decode_gqa* kernels: row p of KV head kvh starts at
 * ((size_t)p * kv_heads + kvh) * hd floats of K (and of V).
 *
 * Launch: gridDim.x = kv_heads * nsplit (1-D; blockIdx.x = kvh * nsplit + s),
 * blockDim.x = 32 * NW with NW in 1..8.  Requirements (the caller checks;
 * the kernel returns without writing when one fails): heads = G * kv_heads
 * with G in 1..8, hd % 4 == 0, 4 <= hd <= 128, 1 <= nsplit <= 64, q, K and V
 * 16-byte aligned.  If plen_dev is not NULL, plen is read from *plen_dev
 * (device-resident step position) and the plen argument is ignored.
 *
 * Workspace ws (only read or written when nsplit > 1), in floats:
 *   [0, CNT)                CNT = (kv_heads + 3) & ~3 ticket counters
 *                           (unsigned), which must be 0 before the first
 *                           launch; the merging CTA resets its counter to 0,
 *                           so the next launch (and a graph replay) starts
 *                           clean without a memset;
 *   [CNT + r * R, + R)      the partial record r = kvh * nsplit + s, with
 *                           R = G * hd + ((2 * G + 3) & ~3): acc[G][hd], then
 *                           m[G], then l[G].
 * Bytes needed: 4 * (CNT + kv_heads * nsplit * R).
 *
 * Documented operation order (the bits are fixed by this order; every float
 * operation is a pinned _rn operation, fma() means one rounding):
 *
 *   nd = hd / 4; LW = 8, 16 or 32 lanes per position (the smallest of these
 *   with LW >= nd); HS = 32 / LW position streams per warp; T = NW * HS
 *   streams per CTA; stream t = w * HS + (lane / LW) of warp w.
 *   chunk C = ceil(plen / nsplit); CTA s owns positions [c0, c1) with
 *   c0 = s * C, c1 = min(plen, c0 + C) (possibly empty).
 *   Stream t visits p = c0 + t + j * T, j = 0, 1, ... (p < c1) in order.
 *   (The GPU body loads two of these positions before it computes either,
 *   reduces the G dot products with a reduce-scatter that adds the same
 *   pairs as the butterfly below, and evaluates each head's exp and (m, l)
 *   update on the lanes that own that head; the bits are those of the
 *   order written here.)
 *
 *   Score of position p for head g: lane i < nd forms
 *     x_i = fma(k3, q3, fma(k2, q2, fma(k1, q1, k0 * q0)))
 *   over its four elements 4i..4i+3; lanes nd..LW-1 hold x_i = 0.  Then the
 *   butterfly: for o = LW/2, ..., 1: x_i = x_i + x_(i^o) (all lanes of the
 *   group end with the same sum, IEEE addition being commutative).
 *     score = x_0 * scale.
 *   Online update of the stream state (m, l, a[hd]), initially
 *   m = -3e38, l = 0, a = 0:
 *     d = score - m;  t = xa_exp(-|d|);
 *     d > 0:  l = fma(l, t, 1);  a = fma(a, t, v);  m = score;
 *     else:   l = l + t;         a = fma(v, t, a).
 *
 *   combine(lo, hi): M = max(lo.m, hi.m); r1 = xa_exp(lo.m - M),
 *   r2 = xa_exp(hi.m - M); l = fma(hi.l, r2, lo.l * r1);
 *   a = fma(hi.a, r2, lo.a * r1); m = M.
 *   Warp state: HS = 1: the stream; HS = 2: combine(s0, s1); HS = 4:
 *   combine(combine(s0, s2), combine(s1, s3)) (s_k = stream group k).
 *
 *   CTA partial from the warp states W_0..W_{NW-1}:
 *     M = max_w W_w.m; r_w = xa_exp(W_w.m - M);
 *     L = r_0 * W_0.l, then L = fma(r_w, W_w.l, L) for w = 1..NW-1;
 *     A = r_0 * W_0.a, then A = fma(r_w, W_w.a, A) likewise.
 *   nsplit == 1: out = A / L (IEEE division).
 *   nsplit > 1: (M, L, A) is stored as record s; after a __threadfence and
 *   a __syncthreads (every thread's stores are done) thread 0 takes a
 *   ticket atomicAdd(&cnt[kvh], 1); the CTA that draws nsplit - 1
 *   (the last of its KV head) merges the records in index order s = 0..:
 *     MM = max_s M_s; w_s = xa_exp(M_s - MM);
 *     LL = w_0 * L_0, then LL = fma(w_s, L_s, LL); AA likewise;
 *     out = AA / LL; and resets cnt[kvh] to 0.
 *   With nsplit == 1 this merge would give the same bits (w_0 = 1), so the
 *   result does not depend on the split count only through this shortcut.
 *
 *   xa_exp(x), used only for x <= 0: NaN -> NaN; x < -86 -> 0; else
 *   n = rint(x * log2(e)) (round to nearest even), r = fma(n, C2, fma(n, -C1,
 *   x)) with C1 = 0.693359375, C2 = 2.12194440e-4, the degree-5 polynomial
 *   P of the Cephes expf in Horner form with fma, y = fma(P, r * r, r) + 1,
 *   result y * 2^n (2^n built from its exponent bits; exact).  Measured
 *   against exp() in double over every float of [-86, 0]: at most 1.01 ulp
 *   (relative 8.4e-8; tests/test_x_attn_emu.cpp with XA_EXP_ALL=1).  The
 *   output is never subnormal.
 *
 * The result is NOT bit-identical to attention_decode_gqa3 (another order and
 * another exp); both are within fp32 rounding of the exact attention.
 * Not handled: soft cap, sliding windows, NaN or infinite scores (garbage in,
 * garbage out as in the stable kernels).
 *
 * Params: (const float *q, const float *K, const float *V, float *out,
 * int heads, int kv_heads, int hd, int plen, int maxpos, float scale,
 * float *ws, int nsplit, const int *plen_dev),
 * param sizes [8,8,8,8,4,4,4,4,4,4,8,4,8].  The first ten are those of the
 * stable attention_decode_gqa3 (maxpos is unused).
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#include <string.h>
#else
#include "x_gpu.h"
#endif

#ifndef XA_MUTANT
#define XA_MUTANT 0     /* test-only operation-order mutants (0 = none) */
#endif

#define XA_NEG    (-3.0e38f)
#define XA_MAXG   8
#define XA_MAXW   8
#define XA_MAXHD  128
#define XA_MAXS   64

/* ---- pinned arithmetic, shared by the GPU body and the twin -------------- */
#ifdef KUDA_SIM
/* the sim objects are compiled with -ffp-contract=off: a * b is one rounding */
#define XA_FN static
#define XA_MUL(a, b)    ((a) * (b))
#define XA_ADD(a, b)    ((a) + (b))
#define XA_SUB(a, b)    ((a) - (b))
#define XA_FMA(a, b, c) fmaf((a), (b), (c))
#define XA_DIV(a, b)    ((a) / (b))
static int xa_f2i_rn(float t) { return (int)rintf(t); }
static float xa_bits2f(int u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}
#else
#define XA_FN static __device__ __forceinline__
#define XA_MUL(a, b)    __fmul_rn((a), (b))
#define XA_ADD(a, b)    __fadd_rn((a), (b))
#define XA_SUB(a, b)    __fsub_rn((a), (b))
#define XA_FMA(a, b, c) __fmaf_rn((a), (b), (c))
#define XA_DIV(a, b)    __fdiv_rn((a), (b))
#define xa_f2i_rn(t)    __float2int_rn(t)
#define xa_bits2f(u)    __int_as_float(u)
#endif

#if XA_MUTANT == 6
#define XA_P4 1.6666667e-1f   /* mutant: one ulp off */
#else
#define XA_P4 1.6666665459e-1f
#endif

/* exp(x) for x <= 0 from pinned operations (see the header) */
XA_FN float xa_exp(float x)
{
    if (x != x)
        return x;
    if (x < -86.0f)
        return 0.0f;
    int n = xa_f2i_rn(XA_MUL(x, 1.44269504088896341f));
    float fn = (float)n;                       /* |n| <= 125: exact */
    float r = XA_FMA(fn, -0.693359375f, x);
    r = XA_FMA(fn, 2.12194440e-4f, r);
    float p = 1.9875691500e-4f;
    p = XA_FMA(p, r, 1.3981999507e-3f);
    p = XA_FMA(p, r, 8.3334519073e-3f);
    p = XA_FMA(p, r, 4.1665795894e-2f);
    p = XA_FMA(p, r, XA_P4);
    p = XA_FMA(p, r, 5.0000001201e-1f);
    float y = XA_FMA(p, XA_MUL(r, r), r);
    y = XA_ADD(y, 1.0f);
    return XA_MUL(y, xa_bits2f((n + 127) << 23));
}

/* shape check shared by both forms: 1 when the launch is valid */
XA_FN int xa_shape_ok(int heads, int kv_heads, int hd, int nsplit, unsigned grid,
                      unsigned block)
{
    if (kv_heads <= 0 || heads <= 0 || heads % kv_heads != 0)
        return 0;
    int G = heads / kv_heads;
    return G >= 1 && G <= XA_MAXG && hd >= 4 && hd <= XA_MAXHD && (hd & 3) == 0 &&
           nsplit >= 1 && nsplit <= XA_MAXS &&
           (long long)grid == (long long)kv_heads * nsplit &&
           block >= 32 && block <= 32 * XA_MAXW && (block & 31) == 0;
}

#ifndef KUDA_SIM
/* ======================= GPU body ========================================== */
/* x_gpu.h's clang stub form lacks fabsf / fmaxf: use the builtins there */
#if defined(__clang__) && defined(__CUDA__) && !defined(__NVCC__)
#define xa_fabs(x)    __builtin_fabsf(x)
#define xa_fmax(a, b) __builtin_fmaxf((a), (b))
#else
#define xa_fabs(x)    fabsf(x)
#define xa_fmax(a, b) fmaxf((a), (b))
#endif
/* One position of every stream of the warp (see the header for the order).
 * The G dot products are reduced with a reduce-scatter: the first SC = log2
 * GP steps of the butterfly (GP = G rounded up to a power of two) also halve
 * the heads a lane carries, so after them every lane holds one head, g_own;
 * the remaining steps finish that head's sum.  Every partial sum is the
 * butterfly's x_i + x_(i^o), so the score bits are those of the plain
 * butterfly.  The owner lanes then do the exp and the (m, l) update of
 * their head once, and broadcast t with the "new maximum" decision in its
 * sign bit; every lane updates its slice of a for all G heads. */
#define XA_UPD(k, v, ok)                                                        \
    do {                                                                        \
        float x_[GP];                                                           \
        for (int g = 0; g < GP; g++) {                                          \
            if (g < G) {                                                        \
                const float4 q_ = XA_QV(g);                                     \
                float y_ = XA_MUL((k).x, q_.x);                                 \
                y_ = XA_FMA((k).y, q_.y, y_);                                   \
                y_ = XA_FMA((k).z, q_.z, y_);                                   \
                x_[g] = XA_FMA((k).w, q_.w, y_);                                \
            } else {                                                            \
                x_[g] = 0.0f;                                                   \
            }                                                                   \
        }                                                                       \
        for (int s_ = 0; s_ < SC; s_++) {                                       \
            const int o_ = LW >> (s_ + 1), h_ = GP >> (s_ + 1);                 \
            const int b_ = (li & o_) != 0;                                      \
            for (int j_ = 0; j_ < h_; j_++) {                                   \
                float snd_ = b_ ? x_[j_] : x_[j_ + h_];                         \
                float kp_ = b_ ? x_[j_ + h_] : x_[j_];                          \
                x_[j_] = XA_ADD(kp_, __shfl_xor_sync(0xffffffffu, snd_, o_));   \
            }                                                                   \
        }                                                                       \
        XA_BUTTERFLY(x_[0]);                                                    \
        float sc_ = XA_MUL(x_[0], scale);                                       \
        float d_ = XA_SUB(sc_, mo);                                             \
        float t_ = xa_exp(-xa_fabs(d_));                                        \
        const int up_ = d_ > 0.0f;                                              \
        if (ok) {                                                               \
            if (up_) {                                                          \
                lo = XA_FMA(lo, t_, 1.0f);                                      \
                mo = sc_;                                                       \
            } else {                                                            \
                lo = XA_ADD(lo, t_);                                            \
            }                                                                   \
        }                                                                       \
        const float ts_ = up_ ? -t_ : t_;                                       \
        for (int g = 0; g < G; g++) {                                           \
            const float tg_ = __shfl_sync(0xffffffffu, ts_, base + XA_OWNER(g)); \
            const float t2_ = xa_fabs(tg_);                                     \
            if (ok) {                                                           \
                if (__float_as_uint(tg_) >> 31) {                               \
                    a[g].x = XA_FMA(a[g].x, t2_, (v).x);                        \
                    a[g].y = XA_FMA(a[g].y, t2_, (v).y);                        \
                    a[g].z = XA_FMA(a[g].z, t2_, (v).z);                        \
                    a[g].w = XA_FMA(a[g].w, t2_, (v).w);                        \
                } else {                                                        \
                    a[g].x = XA_FMA((v).x, t2_, a[g].x);                        \
                    a[g].y = XA_FMA((v).y, t2_, a[g].y);                        \
                    a[g].z = XA_FMA((v).z, t2_, a[g].z);                        \
                    a[g].w = XA_FMA((v).w, t2_, a[g].w);                        \
                }                                                               \
            }                                                                   \
        }                                                                       \
    } while (0)

/* the butterfly steps after the reduce-scatter: o = LW / (2 GP) .. 1 */
#if XA_MUTANT == 3
/* mutant: ascending steps (another addition tree) */
#define XA_BUTTERFLY(x)                                                         \
    for (int o = 1; o <= (LW >> (SC + 1)); o <<= 1)                             \
        x = XA_ADD(x, __shfl_xor_sync(0xffffffffu, x, o))
#else
#define XA_BUTTERFLY(x)                                                         \
    for (int o = LW >> (SC + 1); o; o >>= 1)                                    \
        x = XA_ADD(x, __shfl_xor_sync(0xffffffffu, x, o))
#endif

/* lane (within its LW group) that owns head g after the reduce-scatter */
#define XA_OWNER(g) xa_owner((g), LW, SC)
static __device__ __forceinline__ int xa_owner(int g, int lw, int sc)
{
    int li = 0;
    for (int k = 0; k < sc; k++)
        if ((g >> (sc - 1 - k)) & 1)
            li |= lw >> (k + 1);
    return li;
}

/* templates need C++ linkage: xa_run stays outside the extern "C" block */
template <int G, int LW>
__device__ static void xa_run(const float *__restrict__ q, const float *__restrict__ K,
                              const float *__restrict__ V, float *__restrict__ out,
                              int kv_heads, int hd, int plen, float scale,
                              float *__restrict__ ws, int nsplit,
                              X_SPTR(float) pa, X_SPTR(float) pm, X_SPTR(float) pl,
                              X_SPTR(float) rr, X_SPTR(unsigned) flag, X_SPTR(float) qs)
{
    const int HS = 32 / LW;
    /* G > 4: q is read from shared memory per position (keeps the register
     * count of the large groups near that of G = 4) */
    const int QS = G > 4;
    const int GP = G <= 1 ? 1 : G <= 2 ? 2 : G <= 4 ? 4 : 8;
    const int SC = GP == 1 ? 0 : GP == 2 ? 1 : GP == 4 ? 2 : 3;
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int NW = (int)(blockDim.x >> 5);
    const int T = NW * HS;
    const int kvh = (int)blockIdx.x / nsplit;
    const int sp = (int)blockIdx.x - kvh * nsplit;
    const int nd = hd >> 2;
    const int li = lane & (LW - 1), grp = lane / LW, base = lane & ~(LW - 1);
    const int act = li < nd;
    const int chunk = plen / nsplit + (plen % nsplit != 0);
    const int c0 = sp * chunk;
#if XA_MUTANT == 9
    const int c1 = c0 + chunk;                         /* mutant: no clamp */
#else
    const int c1 = c0 + chunk < plen ? c0 + chunk : plen;
#endif
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 qv[QS ? 1 : G], a[G];
    float m[G], l[G];
    float mo = XA_NEG, lo = 0.0f;   /* (m, l) of the head this lane owns */
    if (QS) {
        for (int i = tid; i < G * hd; i += (int)blockDim.x)
            qs[i] = x_ldg(q + (long long)kvh * G * hd + i);
        __syncthreads();
    }
#define XA_QV(g) (QS ? (act ? (float4)X_SCAST(float4, qs)[(g) * nd + li] : z4) : qv[QS ? 0 : (g)])
    for (int g = 0; g < G; g++) {
        if (!QS)
            qv[g] = act ? x_ldg((const float4 *)(q + (long long)(kvh * G + g) * hd) + li) : z4;
        a[g] = z4;
    }
    const long long row = (long long)kv_heads * hd;
    const float *Kh = K + (long long)kvh * hd, *Vh = V + (long long)kvh * hd;
    /* Two positions of every stream per trip, both loaded before either is
     * used.  The trip count depends on the warp only (shuffles stay
     * converged); a stream past c1 skips its update. */
    for (int pw = c0 + wid * HS; pw < c1; pw += 2 * T) {
        const int pA = pw + grp, pB = pA + T;
        const int okA = pA < c1, okB = pB < c1;
        float4 kA = z4, vA = z4, kB = z4, vB = z4;
        if (act && okA) {
            kA = x_ldg((const float4 *)(Kh + (long long)pA * row) + li);
            vA = x_ldg((const float4 *)(Vh + (long long)pA * row) + li);
        }
        if (act && okB) {
            kB = x_ldg((const float4 *)(Kh + (long long)pB * row) + li);
            vB = x_ldg((const float4 *)(Vh + (long long)pB * row) + li);
        }
#if XA_MUTANT == 4
        XA_UPD(kB, vB, okB);                           /* mutant: order B, A */
        XA_UPD(kA, vA, okA);
#else
        XA_UPD(kA, vA, okA);
        XA_UPD(kB, vB, okB);
#endif
    }
    for (int g = 0; g < G; g++) {
        m[g] = __shfl_sync(0xffffffffu, mo, base + XA_OWNER(g));
        l[g] = __shfl_sync(0xffffffffu, lo, base + XA_OWNER(g));
    }
    /* combine the HS streams of the warp: partner lane ^ o, o = 16 .. LW */
    for (int o = 16; o >= LW; o >>= 1) {
#if XA_MUTANT == 10
        const int lower = (lane & o) != 0;             /* mutant: swapped */
#else
        const int lower = (lane & o) == 0;
#endif
        for (int g = 0; g < G; g++) {
            float om = __shfl_xor_sync(0xffffffffu, m[g], o);
            float ol = __shfl_xor_sync(0xffffffffu, l[g], o);
            float ox = __shfl_xor_sync(0xffffffffu, a[g].x, o);
            float oy = __shfl_xor_sync(0xffffffffu, a[g].y, o);
            float oz = __shfl_xor_sync(0xffffffffu, a[g].z, o);
            float ow = __shfl_xor_sync(0xffffffffu, a[g].w, o);
            float lm = lower ? m[g] : om, hm = lower ? om : m[g];
            float ll = lower ? l[g] : ol, hl = lower ? ol : l[g];
            float4 la = lower ? a[g] : make_float4(ox, oy, oz, ow);
            float4 ha = lower ? make_float4(ox, oy, oz, ow) : a[g];
            float M = xa_fmax(lm, hm);
            float r1 = xa_exp(XA_SUB(lm, M)), r2 = xa_exp(XA_SUB(hm, M));
            l[g] = XA_FMA(hl, r2, XA_MUL(ll, r1));
            a[g].x = XA_FMA(ha.x, r2, XA_MUL(la.x, r1));
            a[g].y = XA_FMA(ha.y, r2, XA_MUL(la.y, r1));
            a[g].z = XA_FMA(ha.z, r2, XA_MUL(la.z, r1));
            a[g].w = XA_FMA(ha.w, r2, XA_MUL(la.w, r1));
            m[g] = M;
        }
    }
    /* warp states to shared memory: pa[(w * G + g) * hd + d], pm/pl[w * G + g] */
    for (int g = 0; g < G; g++) {
        if (lane == 0) {
            pm[wid * G + g] = m[g];
            pl[wid * G + g] = l[g];
        }
        if (grp == 0 && act)
            X_SCAST(float4, pa + (long long)(wid * G + g) * hd)[li] = a[g];
    }
#if XA_MUTANT != 7
    __syncthreads();
#endif
    /* rr[w * G + g] = xa_exp(m_w - M_g); rr[NW * G + g] = M_g */
    if (tid < NW * G) {
        const int g = tid % G;
        float M = pm[g];
        for (int w = 1; w < NW; w++)
            M = xa_fmax(M, (float)pm[w * G + g]);
        rr[tid] = xa_exp(XA_SUB((float)pm[tid], M));
        if (tid < G)
            rr[NW * G + tid] = M;
    }
    __syncthreads();
    const int R = G * hd + ((2 * G + 3) & ~3);
    const int CNT = (kv_heads + 3) & ~3;
    unsigned *cnt = (unsigned *)ws;
    float *rec = ws + CNT + (long long)((long long)kvh * nsplit + sp) * R;
    for (int i = tid; i < G * hd; i += (int)blockDim.x) {
        const int g = i / hd;
        float r0 = rr[g];
        float L = XA_MUL(r0, (float)pl[g]);
        float A = XA_MUL(r0, (float)pa[i]);
        for (int w = 1; w < NW; w++) {
            float r = rr[w * G + g];
            L = XA_FMA(r, (float)pl[w * G + g], L);
            A = XA_FMA(r, (float)pa[(long long)w * G * hd + i], A);
        }
        if (nsplit == 1) {
            x_st(out + (long long)kvh * G * hd + i, XA_DIV(A, L));
        } else {
            x_st(rec + i, A);
            if (i - g * hd == 0) {
                x_st(rec + G * hd + g, (float)rr[NW * G + g]);
                x_st(rec + G * hd + G + g, L);
            }
        }
    }
    if (nsplit == 1)
        return;
    /* last-CTA ticket: every thread's record stores are fenced and then
     * joined by the barrier before thread 0 draws the ticket */
    __threadfence();
#if XA_MUTANT != 11
    __syncthreads();
#endif
    if (tid == 0) {
        unsigned k = atomicAdd(cnt + kvh, 1u);
#if XA_MUTANT == 5
        flag[0] = k == (unsigned)nsplit;               /* mutant: off by one */
#else
        flag[0] = k == (unsigned)nsplit - 1u;
#endif
    }
    __syncthreads();
    if (!flag[0])
        return;
    __threadfence();
    const float *rec0 = ws + CNT + (long long)kvh * nsplit * R;
    /* MM_g into rr[g] (rr is free again after the barrier above) */
    if (tid < G) {
        float MM = x_ld(rec0 + G * hd + tid);
        for (int s = 1; s < nsplit; s++)
            MM = xa_fmax(MM, x_ld(rec0 + (long long)s * R + G * hd + tid));
        rr[tid] = MM;
    }
    __syncthreads();
    /* w_s,g into pa[s * G + g] */
    for (int j = tid; j < nsplit * G; j += (int)blockDim.x) {
        const int s = j / G, g = j - s * G;
        pa[j] = xa_exp(XA_SUB(x_ld(rec0 + (long long)s * R + G * hd + g), (float)rr[g]));
    }
    __syncthreads();
    for (int i = tid; i < G * hd; i += (int)blockDim.x) {
        const int g = i / hd;
#if XA_MUTANT == 2
        /* mutant: start with the merging CTA's own record (arrival order) */
        int s0 = sp;
#else
        int s0 = 0;
#endif
        float w0 = pa[s0 * G + g];
        float LL = XA_MUL(w0, x_ld(rec0 + (long long)s0 * R + G * hd + G + g));
        float AA = XA_MUL(w0, x_ld(rec0 + (long long)s0 * R + i));
        for (int j = 1; j < nsplit; j++) {
            const int s = (s0 + j) % nsplit;
            float w = pa[s * G + g];
            LL = XA_FMA(w, x_ld(rec0 + (long long)s * R + G * hd + G + g), LL);
            AA = XA_FMA(w, x_ld(rec0 + (long long)s * R + i), AA);
        }
        x_st(out + (long long)kvh * G * hd + i, XA_DIV(AA, LL));
    }
#if XA_MUTANT != 1
    if (tid == 0)
        atomicExch(cnt + kvh, 0u);                     /* ready for the next launch */
#endif
}
#endif /* !KUDA_SIM */

#ifdef __cplusplus
extern "C" {
#endif

#ifndef KUDA_SIM
#define XA_CASE_LW(G_)                                                           \
    case G_:                                                                     \
        if (LWsel == 8)                                                          \
            xa_run<G_, 8>(q, K, V, out, kv_heads, hd, plen, scale, ws, nsplit,   \
                          xa_pa, xa_pm, xa_pl, xa_rr, xa_flag, xa_q);                  \
        else if (LWsel == 16)                                                    \
            xa_run<G_, 16>(q, K, V, out, kv_heads, hd, plen, scale, ws, nsplit,  \
                           xa_pa, xa_pm, xa_pl, xa_rr, xa_flag, xa_q);                 \
        else                                                                     \
            xa_run<G_, 32>(q, K, V, out, kv_heads, hd, plen, scale, ws, nsplit,  \
                           xa_pa, xa_pm, xa_pl, xa_rr, xa_flag, xa_q);                 \
        break
#endif

__global__ void x_attn_split(const float *__restrict__ q, const float *__restrict__ K,
                             const float *__restrict__ V, float *__restrict__ out,
                             int heads, int kv_heads, int hd, int plen, int maxpos,
                             float scale, float *__restrict__ ws, int nsplit,
                             const int *__restrict__ plen_dev)
{
    (void)maxpos;
#ifndef KUDA_SIM
    /* 32 KB + 4 KB + 0.6 KB: warp partials (also the merge weights, nsplit * G <= 512) */
    X_SHARED(float, xa_pa, XA_MAXW * XA_MAXG * XA_MAXHD);
    X_SHARED(float, xa_pm, XA_MAXW * XA_MAXG);
    X_SHARED(float, xa_pl, XA_MAXW * XA_MAXG);
    X_SHARED(float, xa_rr, XA_MAXW * XA_MAXG + XA_MAXG);
    X_SHARED(unsigned, xa_flag, 4);
    X_SHARED(float, xa_q, XA_MAXG * XA_MAXHD);
    if (!xa_shape_ok(heads, kv_heads, hd, nsplit, gridDim.x, blockDim.x) || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1)
        return;
    if (plen_dev)
        plen = x_ld(plen_dev);
    if (plen <= 0)
        return;
    const int nd = hd >> 2;
    const int LWsel = nd <= 8 ? 8 : nd <= 16 ? 16 : 32;
    switch (heads / kv_heads) {
    XA_CASE_LW(1);
    XA_CASE_LW(2);
    XA_CASE_LW(3);
    XA_CASE_LW(4);
    XA_CASE_LW(5);
    XA_CASE_LW(6);
    XA_CASE_LW(7);
    XA_CASE_LW(8);
    default:
        break;
    }
#else
    /* C twin: thread 0 of each block computes the CTA in the documented
     * order; blocks run one after another in the sim, the ticket works the
     * same way (plain increments, the last block merges). */
    static float st_m[4][XA_MAXG], st_l[4][XA_MAXG], st_a[4][XA_MAXG][XA_MAXHD];
    static float w_m[XA_MAXW][XA_MAXG], w_l[XA_MAXW][XA_MAXG];
    static float w_a[XA_MAXW][XA_MAXG][XA_MAXHD];
    if (threadIdx.x != 0)
        return;
    if (!xa_shape_ok(heads, kv_heads, hd, nsplit, gridDim.x, blockDim.x) || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1)
        return;
    if (plen_dev)
        plen = *plen_dev;
    if (plen <= 0)
        return;
    const int G = heads / kv_heads, nd = hd >> 2;
    const int LW = nd <= 8 ? 8 : nd <= 16 ? 16 : 32, HS = 32 / LW;
    const int NW = (int)(blockDim.x >> 5), T = NW * HS;
    const int kvh = (int)blockIdx.x / nsplit, sp = (int)blockIdx.x - kvh * nsplit;
    const int chunk = plen / nsplit + (plen % nsplit != 0);
    const int c0 = sp * chunk, c1 = c0 + chunk < plen ? c0 + chunk : plen;
    const size_t row = (size_t)kv_heads * hd;
    for (int w = 0; w < NW; w++) {
        for (int h = 0; h < HS; h++) {
            const int t = w * HS + h;
            for (int g = 0; g < G; g++) {
                st_m[h][g] = XA_NEG;
                st_l[h][g] = 0.0f;
                for (int d = 0; d < hd; d++)
                    st_a[h][g][d] = 0.0f;
            }
            for (int p = c0 + t; p < c1; p += T) {
                const float *kp = K + (size_t)p * row + (size_t)kvh * hd;
                const float *vp = V + (size_t)p * row + (size_t)kvh * hd;
                for (int g = 0; g < G; g++) {
                    const float *qh = q + (size_t)(kvh * G + g) * hd;
                    float x[32], y[32];
                    for (int i = 0; i < LW; i++) {
                        if (i < nd) {
                            float s = XA_MUL(kp[4 * i], qh[4 * i]);
                            s = XA_FMA(kp[4 * i + 1], qh[4 * i + 1], s);
                            s = XA_FMA(kp[4 * i + 2], qh[4 * i + 2], s);
                            x[i] = XA_FMA(kp[4 * i + 3], qh[4 * i + 3], s);
                        } else {
                            x[i] = 0.0f;
                        }
                    }
                    for (int o = LW >> 1; o; o >>= 1) {
                        for (int i = 0; i < LW; i++)
                            y[i] = XA_ADD(x[i], x[i ^ o]);
                        for (int i = 0; i < LW; i++)
                            x[i] = y[i];
                    }
                    float sc = XA_MUL(x[0], scale);
                    float d = XA_SUB(sc, st_m[h][g]);
                    float tt = xa_exp(-fabsf(d));
                    float *a = st_a[h][g];
                    if (d > 0.0f) {
                        st_l[h][g] = XA_FMA(st_l[h][g], tt, 1.0f);
                        for (int e = 0; e < hd; e++)
                            a[e] = XA_FMA(a[e], tt, vp[e]);
                        st_m[h][g] = sc;
                    } else {
                        st_l[h][g] = XA_ADD(st_l[h][g], tt);
                        for (int e = 0; e < hd; e++)
                            a[e] = XA_FMA(vp[e], tt, a[e]);
                    }
                }
            }
        }
        /* stream tree: (0,2) and (1,3) at o = 16, then (0,1) at o = 8 */
        for (int span = HS >> 1; span; span >>= 1) {
            for (int lo = 0; lo < span; lo++) {
                const int hi = lo + span;
                for (int g = 0; g < G; g++) {
                    float M = fmaxf(st_m[lo][g], st_m[hi][g]);
                    float r1 = xa_exp(XA_SUB(st_m[lo][g], M));
                    float r2 = xa_exp(XA_SUB(st_m[hi][g], M));
                    st_l[lo][g] = XA_FMA(st_l[hi][g], r2, XA_MUL(st_l[lo][g], r1));
                    for (int e = 0; e < hd; e++)
                        st_a[lo][g][e] = XA_FMA(st_a[hi][g][e], r2,
                                                XA_MUL(st_a[lo][g][e], r1));
                    st_m[lo][g] = M;
                }
            }
        }
        for (int g = 0; g < G; g++) {
            w_m[w][g] = st_m[0][g];
            w_l[w][g] = st_l[0][g];
            for (int e = 0; e < hd; e++)
                w_a[w][g][e] = st_a[0][g][e];
        }
    }
    const int R = G * hd + ((2 * G + 3) & ~3);
    const int CNT = (kv_heads + 3) & ~3;
    unsigned *cnt = (unsigned *)(void *)ws;
    float *rec = ws + CNT + (size_t)((long long)kvh * nsplit + sp) * R;
    for (int g = 0; g < G; g++) {
        float M = w_m[0][g], r[XA_MAXW];
        for (int w = 1; w < NW; w++)
            M = fmaxf(M, w_m[w][g]);
        for (int w = 0; w < NW; w++)
            r[w] = xa_exp(XA_SUB(w_m[w][g], M));
        float L = XA_MUL(r[0], w_l[0][g]);
        for (int w = 1; w < NW; w++)
            L = XA_FMA(r[w], w_l[w][g], L);
        for (int e = 0; e < hd; e++) {
            float A = XA_MUL(r[0], w_a[0][g][e]);
            for (int w = 1; w < NW; w++)
                A = XA_FMA(r[w], w_a[w][g][e], A);
            if (nsplit == 1)
                out[(size_t)(kvh * G + g) * hd + e] = XA_DIV(A, L);
            else
                rec[g * hd + e] = A;
        }
        if (nsplit > 1) {
            rec[G * hd + g] = M;
            rec[G * hd + G + g] = L;
        }
    }
    if (nsplit == 1)
        return;
    if (cnt[kvh]++ != (unsigned)nsplit - 1u)
        return;
    const float *rec0 = ws + CNT + (size_t)kvh * nsplit * R;
    for (int g = 0; g < G; g++) {
        float MM = rec0[G * hd + g], wv[XA_MAXS];
        for (int s = 1; s < nsplit; s++)
            MM = fmaxf(MM, rec0[(size_t)s * R + G * hd + g]);
        for (int s = 0; s < nsplit; s++)
            wv[s] = xa_exp(XA_SUB(rec0[(size_t)s * R + G * hd + g], MM));
        float LL = XA_MUL(wv[0], rec0[G * hd + G + g]);
        for (int s = 1; s < nsplit; s++)
            LL = XA_FMA(wv[s], rec0[(size_t)s * R + G * hd + G + g], LL);
        for (int e = 0; e < hd; e++) {
            float AA = XA_MUL(wv[0], rec0[g * hd + e]);
            for (int s = 1; s < nsplit; s++)
                AA = XA_FMA(wv[s], rec0[(size_t)s * R + g * hd + e], AA);
            out[(size_t)(kvh * G + g) * hd + e] = XA_DIV(AA, LL);
        }
    }
    cnt[kvh] = 0;
#endif
}

#ifdef __cplusplus
}
#endif
