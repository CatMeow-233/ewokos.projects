/*
 * x_argmax.cu - EXPERIMENTAL (ops_x): exact argmax over n floats with many
 * CTAs; drop-in for argmax_f32 (launched by llm.c as one 1024-thread block)
 * through the launch hook.
 *
 * Result rule (identical to argmax_f32.cu's GPU body): the lowest index of
 * the largest value, NaN and -inf never taken, -0 equal to +0, 0 when no
 * element can be taken.  Implemented with the order key of x_mv_ring.h:
 * max over elements of key(v, i), one 64-bit atomicMax per CTA into ws[0];
 * a ticket in ws[1] picks the last CTA, which writes *out and resets ws[0]
 * and ws[1] to 0, so the next launch (or a graph replay) starts clean.
 * The order of CTAs and of atomics does not change the result (max is
 * exact and order free).
 *
 * Params: (const float *x, int n, int *out, unsigned long long *ws)
 * param sizes [8,4,8,8].  ws: 2 words, 0 before the first launch (the
 * hook's zeroed scratch); n <= 0 writes 0 (and resets ws).
 * Launch: 1-D, block 256 (any multiple of 32 up to 1024), any grid; each
 * thread scans float4 elements grid-stride (x 16-byte aligned) or scalars.
 *
 * C twin (sim): the same rule as one sequential scan by thread 0 of CTA 0.
 */
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#else
#include "x_gpu.h"
#endif
#include "x_mv_ring.h"

#ifndef KUDA_SIM
#if defined(KUDA_EMU) && defined(X_AM_MUTANTS)
extern int g_x_am_mut;
#define X_AM_MUT(k) (g_x_am_mut == (k))
#else
#define X_AM_MUT(k) 0
#endif

/* key with the test mutants (production: xam_key) */
static __device__ __forceinline__ unsigned long long xam_key_m(float v, int i)
{
    if (X_AM_MUT(1)) { /* -0 not merged with +0 */
        unsigned u = __float_as_uint(v);
        if ((u & 0x7fffffffu) > 0x7f800000u || u == 0xff800000u)
            return 0ull;
        unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        return ((unsigned long long)o << 32) | (0xffffffffu - (unsigned)i);
    }
    if (X_AM_MUT(2)) /* ties keep the highest index */
        return (xam_key(v, i) & 0xffffffff00000000ull) | (unsigned)i;
    if (X_AM_MUT(3)) { /* -inf allowed */
        if (__float_as_uint(v) == 0xff800000u)
            return (0x007fffffull << 32) | (0xffffffffu - (unsigned)i);
    }
    return xam_key(v, i);
}

#endif /* !KUDA_SIM */

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void x_argmax(const float *x, int n, int *out, unsigned long long *ws)
{
    if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0)
        return;
    unsigned long long best = ws[0];
    for (int i = 0; i < n; i++) {
        unsigned long long k = xam_key(x[i], i);
        best = k > best ? k : best;
    }
    *out = xam_token(best);
    ws[0] = 0;
    ws[1] = 0;
}
#else

__global__ void x_argmax(const float *__restrict__ x, int n, int *out,
                         unsigned long long *ws)
{
    X_SHARED(unsigned long long, s_k, 32);
    const int lane = (int)(threadIdx.x & 31), wid = (int)(threadIdx.x >> 5);
    const long long nthr = (long long)gridDim.x * (long long)blockDim.x;
    unsigned long long best = 0ull;
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (n > 0 && ((uintptr_t)x & 15u) == 0u) {
        long long n4 = (long long)n >> 2;
        const float4 *x4 = (const float4 *)x;
        for (long long i = tid; i < n4; i += nthr) {
            float4 v = x_ldg(x4 + i);
            int b = (int)(i * 4);
            unsigned long long k0 = xam_key_m(v.x, b), k1 = xam_key_m(v.y, b + 1);
            unsigned long long k2 = xam_key_m(v.z, b + 2), k3 = xam_key_m(v.w, b + 3);
            k0 = k1 > k0 ? k1 : k0;
            k2 = k3 > k2 ? k3 : k2;
            k0 = k2 > k0 ? k2 : k0;
            best = k0 > best ? k0 : best;
        }
        for (long long i = n4 * 4 + tid; i < n; i += nthr) {
            unsigned long long k = xam_key_m(x_ldg(x + i), (int)i);
            best = k > best ? k : best;
        }
    } else {
        for (long long i = tid; i < n; i += nthr) {
            unsigned long long k = xam_key_m(x_ldg(x + i), (int)i);
            best = k > best ? k : best;
        }
    }
    best = xmv_kmax(best);
    if (lane == 0)
        s_k[wid] = best;
    __syncthreads();
    if (wid == 0) {
        unsigned long long k = lane < (int)(blockDim.x >> 5) ? (unsigned long long)s_k[lane] : 0ull;
        k = xmv_kmax(k);
        if (lane == 0) {
            unsigned long long c = 0;
            if (X_AM_MUT(5))   /* mutant: ticket before the CTA's contribution */
                c = atomicAdd(&ws[1], 1ull);
            if (k)
                atomicMax(&ws[0], k);
            __threadfence();
            if (!X_AM_MUT(5))
                c = atomicAdd(&ws[1], 1ull);
            if (!X_AM_MUT(4) && c == (unsigned long long)gridDim.x - 1ull) {
                __threadfence();
                unsigned long long r = atomicMax(&ws[0], 0ull);   /* atomic read */
                x_st(out, xam_token(r));
                atomicExch(&ws[0], 0ull);
                atomicExch(&ws[1], 0ull);
            } else if (X_AM_MUT(4) && c == 0ull) {
                /* mutant: the first CTA, not the last, publishes */
                unsigned long long r = atomicMax(&ws[0], 0ull);
                x_st(out, xam_token(r));
            }
        }
    }
}

#endif /* GPU body */

#ifdef __cplusplus
}
#endif

#ifndef KUDA_SIM
#undef X_AM_MUT
#endif
