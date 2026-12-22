/*
 * x86_math.c - 4-wide GPU-tolerance transcendental helpers for the x86 JIT.
 *
 * SSE2 mirror of the NEON backend's neon_math.c: the emitter lowers nir
 * fsin/fcos/fexp2/flog2/fatan2 to `call r11` into these (SysV: __m128 in
 * xmm0 [, xmm1], result in xmm0).  Same cephes minimax polynomials and
 * Cody-Waite range reduction; SSE2 has no FMA, so vfma() is mul+add (the
 * precision contract is GPU-level tolerance, NOT bit-identity).
 * Round-to-nearest uses cvtps2dq/cvtdq2ps under the default MXCSR RN mode
 * (SSE2 has no roundps); the kernel never changes MXCSR.  x86-64 only.
 */
#include <stdint.h>
#include <math.h>
#include <emmintrin.h>

#include "shaderjit_abi.h"

#define PI_HI   1.57079637050628662109375f   /* float(pi/2), low bits zero-ish */
#define PI_LO  -4.37113882867379288654e-8f   /* pi/2 - PI_HI                 */
#define INV_PIO2 0.63661977236758134308f     /* 2/pi                          */
#define LN2     0.69314718055994530942f

static inline __m128
vfma(__m128 a, __m128 b, __m128 c)
{
   return _mm_add_ps(c, _mm_mul_ps(a, b)); /* c + a*b (no FMA on SSE2) */
}

static inline __m128
vdup(float v)
{
   return _mm_set1_ps(v);
}

static inline __m128i
vdupi(int32_t v)
{
   return _mm_set1_epi32(v);
}

/* round-to-nearest-even (MXCSR default RN); SSE2 has no roundps */
static inline __m128
vrndn(__m128 x)
{
   return _mm_cvtepi32_ps(_mm_cvtps_epi32(x));
}

/* per-lane bit select: (a & mask) | (b & ~mask) */
static inline __m128
vbsl(__m128 mask, __m128 a, __m128 b)
{
   return _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b));
}

static inline __m128i
vbsli(__m128i mask, __m128i a, __m128i b)
{
   return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

static inline __m128
vabs(__m128 x)
{
   return _mm_and_ps(x, _mm_castsi128_ps(vdupi(0x7FFFFFFF)));
}

/* sin(r), cos(r) for |r| <= pi/4 + eps (cephes sincof/coscof). */
static inline __m128
sin_poly(__m128 r)
{
   __m128 r2 = _mm_mul_ps(r, r);
   __m128 p = vdup(1.5896910177e-10f);
   p = vfma(p, r2, vdup(-2.5050759689e-8f));
   p = vfma(p, r2, vdup(2.7557314297e-6f));
   p = vfma(p, r2, vdup(-1.9841270114e-4f));
   p = vfma(p, r2, vdup(8.3333337680e-3f));
   p = vfma(p, r2, vdup(-1.6666667163e-1f));
   return vfma(_mm_mul_ps(r, r2), p, r);
}

static inline __m128
cos_poly(__m128 r)
{
   __m128 r2 = _mm_mul_ps(r, r);
   __m128 p = vdup(-1.1358536452e-11f);
   p = vfma(p, r2, vdup(2.0875723213e-9f));
   p = vfma(p, r2, vdup(-2.7557314297e-7f));
   p = vfma(p, r2, vdup(2.4801587642e-5f));
   p = vfma(p, r2, vdup(-1.3888889225e-3f));
   p = vfma(p, r2, vdup(4.1666667908e-2f));
   /* 1 - r^2/2 + r^4 * p */
   return vfma(_mm_mul_ps(r2, r2), p,
               vfma(r2, vdup(-0.5f), vdup(1.0f)));
}

/* quadrant select: q&3 picks (s,c) / (c,-s) / (-s,-c) / (-c,s) for sin;
 * cos is the same table shifted by one quadrant. */
static inline __m128
sincos_select(__m128 s, __m128 c, __m128i q, int is_cos)
{
   __m128i qq = _mm_add_epi32(q, vdupi(is_cos ? 1 : 0));
   __m128i odd  = _mm_and_si128(qq, vdupi(1));            /* q odd: use c */
   __m128i sign = _mm_and_si128(_mm_srai_epi32(qq, 1), vdupi(1));
   sign = _mm_slli_epi32(sign, 31);                       /* 0x80000000 */
   __m128i use_c = _mm_cmpeq_epi32(odd, vdupi(1));
   __m128 mag = vbsl(_mm_castsi128_ps(use_c), c, s);
   return _mm_xor_ps(mag, _mm_castsi128_ps(sign));
}

__m128
x86_sin4(__m128 x)
{
   __m128 k = vrndn(_mm_mul_ps(x, vdup(INV_PIO2)));
   /* r = (x - k*PI_HI) - k*PI_LO */
   __m128 r = vfma(k, vdup(-PI_HI), x);
   r = vfma(k, vdup(-PI_LO), r);
   __m128i q = _mm_cvttps_epi32(k);
   return sincos_select(sin_poly(r), cos_poly(r), q, 0);
}

__m128
x86_cos4(__m128 x)
{
   __m128 k = vrndn(_mm_mul_ps(x, vdup(INV_PIO2)));
   __m128 r = vfma(k, vdup(-PI_HI), x);
   r = vfma(k, vdup(-PI_LO), r);
   __m128i q = _mm_cvttps_epi32(k);
   return sincos_select(sin_poly(r), cos_poly(r), q, 1);
}

__m128
x86_exp24(__m128 x)
{
   /* clamp to the normal fp32 exponent range; GPU exp2 saturates likewise */
   x = _mm_max_ps(_mm_min_ps(x, vdup(128.0f)), vdup(-126.0f));
   __m128 n = vrndn(x);
   __m128 f = _mm_sub_ps(x, n);
   /* 2^f, f in [-0.5, 0.5] (cephes exp2 polynomial) */
   __m128 p = vdup(1.540353039338161e-4f);
   p = vfma(p, f, vdup(1.3333558146428443e-3f));
   p = vfma(p, f, vdup(9.618129107628477e-3f));
   p = vfma(p, f, vdup(5.550410866482158e-2f));
   p = vfma(p, f, vdup(2.402265069591007e-1f));
   p = vfma(p, f, vdup(LN2));
   p = vfma(p, f, vdup(1.0f));
   /* scale by 2^n: add n to the exponent field */
   __m128i e = _mm_add_epi32(_mm_cvttps_epi32(n), vdupi(127));
   e = _mm_slli_epi32(e, 23);
   return _mm_mul_ps(p, _mm_castsi128_ps(e));
}

__m128
x86_log24(__m128 x)
{
   /* x <= 0: -inf (GPU undefined-result convention); NaN propagates. */
   __m128i bits = _mm_castps_si128(x);
   __m128i e = _mm_sub_epi32(_mm_srli_epi32(bits, 23), vdupi(127));
   /* m in [1,2) */
   __m128i mb = _mm_or_si128(_mm_and_si128(bits, vdupi(0x007FFFFF)),
                             vdupi(0x3F800000));
   __m128 m = _mm_castsi128_ps(mb);
   /* fold m into [sqrt(1/2), sqrt(2)) for a tight atanh series */
   __m128 big = _mm_cmpgt_ps(m, vdup(1.41421356237f));
   m = vbsl(big, _mm_mul_ps(m, vdup(0.5f)), m);
   e = vbsli(_mm_castps_si128(big), _mm_add_epi32(e, vdupi(1)), e);
   /* log2(m) = (2/ln2) * atanh((m-1)/(m+1)) */
   __m128 u = _mm_div_ps(_mm_sub_ps(m, vdup(1.0f)),
                         _mm_add_ps(m, vdup(1.0f)));
   __m128 u2 = _mm_mul_ps(u, u);
   __m128 p = vdup(1.0f / 11.0f);
   p = vfma(p, u2, vdup(1.0f / 9.0f));
   p = vfma(p, u2, vdup(1.0f / 7.0f));
   p = vfma(p, u2, vdup(1.0f / 5.0f));
   p = vfma(p, u2, vdup(1.0f / 3.0f));
   p = vfma(_mm_mul_ps(u, u2), p, u);
   __m128 res = vfma(p, vdup(2.0f / LN2), _mm_cvtepi32_ps(e));
   /* x <= 0 -> -inf; keep NaN as NaN (unordered-with-self == NaN) */
   __m128 nonpos = _mm_cmple_ps(x, vdup(0.0f));
   __m128 is_nan = _mm_cmpunord_ps(x, x);
   res = vbsl(nonpos, vdup(-INFINITY), res);
   return vbsl(is_nan, x, res);
}

__m128
x86_atan24(__m128 y, __m128 x)
{
   /* atan(t) for |t|<=1 (cephes-style odd polynomial), quadrant fixup. */
   __m128 ax = vabs(x), ay = vabs(y);
   __m128 swap = _mm_cmpgt_ps(ay, ax);
   __m128 hi = vbsl(swap, ay, ax);
   __m128 lo = vbsl(swap, ax, ay);
   __m128 t = _mm_div_ps(lo, hi);
   __m128 t2 = _mm_mul_ps(t, t);
   __m128 p = vdup(8.05374449538e-2f);
   p = vfma(p, t2, vdup(-1.38776856032e-1f));
   p = vfma(p, t2, vdup(1.99777106478e-1f));
   p = vfma(p, t2, vdup(-3.33329491539e-1f));
   __m128 a = vfma(_mm_mul_ps(t, t2), p, t);
   a = vbsl(swap, _mm_sub_ps(vdup(1.57079632679f), a), a);
   /* x < 0: pi - a */
   __m128 xneg = _mm_cmplt_ps(x, vdup(0.0f));
   a = vbsl(xneg, _mm_sub_ps(vdup(3.14159265359f), a), a);
   /* sign of y */
   __m128 ysign = _mm_and_ps(y, _mm_castsi128_ps(vdupi((int32_t)0x80000000u)));
   return _mm_xor_ps(a, ysign);
}

/* atan2 takes two vector args (xmm0, xmm1); the emitter loads both before
 * the call. */
typedef __m128 (*x86_fn1)(__m128);
typedef __m128 (*x86_fn2)(__m128, __m128);

#ifdef SJIT_EMIT_TRACE
/* Diagnostic carry-phi trace: the harness defines this; the emitter calls it
 * once per carry per iteration (edi=tag, esi=iter, xmm0=value). */
extern void sjit_trace_hook(uint32_t tag, uint32_t iter, __m128 v);
#endif

#ifdef SJIT_MATH_LIBM
/* Diagnostic build: per-lane libm so the kernel uses the SAME transcendental
 * math as the scalar reference.  Isolates emitter correctness from polynomial
 * drift (chaotic raymarchers diverge wildly between libm and polynomial). */
static __m128 libm_sin4(__m128 x){ float r[4]; _mm_storeu_ps(r,x);
   for(int i=0;i<4;i++) r[i]=sinf(r[i]); return _mm_loadu_ps(r); }
static __m128 libm_cos4(__m128 x){ float r[4]; _mm_storeu_ps(r,x);
   for(int i=0;i<4;i++) r[i]=cosf(r[i]); return _mm_loadu_ps(r); }
static __m128 libm_exp24(__m128 x){ float r[4]; _mm_storeu_ps(r,x);
   for(int i=0;i<4;i++) r[i]=exp2f(r[i]); return _mm_loadu_ps(r); }
static __m128 libm_log24(__m128 x){ float r[4]; _mm_storeu_ps(r,x);
   for(int i=0;i<4;i++) r[i]=log2f(r[i]); return _mm_loadu_ps(r); }
static __m128 libm_atan24(__m128 y, __m128 x){
   float a[4],b[4]; _mm_storeu_ps(a,y); _mm_storeu_ps(b,x);
   for(int i=0;i<4;i++) a[i]=atan2f(a[i],b[i]); return _mm_loadu_ps(a); }
#endif

void *
sjit_helper_addr(uint32_t helper)
{
   switch (helper) {
#ifdef SJIT_EMIT_TRACE
   case SJIT_HLP_TRACE: return (void *)(uintptr_t)sjit_trace_hook;
#endif
#ifdef SJIT_MATH_LIBM
   case SJIT_HLP_SIN:   return (void *)(uintptr_t)(x86_fn1)libm_sin4;
   case SJIT_HLP_COS:   return (void *)(uintptr_t)(x86_fn1)libm_cos4;
   case SJIT_HLP_EXP2:  return (void *)(uintptr_t)(x86_fn1)libm_exp24;
   case SJIT_HLP_LOG2:  return (void *)(uintptr_t)(x86_fn1)libm_log24;
   case SJIT_HLP_ATAN2: return (void *)(uintptr_t)(x86_fn2)libm_atan24;
#else
   case SJIT_HLP_SIN:   return (void *)(uintptr_t)(x86_fn1)x86_sin4;
   case SJIT_HLP_COS:   return (void *)(uintptr_t)(x86_fn1)x86_cos4;
   case SJIT_HLP_EXP2:  return (void *)(uintptr_t)(x86_fn1)x86_exp24;
   case SJIT_HLP_LOG2:  return (void *)(uintptr_t)(x86_fn1)x86_log24;
   case SJIT_HLP_ATAN2: return (void *)(uintptr_t)(x86_fn2)x86_atan24;
#endif
   default:             return NULL;
   }
}