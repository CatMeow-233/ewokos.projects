/*
 * neon_math.c - 4-wide GPU-tolerance transcendental helpers for the NEON JIT.
 *
 * The emitter lowers nir fsin/fcos/fexp2/flog2/fatan2 to `blr` calls into these
 * (AAPCS64: float32x4_t in v0, result in v0).  Polynomial approximations at
 * GPU-level tolerance (the precision contract is MAE + visual parity with the
 * interpreter, NOT bit-identity); the scalar interpreter stays the reference.
 *
 * Range reduction is Cody-Waite two-step; polynomials are the classic cephes
 * minimax sets (float coefficients), evaluated with NEON FMA.  aarch64 only
 * (vector FMA / vdiv are base ARMv8-A); no other arch builds this file.
 */
#include <stdint.h>
#include <math.h>
#include <arm_neon.h>

#include "shaderjit_abi.h"

#define PI_HI   1.57079637050628662109375f   /* float(pi/2), low bits zero-ish */
#define PI_LO  -4.37113882867379288654e-8f   /* pi/2 - PI_HI                 */
#define INV_PIO2 0.63661977236758134308f     /* 2/pi                          */
#define LOG2E   1.4426950408889634074f
#define LN2     0.69314718055994530942f

static inline float32x4_t
vfma(float32x4_t a, float32x4_t b, float32x4_t c)
{
   return vfmaq_f32(c, a, b); /* c + a*b */
}

/* sin(r), cos(r) for |r| <= pi/4 + eps (cephes sincof/coscof). */
static inline float32x4_t
sin_poly(float32x4_t r)
{
   float32x4_t r2 = vmulq_f32(r, r);
   float32x4_t p = vdupq_n_f32(1.5896910177e-10f);
   p = vfma(p, r2, vdupq_n_f32(-2.5050759689e-8f));
   p = vfma(p, r2, vdupq_n_f32(2.7557314297e-6f));
   p = vfma(p, r2, vdupq_n_f32(-1.9841270114e-4f));
   p = vfma(p, r2, vdupq_n_f32(8.3333337680e-3f));
   p = vfma(p, r2, vdupq_n_f32(-1.6666667163e-1f));
   return vfma(vmulq_f32(r, r2), p, r);
}

static inline float32x4_t
cos_poly(float32x4_t r)
{
   float32x4_t r2 = vmulq_f32(r, r);
   float32x4_t p = vdupq_n_f32(-1.1358536452e-11f);
   p = vfma(p, r2, vdupq_n_f32(2.0875723213e-9f));
   p = vfma(p, r2, vdupq_n_f32(-2.7557314297e-7f));
   p = vfma(p, r2, vdupq_n_f32(2.4801587642e-5f));
   p = vfma(p, r2, vdupq_n_f32(-1.3888889225e-3f));
   p = vfma(p, r2, vdupq_n_f32(4.1666667908e-2f));
   /* 1 - r^2/2 + r^4 * p */
   return vfma(vmulq_f32(r2, r2), p,
               vfma(r2, vdupq_n_f32(-0.5f), vdupq_n_f32(1.0f)));
}

/* quadrant select: q&3 picks (s,c) / (c,-s) / (-s,-c) / (-c,s) for sin;
 * cos is the same table shifted by one quadrant. */
static inline float32x4_t
sincos_select(float32x4_t s, float32x4_t c, int32x4_t q, int is_cos)
{
   int32x4_t qq = vaddq_s32(q, vdupq_n_s32(is_cos ? 1 : 0));
   int32x4_t odd  = vandq_s32(qq, vdupq_n_s32(1));           /* q odd: use c */
   int32x4_t sign = vandq_s32(vshrq_n_s32(qq, 1), vdupq_n_s32(1));
   sign = vshlq_n_s32(sign, 31);                             /* 0x80000000 */
   uint32x4_t use_c = vceqq_s32(odd, vdupq_n_s32(1));
   float32x4_t mag = vbslq_f32(use_c, c, s);
   return vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(mag), vreinterpretq_u32_s32(sign)));
}

float32x4_t
neon_sin4(float32x4_t x)
{
   float32x4_t k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(INV_PIO2)));
   /* r = (x - k*PI_HI) - k*PI_LO */
   float32x4_t r = vfma(k, vdupq_n_f32(-PI_HI), x);
   r = vfma(k, vdupq_n_f32(-PI_LO), r);
   int32x4_t q = vcvtq_s32_f32(k);
   return sincos_select(sin_poly(r), cos_poly(r), q, 0);
}

float32x4_t
neon_cos4(float32x4_t x)
{
   float32x4_t k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(INV_PIO2)));
   float32x4_t r = vfma(k, vdupq_n_f32(-PI_HI), x);
   r = vfma(k, vdupq_n_f32(-PI_LO), r);
   int32x4_t q = vcvtq_s32_f32(k);
   return sincos_select(sin_poly(r), cos_poly(r), q, 1);
}

float32x4_t
neon_exp24(float32x4_t x)
{
   /* clamp to the normal fp32 exponent range; GPU exp2 saturates likewise */
   x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(128.0f)), vdupq_n_f32(-126.0f));
   float32x4_t n = vrndnq_f32(x);
   float32x4_t f = vsubq_f32(x, n);
   /* 2^f, f in [-0.5, 0.5] (cephes exp2 polynomial) */
   float32x4_t p = vdupq_n_f32(1.540353039338161e-4f);
   p = vfma(p, f, vdupq_n_f32(1.3333558146428443e-3f));
   p = vfma(p, f, vdupq_n_f32(9.618129107628477e-3f));
   p = vfma(p, f, vdupq_n_f32(5.550410866482158e-2f));
   p = vfma(p, f, vdupq_n_f32(2.402265069591007e-1f));
   p = vfma(p, f, vdupq_n_f32(LN2));
   p = vfma(p, f, vdupq_n_f32(1.0f));
   /* scale by 2^n: add n to the exponent field */
   int32x4_t e = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
   e = vshlq_n_s32(e, 23);
   return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

float32x4_t
neon_log24(float32x4_t x)
{
   /* x <= 0: -inf (GPU undefined-result convention); NaN propagates. */
   uint32x4_t bits = vreinterpretq_u32_f32(x);
   int32x4_t e = vsubq_s32(
      vreinterpretq_s32_u32(vshrq_n_u32(bits, 23)), vdupq_n_s32(127));
   /* m in [1,2) */
   uint32x4_t mb = vorrq_u32(vandq_u32(bits, vdupq_n_u32(0x007FFFFFu)),
                             vdupq_n_u32(0x3F800000u));
   float32x4_t m = vreinterpretq_f32_u32(mb);
   /* fold m into [sqrt(1/2), sqrt(2)) for a tight atanh series */
   uint32x4_t big = vcgtq_f32(m, vdupq_n_f32(1.41421356237f));
   m = vbslq_f32(big, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
   e = vbslq_s32(big, vaddq_s32(e, vdupq_n_s32(1)), e);
   /* log2(m) = (2/ln2) * atanh((m-1)/(m+1)) */
   float32x4_t u = vdivq_f32(vsubq_f32(m, vdupq_n_f32(1.0f)),
                             vaddq_f32(m, vdupq_n_f32(1.0f)));
   float32x4_t u2 = vmulq_f32(u, u);
   float32x4_t p = vdupq_n_f32(1.0f / 11.0f);
   p = vfma(p, u2, vdupq_n_f32(1.0f / 9.0f));
   p = vfma(p, u2, vdupq_n_f32(1.0f / 7.0f));
   p = vfma(p, u2, vdupq_n_f32(1.0f / 5.0f));
   p = vfma(p, u2, vdupq_n_f32(1.0f / 3.0f));
   p = vfma(vmulq_f32(u, u2), p, u);
   float32x4_t res = vfma(p, vdupq_n_f32(2.0f / LN2), vcvtq_f32_s32(e));
   /* x <= 0 -> -inf; keep NaN as NaN */
   uint32x4_t nonpos = vcleq_f32(x, vdupq_n_f32(0.0f));
   uint32x4_t is_nan = vcgtq_u32(bits, vdupq_n_u32(0x7F800000u));
   res = vbslq_f32(nonpos, vdupq_n_f32(-INFINITY), res);
   return vbslq_f32(is_nan, x, res);
}

float32x4_t
neon_atan24(float32x4_t y, float32x4_t x)
{
   /* atan(t) for |t|<=1 (cephes-style odd polynomial), quadrant fixup. */
   float32x4_t ax = vabsq_f32(x), ay = vabsq_f32(y);
   uint32x4_t swap = vcgtq_f32(ay, ax);
   float32x4_t hi = vbslq_f32(swap, ay, ax);
   float32x4_t lo = vbslq_f32(swap, ax, ay);
   float32x4_t t = vdivq_f32(lo, hi);
   float32x4_t t2 = vmulq_f32(t, t);
   float32x4_t p = vdupq_n_f32(8.05374449538e-2f);
   p = vfma(p, t2, vdupq_n_f32(-1.38776856032e-1f));
   p = vfma(p, t2, vdupq_n_f32(1.99777106478e-1f));
   p = vfma(p, t2, vdupq_n_f32(-3.33329491539e-1f));
   float32x4_t a = vfma(vmulq_f32(t, t2), p, t);
   a = vbslq_f32(swap, vsubq_f32(vdupq_n_f32(1.57079632679f), a), a);
   /* x < 0: pi - a */
   uint32x4_t xneg = vcltq_f32(x, vdupq_n_f32(0.0f));
   a = vbslq_f32(xneg, vsubq_f32(vdupq_n_f32(3.14159265359f), a), a);
   /* sign of y */
   uint32x4_t ysign = vandq_u32(vreinterpretq_u32_f32(y), vdupq_n_u32(0x80000000u));
   return vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(a), ysign));
}

/* atan2 takes two vector args (v0, v1); the emitter loads both before blr. */
typedef float32x4_t (*neon_fn1)(float32x4_t);
typedef float32x4_t (*neon_fn2)(float32x4_t, float32x4_t);

#ifdef SJIT_EMIT_TRACE
/* Diagnostic carry-phi trace: the harness defines this; the emitter calls it
 * once per carry per iteration (w0=tag, w1=iter, v0=value). */
extern void sjit_trace_hook(uint32_t tag, uint32_t iter, float32x4_t v);
#endif

#ifdef SJIT_MATH_LIBM
/* Diagnostic build: per-lane libm so the kernel uses the SAME transcendental
 * math as the scalar reference.  Isolates emitter correctness from polynomial
 * drift (chaotic raymarchers diverge wildly between libm and polynomial). */
static float32x4_t libm_sin4(float32x4_t x){ float r[4]; vst1q_f32(r,x);
   for(int i=0;i<4;i++) r[i]=sinf(r[i]); return vld1q_f32(r); }
static float32x4_t libm_cos4(float32x4_t x){ float r[4]; vst1q_f32(r,x);
   for(int i=0;i<4;i++) r[i]=cosf(r[i]); return vld1q_f32(r); }
static float32x4_t libm_exp24(float32x4_t x){ float r[4]; vst1q_f32(r,x);
   for(int i=0;i<4;i++) r[i]=exp2f(r[i]); return vld1q_f32(r); }
static float32x4_t libm_log24(float32x4_t x){ float r[4]; vst1q_f32(r,x);
   for(int i=0;i<4;i++) r[i]=log2f(r[i]); return vld1q_f32(r); }
static float32x4_t libm_atan24(float32x4_t y, float32x4_t x){
   float a[4],b[4]; vst1q_f32(a,y); vst1q_f32(b,x);
   for(int i=0;i<4;i++) a[i]=atan2f(a[i],b[i]); return vld1q_f32(a); }
#endif

void *
sjit_helper_addr(uint32_t helper)
{
   switch (helper) {
#ifdef SJIT_EMIT_TRACE
   case SJIT_HLP_TRACE: return (void *)(uintptr_t)sjit_trace_hook;
#endif
#ifdef SJIT_MATH_LIBM
   case SJIT_HLP_SIN:   return (void *)(uintptr_t)(neon_fn1)libm_sin4;
   case SJIT_HLP_COS:   return (void *)(uintptr_t)(neon_fn1)libm_cos4;
   case SJIT_HLP_EXP2:  return (void *)(uintptr_t)(neon_fn1)libm_exp24;
   case SJIT_HLP_LOG2:  return (void *)(uintptr_t)(neon_fn1)libm_log24;
   case SJIT_HLP_ATAN2: return (void *)(uintptr_t)(neon_fn2)libm_atan24;
#else
   case SJIT_HLP_SIN:   return (void *)(uintptr_t)(neon_fn1)neon_sin4;
   case SJIT_HLP_COS:   return (void *)(uintptr_t)(neon_fn1)neon_cos4;
   case SJIT_HLP_EXP2:  return (void *)(uintptr_t)(neon_fn1)neon_exp24;
   case SJIT_HLP_LOG2:  return (void *)(uintptr_t)(neon_fn1)neon_log24;
   case SJIT_HLP_ATAN2: return (void *)(uintptr_t)(neon_fn2)neon_atan24;
#endif
   default:             return NULL;
   }
}