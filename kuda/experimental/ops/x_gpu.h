/*
 * x_gpu.h - device primitives for the GPU bodies of the EXPERIMENTAL kernel
 * module ops_x (kuda/experimental/ops/x_*.cu).  Kernel code never contains
 * raw inline asm: everything that needs PTX is an inline function here.
 *
 * One header, three forms, chosen by the compiler that reads it:
 *
 *   nvcc (__NVCC__)        the real device form: inline PTX, CUDA intrinsics.
 *   clang -x cuda without the CUDA headers (abi_check.sh, cuda_stub/): the
 *                          same inline PTX; the CUDA names a GPU body may use
 *                          (__syncthreads, __shfl_*_sync, atomics, the _rn
 *                          float intrinsics, vector types) are defined here,
 *                          also as inline PTX, so the parameter check
 *                          compiles GPU bodies without a CUDA SDK.
 *   host C++ with KUDA_EMU the SIMT emulator (kuda/experimental/emu/): every
 *                          function has the same meaning, executed per thread
 *                          on fibers, with the checks listed in simt_emu.h.
 *
 * Never included under KUDA_SIM: the C twin of a kernel is a scalar
 * reference and has no GPU body.
 *
 * Interface (identical in all three forms):
 *
 *   Shared memory (static, at most 48 KB per CTA in total: B1 has no
 *   kuFuncSetAttribute, so the opt-in above 48 KB is unavailable):
 *     X_SHARED(T, name, n)    declare a shared array T name[n] (16-byte
 *                             aligned).  Inside a __device__/__global__
 *                             function body only.
 *     X_SHARED_DYN(T, name)   the dynamic shared array (launch sharedMem).
 *     X_SPTR(T)               the type of a pointer into shared memory
 *                             (T * on the device, a checked pointer in the
 *                             emulator).  &name[i] has this type.
 *     X_SCAST(U, p)           reinterpret a shared pointer as U (the access
 *                             width and alignment are then those of U).
 *     Read and write elements with name[i] / p[i] / *p.  In the emulator an
 *     element is a proxy: copy a vector element to a local before using .x.
 *
 *   Global memory (checked in the emulator: bounds, alignment of the width):
 *     x_ldg(p)                read-only load (ld.global.nc), any width
 *     x_ld(p)                 L2 load for data written by other CTAs of the
 *                             same launch (ld.global.cg with nvcc, also on a
 *                             const __restrict__ pointer; plain load in the
 *                             clang ABI build): coherent once the writer's
 *                             __threadfence + atomic is ordered before it
 *                             (no acquire); same check as x_ldg here
 *     x_st(p, v)              store
 *     x_policy_evict_first()  createpolicy L2::evict_first (64-bit policy)
 *     x_policy_evict_last()   createpolicy L2::evict_last
 *     x_ld_hint(p, pol)       load with an L2 cache hint (4, 8 or 16 bytes)
 *     x_prefetch_l2(p, bytes) cp.async.bulk.prefetch.L2 (bytes % 16 == 0)
 *
 *   Asynchronous copies (sm_80 cp.async, 4/8/16 bytes per thread):
 *     x_cp_async4/8/16(dst, src)   dst shared, src global, both aligned
 *     x_cp_async16_zfill(dst, src, n)  copies n (0..16) bytes, zero-fills
 *     x_cp_async_commit()          close the thread's current group
 *     x_cp_async_wait<N>()         wait until at most N groups are pending
 *     x_cp_async_wait_all()        commit and wait for everything
 *   The data is visible to the issuing thread after the wait; other threads
 *   need a __syncthreads after it.
 *
 *   Bulk copies with an mbarrier (sm_90+ cp.async.bulk, TMA-free form):
 *     X_SHARED(uint64_t, bar, 1);  the mbarrier object (8 bytes)
 *     x_mbar_init(bar, count)      count arrivals per phase; then
 *                                  __syncthreads before any other use
 *     x_mbar_arrive(bar)           one arrival; returns the state token
 *     x_mbar_arrive_expect_tx(bar, bytes)  arrival plus expected bytes
 *     x_mbar_expect_tx(bar, bytes) expected bytes without arriving
 *     x_bulk_g2s(dst, src, bytes, bar)  copy bytes (% 16 == 0, both ends
 *                                  16-byte aligned) global -> shared,
 *                                  completing bytes on bar
 *     x_mbar_try_wait_parity(bar, parity)  1 when the phase with that
 *                                  parity has completed
 *     x_mbar_wait_parity(bar, parity)  spin until it has
 *
 *   Tensor cores (mma.sync, row.col, s32 accumulate; one warp, all 32
 *   lanes; fragments as in the PTX ISA, see kuda/experimental/emu/mma_emu.h):
 *     x_mma_u4s4_16864(d, a, b, c)  m16n8k64, A u4, B s4
 *     x_mma_u8s8_16832(d, a, b, c)  m16n8k32, A u8, B s8
 *     x_mma_s8s8_16832(d, a, b, c)  m16n8k32, A s8, B s8
 *   (int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]).
 *   sm_120 has no native u4 MMA: nvcc emits a software routine for
 *   x_mma_u4s4_16864 (8 calls per Q4_K super-block in the stable kernels);
 *   the u8.s8 form is the native one.
 *
 *   Half precision (IEEE binary16 bits in an unsigned short):
 *     x_h2f(h)                     exact conversion to float
 *     x_f2h_rn(f)                  float to half, round to nearest even
 *
 *   Programmatic dependent launch (no-ops without PDL):
 *     x_griddep_wait()             griddepcontrol.wait
 *     x_griddep_launch()           griddepcontrol.launch_dependents
 *
 *   CUDA names usable in a GPU body in all three forms: __syncthreads,
 *   __syncwarp, __shfl_sync / _up / _down / _xor (int, unsigned, float),
 *   __ballot_sync, __any_sync, __all_sync, __activemask, atomicAdd / Sub /
 *   Max / Min / Exch / CAS / And / Or / Xor (int, unsigned, unsigned long
 *   long; atomicAdd and atomicExch also float), __threadfence,
 *   __threadfence_block, __fadd_rn __fsub_rn __fmul_rn __fmaf_rn __fdiv_rn
 *   __frcp_rn __fsqrt_rn, __float2int_rn __float2uint_rn __int2float_rn
 *   __uint2float_rn, __float_as_uint __uint_as_float __float_as_int
 *   __int_as_float, __byte_perm __popc __clz __brev __ffs, fmaxf fminf
 *   fabsf, the vector types (u)int2/3/4 float2/3/4 with make_*.
 *
 * Floating-point rule for GPU bodies: every float multiply, add and fused
 * multiply-add is written __fmul_rn / __fadd_rn (__fsub_rn) / __fmaf_rn, so
 * nvcc has no contraction freedom and the source fixes every rounding.
 */
#ifndef KUDA_X_GPU_H
#define KUDA_X_GPU_H

#ifdef KUDA_SIM
#error "x_gpu.h is for GPU bodies (#ifndef KUDA_SIM); the C twin is a scalar reference"
#endif

#if defined(KUDA_EMU)
/* ======================= emulator form ================================== */
#include "../emu/simt_emu.h"
#include "../emu/include/cuda_fp16.h"

#define X_SHARED(T, name, n) \
    static emu::shared_site emu_site_##name; \
    emu::sarray<T> name = emu_site_##name.template get<T>((long long)(n))
#define X_SHARED_DYN(T, name) \
    emu::sarray<T> name = emu::shared_dynamic<T>()
#define X_SPTR(T) emu::sptr<T>
#define X_SCAST(U, p) (emu::scast<U>(p))

template <class T> static inline T x_ldg(const T *p) { return emu::gload(p); }
template <class T> static inline T x_ld(const T *p) { return emu::gload(p); }
template <class T> static inline void x_st(T *p, T v) { emu::gstore(p, v); }
static inline uint64_t x_policy_evict_first(void) { return 0x1ull; }
static inline uint64_t x_policy_evict_last(void) { return 0x2ull; }
template <class T> static inline T x_ld_hint(const T *p, uint64_t pol)
{
    static_assert(sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16,
                  "x_ld_hint: 4, 8 or 16 bytes");
    (void)pol;
    return emu::gload(p);
}
static inline void x_prefetch_l2(const void *p, unsigned bytes)
{
    emu::prefetch_l2(p, bytes);
}

template <class T> static inline void x_cp_async4(emu::sptr<T> d, const void *s)
{
    emu::cp_async(d.raw(), s, 4, 4);
}
template <class T> static inline void x_cp_async8(emu::sptr<T> d, const void *s)
{
    emu::cp_async(d.raw(), s, 8, 8);
}
template <class T> static inline void x_cp_async16(emu::sptr<T> d, const void *s)
{
    emu::cp_async(d.raw(), s, 16, 16);
}
template <class T>
static inline void x_cp_async16_zfill(emu::sptr<T> d, const void *s, int n)
{
    emu::cp_async(d.raw(), s, 16, n);
}
static inline void x_cp_async_commit(void) { emu::cp_async_commit(); }
template <int N> static inline void x_cp_async_wait(void)
{
    static_assert(N >= 0 && N <= 7, "x_cp_async_wait<N>: N in 0..7");
    emu::cp_async_wait(N);
}
static inline void x_cp_async_wait_all(void)
{
    emu::cp_async_commit();
    emu::cp_async_wait(0);
}

static inline void x_mbar_init(emu::sptr<uint64_t> b, unsigned count)
{
    emu::mbar_init(b.raw(), count);
}
static inline uint64_t x_mbar_arrive(emu::sptr<uint64_t> b)
{
    return emu::mbar_arrive(b.raw(), 0, true);
}
static inline uint64_t x_mbar_arrive_expect_tx(emu::sptr<uint64_t> b, unsigned bytes)
{
    return emu::mbar_arrive(b.raw(), bytes, true);
}
static inline void x_mbar_expect_tx(emu::sptr<uint64_t> b, unsigned bytes)
{
    (void)emu::mbar_arrive(b.raw(), bytes, false);
}
template <class T>
static inline void x_bulk_g2s(emu::sptr<T> d, const void *s, unsigned bytes,
                              emu::sptr<uint64_t> b)
{
    emu::bulk_g2s(d.raw(), s, bytes, b.raw());
}
static inline int x_mbar_try_wait_parity(emu::sptr<uint64_t> b, unsigned parity)
{
    return emu::mbar_try_wait(b.raw(), parity);
}
static inline void x_mbar_wait_parity(emu::sptr<uint64_t> b, unsigned parity)
{
    while (!emu::mbar_try_wait(b.raw(), parity)) {
    }
}

static inline void x_mma_u4s4_16864(int d[4], const uint32_t a[4],
                                    const uint32_t b[2], const int c[4])
{
    emu::mma(emu::MMA_U4S4_16864, d, a, b, c);
}
static inline void x_mma_u8s8_16832(int d[4], const uint32_t a[4],
                                    const uint32_t b[2], const int c[4])
{
    emu::mma(emu::MMA_U8S8_16832, d, a, b, c);
}
static inline void x_mma_s8s8_16832(int d[4], const uint32_t a[4],
                                    const uint32_t b[2], const int c[4])
{
    emu::mma(emu::MMA_S8S8_16832, d, a, b, c);
}

static inline float x_h2f(unsigned short h) { return __half2float(__ushort_as_half(h)); }
static inline unsigned short x_f2h_rn(float f) { return __float2half(f).x; }

static inline void x_griddep_wait(void) { emu::preempt_point(); }
static inline void x_griddep_launch(void) { emu::preempt_point(); }

#else
/* ======================= device form ==================================== */
#include <stdint.h>

#if defined(__CUDA__) && !defined(__CUDACC__)
/* clang -x cuda -nocudainc (abi_check.sh): no CUDA headers.  Provide the CUDA
 * names a GPU body may use, as inline PTX. */
#define X_GPU_STUB 1
#define X_DEV static __device__ __inline__ __attribute__((always_inline))

#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
#ifndef __forceinline__
#define __forceinline__ __inline__ __attribute__((always_inline))
#endif

struct __attribute__((aligned(8))) int2 { int x, y; };
struct int3 { int x, y, z; };
struct __attribute__((aligned(16))) int4 { int x, y, z, w; };
struct __attribute__((aligned(8))) uint2 { unsigned x, y; };
struct uint3 { unsigned x, y, z; };
struct __attribute__((aligned(16))) uint4 { unsigned x, y, z, w; };
struct __attribute__((aligned(8))) float2 { float x, y; };
struct float3 { float x, y, z; };
struct __attribute__((aligned(16))) float4 { float x, y, z, w; };
X_DEV int2 make_int2(int x, int y) { int2 r = {x, y}; return r; }
X_DEV int4 make_int4(int x, int y, int z, int w) { int4 r = {x, y, z, w}; return r; }
X_DEV uint2 make_uint2(unsigned x, unsigned y) { uint2 r = {x, y}; return r; }
X_DEV uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w)
{
    uint4 r = {x, y, z, w};
    return r;
}
X_DEV float2 make_float2(float x, float y) { float2 r = {x, y}; return r; }
X_DEV float4 make_float4(float x, float y, float z, float w)
{
    float4 r = {x, y, z, w};
    return r;
}

#if !__has_builtin(__syncthreads)
X_DEV void __syncthreads(void) { asm volatile("bar.sync 0;" ::: "memory"); }
#endif
X_DEV void __syncwarp(unsigned m = 0xffffffffu)
{
    asm volatile("bar.warp.sync %0;" ::"r"(m) : "memory");
}
X_DEV void __threadfence(void) { asm volatile("fence.sc.gpu;" ::: "memory"); }
X_DEV void __threadfence_block(void) { asm volatile("fence.sc.cta;" ::: "memory"); }
X_DEV unsigned __activemask(void)
{
    unsigned r;
    asm volatile("activemask.b32 %0;" : "=r"(r));
    return r;
}

X_DEV unsigned __float_as_uint(float f) { return __builtin_bit_cast(unsigned, f); }
X_DEV float __uint_as_float(unsigned u) { return __builtin_bit_cast(float, u); }
X_DEV int __float_as_int(float f) { return __builtin_bit_cast(int, f); }
X_DEV float __int_as_float(int u) { return __builtin_bit_cast(float, u); }

#define X_SHFL_DEF(name, op, cfn)                                               \
    X_DEV unsigned name(unsigned m, unsigned v, int s, int w = 32)              \
    {                                                                           \
        unsigned r;                                                             \
        asm volatile("shfl.sync." op ".b32 %0, %1, %2, %3, %4;"                 \
                     : "=r"(r) : "r"(v), "r"(s), "r"(cfn(w)), "r"(m));          \
        return r;                                                               \
    }                                                                           \
    X_DEV int name(unsigned m, int v, int s, int w = 32)                        \
    {                                                                           \
        return (int)name(m, (unsigned)v, s, w);                                 \
    }                                                                           \
    X_DEV float name(unsigned m, float v, int s, int w = 32)                    \
    {                                                                           \
        return __uint_as_float(name(m, __float_as_uint(v), s, w));              \
    }
#define X_SHFL_C_HI(w) ((unsigned)((32 - (w)) << 8) | 0x1fu)
#define X_SHFL_C_LO(w) ((unsigned)((32 - (w)) << 8))
X_SHFL_DEF(__shfl_sync, "idx", X_SHFL_C_HI)
X_SHFL_DEF(__shfl_xor_sync, "bfly", X_SHFL_C_HI)
X_SHFL_DEF(__shfl_down_sync, "down", X_SHFL_C_HI)
X_SHFL_DEF(__shfl_up_sync, "up", X_SHFL_C_LO)
#undef X_SHFL_DEF

X_DEV unsigned __ballot_sync(unsigned m, int p)
{
    unsigned r;
    asm volatile("{ .reg .pred q; setp.ne.s32 q, %1, 0; vote.sync.ballot.b32 %0, q, %2; }"
                 : "=r"(r) : "r"(p), "r"(m));
    return r;
}
X_DEV int __any_sync(unsigned m, int p) { return __ballot_sync(m, p) != 0; }
X_DEV int __all_sync(unsigned m, int p)
{
    unsigned r;
    asm volatile("{ .reg .pred q, o; setp.ne.s32 q, %1, 0; vote.sync.all.pred o, q, %2; selp.u32 %0, 1, 0, o; }"
                 : "=r"(r) : "r"(p), "r"(m));
    return (int)r;
}

/* atomics on generic addresses (global or shared) */
#define X_ATOM2(name, T, ptx, reg)                                              \
    X_DEV T name(T *p, T v)                                                     \
    {                                                                           \
        T r;                                                                    \
        asm volatile("atom." ptx " %0, [%1], %2;"                               \
                     : "=" reg(r) : "l"(p), reg(v) : "memory");                 \
        return r;                                                               \
    }
X_ATOM2(atomicAdd, int, "add.s32", "r")
X_ATOM2(atomicAdd, unsigned, "add.u32", "r")
X_ATOM2(atomicAdd, unsigned long long, "add.u64", "l")
X_ATOM2(atomicAdd, float, "add.f32", "f")
X_ATOM2(atomicMax, int, "max.s32", "r")
X_ATOM2(atomicMax, unsigned, "max.u32", "r")
X_ATOM2(atomicMax, unsigned long long, "max.u64", "l")
X_ATOM2(atomicMin, int, "min.s32", "r")
X_ATOM2(atomicMin, unsigned, "min.u32", "r")
X_ATOM2(atomicMin, unsigned long long, "min.u64", "l")
X_ATOM2(atomicExch, int, "exch.b32", "r")
X_ATOM2(atomicExch, unsigned, "exch.b32", "r")
X_ATOM2(atomicExch, unsigned long long, "exch.b64", "l")
X_ATOM2(atomicExch, float, "exch.b32", "f")
X_ATOM2(atomicAnd, int, "and.b32", "r")
X_ATOM2(atomicAnd, unsigned, "and.b32", "r")
X_ATOM2(atomicAnd, unsigned long long, "and.b64", "l")
X_ATOM2(atomicOr, int, "or.b32", "r")
X_ATOM2(atomicOr, unsigned, "or.b32", "r")
X_ATOM2(atomicOr, unsigned long long, "or.b64", "l")
X_ATOM2(atomicXor, int, "xor.b32", "r")
X_ATOM2(atomicXor, unsigned, "xor.b32", "r")
X_ATOM2(atomicXor, unsigned long long, "xor.b64", "l")
#undef X_ATOM2
X_DEV int atomicSub(int *p, int v) { return atomicAdd(p, -v); }
X_DEV unsigned atomicSub(unsigned *p, unsigned v) { return atomicAdd(p, 0u - v); }
X_DEV int atomicCAS(int *p, int c, int v)
{
    int r;
    asm volatile("atom.cas.b32 %0, [%1], %2, %3;" : "=r"(r) : "l"(p), "r"(c), "r"(v) : "memory");
    return r;
}
X_DEV unsigned atomicCAS(unsigned *p, unsigned c, unsigned v)
{
    unsigned r;
    asm volatile("atom.cas.b32 %0, [%1], %2, %3;" : "=r"(r) : "l"(p), "r"(c), "r"(v) : "memory");
    return r;
}
X_DEV unsigned long long atomicCAS(unsigned long long *p, unsigned long long c,
                                   unsigned long long v)
{
    unsigned long long r;
    asm volatile("atom.cas.b64 %0, [%1], %2, %3;" : "=l"(r) : "l"(p), "l"(c), "l"(v) : "memory");
    return r;
}

#define X_F2(name, ptx)                                                         \
    X_DEV float name(float a, float b)                                          \
    {                                                                           \
        float r;                                                                \
        asm(ptx " %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));                     \
        return r;                                                               \
    }
X_F2(__fadd_rn, "add.rn.f32")
X_F2(__fsub_rn, "sub.rn.f32")
X_F2(__fmul_rn, "mul.rn.f32")
X_F2(__fdiv_rn, "div.rn.f32")
#undef X_F2
X_DEV float __fmaf_rn(float a, float b, float c)
{
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
X_DEV float __frcp_rn(float a)
{
    float r;
    asm("rcp.rn.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
X_DEV float __fsqrt_rn(float a)
{
    float r;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
X_DEV int __float2int_rn(float a)
{
    int r;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}
X_DEV unsigned __float2uint_rn(float a)
{
    unsigned r;
    asm("cvt.rni.u32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}
X_DEV float __int2float_rn(int a)
{
    float r;
    asm("cvt.rn.f32.s32 %0, %1;" : "=f"(r) : "r"(a));
    return r;
}
X_DEV float __uint2float_rn(unsigned a)
{
    float r;
    asm("cvt.rn.f32.u32 %0, %1;" : "=f"(r) : "r"(a));
    return r;
}
X_DEV unsigned __byte_perm(unsigned a, unsigned b, unsigned s)
{
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
X_DEV int __popc(unsigned a) { return __builtin_popcount(a); }
X_DEV int __clz(int a) { return a ? __builtin_clz((unsigned)a) : 32; }
X_DEV unsigned __brev(unsigned a)
{
    unsigned r;
    asm("brev.b32 %0, %1;" : "=r"(r) : "r"(a));
    return r;
}
X_DEV int __ffs(int a) { return __builtin_ffs(a); }
#undef X_DEV
#endif /* clang without CUDA headers */

#define X_SHARED(T, name, n) __shared__ __align__(16) T name[n]
#define X_SHARED_DYN(T, name) extern __shared__ __align__(16) T name[]
#define X_SPTR(T) T *
#define X_SCAST(U, p) (reinterpret_cast<U *>(p))

#define X_DEVI static __device__ __forceinline__

/* 32-bit shared-window address of a generic pointer into shared memory */
X_DEVI unsigned x_smem_addr(const void *p)
{
#if defined(__NVCC__)
    return (unsigned)__cvta_generic_to_shared(p);
#else
    unsigned r;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
        : "=r"(r) : "l"(p));
    return r;
#endif
}

template <class T> X_DEVI T x_ldg(const T *p)
{
#if defined(__NVCC__)
    return __ldg(p);
#else
    return *p;
#endif
}
/* ld.global.cg: cached in L2 only and never turned into a non-coherent
 * (ld.global.nc) load, even through a const __restrict__ pointer.  It is
 * coherent with what other CTAs wrote only once that write is ordered
 * before the load (their __threadfence and the ticket atomic, as in the
 * ticket merge); it is not an acquire. */
template <class T> X_DEVI T x_ld(const T *p)
{
#if defined(__NVCC__)
    return __ldcg(p);
#else
    return *p;
#endif
}
template <class T> X_DEVI void x_st(T *p, T v) { *p = v; }

X_DEVI uint64_t x_policy_evict_first(void)
{
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
X_DEVI uint64_t x_policy_evict_last(void)
{
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
template <class T> X_DEVI T x_ld_hint(const T *p, uint64_t pol)
{
    static_assert(sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16,
                  "x_ld_hint: 4, 8 or 16 bytes");
    union {
        T t;
        unsigned u[4];
    } r;
    if (sizeof(T) == 4)
        asm volatile("ld.global.L2::cache_hint.b32 %0, [%1], %2;"
                     : "=r"(r.u[0]) : "l"(p), "l"(pol));
    else if (sizeof(T) == 8)
        asm volatile("ld.global.L2::cache_hint.v2.b32 {%0,%1}, [%2], %3;"
                     : "=r"(r.u[0]), "=r"(r.u[1]) : "l"(p), "l"(pol));
    else
        asm volatile("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(r.u[0]), "=r"(r.u[1]), "=r"(r.u[2]), "=r"(r.u[3])
                     : "l"(p), "l"(pol));
    return r.t;
}
X_DEVI void x_prefetch_l2(const void *p, unsigned bytes)
{
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

template <class T> X_DEVI void x_cp_async4(T *d, const void *s)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(x_smem_addr(d)), "l"(s) : "memory");
}
template <class T> X_DEVI void x_cp_async8(T *d, const void *s)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(x_smem_addr(d)), "l"(s) : "memory");
}
template <class T> X_DEVI void x_cp_async16(T *d, const void *s)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(x_smem_addr(d)), "l"(s) : "memory");
}
template <class T> X_DEVI void x_cp_async16_zfill(T *d, const void *s, int n)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 ::"r"(x_smem_addr(d)), "l"(s), "r"(n) : "memory");
}
X_DEVI void x_cp_async_commit(void) { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> X_DEVI void x_cp_async_wait(void)
{
    static_assert(N >= 0 && N <= 7, "x_cp_async_wait<N>: N in 0..7");
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
X_DEVI void x_cp_async_wait_all(void) { asm volatile("cp.async.wait_all;" ::: "memory"); }

X_DEVI void x_mbar_init(uint64_t *b, unsigned count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(x_smem_addr(b)), "r"(count) : "memory");
}
X_DEVI uint64_t x_mbar_arrive(uint64_t *b)
{
    uint64_t s;
    asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(s) : "r"(x_smem_addr(b)) : "memory");
    return s;
}
X_DEVI uint64_t x_mbar_arrive_expect_tx(uint64_t *b, unsigned bytes)
{
    uint64_t s;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;"
                 : "=l"(s) : "r"(x_smem_addr(b)), "r"(bytes) : "memory");
    return s;
}
X_DEVI void x_mbar_expect_tx(uint64_t *b, unsigned bytes)
{
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;"
                 ::"r"(x_smem_addr(b)), "r"(bytes) : "memory");
}
template <class T>
X_DEVI void x_bulk_g2s(T *d, const void *s, unsigned bytes, uint64_t *b)
{
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(x_smem_addr(d)), "l"(s), "r"(bytes), "r"(x_smem_addr(b)) : "memory");
}
X_DEVI int x_mbar_try_wait_parity(uint64_t *b, unsigned parity)
{
    unsigned ok;
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(x_smem_addr(b)), "r"(parity) : "memory");
    return (int)ok;
}
X_DEVI void x_mbar_wait_parity(uint64_t *b, unsigned parity)
{
    while (!x_mbar_try_wait_parity(b, parity)) {
    }
}

X_DEVI void x_mma_u4s4_16864(int d[4], const uint32_t a[4], const uint32_t b[2],
                             const int c[4])
{
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
X_DEVI void x_mma_u8s8_16832(int d[4], const uint32_t a[4], const uint32_t b[2],
                             const int c[4])
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
X_DEVI void x_mma_s8s8_16832(int d[4], const uint32_t a[4], const uint32_t b[2],
                             const int c[4])
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

X_DEVI float x_h2f(unsigned short h)
{
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
X_DEVI unsigned short x_f2h_rn(float f)
{
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

X_DEVI void x_griddep_wait(void) { asm volatile("griddepcontrol.wait;" ::: "memory"); }
X_DEVI void x_griddep_launch(void) { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

#undef X_DEVI
#endif /* device form */

#endif /* KUDA_X_GPU_H */
