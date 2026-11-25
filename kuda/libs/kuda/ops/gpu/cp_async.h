/*
 * cp_async.h - sm_87 cp.async helpers shared by the GPU-only perf kernels
 * (tiled_gemm / wmma_gemm).  16B copies, commit-group / wait-group pipeline.
 */
#ifndef KUDA_OPS_CP_ASYNC_H
#define KUDA_OPS_CP_ASYNC_H

#include <stdint.h>

__device__ __forceinline__ void wm_cp_async16(void *dst, const void *src)
{
    uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}

__device__ __forceinline__ void wm_cp_commit(void)
{
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void wm_cp_wait1(void)
{
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void wm_cp_wait0(void)
{
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}


/* sm80+ mbarrier helpers for async multi-stage pipelines (non-rendezvous
 * arrive/wait, unlike bar.sync).  phase toggles 0/1 each completion. */
__device__ __forceinline__ void wm_mbar_init(uint64_t *bar, uint32_t count)
{
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory");
}

__device__ __forceinline__ void wm_mbar_arrive(uint64_t *bar)
{
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(a) : "memory");
}

/* arrive when this thread's prior cp.async complete */
__device__ __forceinline__ void wm_mbar_cp_arrive(uint64_t *bar)
{
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile("cp.async.mbarrier.arrive.shared.b64 [%0];" :: "r"(a) : "memory");
}

__device__ __forceinline__ void wm_mbar_wait(uint64_t *bar, uint32_t phase)
{
    uint32_t a = (uint32_t)__cvta_generic_to_shared(bar);
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "MBWAIT:\n\t"
        "mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n\t"
        "@!p bra MBWAIT;\n\t}" :: "r"(a), "r"(phase) : "memory");
}

#endif