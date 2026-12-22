/*
 * probe_sm120.cu - instruction probes for llm/scripts/host/sass_audit_sm120.sh.
 *
 * Each probe is compiled on its own (nvcc -arch=sm_120 -cubin -DPROBE_<NAME>)
 * so one unsupported instruction cannot hide the answer for another.  The
 * audit records whether ptxas accepts the probe and which SASS instructions
 * it produces.  Nothing here is ever launched; no GPU is needed.
 *
 *   PROBE_BASE    a plain kernel (control: the toolkit targets sm_120 at all)
 *   PROBE_BULK    cp.async.bulk global->shared completing on an mbarrier
 *                 (expected SASS: UBLKCP, SYNCS.*)
 *   PROBE_PDL     griddepcontrol.wait / griddepcontrol.launch_dependents
 *                 (expected SASS: ACQBULK, PREEXIT)
 *   PROBE_EVICT   createpolicy.fractional.L2::evict_first + ld.global with
 *                 L2::cache_hint (the policy becomes part of the load's
 *                 descriptor; there is no separate opcode to look for)
 *   PROBE_L2PF    cp.async.bulk.prefetch.L2 (expected SASS: UBLKPF)
 *   PROBE_MMA_U4  mma.sync m16n8k64 s32.u4.s4.s32: native when the SASS has
 *                 an IMMA with U4 operands, emulated when it CALLs a routine
 *   PROBE_MMA_U8  mma.sync m16n8k32 s32.u8.s8.s32 (expected IMMA.16832.U8.S8)
 */

#if defined(PROBE_BASE)
extern "C" __global__ void probe_base(float *p)
{
    p[threadIdx.x] = 1.0f;
}
#endif

#if defined(PROBE_BULK)
extern "C" __global__ void probe_bulk(const void *src, float *out)
{
    __shared__ __align__(128) unsigned char ring[4096];
    __shared__ __align__(8) unsigned long long bar;
    unsigned bar_s = (unsigned)__cvta_generic_to_shared(&bar);
    unsigned ring_s = (unsigned)__cvta_generic_to_shared(ring);
    if (threadIdx.x == 0)
        asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar_s), "r"(1));
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                     ::"r"(bar_s), "r"(2304));
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                     " [%0], [%1], %2, [%3];"
                     ::"r"(ring_s), "l"(src), "r"(2304), "r"(bar_s)
                     : "memory");
    }
    int ok = 0;
    while (!ok)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2;"
                     " selp.b32 %0, 1, 0, p; }"
                     : "=r"(ok)
                     : "r"(bar_s), "r"(0)
                     : "memory");
    out[threadIdx.x] = (float)ring[threadIdx.x];
}
#endif

#if defined(PROBE_PDL)
extern "C" __global__ void probe_pdl(const float *a, float *b)
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
    b[blockIdx.x] = a[blockIdx.x];
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#endif

#if defined(PROBE_EVICT)
extern "C" __global__ void probe_evict(const unsigned long long *a,
                                       unsigned long long *b)
{
    unsigned long long pol, v;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;"
                 : "=l"(v)
                 : "l"(a + threadIdx.x), "l"(pol));
    b[threadIdx.x] = v;
}
#endif

#if defined(PROBE_L2PF)
extern "C" __global__ void probe_l2pf(const void *a)
{
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"(4096)
                 : "memory");
}
#endif

#if defined(PROBE_MMA_U4)
extern "C" __global__ void probe_mma_u4(const unsigned *a, const unsigned *b, int *c)
{
    const unsigned *pa = a + threadIdx.x * 4, *pb = b + threadIdx.x * 2;
    int d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32"
                 " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]),
                   "r"(pb[0]), "r"(pb[1]), "r"(0), "r"(0), "r"(0), "r"(0));
    int *pc = c + threadIdx.x * 4;
    pc[0] = d0;
    pc[1] = d1;
    pc[2] = d2;
    pc[3] = d3;
}
#endif

#if defined(PROBE_MMA_U8)
extern "C" __global__ void probe_mma_u8(const unsigned *a, const unsigned *b, int *c)
{
    const unsigned *pa = a + threadIdx.x * 4, *pb = b + threadIdx.x * 2;
    int d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32"
                 " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]),
                   "r"(pb[0]), "r"(pb[1]), "r"(0), "r"(0), "r"(0), "r"(0));
    int *pc = c + threadIdx.x * 4;
    pc[0] = d0;
    pc[1] = d1;
    pc[2] = d2;
    pc[3] = d3;
}
#endif
