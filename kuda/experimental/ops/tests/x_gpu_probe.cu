/*
 * x_gpu_probe.cu - one small kernel per primitive of ../x_gpu.h, compiled
 * by x_gpu_check.sh with nvcc for sm_120 (and with clang -x cuda against
 * tests/cuda_stub/ for the header-only form).  Each "sass:" line names a
 * kernel and an extended regular expression that its disassembly
 * (cuobjdump -sass) must match; "nosass:" lines must NOT match.
 * Not part of ops_x (no x_ prefix, not in the manifest).
 *
 * sass: p_mma_u8s8 IMMA\.16832\.U8\.S8
 * sass: p_mma_s8s8 IMMA\.16832\.S8\.S8
 * sass: p_mma_u4s4 IMMA\.16864\.U4\.S4|CALL\.REL
 * sass: p_cp_async4 LDGSTS\.E[ .]
 * sass: p_cp_async8 LDGSTS\.E\.64
 * sass: p_cp_async16 LDGSTS\.E\.BYPASS\.128
 * sass: p_cp_async16_zfill LDGSTS\.E\.BYPASS\.(LTC128B\.)?128\.ZFILL
 * sass: p_cp_async16 LDGDEPBAR
 * sass: p_cp_async16 DEPBAR\.LE SB0, 0x1
 * sass: p_cp_async_all DEPBAR\.LE SB0, 0x0
 * sass: p_bulk SYNCS\.EXCH\.64
 * sass: p_bulk SYNCS\.ARRIVE\.TRANS64
 * sass: p_bulk UBLKCP\.S\.G
 * sass: p_bulk SYNCS\.PHASECHK\.TRANS64\.TRYWAIT
 * sass: p_mbar_expect SYNCS\.ARRIVE\.TRANS64
 * sass: p_prefetch UBLKPF\.L2
 * sass: p_pdl ACQBULK
 * sass: p_pdl PREEXIT
 * sass: p_hint LDG\.E\.128
 * sass: p_hint LDG\.E\.64
 * sass: p_shfl SHFL\.BFLY
 * sass: p_shfl SHFL\.IDX
 * sass: p_shfl SHFL\.DOWN
 * sass: p_shfl SHFL\.UP
 * sass: p_shfl VOTE\.ANY
 * sass: p_atomic_s ATOMS\.
 * sass: p_atomic_g ATOMG\.E\.ADD\.STRONG\.GPU|ATOMG\.E\.ADD
 * sass: p_atomic_g64 ATOMG\.E\.MAX\.64
 * sass: p_atomic_f ATOMG\.E\.ADD\.F32
 * sass: p_rn FMUL
 * sass: p_rn FADD
 * sass: p_rn FFMA
 * sass: p_nofuse FMUL
 * sass: p_nofuse FADD
 * nosass: p_nofuse FFMA
 * sass: p_sync BAR\.SYNC
 * sass: p_fence MEMBAR
 * sass: p_half F2FP\.F16\.F32
 * sass: p_half HADD2\.F32|F2F\.F32\.F16
 */
#include "../x_gpu.h"

#ifdef __cplusplus
extern "C" {
#endif

__global__ void p_mma_u8s8(const uint32_t *in, int *out)
{
    uint32_t a[4] = {in[0], in[1], in[2], in[3]}, b[2] = {in[4], in[5]};
    int c[4] = {0, 0, 0, 0}, d[4];
    x_mma_u8s8_16832(d, a, b, c);
    for (int i = 0; i < 4; i++) out[threadIdx.x * 4 + i] = d[i];
}

__global__ void p_mma_s8s8(const uint32_t *in, int *out)
{
    uint32_t a[4] = {in[0], in[1], in[2], in[3]}, b[2] = {in[4], in[5]};
    int c[4] = {1, 2, 3, 4}, d[4];
    x_mma_s8s8_16832(d, a, b, c);
    for (int i = 0; i < 4; i++) out[threadIdx.x * 4 + i] = d[i];
}

__global__ void p_mma_u4s4(const uint32_t *in, int *out)
{
    uint32_t a[4] = {in[0], in[1], in[2], in[3]}, b[2] = {in[4], in[5]};
    int c[4] = {0, 0, 0, 0}, d[4];
    x_mma_u4s4_16864(d, a, b, c);
    for (int i = 0; i < 4; i++) out[threadIdx.x * 4 + i] = d[i];
}

__global__ void p_cp_async4(const float *src, float *out)
{
    X_SHARED(float, s, 256);
    x_cp_async4(&s[threadIdx.x], src + threadIdx.x);
    x_cp_async_commit();
    x_cp_async_wait<0>();
    __syncthreads();
    out[threadIdx.x] = s[255 - threadIdx.x];
}

__global__ void p_cp_async8(const float2 *src, float2 *out)
{
    X_SHARED(float2, s, 256);
    x_cp_async8(&s[threadIdx.x], src + threadIdx.x);
    x_cp_async_commit();
    x_cp_async_wait<0>();
    __syncthreads();
    out[threadIdx.x] = s[255 - threadIdx.x];
}

__global__ void p_cp_async16(const uint4 *src, uint4 *out)
{
    X_SHARED(uint4, s, 512);
    x_cp_async16(&s[threadIdx.x], src + threadIdx.x);
    x_cp_async_commit();
    x_cp_async16(&s[256 + threadIdx.x], src + 256 + threadIdx.x);
    x_cp_async_commit();
    x_cp_async_wait<1>();
    __syncthreads();
    out[threadIdx.x] = s[255 - threadIdx.x];
    x_cp_async_wait<0>();
    __syncthreads();
    out[256 + threadIdx.x] = s[511 - threadIdx.x];
}

__global__ void p_cp_async16_zfill(const uint4 *src, uint4 *out, int n)
{
    X_SHARED(uint4, s, 256);
    x_cp_async16_zfill(&s[threadIdx.x], src + threadIdx.x, n);
    x_cp_async_wait_all();
    __syncthreads();
    out[threadIdx.x] = s[255 - threadIdx.x];
}

__global__ void p_cp_async_all(const uint4 *src, uint4 *out)
{
    X_SHARED(uint4, s, 256);
    x_cp_async16(&s[threadIdx.x], src + threadIdx.x);
    x_cp_async_wait_all();
    __syncthreads();
    out[threadIdx.x] = s[255 - threadIdx.x];
}

__global__ void p_bulk(const uint4 *src, uint4 *out)
{
    X_SHARED(uint4, s, 256);
    X_SHARED(uint64_t, bar, 1);
    if (threadIdx.x == 0)
        x_mbar_init(&bar[0], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        x_mbar_arrive_expect_tx(&bar[0], 4096);
        x_bulk_g2s(&s[0], src, 4096, &bar[0]);
    }
    x_mbar_wait_parity(&bar[0], 0);
    out[threadIdx.x] = s[255 - threadIdx.x];
}

__global__ void p_mbar_expect(const uint4 *src, uint4 *out)
{
    X_SHARED(uint4, s, 256);
    X_SHARED(uint64_t, bar, 1);
    if (threadIdx.x == 0)
        x_mbar_init(&bar[0], 32);
    __syncthreads();
    if (threadIdx.x == 0) {
        x_mbar_expect_tx(&bar[0], 4096);
        x_bulk_g2s(&s[0], src, 4096, &bar[0]);
    }
    if (threadIdx.x < 32)
        x_mbar_arrive(&bar[0]);
    x_mbar_wait_parity(&bar[0], 0);
    out[threadIdx.x] = s[255 - threadIdx.x];
}

__global__ void p_prefetch(const uint4 *src)
{
    x_prefetch_l2(src + blockIdx.x * 256, 4096);
}

__global__ void p_pdl(const float *a, float *b)
{
    x_griddep_wait();
    b[blockIdx.x] = x_ldg(a + blockIdx.x);
    x_griddep_launch();
}

__global__ void p_hint(const uint4 *a, const uint2 *c, uint4 *b, uint2 *d)
{
    uint64_t pol = x_policy_evict_first();
    b[threadIdx.x] = x_ld_hint(a + threadIdx.x, pol);
    d[threadIdx.x] = x_ld_hint(c + threadIdx.x, x_policy_evict_last());
}

__global__ void p_shfl(const float *a, float *b, unsigned *c)
{
    float v = a[threadIdx.x];
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = __fadd_rn(v, __shfl_sync(0xffffffffu, v, 3));
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_up_sync(0xffffffffu, v, 4));
    b[threadIdx.x] = v;
    c[threadIdx.x] = __ballot_sync(0xffffffffu, v > 0.0f);
}

__global__ void p_atomic_s(const int *a, int *b)
{
    X_SHARED(int, cnt, 32);
    if (threadIdx.x < 32)
        cnt[threadIdx.x] = 0;
    __syncthreads();
    atomicAdd(&cnt[a[threadIdx.x] & 31], 1);
    __syncthreads();
    if (threadIdx.x < 32)
        b[threadIdx.x] = cnt[threadIdx.x];
}

__global__ void p_atomic_g(unsigned *ctr, unsigned *out)
{
    out[blockIdx.x * blockDim.x + threadIdx.x] = atomicAdd(ctr, 1u);
}

__global__ void p_atomic_g64(unsigned long long *slot, const unsigned long long *v,
                             unsigned long long *out)
{
    out[threadIdx.x] = atomicMax(slot, v[threadIdx.x]);
}

__global__ void p_atomic_f(float *acc, const float *v, float *out)
{
    out[threadIdx.x] = atomicAdd(acc, v[threadIdx.x]);
}

__global__ void p_rn(const float *a, float *b)
{
    float x = a[threadIdx.x], y = a[threadIdx.x + 256], z = a[threadIdx.x + 512];
    b[threadIdx.x] = __fmaf_rn(x, y, z);
    b[threadIdx.x + 256] = __fmul_rn(x, y);
    b[threadIdx.x + 512] = __fadd_rn(x, z);
}

/* a*b + c written with the _rn intrinsics must not become one FFMA */
__global__ void p_nofuse(const float *a, float *b)
{
    float x = a[threadIdx.x], y = a[threadIdx.x + 256], z = a[threadIdx.x + 512];
    b[threadIdx.x] = __fadd_rn(__fmul_rn(x, y), z);
}

__global__ void p_sync(const float *a, float *b)
{
    X_SHARED(float, s, 256);
    s[threadIdx.x] = a[threadIdx.x];
    __syncthreads();
    b[threadIdx.x] = s[255 - threadIdx.x];
}

__global__ void p_fence(unsigned *flag, float *data)
{
    data[blockIdx.x] = 1.0f;
    __threadfence();
    atomicAdd(flag, 1u);
}

__global__ void p_half(const unsigned short *h, const float *f, float *o, unsigned short *oh)
{
    o[threadIdx.x] = x_h2f(h[threadIdx.x]);
    oh[threadIdx.x] = x_f2h_rn(f[threadIdx.x]);
}

#ifdef __cplusplus
}
#endif
