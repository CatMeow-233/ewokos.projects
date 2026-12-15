/*
 * test_rv_custom.cu - Standalone user CUDA kernels (NOT in ops_all.cu) to
 * verify end-to-end CUDA -> RV64GCV+Zvfh compilation, SPMD/RVV codegen, and
 * full CUDA frontend language coverage.
 *
 * Covers:
 *   1. custom_axpby_silu        : M0 barrier-free fused elementwise + inline RVV expf
 *   2. custom_block_dot         : M3 SPMD __shared__ + __shfl_down_sync (RVV vfredusum)
 *   3. custom_hist_u32          : M0 RV64A atomicAdd(uint32)
 *   4. custom_fp16_scale        : M0 FP16 (__half2float / __float2half -> Zfh/Zvfh)
 *   5. custom_dyn_smem_rev      : kernel-scope extern __shared__ float[] + __syncthreads
 *   6. custom_file_dyn_smem     : file-scope extern __shared__ int[] + warpSize
 *   7. custom_tiled_transpose_2d: 2D __shared__ tile[16][17] + 2D blocks (16,16)
 *   8. custom_tiled_gemm_2d     : 2D __shared__ tiled GEMM + uniform barrier k-loop
 *   9. custom_warp_vote         : __ballot_sync, __any_sync, __all_sync, __activemask, __shfl_up_sync
 *  10. custom_atomics_all       : atomicAdd(i32/u32/u64/f32/f64), Sub, Exch, Min, Max, And, Or, Xor, CAS
 *  11. custom_bits_and_half2    : __float_as_int/uint, __brev, __ffs, __popc/ll, __clz/ll, half2 ops
 */
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" {

extern __shared__ int g_dyn_i32[];

__global__ void custom_axpby_silu(const float *x, const float *y, float *out,
                                  float a, float b, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a * x[i] + b * y[i];
    out[i] = v / (1.0f + expf(-v));
}

__global__ void custom_block_dot(const float *a, const float *b,
                                 float *partial, int n)
{
    __shared__ float s_warp[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int i = gid; i < n; i += stride)
        acc += a[i] * b[i];

    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);

    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0)
        s_warp[wid] = acc;
    __syncthreads();

    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        float v = (lane < nw) ? s_warp[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0)
            partial[blockIdx.x] = v;
    }
}

__global__ void custom_hist_u32(const int *idx, unsigned int *hist,
                                int n, int bins)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int b = idx[i];
    if (b >= 0 && b < bins)
        atomicAdd(&hist[b], 1u);
}

__global__ void custom_fp16_scale(const __half *in, __half *out,
                                  float s, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __half2float(in[i]) * s + 0.25f;
    out[i] = __float2half(v);
}

__global__ void custom_dyn_smem_rev(const float *in, float *out, int n)
{
    extern __shared__ float dyn_buf[];
    int tid = threadIdx.x;
    int base = blockIdx.x * blockDim.x;
    int len = n - base;
    if (len > (int)blockDim.x) len = (int)blockDim.x;
    if (tid < len)
        dyn_buf[tid] = in[base + tid];
    __syncthreads();
    if (tid < len)
        out[base + tid] = dyn_buf[len - 1 - tid] + (float)warpSize;
}

__global__ void custom_file_dyn_smem(const int *in, int *out, int n)
{
    int tid = threadIdx.x;
    int base = blockIdx.x * blockDim.x;
    int len = n - base;
    if (len > (int)blockDim.x) len = (int)blockDim.x;
    if (tid < len)
        g_dyn_i32[tid] = in[base + tid] * 3 + warpSize;
    __syncthreads();
    if (tid < len)
        out[base + tid] = g_dyn_i32[(tid + 1) % len];
}

__global__ void custom_tiled_transpose_2d(const float *in, float *out,
                                          int rows, int cols)
{
    __shared__ float tile[16][17];
    int x = blockIdx.x * 16 + threadIdx.x;
    int y = blockIdx.y * 16 + threadIdx.y;
    if (x < cols && y < rows)
        tile[threadIdx.y][threadIdx.x] = in[y * cols + x];
    __syncthreads();
    int ox = blockIdx.y * 16 + threadIdx.x;
    int oy = blockIdx.x * 16 + threadIdx.y;
    if (ox < rows && oy < cols)
        out[oy * rows + ox] = tile[threadIdx.x][threadIdx.y];
}

__global__ void custom_tiled_gemm_2d(const float *A, const float *B, float *C,
                                     int M, int N, int K)
{
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < K; t += 16) {
        int ac = t + threadIdx.x;
        int br = t + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ac < K) ? A[row * K + ac] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (br < K && col < N) ? B[br * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < 16; k++)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N)
        C[row * N + col] = acc;
}

__global__ void custom_warp_vote(const int *in, uint32_t *out_ballot,
                                 int *out_any, int *out_all,
                                 uint32_t *out_amask, int *out_shfl_up, int n)
{
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int val = (gid < n) ? in[gid] : 0;
    int pred = (val > 0) ? 1 : 0;
    uint32_t am = __activemask();
    uint32_t b  = __ballot_sync(0xffffffffu, pred);
    int a1      = __any_sync(0xffffffffu, pred);
    int a2      = __all_sync(0xffffffffu, pred);
    int up      = __shfl_up_sync(0xffffffffu, val, 1);
    if (gid < n) {
        out_ballot[gid]  = b;
        out_any[gid]     = a1;
        out_all[gid]     = a2;
        out_amask[gid]   = am;
        out_shfl_up[gid] = up;
    }
}

__global__ void custom_atomics_all(const int *vals, int *out_i32,
                                   uint32_t *out_u32, uint64_t *out_u64,
                                   float *out_f32, double *out_f64, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int v = vals[i];
    uint32_t u = (uint32_t)(i + 1);
    /* out_i32: [0]=add, [1]=sub, [2]=min, [3]=max, [4]=cas_sum */
    atomicAdd(&out_i32[0], v);
    atomicSub(&out_i32[1], v);
    atomicMin(&out_i32[2], v);
    atomicMax(&out_i32[3], v);
    /* CAS loop adding v to out_i32[4] */
    int old = out_i32[4];
    for (;;) {
        int prev = atomicCAS(&out_i32[4], old, old + v);
        if (prev == old) break;
        old = prev;
    }
    /* out_u32: [0]=add, [1]=min, [2]=max, [3]=and, [4]=or, [5]=xor, [6]=exch_marker */
    atomicAdd(&out_u32[0], u);
    atomicMin(&out_u32[1], u);
    atomicMax(&out_u32[2], u);
    atomicAnd(&out_u32[3], ~(1u << (i & 15)));
    atomicOr(&out_u32[4], (1u << (i & 31)));
    atomicXor(&out_u32[5], u);
    if (i == n - 1) atomicExch(&out_u32[6], 0xCAFEBABEu);
    /* out_u64: [0]=add, [1]=cas_add */
    atomicAdd(&out_u64[0], (uint64_t)u);
    uint64_t old64 = out_u64[1];
    for (;;) {
        uint64_t prev64 = atomicCAS(&out_u64[1], old64, old64 + (uint64_t)u);
        if (prev64 == old64) break;
        old64 = prev64;
    }
    /* out_f32: [0]=add, [1]=exch */
    atomicAdd(&out_f32[0], (float)v * 0.25f);
    if (i == 0) atomicExch(&out_f32[1], 42.5f);
    /* out_f64: [0]=add */
    atomicAdd(&out_f64[0], (double)v * 0.125);
}

__global__ void custom_bits_and_half2(const float *fa, const float *fb,
                                      const uint32_t *u_in, const uint64_t *ull_in,
                                      float *out_h2_res, uint32_t *out_bits, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    /* half2 arithmetic: hfma2(a, b, hadd2(a, hneg2(b))) */
    __half2 ha = __float22half2_rn(make_float2(fa[2 * i], fa[2 * i + 1]));
    __half2 hb = __halves2half2(__float2half_rn(fb[2 * i]), __float2half_rn(fb[2 * i + 1]));
    __half2 diff = __hsub2(ha, hb);
    __half2 prod = __hmul2(ha, hb);
    __half2 res  = __hfma2(ha, hb, __hadd2(diff, __hneg2(prod)));
    /* Also exercise __low2float, __high2float, __half22float2, scalar __hadd */
    float2 rf = __half22float2(res);
    __half hsum = __hadd(__low2half(ha), __high2half(hb));
    out_h2_res[2 * i]     = __low2float(res) + __half2float(hsum);
    out_h2_res[2 * i + 1] = __high2float(res) + rf.y * 0.5f;

    /* bitcasts & bit-ops */
    uint32_t u = u_in[i];
    uint64_t ull = ull_in[i];
    int fi = __float_as_int(fa[2 * i]);
    float fback = __int_as_float(fi);
    uint32_t fu = __float_as_uint(fback);
    float fback2 = __uint_as_float(fu);
    uint32_t br = __brev(u);
    int ff = __ffs((int)u);
    int pc = __popc(u) + __popcll(ull);
    int cz = __clz(u) + __clzll(ull);
    out_bits[4 * i + 0] = br;
    out_bits[4 * i + 1] = (uint32_t)(ff * 1000 + pc * 100 + cz);
    out_bits[4 * i + 2] = __float_as_uint(fback2);
    out_bits[4 * i + 3] = (uint32_t)warpSize;
}

/* 12. Arbitrary user-named warp-synchronous online softmax dot kernel using
 *     __shfl_xor_sync inside a warp loop + __syncthreads() cross-warp merge.
 *     Proves SPMD warp packetization works without matching any kernel name. */
__global__ void custom_warp_online_attn(const float *q, const float *K,
                                        const float *V, float *out,
                                        int heads, int hd, int plen, float scale)
{
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16 * 64];
    int h = blockIdx.x;
    if (h >= heads || hd > 64 || (hd & 1) != 0) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int nw = blockDim.x >> 5;
    int d0 = lane * 2;
    int act = d0 < hd;
    float q0 = act ? q[h * hd + d0] : 0.0f;
    float q1 = act ? q[h * hd + d0 + 1] : 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    float m = -1e30f, l = 0.0f;
    for (int p = wid; p < plen; p += nw) {
        const float *kp = K + ((size_t)p * heads + h) * hd;
        const float *vp = V + ((size_t)p * heads + h) * hd;
        float k0 = act ? kp[d0] : 0.0f;
        float k1 = act ? kp[d0 + 1] : 0.0f;
        float v0 = act ? vp[d0] : 0.0f;
        float v1 = act ? vp[d0 + 1] : 0.0f;
        float s = k0 * q0 + k1 * q1;
        for (int o = 16; o > 0; o >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, o);
        float sg = s * scale;
        float diff = sg - m;
        float t = expf(-fabsf(diff));
        float r = diff > 0.0f ? t : 1.0f;
        float e = diff > 0.0f ? 1.0f : t;
        l = l * r + e;
        a0 = a0 * r + e * v0;
        a1 = a1 * r + e * v1;
        m = fmaxf(m, sg);
    }
    if (lane == 0) {
        sm_m[wid] = m;
        sm_l[wid] = l;
    }
    if (act) {
        sm_a[wid * 64 + d0]     = a0;
        sm_a[wid * 64 + d0 + 1] = a1;
    }
    __syncthreads();
    if (tid < hd) {
        float M = sm_m[0];
        for (int w = 1; w < nw; w++) M = fmaxf(M, sm_m[w]);
        float acc = 0.0f, L = 0.0f;
        for (int w = 0; w < nw; w++) {
            float r = expf(sm_m[w] - M);
            acc += r * sm_a[w * 64 + tid];
            L += r * sm_l[w];
        }
        out[h * hd + tid] = acc / L;
    }
}

/* 13. Arbitrary user-named grid-stride quantized dot kernel calling an inline
 *     helper with fixed-size vector accumulator array. Proves generic
 *     unroll-and-jam + vector accumulator promotion works without name match. */
__device__ static inline float my_user_i8_dot(const int8_t *row, const float *scales,
                                              const float *x, int nb)
{
    float vsum[32];
    for (int l = 0; l < 32; l++) vsum[l] = 0.0f;
    for (int b = 0; b < nb; b++) {
        float d = scales[b];
        const int8_t *qs = row + (size_t)b * 32;
        const float *xb = x + (size_t)b * 32;
        for (int l = 0; l < 32; l++)
            vsum[l] += (d * (float)qs[l]) * xb[l];
    }
    float acc = 0.0f;
    for (int l = 0; l < 32; l++) acc += vsum[l];
    return acc;
}

__global__ void custom_strided_qdot(const int8_t *W, const float *S,
                                    const float *x, float *y, int N, int K)
{
    int nb = K >> 5;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = my_user_i8_dot(W + (size_t)i * (size_t)nb * 32,
                              S + (size_t)i * (size_t)nb, x, nb);
}

/* 14. Unseen inline 4-bit quantized GEMV: NO __device__ helper, plain scalar
 *     float acc, separate W & S pointers, no qk_h2f, direct x[b*32 + l].
 *     Compiler must structurally detect q in [-8,7] and lower to IME2 i4. */
__global__ void custom_inline_i4_gemv(const uint8_t *W, const float *S,
                                      const float *x, float *y, int N, int K)
{
    int nb = K >> 5;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x) {
        const uint8_t *row = W + (size_t)i * (size_t)nb * 16;
        const float *sc = S + (size_t)i * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            float d = sc[b];
            const uint8_t *qs = row + (size_t)b * 16;
            for (int l = 0; l < 16; l++) {
                uint8_t q = qs[l];
                acc += d * (float)((int)(q & 0xFu) - 8) * x[b * 32 + l];
                acc += d * (float)((int)(q >> 4)   - 8) * x[b * 32 + l + 16];
            }
        }
        y[i] = acc;
    }
}

/* 15. Unseen inline 5-bit quantized GEMV: q in [-16, 15], 16 weights/block,
 *     NO __device__ helper, plain scalar float acc, separate W & S pointers,
 *     commuted multiply order x[...] * (d * q).
 *     Compiler must structurally detect q in [-16,15] -> [-128,127] (IME2 i8). */
__global__ void custom_inline_i5_gemv(const uint8_t *W, const float *S,
                                      const float *x, float *y, int N, int K)
{
    int nb = K >> 4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x) {
        const uint8_t *row = W + (size_t)i * (size_t)nb * 16;
        const float *sc = S + (size_t)i * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            float d = sc[b];
            const uint8_t *qs = row + (size_t)b * 16;
            for (int l = 0; l < 16; l++) {
                uint8_t q = qs[l];
                acc += x[b * 16 + l] * (d * (float)((int)(q & 0x1Fu) - 16));
            }
        }
        y[i] = acc;
    }
}

/* 16. In-place buffer mutator (non-const float *S -> RVK_ARG_WRITABLE) for
 *     testing kernel-to-kernel tile-cache write coherence. */
__global__ void custom_scale_inplace(float *S, float factor, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        S[i] *= factor;
}

/* 17. Unseen AWQ/GPTQ-style affine unsigned 4-bit GEMV with runtime zero-point Z:
 *     3 separate pointer keys (W, S, Z), inline __global__, scalar acc,
 *     factored scale * ((float)q - zp) * x -> must auto-hit affine IME2 i4 (640B tile)! */
__global__ void custom_affine_awq_u4_gemv(const uint8_t *W, const float *S,
                                          const float *Z, const float *x,
                                          float *y, int N, int K)
{
    int nb = K >> 5;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x) {
        const uint8_t *row = W + (size_t)i * (size_t)nb * 16;
        const float *sc = S + (size_t)i * (size_t)nb;
        const float *zp = Z + (size_t)i * (size_t)nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            float d = sc[b];
            float z = zp[b];
            const uint8_t *qs = row + (size_t)b * 16;
            for (int l = 0; l < 16; l++) {
                uint8_t q = qs[l];
                acc += d * ((float)(q & 0xFu) - z) * x[b * 32 + l];
                acc += d * ((float)(q >> 4)   - z) * x[b * 32 + l + 16];
            }
        }
        y[i] = acc;
    }
}

/* 18. Generalized single-block argmin with 5 params, input offset, and out[out_idx]:
 *     must auto-hit generalized try_emit_block_argmax_red (RVK_FLAG_SPLIT_RED)! */
__global__ void custom_argmin_offset(const float *x, int off, int n,
                                     int *out, int out_idx)
{
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int tid = threadIdx.x;
    const float *xp = x + off;
    float bv = 1e38f;
    int bi = 0x7fffffff;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = xp[i];
        if (v < bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) {
        if (tid < s) {
            float v = sv[tid + s];
            int idx = si[tid + s];
            if (v < sv[tid] || (v == sv[tid] && idx < si[tid])) {
                sv[tid] = v;
                si[tid] = idx;
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        out[out_idx] = si[0];
}

/* 19. Generalized 1D->2D GEMM with helper decl + col-before-row order:
 *     must auto-hit generalized try_emit_m0_rowchunk! */
__global__ void custom_col_first_gemm(const float *A, const float *B,
                                      float *C, int M, int N, int K)
{
    int total = M * N;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int col = idx % N;
    int row = idx / N;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

/* 20. Generalized warp-per-row FP32 dot with local offset x pointer + lane-0 bias init:
 *     must auto-hit generalized try_emit_warp_row_dot! */
__global__ void custom_warp_dot_bias(const float *W, const float *x,
                                     const float *bias, float *y,
                                     int N, int K, int xoff)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    const float *xp = x + xoff;
    for (int i = warp; i < N; i += nw) {
        const float *w = W + (size_t)i * K;
        float acc = (lane == 0) ? bias[i] : 0.0f;
        for (int k = lane; k < K; k += 32)
            acc += w[k] * xp[k];
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0)
            y[i] = acc;
    }
}

/* 21. Direct-indexed warp-per-row dot: NO local row pointer w, o /= 2, 0 == lane */
__global__ void custom_direct_warp_dot(const float *W, const float *x,
                                       float *y, int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid / 32;
    int lane = tid % 32;
    int nw = (gridDim.x * blockDim.x) / 32;
    for (int i = warp; i < N; i += nw) {
        float acc = 0.0f;
        for (int k = lane; k < K; k += 32)
            acc += W[i * K + k] * x[k];
        for (int o = 16; o > 0; o /= 2)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (0 == lane)
            y[i] = acc;
    }
}

/* 22. Positive-guarded GEMM: if (idx < M*N) { ... } + acc = acc + ... -> m0_rowchunk */
__global__ void custom_guarded_gemm(const float *A, const float *B,
                                    float *C, int M, int N, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        int col = idx % N;
        int row = idx / N;
        float acc = 0.0f;
        for (int k = 0; k < K; k++)
            acc = acc + A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

/* 23. Direct 1-stmt argmax using threadIdx.x directly + s /= 2 + 0 == threadIdx.x */
__global__ void custom_direct_argmax_1stmt(const float *x, int n, int *out)
{
    __shared__ float sv[1024];
    __shared__ int si[1024];
    float bv = -1e38f;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (x[i] > bv) { bv = x[i]; bi = i; }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            if (sv[threadIdx.x + s] > sv[threadIdx.x]) {
                sv[threadIdx.x] = sv[threadIdx.x + s];
                si[threadIdx.x] = si[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (0 == threadIdx.x)
        *out = si[0];
}

/* ---- Soundness & Generalization Audit Regression Kernels (S1-S10) ---- */

/* 24. S1: argmax with a side-effecting preceding loop (must NOT drop preceding loop!) */
__global__ void custom_argmax_pre_negate(const float *x, float *y, int n, int *out)
{
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int tid = threadIdx.x;
    float bv = -1e38f;
    int bi = 0x7fffffff;
    for (int i = tid; i < n; i += blockDim.x)
        y[i] = -x[i];
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) {
        float v = y[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        *out = si[0];
}

/* 25. S2: argmax scanning exact sub-range [base, n) without a preceding float4 loop */
__global__ void custom_argmax_slice_base(const float *x, int base, int n, int *out)
{
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int tid = threadIdx.x;
    float bv = -1e38f;
    int bi = 0x7fffffff;
    for (int i = base + tid; i < n; i += blockDim.x) {
        float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        *out = si[0];
}

/* 26. S3: argmax with non-trivial RHS expression referencing both sv[0] and si[0] */
__global__ void custom_argmax_rhs_expr(const float *x, int n, int add_off, int *out)
{
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int tid = threadIdx.x;
    float bv = -1e38f;
    int bi = 0x7fffffff;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        *out = (sv[0] > 0.0f) ? (si[0] + add_off) : -1;
}

/* 27. S4: warp dot whose float4 branch has DIFFERENT math (2x scale) — must reject warp_row_dot! */
__global__ void custom_warp_dot_non_equiv_f4(const float *W, const float *x, float *y, int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int vec = (K & 3) == 0 && (((uintptr_t)W | (uintptr_t)x) & 15) == 0;
    for (int i = warp; i < N; i += nw) {
        const float *w = W + (size_t)i * K;
        float acc = 0.0f;
        if (vec) {
            const float4 *w4 = (const float4 *)w;
            const float4 *x4 = (const float4 *)x;
            for (int j = lane; j < K >> 2; j += 32) {
                float4 a = w4[j], b = x4[j];
                acc += 2.0f * (a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
            }
        } else {
            for (int k = lane; k < K; k += 32)
                acc += w[k] * x[k];
        }
        for (int o = 16; o; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0)
            y[i] = acc;
    }
}

/* 28. S5 + Generalization: warp dot with 0==lane ternary init AND post-shfl scaling */
__global__ void custom_warp_dot_post_scale(const float *W, const float *x, const float *bias,
                                           float *y, int N, int K, float scale)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    for (int i = warp; i < N; i += nw) {
        float acc = (0 == lane) ? bias[i] : 0.0f;
        for (int k = lane; k < K; k += 32)
            acc += W[(size_t)i * K + k] * x[k];
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        acc = acc * scale;
        if (0 == lane)
            y[i] = acc;
    }
}

/* 29. S6: float4 block-stride loop reduced by block_max (NOT block_sum!) — must reject f4_linear_stride! */
__device__ __forceinline__ float custom_block_max_helper(float v, float *red)
{
    __syncthreads();
    for (int o = 16; o; o >>= 1) {
        float w = __shfl_down_sync(0xffffffffu, v, o);
        v = fmaxf(v, w);
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0)
        red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        v = (lane < nw) ? red[lane] : -1e38f;
        for (int o = 16; o; o >>= 1) {
            float w = __shfl_down_sync(0xffffffffu, v, o);
            v = fmaxf(v, w);
        }
        if (lane == 0)
            red[0] = v;
    }
    __syncthreads();
    return red[0];
}

__global__ void custom_f4_block_max(const float *x, float *out, int cols)
{
    __shared__ float red[32];
    int tid = threadIdx.x;
    float ss = 0.0f;
    const float4 *x4 = (const float4 *)x;
    for (int j = tid; j < cols >> 2; j += blockDim.x) {
        float4 v = x4[j];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float mx = custom_block_max_helper(ss, red);
    if (tid == 0)
        *out = mx;
}

/* 30. S7: float4 grid-stride loop calling expf() inside make_float4 — must compile & match! */
__global__ void custom_f4_exp_store(const float *x, float *y, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    const float4 *x4 = (const float4 *)x;
    float4 *y4 = (float4 *)y;
    for (int j = tid; j < n >> 2; j += stride) {
        float4 v = x4[j];
        y4[j] = make_float4(expf(v.x), expf(v.y), expf(v.z), expf(v.w));
    }
}

/* 31. S8: OP_BOR range soundness — (([1,8] | [1,8]) + [0,7]) has true max 15+7=22 (>15),
 *     old buggy `h1 | h2` gave 8+7=15 and truncated high bits in UJ_IME2_I4! */
__global__ void custom_bor_range_qgemv(const uint8_t *A, const uint8_t *B, const uint8_t *C,
                                       const float *scales, const float *x, float *y, int N, int K)
{
    int nb = K >> 5;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < N;
         row += gridDim.x * blockDim.x) {
        const uint8_t *ra = A + (size_t)row * K;
        const uint8_t *rb = B + (size_t)row * K;
        const uint8_t *rc = C + (size_t)row * K;
        const float *rs = scales + (size_t)row * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            float d = rs[b];
            const float *xb = x + b * 32;
            const uint8_t *ba = ra + b * 32;
            const uint8_t *bb = rb + b * 32;
            const uint8_t *bc = rc + b * 32;
            for (int l = 0; l < 32; l++) {
                int x1 = (int)(ba[l] & 7u) + 1; /* [1, 8] */
                int x2 = (int)(bb[l] & 7u) + 1; /* [1, 8] -> x1|x2 in [1, 15], NOT [0, 8]! */
                int q  = (x1 | x2) + (int)(bc[l] & 7u); /* [1, 22] -> MUST use I8, not I4! */
                acc += d * (float)q * xb[l];
            }
        }
        y[row] = acc;
    }
}

/* 32. S9: Inline i4 quantized GEMV with extra scalar `global_scale` parameter —
 *     must hash scalar params into IME2 tile cache tag so changing global_scale invalidates! */
__global__ void custom_inline_i4_scaled_gemv(const uint8_t *W, const float *x, float *y,
                                             int N, int K, float global_scale)
{
    int nb = K >> 5;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < N;
         row += gridDim.x * blockDim.x) {
        const uint8_t *rw = W + (size_t)row * (size_t)nb * 18;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rw + (size_t)b * 18;
            uint16_t bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = __half2float(__ushort_as_half(bits)) * global_scale;
            const uint8_t *qs = blk + 2;
            const float *xb = x + (size_t)b * 32;
            for (int l = 0; l < 16; l++) {
                int q0 = (int)(qs[l] & 0xFu) - 8;
                int q1 = (int)(qs[l] >> 4) - 8;
                acc += d * (float)q0 * xb[l];
                acc += d * (float)q1 * xb[l + 16];
            }
        }
        y[row] = acc;
    }
}

/* 33. S10: 1D GEMM-like kernel writing into B (which is read in the k-loop!) —
 *     must reject m0_rowchunk loop interchange! */
__global__ void custom_gemm_inplace_b(const float *A, float *B, int M, int N, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int row = idx / N;
    int col = idx % N;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += A[row * K + k] * B[k * N + col];
    B[row * N + col] = acc;
}

/* 34. S10b: Forward local pointer alias in pre_u (`float *bp = B + off;`) while k-loop reads B
 *     directly and tail writes `bp[row*N+col] = acc;` — must reject m0_rowchunk! */
__global__ void custom_gemm_alias_local_ptr(const float *A, float *B, int M, int N, int K, int off)
{
    float *bp = B + off;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int row = idx / N;
    int col = idx % N;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += A[row * K + k] * B[k * N + col];
    bp[row * N + col] = acc;
}

/* 35. S5b: Forward local pointer alias in warp_row_dot (`float *xp = x + off;` in pre_u,
 *     dot reads x[k], lane==0 writes xp[i] = acc) — must reject warp_row_dot! */
__global__ void custom_warp_dot_alias_local_ptr(const float *W, float *x, int N, int K, int off)
{
    float *xp = x + off;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    int wid = blockIdx.x * nwarps + warp;
    int total_warps = gridDim.x * nwarps;
    for (int i = wid; i < N; i += total_warps) {
        const float *row = W + (size_t)i * K;
        float acc = 0.0f;
        for (int k = lane; k < K; k += 32)
            acc += row[k] * x[k];
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0)
            xp[i] = acc;
    }
}

/* 36. S5c: post_shfl mutating a pre_u uniform scalar (`s += 1.0f;`) across rows —
 *     must reject warp_row_dot! */
__global__ void custom_warp_dot_post_mut_pre_u(const float *W, const float *x, float *y,
                                               int N, int K, float scale)
{
    float s = scale;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    int wid = blockIdx.x * nwarps + warp;
    int total_warps = gridDim.x * nwarps;
    for (int i = wid; i < N; i += total_warps) {
        const float *row = W + (size_t)i * K;
        float acc = 0.0f;
        for (int k = lane; k < K; k += 32)
            acc += row[k] * x[k];
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        s += 1.0f;
        acc *= s;
        if (lane == 0)
            y[i] = acc;
    }
}

/* 37. IEEE-754 fmaxf/fminf NaN handling + powf negative/zero base + strict-fp32 math */
__global__ void custom_fp_semantics(const float *a, const float *b, float *out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y = b[i];
    out[8 * i + 0] = fmaxf(x, y);
    out[8 * i + 1] = fminf(x, y);
    out[8 * i + 2] = powf(x, y);
    out[8 * i + 3] = expf(y);
    out[8 * i + 4] = logf(fabsf(y) + 1.0f);
    out[8 * i + 5] = sinf(y);
    out[8 * i + 6] = cosf(y);
    out[8 * i + 7] = tanhf(y);
}

/* 38. Empty-input argmax preserving exact bv_init (-1e38f, NOT -Inf) when out_rhs reads sv[0] */
__global__ void custom_argmax_empty_sv(const float *x, int *out, int n)
{
    __shared__ float sv[256];
    __shared__ int   si[256];
    int tid = threadIdx.x;
    float bv = -1e38f;
    int   bi = 0x7fffffff;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out = (sv[0] == -1e38f) ? 12345 : si[0];
}

/* 39. Canonicalization stress test: 1-thread-per-row (if (row >= N) return;) +
 *     factored block sum (float bsum = 0; ... acc += d * bsum;) +
 *     fmaf() + local float temps + 4-bit sign-extension shift ((int)(v << 28) >> 28).
 *     Must canonicalize cleanly to Layer-2 RVV & Layer-3 IME2 I4! */
__global__ void custom_q4_one_thr_row_bsum_fma(const uint8_t *W, const float *S,
                                               const float *x, float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *qs = W + ((size_t)row * (size_t)nb + (size_t)b) * 16;
        const float *xb = x + (size_t)b * 32;
        float d = S[(size_t)row * (size_t)nb + (size_t)b];
        float bsum = 0.0f;
        for (int l = 0; l < 16; l++) {
            uint8_t byte = qs[l];
            int q0 = ((int)((uint32_t)(byte & 0xFu) << 28)) >> 28;
            int q1 = ((int)((uint32_t)(byte >> 4) << 28)) >> 28;
            float f0 = (float)q0;
            float f1 = (float)q1;
            float x0 = xb[l];
            float x1 = xb[l + 16];
            bsum = fmaf(f0, x0, bsum);
            bsum = fmaf(f1, x1, bsum);
        }
        acc = fmaf(d, bsum, acc);
    }
    y[row] = acc;
}

/* 40. Warp-per-row quantized GEMV: 1 warp (32 lanes) per row, block loop strided by lane,
 *     warp butterfly __shfl_down_sync reduction, lane==0 store.
 *     Must canonicalize to IME2 I4 in default mode and exact FP32 under --strict-fp32! */
__global__ void custom_q4_warp_per_row(const uint8_t *W, const float *S,
                                       const float *x, float *y, int N, int K)
{
    int wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= N) return;
    int nb = K >> 5;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t *qs = W + ((size_t)wid * (size_t)nb + (size_t)b) * 16;
        const float *xb = x + (size_t)b * 32;
        float d = S[(size_t)wid * (size_t)nb + (size_t)b];
        for (int l = 0; l < 16; l++) {
            uint8_t byte = qs[l];
            int q0 = (int)(byte & 0xFu) - 8;
            int q1 = (int)(byte >> 4) - 8;
            acc += (d * (float)q0) * xb[l] + (d * (float)q1) * xb[l + 16];
        }
    }
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[wid] = acc;
}

/* 41. Warp-stride INT8 GEMV + factored bsum + fused bias & activation epilogue.
 *     Tests warp-stride normalization + Epilogue Decoupling + runtime bias==y alias safety! */
__global__ void custom_q8_warp_stride_epilogue(const int8_t *W, const float *S,
                                               const float *x, const float *bias,
                                               float *y, int N, int K, float alpha)
{
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nw = blockDim.x >> 5;
    int wid = blockIdx.x * nw + warp;
    int total_warps = gridDim.x * nw;
    int nb = K >> 5;
    for (int row = wid; row < N; row += total_warps) {
        float acc = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const int8_t *qs = W + ((size_t)row * (size_t)nb + (size_t)b) * 32;
            const float *xb = x + (size_t)b * 32;
            float d = S[(size_t)row * (size_t)nb + (size_t)b];
            float bsum = 0.0f;
            for (int l = 0; l < 32; l++)
                bsum += (float)qs[l] * xb[l];
            acc += d * bsum;
        }
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0)
            y[row] = (acc * alpha + bias[row]) > 0.0f ? (acc * alpha + bias[row]) : 0.0f;
    }
}

/* 42. CUDA __dp4a intrinsic coverage (signed x signed, unsigned x unsigned, mixed, char4) */
__global__ void custom_dp4a_basic(const int *a, const int *b,
                                  const unsigned int *ua, const unsigned int *ub,
                                  int *out_s, unsigned int *out_u, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int ss = __dp4a(a[i], b[i], 7);
    int su = __dp4a(a[i], ub[i], -3);
    int us = __dp4a(ua[i], b[i], 5);
    unsigned int uu = __dp4a(ua[i], ub[i], 11u);
    out_s[3 * i + 0] = ss;
    out_s[3 * i + 1] = su;
    out_s[3 * i + 2] = us;
    out_u[i] = uu;
}

/* 43. llama.cpp-style explicit __dp4a quantized GEMV (1-thread-per-row + Sx + bias epilogue):
 *     lowers directly to SpacemiT IME2 kfe_spacemit_ime2_i8_q8x with ZERO activation quant loss! */
__global__ void custom_dp4a_q8_gemv(const int *W, const float *Sw,
                                    const int *X, const float *Sx,
                                    const float *bias, float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int *wp = W + ((size_t)row * (size_t)nb + (size_t)b) * 8;
        const int *xp = X + (size_t)b * 8;
        int isum = 0;
        for (int l = 0; l < 8; l++)
            isum = __dp4a(wp[l], xp[l], isum);
        acc += Sw[(size_t)row * (size_t)nb + (size_t)b] * Sx[b] * (float)isum;
    }
    y[row] = acc + bias[row];
}

/* 44. Hand-written scalar int8_t x int8_t block-dot GEMV (NO __dp4a):
 *     must automatically lower to kfe_spacemit_ime2_i8_q8x on K3! */
__global__ void custom_i8_scalar_block_gemv(const int8_t *W, const float *Sw,
                                            const int8_t *X, const float *Sx,
                                            float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int8_t *qs = W + ((size_t)row * (size_t)nb + (size_t)b) * 32;
        const int8_t *xs = X + (size_t)b * 32;
        int isum = 0;
        for (int l = 0; l < 32; l++)
            isum += (int)qs[l] * (int)xs[l];
        acc += Sw[(size_t)row * (size_t)nb + (size_t)b] * Sx[b] * (float)isum;
    }
    y[row] = acc;
}

/* 45. Manually unrolled 4x __dp4a per 16-elem block (NO inner for loop, interleaved local decls):
 *     must automatically lower to kfe_spacemit_ime2_i8_q8x on K3! */
__global__ void custom_dp4a_unrolled_gemv(const int *W, const float *Sw,
                                          const int *X, const float *Sx,
                                          float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 4;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int *wp = W + ((size_t)row * (size_t)nb + (size_t)b) * 4;
        const int *xp = X + (size_t)b * 4;
        int isum = 0;
        int w0 = wp[0]; isum = __dp4a(w0, xp[0], isum);
        int w1 = wp[1]; isum = __dp4a(w1, xp[1], isum);
        int w2 = wp[2]; isum = __dp4a(w2, xp[2], isum);
        int w3 = wp[3]; isum = __dp4a(w3, xp[3], isum);
        acc += Sw[(size_t)row * (size_t)nb + (size_t)b] * Sx[b] * (float)isum;
    }
    y[row] = acc;
}

/* 46. Single flat loop scalar int8_t x int8_t GEMV + per-tensor scale & bias epilogue:
 *     hits kfe_spacemit_ime2_i8_q8x when K % 16 == 0, safely falls back to scalar otherwise! */
__global__ void custom_i8_flat_loop_gemv(const int8_t *W, const int8_t *X,
                                         const float *bias, float *y,
                                         int N, int K, float scale)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int isum = 0;
    for (int k = 0; k < K; k++)
        isum += (int)W[(size_t)row * (size_t)K + (size_t)k] * (int)X[k];
    y[row] = (float)isum * scale + bias[row];
}

/* 47. Single flat warp-per-row __dp4a GEMV (for (k = lane; k < K4; k += 32)):
 *     canonicalizes warp-per-row + flat __dp4a -> kfe_spacemit_ime2_i8_q8x_i32_strip! */
__global__ void custom_dp4a_flat_warp_gemv(const int *W, const int *X,
                                           float *y, int N, int K4, float scale)
{
    int wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= N) return;
    const int *wp = W + (size_t)wid * (size_t)K4;
    int isum = 0;
    for (int k = lane; k < K4; k += 32)
        isum = __dp4a(wp[k], X[k], isum);
    for (int o = 16; o > 0; o /= 2)
        isum += __shfl_down_sync(0xffffffffu, isum, o);
    if (lane == 0) y[wid] = (float)isum * scale;
}

/* 48. P0-1 regression: warp_mode with unit-stride loop `for (b = 0; b < nb; b++)` + warp sum.
 *     Original CUDA semantics = 32 * row_dot (each lane sums all blocks); MUST NOT collapse to 1x! */
__global__ void custom_p0_1_warp_unit_loop(const int8_t *W, const float *S,
                                           const float *x, float *y, int N, int K)
{
    int wid  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= N) return;
    int nb = K >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int8_t *qs = W + ((size_t)wid * (size_t)nb + (size_t)b) * 32;
        const float *xb = x + (size_t)b * 32;
        float d = S[(size_t)wid * (size_t)nb + (size_t)b];
        for (int l = 0; l < 32; l++)
            acc += d * (float)qs[l] * xb[l];
    }
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[wid] = acc;
}

/* 49. P0-2 regression: mixed inner writes to BOTH bsum (scaled by d) AND acc (unscaled).
 *     MUST NOT pollute direct `acc` term with `bsum_scale_e`! */
__global__ void custom_p0_2_mixed_bsum_acc(const int8_t *W, const float *S,
                                           const float *x, float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int8_t *qs = W + ((size_t)row * (size_t)nb + (size_t)b) * 32;
        const float *xb = x + (size_t)b * 32;
        float d = S[(size_t)row * (size_t)nb + (size_t)b];
        float bsum = 0.0f;
        for (int l = 0; l < 16; l++) {
            bsum += (float)qs[l] * xb[l];
            acc  += (float)qs[l + 16] * xb[l + 16];
        }
        acc += d * bsum;
    }
    y[row] = acc;
}

/* 50. P0-3 regression: 64-bit `(int64_t)(v << 28) >> 28` is 36-bit signed (NOT 4-bit!).
 *     MUST NOT be misclassified as [-8, 7] or truncated to int8 in IME2! */
__global__ void custom_p0_3_i64_shift_range(const int *W, const float *x,
                                            float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 4;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int *wp = W + ((size_t)row * (size_t)nb + (size_t)b) * 16;
        const float *xb = x + (size_t)b * 16;
        for (int l = 0; l < 16; l++) {
            int64_t q64 = ((int64_t)wp[l] << 28) >> 28;
            acc += (float)q64 * xb[l];
        }
    }
    y[row] = acc;
}

/* 51. P0-4 regression: manually unrolled 4x __dp4a reusing ONE local `int w` variable
 *     plus scale declared AFTER the __dp4a calls. Must lower cleanly to IME2 i8_q8x! */
__global__ void custom_p0_4_unrolled_reuse_w(const int *W, const float *Sw,
                                             const int *X, const float *Sx,
                                             float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 4;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int *wp = W + ((size_t)row * (size_t)nb + (size_t)b) * 4;
        const int *xp = X + (size_t)b * 4;
        int isum = 0;
        int w = 0;
        w = wp[0]; isum = __dp4a(w, xp[0], isum);
        w = wp[1]; isum = __dp4a(w, xp[1], isum);
        w = wp[2]; isum = __dp4a(w, xp[2], isum);
        w = wp[3]; isum = __dp4a(w, xp[3], isum);
        float dw = Sw[(size_t)row * (size_t)nb + (size_t)b];
        float sx = Sx[b];
        acc += (dw * sx) * (float)isum;
    }
    y[row] = acc;
}

/* 52. P0-5 regression: __dp4a block-dot with block-local `float sx = Sx[b];` and `float ds = dw * sx;`.
 *     Must expand local float temps cleanly (zero undeclared us_s<sx>) and hit IME2 i8_q8x! */
__global__ void custom_p0_5_dp4a_local_sx(const int *W, const float *Sw,
                                          const int *X, const float *Sx,
                                          float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int *wp = W + ((size_t)row * (size_t)nb + (size_t)b) * 8;
        const int *xp = X + (size_t)b * 8;
        float sx = Sx[b];
        float dw = Sw[(size_t)row * (size_t)nb + (size_t)b];
        float ds = dw * sx;
        int isum = 0;
        for (int l = 0; l < 8; l++)
            isum = __dp4a(wp[l], xp[l], isum);
        acc += ds * (float)isum;
    }
    y[row] = acc;
}

/* 53. P0-6a regression: post-guard uniform decl `int nb = K / g;` with N == 0, g == 0
 *     must NOT execute before `if (_lim <= 0) return;` (no div-by-zero!). */
__global__ void custom_p0_6a_n0_postguard(const int8_t *W, const float *S,
                                          const float *x, float *y, int N, int K, int g)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K / g;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int8_t *qs = W + ((size_t)row * (size_t)nb + (size_t)b) * 32;
        const float *xb = x + (size_t)b * 32;
        float d = S[(size_t)row * (size_t)nb + (size_t)b];
        for (int l = 0; l < 32; l++)
            acc += d * (float)qs[l] * xb[l];
    }
    y[row] = acc;
}

/* 54. P0-6b regression: mutated `int off = 0; ... off += 32;` inside main_for must NOT be
 *     shared across rows (must stay private per-row so row 1..N-1 aren't corrupted!). */
__global__ void custom_p0_6b_mut_shared(const int8_t *W, const float *S,
                                        const float *x, float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 5;
    int off = 0;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int8_t *qs = W + ((size_t)row * (size_t)nb + (size_t)b) * 32;
        float d = S[(size_t)row * (size_t)nb + (size_t)b];
        for (int l = 0; l < 32; l++)
            acc += d * (float)qs[l] * x[off + l];
        off += 32;
    }
    y[row] = acc;
}

/* 55. P1-2 + P1-3 regression:
 *     (a) Exact >2^24 int32 flat dot: `y[row] = (float)(isum - base)` verifies pure-int32 IME2
 *         preserves LSB when |isum| > 2^24 (33,032,193 -> exact, float roundtrip would be off by 1.0!).
 *     (b) 4-way factored block sums (a0..a3, q6k_gemv style) + ONE_THR_ROW non-32-per-core N=400! */
__global__ void custom_p1_2_i32_exact_gt24(const int8_t *W, const int8_t *X,
                                           float *y, int N, int K, int base)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int isum = 0;
    for (int k = 0; k < K; k++)
        isum += (int)W[(size_t)row * (size_t)K + (size_t)k] * (int)X[k];
    y[row] = (float)(isum - base);
}

__global__ void custom_p1_3_multi_bsum4(const int8_t *W, const float *S,
                                        const float *x, float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 7; /* 128 elems per block = 4 x 32 */
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const int8_t *qs = W + ((size_t)row * (size_t)nb + (size_t)b) * 128;
        const float *xb = x + (size_t)b * 128;
        const float *sb = S + ((size_t)row * (size_t)nb + (size_t)b) * 4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int l = 0; l < 32; l++) {
            a0 += (float)qs[l + 0]  * xb[l + 0];
            a1 += (float)qs[l + 32] * xb[l + 32];
            a2 += (float)qs[l + 64] * xb[l + 64];
            a3 += (float)qs[l + 96] * xb[l + 96];
        }
        acc += sb[0] * a0;
        acc += sb[1] * a1;
        acc += sb[2] * a2;
        acc += sb[3] * a3;
    }
    y[row] = acc;
}

/* 56. Non-const weight pointer safety: W is NOT const-qualified, so cross-call
 *     Tile Cache (IME2) MUST be disabled (falls back to Layer-2 generic RVV). */
__global__ void custom_nonconst_w_nocache(int8_t *W, const float *S,
                                          const float *x, float *y, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int nb = K >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        int8_t *qs = W + ((size_t)row * (size_t)nb + (size_t)b) * 32;
        const float *xb = x + (size_t)b * 32;
        float sc = S[(size_t)row * (size_t)nb + (size_t)b];
        for (int l = 0; l < 32; l++)
            acc += sc * (float)qs[l] * xb[l];
    }
    y[row] = acc;
}

} /* extern "C" */
