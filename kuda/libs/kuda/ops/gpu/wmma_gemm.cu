/*
 * wmma_gemm.cu - fp16 tensor-core GEMM (GPU-only, NOT single-source: uses
 * nvkuda::wmma; the fp16-emulated sim twin lives in sim_perf.c).
 * C(fp32) = A(fp16) * B(fp16) + bias(fp32), A [M,K], B [K,N] row-major.
 * Parameter ABI matches gemm: pointers are 8 bytes regardless of pointee.
 *
 * Three paths selected by launch config (shared memory is DYNAMIC, passed
 * as sharedMemBytes at launch; bypasses the 48KB static-smem cap):
 *   blockDim (256,1), dyn 71680: 128x128 CTA, 8 warps (4x2), 32x64 warp
 *     tile, BK=64 2-stage cp.async; A tile XOR-swizzled (seg^(row&7), 8
 *     16B segments per row) for conflict-free ldmatrix.x4, B padded.
 *     Requires M,N %128 == 0, K %64 == 0, 16B-aligned A/B.
 *   blockDim (128,1), dyn 37888: 64x64 CTA, 4 warps, 32x32 warp tile,
 *     BK=32 2-stage cp.async, padded rows.  M,N %64, K %32.
 *   blockDim (32,1), dyn 0: legacy one-warp-per-16x16-tile; M,N,K %16.
 */
#include <mma.h>
#include <stdint.h>
#include "cp_async.h"

using namespace nvkuda;

#ifdef __cplusplus
extern "C" {
#endif

#define WM_BK 32
#define W2_BK 64
#define W2_BM 128
#define W2_BN 128
#define WM_APAD 40   /* 32+8 halfs */
#define WM_BPAD 136  /* 128+8 halfs */
#define W2_APAD 72   /* 64+8 halfs */
#define W2_DYN 37888 /* same pool as v1: 2*128*40*2 + 2*32*136*2 */
#define V1_DYN 37888 /* 2*128*40*2 + 2*32*136*2 */

/* Swizzled A fragment load: ldmatrix.x4 with lane->row/segment mapping
 * verified against nvcc's load_matrix_sync SASS (row = lane%16, segment =
 * lane/16); physical segment = logical ^ (row&7).  Fragment storage takes
 * the four LDSM result registers in order. */
__device__ __forceinline__ void wm_load_a_swz(
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> &f,
    const __half *base, int ldm, int row0, int col0)
{
    int lane = threadIdx.x & 31;
    int row = row0 + (lane & 15);
    int seg = (col0 >> 3) + (lane >> 4);
    const __half *p = base + row * ldm + ((seg ^ (row & 7)) << 3);
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(p);
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
    /* x[] is __half[16] (unpacked storage); one LDSM.x4 fills the first
     * 8 halfs as 4 packed b32 -- write through an unsigned alias */
    unsigned *xs = (unsigned *)f.x;
    xs[0] = r0; xs[1] = r1; xs[2] = r2; xs[3] = r3;
}

/* Swizzled B fragment load: ldmatrix.trans.x4 (row-major B), same lane
 * mapping as A; B rows have 16 segments so seg^(row&7) stays in range. */
__device__ __forceinline__ void wm_load_b_swz(
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> &f,
    const __half *base, int ldm, int row0, int col0)
{
    int lane = threadIdx.x & 31;
    int row = row0 + (lane & 15);
    int seg = (col0 >> 3) + (lane >> 4);
    const __half *p = base + row * ldm + ((seg ^ (row & 7)) << 3);
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(p);
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
    unsigned *xs = (unsigned *)f.x;
    xs[0] = r0; xs[1] = r1; xs[2] = r2; xs[3] = r3;
}

__global__ void wmma_gemm(const __half *A, const __half *B, const float *bias,
                          float *C, int M, int N, int K)
{
    extern __shared__ __half dyn[];
    if (blockDim.x == 256 && blockDim.y == 1) {
        /* 128x128 CTA, 8 warps (4x2), 32x64 warp tile, BK=32 2-stage
         * cp.async, padded rows.  Measured best (6000 GF): BK=64 + A
         * XOR-swizzle is correct but slower (5414) -- B-side conflicts
         * and deeper-stage overhead dominate.  Dynamic smem (37888B). */
        __half (*As)[WM_APAD] = (__half (*)[WM_APAD])dyn;        /* [2][128][40] */
        __half (*Bs)[128] = (__half (*)[128])(dyn + 2 * 128 * WM_APAD); /* [2][32][128] swizzled */
        int tid = threadIdx.x;
        int warp = tid >> 5, lane = tid & 31;
        int wy = warp >> 1, wx = warp & 1;
        int tileM = blockIdx.y * W2_BM, tileN = blockIdx.x * W2_BN;
        int ar = tid >> 2, ac = (tid & 3) * 8;
        int ar2 = (tid + 256) >> 2, ac2 = ((tid + 256) & 3) * 8;
        int br = tid >> 4, bc = (tid & 15) * 8;
        int br2 = (tid + 256) >> 4, bc2 = ((tid + 256) & 15) * 8;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 4; j++)
                wmma::fill_fragment(acc[i][j], 0.0f);
        wm_cp_async16(&As[ar][ac], A + (size_t)(tileM + ar) * K + ac);
        wm_cp_async16(&As[ar2][ac2], A + (size_t)(tileM + ar2) * K + ac2);
        wm_cp_async16(&Bs[br][((bc >> 3) ^ (br & 7)) << 3], B + (size_t)br * N + tileN + bc);
        wm_cp_async16(&Bs[br2][((bc2 >> 3) ^ (br2 & 7)) << 3], B + (size_t)br2 * N + tileN + bc2);
        wm_cp_commit();
        int stage = 0;
        for (int k0 = 0; k0 < K; k0 += WM_BK) {
            int next = k0 + WM_BK;
            if (next < K) {
                int ns = stage ^ 1;
                wm_cp_async16(&As[ns * 128 + ar][ac], A + (size_t)(tileM + ar) * K + next + ac);
                wm_cp_async16(&As[ns * 128 + ar2][ac2], A + (size_t)(tileM + ar2) * K + next + ac2);
                wm_cp_async16(&Bs[ns * 32 + br][((bc >> 3) ^ (br & 7)) << 3], B + (size_t)(next + br) * N + tileN + bc);
                wm_cp_async16(&Bs[ns * 32 + br2][((bc2 >> 3) ^ (br2 & 7)) << 3], B + (size_t)(next + br2) * N + tileN + bc2);
                wm_cp_commit();
                wm_cp_wait1();
            } else {
                wm_cp_wait0();
            }
            __syncthreads();
            for (int kk = 0; kk < WM_BK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[4];
                for (int i = 0; i < 2; i++)
                    wmma::load_matrix_sync(af[i], &As[stage * 128 + wy * 32 + i * 16][kk], WM_APAD);
                for (int j = 0; j < 4; j++)
                    wm_load_b_swz(bf[j], &Bs[0][0], 128, stage * 32 + kk, wx * 64 + j * 16);
                for (int i = 0; i < 2; i++)
                    for (int j = 0; j < 4; j++)
                        wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            stage ^= 1;
            __syncthreads();
        }
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 4; j++)
                wmma::store_matrix_sync(
                    C + (size_t)(tileM + wy * 32 + i * 16) * N + tileN + wx * 64 + j * 16,
                    acc[i][j], N, wmma::mem_row_major);
        __syncwarp();
        if (bias) {
            for (int i = lane; i < 32 * 64; i += 32) {
                int r = i >> 6, c = i & 63;
                size_t idx = (size_t)(tileM + wy * 32 + r) * N + tileN + wx * 64 + c;
                C[idx] += bias[tileN + wx * 64 + c];
            }
        }
        return;
    }
    if (blockDim.x == 128 && blockDim.y == 1) {
        __half (*As1)[WM_APAD] = (__half (*)[WM_APAD])dyn;        /* [2][128][40], rows 0-63 used */
        __half (*Bs1)[WM_BPAD] = (__half (*)[WM_BPAD])(dyn + 2 * 128 * WM_APAD); /* [2][32][136] */
        int tid = threadIdx.x;
        int warp = tid >> 5, lane = tid & 31;
        int wy = warp >> 1, wx = warp & 1;
        int tileM = blockIdx.y * 64, tileN = blockIdx.x * 64;
        int ar = tid >> 2, ac = (tid & 3) * 8;
        int br = tid >> 3, bc = (tid & 7) * 8;
        int ar2 = (tid + 128) >> 2, ac2 = ((tid + 128) & 3) * 8;
        int br2 = (tid + 128) >> 3, bc2 = ((tid + 128) & 7) * 8;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                wmma::fill_fragment(acc[i][j], 0.0f);
        wm_cp_async16(&As1[ar][ac], A + (size_t)(tileM + ar) * K + ac);
        wm_cp_async16(&As1[ar2][ac2], A + (size_t)(tileM + ar2) * K + ac2);
        wm_cp_async16(&Bs1[br][bc], B + (size_t)br * N + tileN + bc);
        wm_cp_async16(&Bs1[br2][bc2], B + (size_t)br2 * N + tileN + bc2);
        wm_cp_commit();
        int stage = 0;
        for (int k0 = 0; k0 < K; k0 += WM_BK) {
            int next = k0 + WM_BK;
            if (next < K) {
                int ns = stage ^ 1;
                wm_cp_async16(&As1[ns * 128 + ar][ac], A + (size_t)(tileM + ar) * K + next + ac);
                wm_cp_async16(&As1[ns * 128 + ar2][ac2], A + (size_t)(tileM + ar2) * K + next + ac2);
                wm_cp_async16(&Bs1[ns * 32 + br][bc], B + (size_t)(next + br) * N + tileN + bc);
                wm_cp_async16(&Bs1[ns * 32 + br2][bc2], B + (size_t)(next + br2) * N + tileN + bc2);
                wm_cp_commit();
                wm_cp_wait1();
            } else {
                wm_cp_wait0();
            }
            __syncthreads();
            for (int kk = 0; kk < WM_BK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];
                for (int i = 0; i < 2; i++)
                    wmma::load_matrix_sync(af[i], &As1[stage * 128 + wy * 32 + i * 16][kk], WM_APAD);
                for (int j = 0; j < 2; j++)
                    wmma::load_matrix_sync(bf[j], &Bs1[stage * 32 + kk][wx * 32 + j * 16], WM_BPAD);
                for (int i = 0; i < 2; i++)
                    for (int j = 0; j < 2; j++)
                        wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            stage ^= 1;
            __syncthreads();
        }
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                wmma::store_matrix_sync(
                    C + (size_t)(tileM + wy * 32 + i * 16) * N + tileN + wx * 32 + j * 16,
                    acc[i][j], N, wmma::mem_row_major);
        __syncwarp();
        if (bias) {
            for (int i = lane; i < 32 * 32; i += 32) {
                int r = i >> 5, c = i & 31;
                size_t idx = (size_t)(tileM + wy * 32 + r) * N + tileN + wx * 32 + c;
                C[idx] += bias[tileN + wx * 32 + c];
            }
        }
        return;
    }
    int tileM = blockIdx.y * 16;
    int tileN = blockIdx.x * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + tileM * K + k, K);
        wmma::load_matrix_sync(b_frag, B + k * N + tileN, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(C + tileM * N + tileN, c_frag, N,
                            wmma::mem_row_major);
    __syncwarp();
    if (bias) {
        for (int i = threadIdx.x; i < 256; i += 32) {
            int r = i / 16, c = i % 16;
            C[(tileM + r) * N + tileN + c] += bias[tileN + c];
        }
    }
}

#ifdef __cplusplus
}
#endif