/*
 * tf32rate_gemm.cu - tf32 TC rate probe (LOSSY, research only). Single-stage
 * 128x128 CTA / 8x8 microtile mirroring the verified fp16 single-stage
 * structure (regular float4 smem loads, NO cp.async -- the 2-stage cp.async
 * tf32 variant hit MMU NACK / warp_esr 0x20 on GA10B).  tf32 mma.m16n16k8,
 * BK=16.  Measures GA10B optimized tf32 throughput to bound the 3xTF32
 * error-compensated fp32 alternative: if tf32 ~= fp16/2 (consumer Ampere),
 * 3xTF32 ceiling ~= 8.35TF/2/3 ~= 1.4TF, ~1.0TF at 71.6% efficiency < the
 * 1213 GF fp32 KUDA-core kernel => 3xTF32 non-competitive.
 */
#include <mma.h>
#include <stdint.h>
using namespace nvcuda;
#ifdef __cplusplus
extern "C" {
#endif
#define TR_APAD 20
#define TR_BPAD 132
__global__ void tf32rate_gemm(const float *A, const float *B, const float *bias,
                              float *C, int M, int N, int K)
{
    __shared__ float smem[4672];
    float (*As)[TR_APAD] = (float (*)[TR_APAD])smem;
    float (*Bs)[TR_BPAD] = (float (*)[TR_BPAD])(smem + 2560);
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int wy = warp >> 1, wx = warp & 1;
    int tileM = blockIdx.y * 128, tileN = blockIdx.x * 128;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[2][4];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 4; j++)
            wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 2; i++) {
            int id = tid + 256 * i;
            int ar = id >> 2, ac = (id & 3) * 4;
            int br = id >> 5, bc = (id & 31) * 4;
            *(float4 *)&As[ar][ac] =
                *(const float4 *)(A + (size_t)(tileM + ar) * K + k0 + ac);
            *(float4 *)&Bs[br][bc] =
                *(const float4 *)(B + (size_t)(k0 + br) * N + tileN + bc);
        }
        __syncthreads();
        for (int kk = 0; kk < 16; kk += 8) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> bf[4];
            for (int i = 0; i < 2; i++) {
                wmma::load_matrix_sync(af[i], &As[wy * 32 + i * 16][kk], TR_APAD);
                for (int e = 0; e < af[i].num_elements; e++)
                    af[i].x[e] = wmma::__float_to_tf32(af[i].x[e]);
            }
            for (int j = 0; j < 4; j++) {
                wmma::load_matrix_sync(bf[j], &Bs[kk][wx * 64 + j * 16], TR_BPAD);
                for (int e = 0; e < bf[j].num_elements; e++)
                    bf[j].x[e] = wmma::__float_to_tf32(bf[j].x[e]);
            }
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++)
                    wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 4; j++)
            wmma::store_matrix_sync(
                C + (size_t)(tileM + wy * 32 + i * 16) * N + tileN + wx * 64 + j * 16,
                acc[i][j], N, wmma::mem_row_major);
    __syncwarp();
    if (bias)
        for (int i = lane; i < 32 * 64; i += 32) {
            int r = i >> 6, c = i & 63;
            C[(size_t)(tileM + wy * 32 + r) * N + tileN + wx * 64 + c] += bias[tileN + wx * 64 + c];
        }
}
#ifdef __cplusplus
}
#endif
