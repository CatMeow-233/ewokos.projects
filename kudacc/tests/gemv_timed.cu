/* gemv_timed.cu - in-kernel cycle timing of the real Q4_K GEMV path.
 * Wraps the same t4_run the delivery kernels use, so the measurement excludes
 * the per-launch IPC floor that makes host-side timing useless here.
 * out[0]=t0 out[1]=t1 out[2]=total; with KUDACC_TIMING also
 * out[3]=prologue cycles out[4]=main-loop cycles. */
#include "q4k_gemv.cu"

extern "C" __global__ void gemv_timed(const uint8_t *W, const float *x, float *y,
                                      int N, int K, unsigned *out)
{
    unsigned t0 = clock();
#ifdef KUDACC_TIMING
    t4_run<32, 0>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 0, NULL, 0, out + 3);
#else
    t4_run<32, 0>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 0, NULL, 0, NULL);
#endif
    unsigned t1 = clock();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = t0;
        out[1] = t1;
        out[2] = t1 - t0;
#ifdef KUDACC_TIMING
        out[3] = out[3] - t0;          /* prologue */
        out[4] = t1 - (t0 + out[3]);   /* main loop */
#endif
    }
}