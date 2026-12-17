/* fence.cu - device-scope memory fence ordering a global write before a
 * cross-thread read.  The fence makes the store visible device-wide; the
 * barrier then guarantees every thread has stored before any reads. */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void fence_probe(const int *unused, int *p, int *q, int n)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n)
        p[t] = t * 3 + 1;
    __threadfence();
    __syncthreads();
    if (t < n) {
        int s = t ^ 1;
        q[t] = p[s < n ? s : t];
    }
}

#ifdef __cplusplus
}
#endif
