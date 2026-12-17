/* Integer SSBO atomic probe: histogram via atomicAdd. */
#ifdef __CUDACC__
extern "C" __global__ void atomic_hist(const int *x, int *h, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&h[x[i]], 1);
}
#endif
