/*
 * vectorAdd.cu - device side of the vectorAdd smoke test.
 * Compile OFFLINE for the Orin Nano GPU (no on-device JIT in EwokOS M0):
 *   nvcc -arch=sm_87 -cubin vectorAdd.cu -o vectorAdd.sm_87.cubin
 * extern "C" keeps the cubin symbol name "vadd" for kuModuleGetFunction.
 */
extern "C" __global__ void vadd(const float *a, const float *b, float *c)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    c[i] = a[i] + b[i];
}