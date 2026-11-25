/*
 * abi_probe.cu - parameter-ABI fixture for the cubin parser: sub-word scalars,
 * by-value structs larger than 63 bytes, unused parameters and a kernel with
 * a per-kernel constant bank 2 (.nv.constant2.<name>), plus a vec_add whose
 * signature differs from the built-in operator of the same name (the sim
 * backend must refuse to bind it to the vec_add twin).
 * Build: scripts/build_cubins.sh (nvcc -arch=sm_87 -cubin).
 */
struct abi_big  { float v[18]; };   /* 72 bytes  */
struct abi_huge { double d[32]; };  /* 256 bytes */

extern "C" {

__global__ void abi_small(char a, short b, int c, long long d, float *out)
{
    out[0] = (float)a + (float)b + (float)c + (float)d;
}

__global__ void abi_struct(abi_big s, float *out, abi_huge h)
{
    out[0] = s.v[17] + (float)h.d[31];
}

__global__ void abi_unused(float *out, int unused1, double unused2, int n)
{
    out[0] = (float)n;
}

__global__ void abi_const2(float *x, int n, float base)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = cosf((float)i * powf(base, -(float)i / (float)n));
}

__global__ void vec_add(const float *a, const float *b, float *c, long long n)
{
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}

}
