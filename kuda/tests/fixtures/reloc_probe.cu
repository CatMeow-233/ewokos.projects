/*
 * reloc_probe.cu - negative fixture: a kernel referencing module-scope device
 * globals, which needs .nv.global storage and load-time relocation.
 * Build: scripts/build_cubins.sh (nvcc -arch=sm_87 -cubin).
 */
__device__ float g_table[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
__device__ int g_counter;

extern "C" __global__ void uses_global(float *out, int i)
{
    out[0] = g_table[i & 3];
    g_counter = i;
}
