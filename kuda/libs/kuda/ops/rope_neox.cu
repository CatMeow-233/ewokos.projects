/*
 * rope_neox.cu - rotary position embedding, NeoX / split-half style used by
 * HF Qwen3 (rotate_half): pair j rotates (x[j], x[j + cols/2]) instead of the
 * interleaved (x[2j], x[2j+1]) of rope.cu.  In-place on x[rows, cols]; row r
 * belongs to absolute position pos0 + r / heads.  One thread per (row, pair).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rope_neox(float *x, int rows, int cols, int heads, int pos0,
                          float base)
{
    int half = cols / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * half)
        return;
    int row = idx / half;
    int j = idx % half;
    int pos = pos0 + row / heads;

    float freq = powf(base, -(float)(2 * j) / (float)cols);
    float ang = (float)pos * freq;
    float c = cosf(ang), s = sinf(ang);

    float *p = x + row * cols;
    float x0 = p[j], x1 = p[j + half];
    p[j] = x0 * c - x1 * s;
    p[j + half] = x0 * s + x1 * c;
}

#ifdef __cplusplus
}
#endif