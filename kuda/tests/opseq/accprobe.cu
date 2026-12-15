/* accprobe.cu - isolate accumulator phi across an if-merge inside a loop.
 * Pure float arithmetic: the only variable is control-flow shape.
 * All four kernels compute the same dot product y[i] = sum_k W[i*K+k]*x[k].
 */
#include <stdint.h>
#include "../../libs/kuda/ops/quant.h"

extern "C" {

/* control: single flat loop, acc carried */
__global__ void p_flat(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const float *w = W + (size_t)i * K;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += w[k] * x[k];
    y[i] = acc;
}

/* fp64 bisect 1: constant -> double -> float.  No load, no add. */
__global__ void p_dbl_cst(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double a = 3.5;
    y[i] = (float)a;
}

/* fp64 bisect 2: float -> double -> float.  Both conversions, no arithmetic. */
__global__ void p_dbl_rt(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double a = (double)W[(size_t)i * K];
    y[i] = (float)a;
}

/* fp64 division: divide by a runtime integer converted to double. */
__global__ void p_dbl_div(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double a = (double)W[(size_t)i * K];
    y[i] = (float)(a / (double)K);
}

/* fp64 bisect 6: TWO live doubles, no fp64 arithmetic at all.  Separates
 * "two live 64-bit values break allocation" from "the ALU op breaks it". */
__global__ void p_dbl_two(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double a = 1.0;
    double v = (double)W[(size_t)i * K];
    if (i == 0) {
        y[0] = (float)a;
        y[1] = (float)v;
        y[2] = (float)a;
        y[3] = (float)v;
    }
}

/* fp64 bisect 5: observe both operands AT the add, then the result.
 * y0 = acc before, y1 = the converted addend, y2 = acc after.  If y1 is right
 * and y2 is zero the add is broken with correct inputs; if y1 is already wrong
 * the operand register is clobbered between the conversion and the add. */
__global__ void p_dbl_obs(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double a = 0.0;
    double v = (double)W[(size_t)i * K];
    float before = (float)a;
    float addend = (float)v;
    a += v;
    float after = (float)a;
    /* only lane 0 writes: any other thread writing y[1..3] would race */
    if (i == 0) {
        y[0] = before;
        y[1] = addend;
        y[2] = after;
        y[3] = (float)v;
    }
}

/* fp64 bisect 4: seeded accumulator -- distinguishes a no-op DADD from a
 * DADD that returns zero. */
__global__ void p_dbl_seed(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double a = 1.0;
    a += (double)W[(size_t)i * K];
    y[i] = (float)a;
}

/* fp64 bisect 3: one DADD, no loop, no phi. */
__global__ void p_dbl_one(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double a = 0.0;
    a += (double)W[(size_t)i * K];
    y[i] = (float)a;
}

/* fp64 isolation A: pure double accumulation of float inputs -- the exact
 * shape route_topk uses (no multiply, no divide). */
__global__ void p_dbl_add(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const float *w = W + (size_t)i * K;
    double acc = 0.0;
    for (int k = 0; k < K; k++)
        acc += (double)w[k];
    y[i] = (float)acc;
}

/* fp64 isolation B: double sum of products -- matches the harness reference */
__global__ void p_dbl_fma(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const float *w = W + (size_t)i * K;
    double acc = 0.0;
    for (int k = 0; k < K; k++)
        acc += (double)w[k] * x[k];
    y[i] = (float)acc;
}

/* suspect: acc carried through if(j&1) merge inside a loop */
__global__ void p_if(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const float *w = W + (size_t)i * K;
    float acc = 0.0f;
    for (int j = 0; j < K / 32; j++) {
        const float *wj = w + j * 32;
        const float *xj = x + j * 32;
        if (j & 1) {
            for (int l = 0; l < 32; l++)
                acc += wj[l] * xj[l];
        } else {
            for (int l = 0; l < 32; l++)
                acc += wj[l] * xj[l];
        }
    }
    y[i] = acc;
}

/* suspect + outer block loop: the full q4k_row_dot shape */
__global__ void p_outer(const float *W, const float *x, float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const float *w = W + (size_t)i * K;
    float acc = 0.0f;
    for (int b = 0; b < K / 256; b++) {
        const float *wb = w + b * 256;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            const float *wj = wb + j * 32;
            const float *xj = xb + j * 32;
            if (j & 1) {
                for (int l = 0; l < 32; l++)
                    acc += wj[l] * xj[l];
            } else {
                for (int l = 0; l < 32; l++)
                    acc += wj[l] * xj[l];
            }
        }
    }
    y[i] = acc;
}

/* suspect + the q4k_gemv3 lane filter and warp grid-stride */
__global__ void p_if_warp(const float *W, const float *x, float *y, int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw) {
        const float *w = W + (size_t)i * K;
        float acc = 0.0f;
        for (int j = 0; j < K / 32; j++) {
            const float *wj = w + j * 32;
            const float *xj = x + j * 32;
            if (j & 1) {
                for (int l = 0; l < 32; l++)
                    acc += wj[l] * xj[l];
            } else {
                for (int l = 0; l < 32; l++)
                    acc += wj[l] * xj[l];
            }
        }
        y[i] = acc;
    }
}

}
/* exact q4k_gemv3 signature (11 params, three W/y/N triples), plain float math:
 * isolates parameter marshalling from the quantized arithmetic */
extern "C" __global__ void p_multi11(const float *W0, float *y0, int N0,
                                     const float *W1, float *y1, int N1,
                                     const float *W2, float *y2, int N2,
                                     const float *x, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    if (lane != 0)
        return;
    for (int i = warp; i < N0; i += nw) {
        const float *w = W0 + (size_t)i * K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++)
            acc += w[k] * x[k];
        y0[i] = acc;
    }
    for (int i = warp; i < N1; i += nw) {
        const float *w = W1 + (size_t)i * K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++)
            acc += w[k] * x[k];
        y1[i] = acc;
    }
    for (int i = warp; i < N2; i += nw) {
        const float *w = W2 + (size_t)i * K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++)
            acc += w[k] * x[k];
        y2[i] = acc;
    }
}

/* quantized path, acc carried (q4k_row_dot shape) */
extern "C" __global__ void p_q_acc(const uint8_t *W, const float *x, float *y,
                                   int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    int nb = K / 256;
    const uint8_t *row = W + (size_t)i * nb * 144;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 144;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            const uint8_t *q = qs + (j / 2) * 32;
            const float *xj = xb + j * 32;
            if (j & 1) {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] >> 4) - mm) * xj[l];
            } else {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] & 0xF) - mm) * xj[l];
            }
        }
    }
    y[i] = acc;
}

/* identical arithmetic, but each product stored directly (q4k_row shape) */
extern "C" __global__ void p_q_direct(const uint8_t *W, const float *x, float *y,
                                      int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    int nb = K / 256;
    const uint8_t *row = W + (size_t)i * nb * 144;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 144;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + b * 256;
        float *yb = y + (size_t)i * K + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            const uint8_t *q = qs + (j / 2) * 32;
            const float *xj = xb + j * 32;
            if (j & 1) {
                for (int l = 0; l < 32; l++)
                    yb[j * 32 + l] = (ds * (float)(q[l] >> 4) - mm) * xj[l];
            } else {
                for (int l = 0; l < 32; l++)
                    yb[j * 32 + l] = (ds * (float)(q[l] & 0xF) - mm) * xj[l];
            }
        }
    }
}

/* identical to p_q_acc but d/dmin are compile-time constants, bypassing
 * qk_h2f entirely: isolates the half->float nested-branch lowering */
extern "C" __global__ void p_q_noh2f(const uint8_t *W, const float *x, float *y,
                                     int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    int nb = K / 256;
    const uint8_t *row = W + (size_t)i * nb * 144;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 144;
        float d = 1.0f, dmin = 0.0f;
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            const uint8_t *q = qs + (j / 2) * 32;
            const float *xj = xb + j * 32;
            if (j & 1) {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] >> 4) - mm) * xj[l];
            } else {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] & 0xF) - mm) * xj[l];
            }
        }
    }
    y[i] = acc;
}

/* qk_h2f in isolation: one half word per thread, no loops, no acc */
extern "C" __global__ void p_h2f_only(const uint8_t *W, const float *x, float *y,
                                      int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    y[i] = qk_h2f(qk_rd16(W + (size_t)i * 2));
}

extern "C" __global__ void p_rd32(const uint8_t *W, const float *x, float *y,
                                  int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const uint32_t *u = (const uint32_t *)W;
    if (i == 0) {
        y[0] = (float)u[48];
        y[1] = (float)u[49];
        y[2] = (float)u[468];
        y[3] = (float)u[469];
    }
}

extern "C" __global__ void p_rd16(const uint8_t *W, const float *x, float *y,
                                  int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    union { uint32_t u; float f; } cvt;
    cvt.u = qk_rd16(W + (size_t)i * 2);
    y[i] = cvt.f;
}

extern "C" __global__ void p_mma8s(const uint8_t *W, const float *x, float *y,
                                   int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const uint32_t *u = (const uint32_t *)W;
    uint32_t a0 = u[0], a1 = u[1], b = u[4];
    int c[4];
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%7,%7}, {%6,%7}, {%7,%7,%7,%7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b), "r"(0));
    if (i == 0) {
        y[0] = (float)c[0];
        y[1] = (float)c[1];
        y[2] = (float)c[2];
        y[3] = (float)c[3];
    }
}

extern "C" __global__ void p_mma8(const uint8_t *W, const float *x, float *y,
                                  int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const uint32_t *u = (const uint32_t *)W;
    uint32_t a[4] = { u[0], u[1], u[2], u[3] };
    uint2 b = make_uint2(u[4], u[5]);
    int c[4];
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b.x), "r"(b.y), "r"(0));
    if (i == 0) {
        y[0] = (float)c[0];
        y[1] = (float)c[1];
        y[2] = (float)c[2];
        y[3] = (float)c[3];
    }
}

/* qk_h2f inside the j/l loop structure but without scale_min/byte extraction */
extern "C" __global__ void p_h2f_loop(const uint8_t *W, const float *x, float *y,
                                      int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    float acc = 0.0f;
    for (int j = 0; j < 8; j++) {
        float d = qk_h2f(qk_rd16(W + (size_t)i * 16 + j * 2));
        for (int l = 0; l < 32; l++)
            acc += d * x[j * 32 + l];
    }
    y[i] = acc;
}

/* qk_h2f with the data-dependent while replaced by a bounded for: isolates
 * whether a variable (possibly zero) trip count is what deadlocks */
__device__ static inline float h2f_bounded(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 127 - 15 + 1;
            for (int k = 0; k < 10 && !(mant & 0x400u); k++) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = x;
    return cvt.f;
}

extern "C" __global__ void p_h2f_bounded(const uint8_t *W, const float *x,
                                         float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    y[i] = h2f_bounded(qk_rd16(W + (size_t)i * 2));
}

/* qk_h2f with the mant==0 nested if removed entirely (all lanes take the
 * normalize path): isolates the nested-if layer from the while itself */
__device__ static inline float h2f_noguard(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        exp = 127 - 15 + 1;
        while (!(mant & 0x400u)) {
            mant <<= 1;
            exp--;
        }
        mant &= 0x3ffu;
        x = sign | (exp << 23) | (mant << 13);
    } else if (exp == 0x1f) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = x;
    return cvt.f;
}

extern "C" __global__ void p_h2f_noguard(const uint8_t *W, const float *x,
                                         float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    /* force mant != 0 so the unguarded while always terminates */
    uint16_t h = qk_rd16(W + (size_t)i * 2);
    if ((h & 0x3ffu) == 0) h |= 1u;
    y[i] = h2f_noguard(h);
}

/* fixed trip count with an internal break: separates "variable trip count at
 * the loop header" from "break inside a divergent loop" */
__device__ static inline float h2f_fixbreak(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 127 - 15 + 1;
            for (int k = 0; k < 10; k++) {
                if (mant & 0x400u) break;
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } cvt;
    cvt.u = x;
    return cvt.f;
}

extern "C" __global__ void p_h2f_fixbreak(const uint8_t *W, const float *x,
                                          float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    y[i] = h2f_fixbreak(qk_rd16(W + (size_t)i * 2));
}
