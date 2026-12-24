/*
 * sim_xkernels.c - sim descriptor module for the EXPERIMENTAL kernel module
 * ops_x (kuda/experimental/ops/x_*.cu).
 *
 * Each entry binds a kernel name to its C twin (compiled from the same .cu
 * source nvcc uses) plus an invoker that unpacks the parameter window packed
 * by kuLaunchKernel.  Offsets follow KUDA's natural-alignment rule in
 * declaration order (module.c: each param aligned to its own size) and MUST
 * match param_size[] below; param_size = sizeof(declared type) (pointer 8,
 * int/float 4).  tests/abi_check.sh compares this table with the .param
 * widths of the PTX that clang emits for every x_*.cu, so keep each table
 * row on one line in the form { "name", nparams, { sizes }, invoker, flags }.
 * A new kernel also needs its prototype in xkernels.h, its line in the
 * manifest and its g_expect[] row in tests/test_xkernels.c (checklist in the
 * manifest header).
 *
 * Sim builds load it with kuModuleLoadData(&mod, &kuda_sim_module_ops_x).
 */
#include <kuda_sim.h>
#include <stdint.h>
#include <string.h>
#include "xkernels.h"

static uint64_t rd64(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static uint32_t rd32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

/* Unpack one parameter at byte offset off of the window b: PTR for pointers
 * (8 bytes), INT for int and FLT for float (4 bytes each).  FLT copies the
 * bytes into a float object (a C99 compound literal) with memcpy, so no
 * pointer cast reads the window through another type. */
#define PTR(b, off, T) ((T)(uintptr_t)rd64((b) + (off)))
#define INT(b, off)    ((int)rd32((b) + (off)))
#define FLT(b, off)    (*(float *)memcpy(&(float){ 0.0f }, (b) + (off), 4))

/* x_gemm_nt / x_gemm_nn_acc / x_gemm_tn and their _tile forms (A@0, B@8, C@16, M@24, N@28, K@32) */
#define INV_GEMM(fn)                                                    \
    static void inv_##fn(const void *packed)                            \
    {                                                                   \
        const uint8_t *b = (const uint8_t *)packed;                     \
        fn(PTR(b, 0, const float *), PTR(b, 8, const float *),          \
           PTR(b, 16, float *), INT(b, 24), INT(b, 28), INT(b, 32));    \
    }

INV_GEMM(x_gemm_nt)
INV_GEMM(x_gemm_nn_acc)
INV_GEMM(x_gemm_tn)
INV_GEMM(x_gemm_nt_tile)
INV_GEMM(x_gemm_nn_acc_tile)
INV_GEMM(x_gemm_tn_tile)

/* x_lse_acc(Z@0, rows@8, cols@12, mx@16, s@24) */
static void inv_x_lse_acc(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_lse_acc(PTR(b, 0, const float *), INT(b, 8), INT(b, 12),
              PTR(b, 16, float *), PTR(b, 24, float *));
}

/* x_gather(Z@0, rows@8, cols@12, idx@16, k@24, off@28, out@32) */
static void inv_x_gather(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_gather(PTR(b, 0, const float *), INT(b, 8), INT(b, 12),
             PTR(b, 16, const int *), INT(b, 24), INT(b, 28),
             PTR(b, 32, float *));
}

/* x_softmax_scale(Z@0, rows@8, cols@12, lse@16, coef@24) */
static void inv_x_softmax_scale(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_softmax_scale(PTR(b, 0, float *), INT(b, 8), INT(b, 12),
                    PTR(b, 16, const float *), PTR(b, 24, const float *));
}

/* x_scatter_add(Z@0, rows@8, cols@12, idx@16, k@24, off@28, val@32) */
static void inv_x_scatter_add(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_scatter_add(PTR(b, 0, float *), INT(b, 8), INT(b, 12),
                  PTR(b, 16, const int *), INT(b, 24), INT(b, 28),
                  PTR(b, 32, const float *));
}

/* x_scatter_set(Z@0, rows@8, cols@12, idx@16, k@24, off@28, val@32) */
static void inv_x_scatter_set(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_scatter_set(PTR(b, 0, float *), INT(b, 8), INT(b, 12),
                  PTR(b, 16, const int *), INT(b, 24), INT(b, 28),
                  PTR(b, 32, const float *));
}

/* x_attn_split(q@0, K@8, V@16, out@24, heads@32, kv_heads@36, hd@40,
 * plen@44, maxpos@48, scale@52, ws@56, nsplit@64, plen_dev@72) */
static void inv_x_attn_split(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_attn_split(PTR(b, 0, const float *), PTR(b, 8, const float *),
                 PTR(b, 16, const float *), PTR(b, 24, float *), INT(b, 32),
                 INT(b, 36), INT(b, 40), INT(b, 44), INT(b, 48), FLT(b, 52),
                 PTR(b, 56, float *), INT(b, 64), PTR(b, 72, const int *));
}

/* x_q4k_mv / x_q6k_mv (W0@0, y0@8, N0@16, W1@24, y1@32, N1@40, W2@48,
 * y2@56, N2@64, x@72, K@80, ks@84, row0@88, amx@96, fin@104) */
#define INV_MV(fn)                                                       \
    static void inv_##fn(const void *packed)                             \
    {                                                                    \
        const uint8_t *b = (const uint8_t *)packed;                      \
        fn(PTR(b, 0, const uint8_t *), PTR(b, 8, float *), INT(b, 16),   \
           PTR(b, 24, const uint8_t *), PTR(b, 32, float *), INT(b, 40), \
           PTR(b, 48, const uint8_t *), PTR(b, 56, float *), INT(b, 64), \
           PTR(b, 72, const float *), INT(b, 80), INT(b, 84), INT(b, 88), \
           PTR(b, 96, unsigned long long *), INT(b, 104));               \
    }

INV_MV(x_q4k_mv)
INV_MV(x_q6k_mv)

/* x_argmax(x@0, n@8, out@16, ws@24) */
static void inv_x_argmax(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_argmax(PTR(b, 0, const float *), INT(b, 8), PTR(b, 16, int *),
             PTR(b, 24, unsigned long long *));
}

/* x_xquant(x@0, dig@8, T@16, K@20) */
static void inv_x_xquant(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_xquant(PTR(b, 0, const float *), PTR(b, 8, uint8_t *), INT(b, 16), INT(b, 20));
}

/* x_q4k_gemm / x_q6k_gemm (W@0, x@8, dig@16, y@24, T@32, N@36, K@40, ks@44) */
#define INV_QGEMM(fn)                                                       \
    static void inv_##fn(const void *packed)                               \
    {                                                                      \
        const uint8_t *b = (const uint8_t *)packed;                        \
        fn(PTR(b, 0, const uint8_t *), PTR(b, 8, const float *),           \
           PTR(b, 16, const uint8_t *), PTR(b, 24, float *), INT(b, 32),   \
           INT(b, 36), INT(b, 40), INT(b, 44));                            \
    }

INV_QGEMM(x_q4k_gemm)
INV_QGEMM(x_q6k_gemm)

/* x_ce_p1_tile(A@0, B@8, Z@16, M@24, N@28, K@32, y@40, off@48, P@56, zy@64) */
static void inv_x_ce_p1_tile(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_ce_p1_tile(PTR(b, 0, const float *), PTR(b, 8, const float *), PTR(b, 16, float *),
                 INT(b, 24), INT(b, 28), INT(b, 32), PTR(b, 40, const int *), INT(b, 48),
                 PTR(b, 56, float *), PTR(b, 64, float *));
}

/* x_lse_fold(P@0, rows@8, T@12, mx@16, s@24, fin@32) */
static void inv_x_lse_fold(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_lse_fold(PTR(b, 0, const float *), INT(b, 8), INT(b, 12), PTR(b, 16, float *),
               PTR(b, 24, float *), PTR(b, 32, float *));
}

static const struct kuda_sim_kernel x_kernels[] = {
    { "x_gemm_nt",       6, { 8, 8, 8, 4, 4, 4 },    inv_x_gemm_nt, 0 },
    { "x_gemm_nn_acc",   6, { 8, 8, 8, 4, 4, 4 },    inv_x_gemm_nn_acc, 0 },
    { "x_gemm_tn",       6, { 8, 8, 8, 4, 4, 4 },    inv_x_gemm_tn, 0 },
    { "x_lse_acc",       5, { 8, 4, 4, 8, 8 },       inv_x_lse_acc, 0 },
    { "x_gather",        7, { 8, 4, 4, 8, 4, 4, 8 }, inv_x_gather, 0 },
    { "x_softmax_scale", 5, { 8, 4, 4, 8, 8 },       inv_x_softmax_scale, 0 },
    { "x_scatter_add",   7, { 8, 4, 4, 8, 4, 4, 8 }, inv_x_scatter_add, 0 },
    { "x_scatter_set",   7, { 8, 4, 4, 8, 4, 4, 8 }, inv_x_scatter_set, 0 },
    { "x_attn_split",   13, { 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 8, 4, 8 }, inv_x_attn_split, 0 },
    { "x_q4k_mv",       15, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4, 4, 4, 8, 4 }, inv_x_q4k_mv, 0 },
    { "x_q6k_mv",       15, { 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 4, 4, 4, 8, 4 }, inv_x_q6k_mv, 0 },
    { "x_argmax",        4, { 8, 4, 8, 8 },          inv_x_argmax, 0 },
    { "x_gemm_nt_tile",  6, { 8, 8, 8, 4, 4, 4 },    inv_x_gemm_nt_tile, 0 },
    { "x_gemm_nn_acc_tile", 6, { 8, 8, 8, 4, 4, 4 }, inv_x_gemm_nn_acc_tile, 0 },
    { "x_gemm_tn_tile",  6, { 8, 8, 8, 4, 4, 4 },    inv_x_gemm_tn_tile, 0 },
    { "x_xquant",        4, { 8, 8, 4, 4 },          inv_x_xquant, 0 },
    { "x_q4k_gemm",      8, { 8, 8, 8, 8, 4, 4, 4, 4 }, inv_x_q4k_gemm, 0 },
    { "x_q6k_gemm",      8, { 8, 8, 8, 8, 4, 4, 4, 4 }, inv_x_q6k_gemm, 0 },
    { "x_ce_p1_tile",   10, { 8, 8, 8, 4, 4, 4, 8, 4, 8, 8 }, inv_x_ce_p1_tile, 0 },
    { "x_lse_fold",      6, { 8, 4, 4, 8, 8, 8 },    inv_x_lse_fold, 0 },
};

const struct kuda_sim_module kuda_sim_module_ops_x = {
    KUDA_SIM_MODULE_MAGIC,
    sizeof(x_kernels) / sizeof(x_kernels[0]),
    x_kernels,
};
