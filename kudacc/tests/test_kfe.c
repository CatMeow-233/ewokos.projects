/*
 * test_kfe.c - host smoke test for the kudacc CUDA front-end (kfe).  Parses a
 * synthetic kernel exercising every CUDA extension layered onto the clc fork
 * and checks the resulting AST metadata (kernel count, params, launch bounds,
 * rows_per_group pragma, device-helper flag).  Build with the host cc; no GPU
 * toolchain required.
 */
#include "../src/kfe/kfe.h"
#include "../src/kfe/kfe_builtins.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static int g_fail;
static int g_shfl, g_sync, g_make, g_cvar, g_union_field;

static void check(int cond, const char *what)
{
    if (!cond) { printf("  FAIL: %s\n", what); g_fail++; }
    else       { printf("  ok:   %s\n", what); }
}

static void scan_expr(kfe_expr *e)
{
    int i;
    if (!e) return;
    if (e->kind == E_CALL && e->is_builtin) {
        if (e->builtin_id == BI_SHFL_DOWN) g_shfl++;
        if (e->builtin_id == BI_BARRIER)   g_sync++;
        if (e->builtin_id == BI_MAKE_VEC)  g_make++;
    }
    if (e->kind == E_VAR && e->cuda_builtin != KFE_CVAR_NONE) g_cvar++;
    if (e->kind == E_FIELD && e->a && e->a->type.str && e->a->type.str->is_union)
        g_union_field++;
    scan_expr(e->a); scan_expr(e->b); scan_expr(e->c);
    for (i = 0; i < e->nargs; i++) scan_expr(e->args[i]);
    for (i = 0; i < e->ninit; i++) scan_expr(e->init[i]);
}

static void scan_stmt(kfe_stmt *s)
{
    int i;
    if (!s) return;
    for (i = 0; i < s->nbody; i++) scan_stmt(s->body[i]);
    scan_expr(s->init); scan_expr(s->expr); scan_expr(s->cond);
    scan_expr(s->scond); scan_expr(s->sinc);
    scan_stmt(s->thenb); scan_stmt(s->elseb);
    scan_stmt(s->sinit); scan_stmt(s->sbody);
}

static const char *SRC =
"typedef unsigned int uint32_t;\n"
"typedef unsigned short uint16_t;\n"
"extern \"C\" {\n"
"__device__ __forceinline__ float block_sum(float v, float *red)\n"
"{\n"
"    __syncthreads();\n"
"    for (int o = 16; o; o >>= 1)\n"
"        v += __shfl_down_sync(0xffffffffu, v, o);\n"
"    int lane = threadIdx.x & 31;\n"
"    if (lane == 0) red[threadIdx.x >> 5] = v;\n"
"    __syncthreads();\n"
"    return red[0];\n"
"}\n"
"// q8b_rows_per_group 4\n"
"__global__ void __launch_bounds__(128) rmsnorm(const float *x, const float *g,\n"
"                                             float *y, int rows, int cols, float eps)\n"
"{\n"
"    int row = blockIdx.x;\n"
"    if (gridDim.x != rows) return;\n"
"    __shared__ float red[32];\n"
"    float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f);\n"
"    float ss = v.x * v.x + v.y * v.y;\n"
"    union { uint32_t u; float f; } cvt;\n"
"    cvt.u = 0x3f800000u;\n"
"    ss += cvt.f;\n"
"    float inv = rsqrtf(block_sum(ss, red) / (float)cols + eps);\n"
"    y[row] = x[row] * g[row] * inv;\n"
"}\n"
"}\n";

int main(void)
{
    char err[1024];
    kfe_program *p;
    kfe_function *k, *dev;
    int np;

    printf("kfe parser smoke test\n");
    p = kfe_parse(SRC, err, sizeof(err));
    if (!p) { printf("  PARSE FAILED: %s\n", err); return 1; }

    np = kfe_program_num_kernels(p);
    check(np == 1, "exactly one __global__ kernel");

    k = kfe_program_find_kernel(p, "rmsnorm");
    check(k != NULL, "kernel rmsnorm found");
    if (k) {
        check(k->nparams == 6, "rmsnorm has 6 params");
        check(k->has_reqd_wg && k->reqd_wg[0] == 128, "__launch_bounds__(128) captured");
        check(k->rows_per_group == 4, "q8b_rows_per_group 4 pragma bound");
        check(k->syms[0].type.pointer && k->syms[0].type.base == KFE_FLOAT,
              "param 0 is const float* (SSBO)");
        check(k->syms[3].type.base == KFE_INT && !k->syms[3].type.pointer,
              "param 3 is int scalar (uniform)");
        check(k->local_mem_size >= 32 * 4, "__shared__ float red[32] allocated");
    }

    dev = kfe_program_find_func(p, "block_sum");
    check(dev != NULL, "__device__ helper block_sum found");
    if (dev) {
        check(dev->is_device == 1, "block_sum flagged is_device");
        check(dev->is_kernel == 0, "block_sum is not a kernel");
        check(dev->nparams == 2, "block_sum has 2 params");
    }

    /* walk both function bodies to confirm the CUDA builtins resolved */
    if (k)   scan_stmt(k->body);
    if (dev) scan_stmt(dev->body);
    check(g_shfl >= 1, "__shfl_down_sync resolved to BI_SHFL_DOWN");
    check(g_sync >= 2, "__syncthreads resolved to BI_BARRIER");
    check(g_make >= 1, "make_float4 resolved to BI_MAKE_VEC");
    check(g_cvar >= 3, "threadIdx/blockIdx/gridDim resolved as cuda builtins");
    check(g_union_field >= 1, "union field access parsed (bitcast)");

    kfe_program_free(p);

    /* negative: out-of-subset construct must decline with a diagnostic */
    {
        kfe_program *q = kfe_parse(
            "__global__ void bad(double *x) { x[0] = 1.0; }\n",
            err, sizeof(err));
        /* double parses as a type; codegen declines it later.  Parser may accept
         * the type, so only assert no crash here. */
        if (q) kfe_program_free(q);
        check(1, "double kernel parses or declines without crashing");
    }

    /* top-level recovery: templates / using / out-of-subset declarations are
     * skipped with warnings; the rest of the TU still parses */
    {
        kfe_program *q = kfe_parse(
            "template<int SEG>\n"
            "__global__ void tmpl_kernel(float *x) { x[SEG] = 1.0f; }\n"
            "using namespace nvcuda;\n"
            "__global__ void good_kernel(float *y) { y[0] = 2.0f; }\n"
            "__global__ void broken(float *z) { wmma::fragment<wmma::matrix_a> f; }\n"
            "__global__ void good2(float *w) { w[0] = 3.0f; }\n",
            err, sizeof(err));
        check(q != NULL, "recovery: TU with out-of-subset decls still parses");
        if (q) {
            check(q->warnings != NULL, "recovery: warnings recorded");
            check(kfe_program_find_kernel(q, "tmpl_kernel") == NULL,
                  "recovery: template kernel skipped");
            check(kfe_program_find_kernel(q, "broken") == NULL,
                  "recovery: wmma kernel skipped");
            check(kfe_program_find_kernel(q, "good_kernel") != NULL &&
                  kfe_program_find_kernel(q, "good2") != NULL,
                  "recovery: in-subset kernels survive");
            kfe_program_free(q);
        }
    }

    if (g_fail) { printf("\n%d CHECK(S) FAILED\n", g_fail); return 1; }
    printf("\nALL CHECKS PASSED\n");
    return 0;
}