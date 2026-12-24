/*
 * null_cuda.c - a libcuda.so.1 stand-in whose calls do nothing.
 *
 * Every entry point returns CUDA_SUCCESS at once and fills its outputs with
 * dummy handles, so a benchmark linked against it measures only the host
 * overhead of the layer above (C shim or kuda-cuda), not of any driver.
 * cuFuncGetParamInfo reports the vec_add layout (8, 8, 8, 4 bytes) for
 * every function, which is what tests/c/bench_launch.c launches.
 *
 * NULL_CUDA_FILL=<sd> (a positive number; unset or 0 = off): every
 * device-to-host copy of 64 KiB or more is filled with the same fixed table
 * of normal deviates (standard deviation sd) as floats, so an engine reading
 * back logits sees distinct, non-zero values (the same on every token)
 * instead of the zeros it otherwise leaves untouched.  Used to measure the
 * sampler's host cost (llm/experimental/README.md 4.8).
 */
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define API __attribute__((visibility("default")))

typedef unsigned long long dptr;

static char handles[4096];
static size_t next_handle;
static dptr next_addr = 0x100000;

static void *handle(void)
{
    next_handle = (next_handle + 16) % sizeof(handles);
    return handles + next_handle;
}

API int cuInit(unsigned f) { (void)f; return 0; }
API int cuDeviceGetCount(int *n) { *n = 1; return 0; }
API int cuDeviceGet(int *d, int o) { (void)o; *d = 0; return 0; }
API int cuDeviceGetName(char *s, int n, int d) { (void)d; strncpy(s, "null", (size_t)n); return 0; }
API int cuDeviceGetAttribute(int *v, int a, int d) { (void)a; (void)d; *v = 1; return 0; }
API int cuDevicePrimaryCtxSetFlags_v2(int d, unsigned f) { (void)d; (void)f; return 0; }
API int cuDevicePrimaryCtxSetFlags(int d, unsigned f) { (void)d; (void)f; return 0; }
API int cuDevicePrimaryCtxRetain(void **c, int d) { (void)d; *c = handle(); return 0; }
API int cuDevicePrimaryCtxRelease_v2(int d) { (void)d; return 0; }
API int cuDevicePrimaryCtxRelease(int d) { (void)d; return 0; }
API int cuCtxSetCurrent(void *c) { (void)c; return 0; }
API int cuCtxSynchronize(void) { return 0; }
API int cuModuleLoad(void **m, const char *f) { (void)f; *m = handle(); return 0; }
API int cuModuleUnload(void *m) { (void)m; return 0; }
API int cuModuleGetFunction(void **f, void *m, const char *n) { (void)m; (void)n; *f = handle(); return 0; }
API int cuFuncGetAttribute(int *v, int a, void *f) { (void)a; (void)f; *v = 0; return 0; }
API int cuFuncGetParamInfo(void *f, size_t i, size_t *off, size_t *size)
{
    static const size_t sz[4] = { 8, 8, 8, 4 };
    (void)f;
    if (i >= 4)
        return 1;
    *off = i * 8;
    *size = sz[i];
    return 0;
}
API int cuOccupancyMaxActiveBlocksPerMultiprocessor(int *n, void *f, int b, size_t s)
{
    (void)f; (void)b; (void)s;
    *n = 1;
    return 0;
}
API int cuMemAlloc_v2(dptr *p, size_t n) { *p = next_addr; next_addr += (n + 255) & ~(size_t)255; return 0; }
API int cuMemAlloc(dptr *p, size_t n) { return cuMemAlloc_v2(p, n); }
API int cuMemFree_v2(dptr p) { (void)p; return 0; }
API int cuMemFree(dptr p) { (void)p; return 0; }
API int cuMemHostAlloc(void **p, size_t n, unsigned f) { (void)f; *p = malloc(n); return *p ? 0 : 2; }
API int cuMemFreeHost(void *p) { free(p); return 0; }
API int cuMemsetD32_v2(dptr d, unsigned v, size_t n) { (void)d; (void)v; (void)n; return 0; }
API int cuMemsetD32(dptr d, unsigned v, size_t n) { (void)d; (void)v; (void)n; return 0; }
API int cuMemcpyHtoD_v2(dptr d, const void *s, size_t n) { (void)d; (void)s; (void)n; return 0; }
API int cuMemcpyHtoD(dptr d, const void *s, size_t n) { (void)d; (void)s; (void)n; return 0; }
API int cuMemcpyHtoDAsync_v2(dptr d, const void *s, size_t n, void *st) { (void)d; (void)s; (void)n; (void)st; return 0; }
/* NULL_CUDA_FILL: a fixed table, built once, copied into large read-backs */
static float *fill_tab;
static size_t fill_n;
static int fill_state;  /* 0 not read yet, 1 off, 2 on */
static double fill_sd;

static void fill_readback(void *d, size_t n)
{
    if (fill_state == 0) {
        const char *v = getenv("NULL_CUDA_FILL");
        fill_sd = v ? strtod(v, NULL) : 0.0;
        fill_state = fill_sd > 0 ? 2 : 1;
    }
    if (fill_state != 2 || n < 65536)
        return;
    size_t m = n / sizeof(float);
    if (m > fill_n) {
        float *t = realloc(fill_tab, m * sizeof(float));
        if (!t)
            return;
        /* xorshift64 + Box-Muller: deterministic, no libm beyond log/cos */
        unsigned long long x = 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < m; i += 2) {
            double u[2];
            for (int k = 0; k < 2; k++) {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                u[k] = ((double)(x >> 11) + 0.5) / 9007199254740992.0;
            }
            double r = sqrt(-2.0 * log(u[0])) * fill_sd;
            t[i] = (float)(r * cos(6.283185307179586 * u[1]));
            if (i + 1 < m)
                t[i + 1] = (float)(r * sin(6.283185307179586 * u[1]));
        }
        fill_tab = t;
        fill_n = m;
    }
    memcpy(d, fill_tab, m * sizeof(float));
}

API int cuMemcpyDtoH_v2(void *d, dptr s, size_t n) { (void)s; fill_readback(d, n); return 0; }
API int cuMemcpyDtoH(void *d, dptr s, size_t n) { (void)s; fill_readback(d, n); return 0; }
API int cuMemcpyDtoD_v2(dptr d, dptr s, size_t n) { (void)d; (void)s; (void)n; return 0; }
API int cuMemcpyDtoD(dptr d, dptr s, size_t n) { (void)d; (void)s; (void)n; return 0; }
API int cuLaunchKernel(void *f, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e,
                       unsigned g, unsigned s, void *st, void **p, void **x)
{
    (void)f; (void)a; (void)b; (void)c; (void)d; (void)e; (void)g; (void)s; (void)st; (void)p; (void)x;
    return 0;
}
/* The C bridge's kb_launch_pdl (KUDA_B1_PDL=1); same no-op. */
API int cuLaunchKernelEx(const void *cfg, void *f, void **p, void **x)
{
    (void)cfg; (void)f; (void)p; (void)x;
    return 0;
}
API int cuEventCreate(void **e, unsigned f) { (void)f; *e = handle(); return 0; }
API int cuEventRecord(void *e, void *s) { (void)e; (void)s; return 0; }
API int cuEventSynchronize(void *e) { (void)e; return 0; }
API int cuEventDestroy_v2(void *e) { (void)e; return 0; }
API int cuGraphCreate(void **g, unsigned f) { (void)f; *g = handle(); return 0; }
API int cuGraphDestroy(void *g) { (void)g; return 0; }
API int cuGraphAddKernelNode_v2(void **n, void *g, void *const *d, size_t nd, const void *p)
{
    (void)g; (void)d; (void)nd; (void)p;
    *n = handle();
    return 0;
}
API int cuGraphAddMemcpyNode(void **n, void *g, void *const *d, size_t nd, const void *p, void *c)
{
    (void)g; (void)d; (void)nd; (void)p; (void)c;
    *n = handle();
    return 0;
}
API int cuGraphAddMemsetNode(void **n, void *g, void *const *d, size_t nd, const void *p, void *c)
{
    (void)g; (void)d; (void)nd; (void)p; (void)c;
    *n = handle();
    return 0;
}
API int cuGraphInstantiateWithFlags(void **x, void *g, unsigned long long f) { (void)g; (void)f; *x = handle(); return 0; }
API int cuGraphExecKernelNodeSetParams_v2(void *x, void *n, const void *p) { (void)x; (void)n; (void)p; return 0; }
API int cuGraphExecMemcpyNodeSetParams(void *x, void *n, const void *p, void *c) { (void)x; (void)n; (void)p; (void)c; return 0; }
API int cuGraphExecMemsetNodeSetParams(void *x, void *n, const void *p, void *c) { (void)x; (void)n; (void)p; (void)c; return 0; }
API int cuGraphLaunch(void *x, void *s) { (void)x; (void)s; return 0; }
API int cuGraphExecDestroy(void *x) { (void)x; return 0; }
API int cuGetErrorString(int e, const char **s) { (void)e; *s = "null driver"; return 0; }
