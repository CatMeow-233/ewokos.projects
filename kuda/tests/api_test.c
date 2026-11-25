/*
 * api_test.c - driver-API regression test on the CPU sim backend: object
 * lifetime (stale handles, context-destroy cascade), device memory range
 * validation, launch limits and parameter passing, occupancy against NVIDIA
 * reference values, image rejection paths and error codes.  Built and run by tests/run_sim_tests.sh (also under
 * AddressSanitizer: every stale-handle check must be rejected without
 * touching freed memory).
 */
#include <kuda.h>
#include <kuda_sim.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int checks, failures;

#define CHECK(x) do { \
    checks++; \
    if (!(x)) { \
        failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
    } \
} while (0)

#define EXPECT(call, want) do { \
    CUresult r_ = (call); \
    checks++; \
    if (r_ != (want)) { \
        failures++; \
        printf("FAIL %s:%d: %s = %d, want %s\n", __FILE__, __LINE__, #call, \
               (int)r_, #want); \
    } \
} while (0)

#define KB 1024

static int whole_calls, thread_calls;
static struct { signed char a; short b; int c; long long d; } mixed_got;

static void inv_whole(const void *p) { (void)p; whole_calls++; }
static void inv_thread(const void *p) { (void)p; thread_calls++; }

static void inv_mixed(const void *p)
{
    const unsigned char *b = (const unsigned char *)p;
    memcpy(&mixed_got.a, b + 0, 1);
    memcpy(&mixed_got.b, b + 2, 2);
    memcpy(&mixed_got.c, b + 4, 4);
    memcpy(&mixed_got.d, b + 8, 8);
}

static const struct kuda_sim_kernel test_kernels[] = {
    { "whole",  0, { 0 },          inv_whole,  KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "thread", 0, { 0 },          inv_thread, 0 },
    { "mixed",  4, { 1, 2, 4, 8 }, inv_mixed,  0 },
};
static const struct kuda_sim_module test_module = {
    KUDA_SIM_MODULE_MAGIC, 3, test_kernels,
};

static const struct kuda_sim_kernel bad_kernels[] = {
    { "bad", 1, { 3 }, inv_whole, 0 },
};
static const struct kuda_sim_module bad_module = {
    KUDA_SIM_MODULE_MAGIC, 1, bad_kernels,
};

static void test_device(CUdevice dev)
{
    int v = 0;
    EXPECT(kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev), KUDA_SUCCESS);
    CHECK(v == 163 * KB);
    EXPECT(kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev), KUDA_SUCCESS);
    CHECK(v == 164 * KB);
    EXPECT(kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, dev), KUDA_SUCCESS);
    CHECK(v == KB);
    EXPECT(kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev), KUDA_SUCCESS);
    CHECK(v == 48 * KB);
    EXPECT(kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, dev), KUDA_SUCCESS);
    CHECK(v == 64);
    EXPECT(kuDeviceGetAttribute(&v, (CUdevice_attribute)9999, dev), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuDeviceGetAttribute(&v, KU_DEVICE_ATTRIBUTE_WARP_SIZE, dev + 1), KUDA_ERROR_INVALID_DEVICE);

    const char *s = NULL;
    EXPECT(kuGetErrorName(KUDA_ERROR_INVALID_HANDLE, &s), KUDA_SUCCESS);
    CHECK(s && strcmp(s, "KUDA_ERROR_INVALID_HANDLE") == 0);
    EXPECT(kuGetErrorName(KUDA_ERROR_FILE_NOT_FOUND, &s), KUDA_SUCCESS);
    CHECK(s && strcmp(s, "KUDA_ERROR_FILE_NOT_FOUND") == 0);
    EXPECT(kuGetErrorString((CUresult)12345, &s), KUDA_ERROR_INVALID_VALUE);
}

static void test_memory(void)
{
    CUdeviceptr d = 0, e = 0;
    size_t free0 = 0, free1 = 0, total = 0;
    unsigned char host[64], back[64];
    for (int i = 0; i < 64; i++)
        host[i] = (unsigned char)(i + 1);

    EXPECT(kuMemGetInfo(&free0, &total), KUDA_SUCCESS);
    EXPECT(kuMemAlloc(&d, 0), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemAlloc(&d, total + 1), KUDA_ERROR_OUT_OF_MEMORY);
    EXPECT(kuMemAlloc(&d, 64), KUDA_SUCCESS);
    EXPECT(kuMemGetInfo(&free1, &total), KUDA_SUCCESS);
    CHECK(free0 - free1 == 64);

    EXPECT(kuMemcpyHtoD(d, host, 64), KUDA_SUCCESS);
    EXPECT(kuMemcpyHtoD(d, host, 65), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemcpyHtoD(d + 32, host, 32), KUDA_SUCCESS);
    EXPECT(kuMemcpyHtoD(d + 32, host, 33), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemcpyHtoD(d, host, 64), KUDA_SUCCESS);
    EXPECT(kuMemcpyDtoH(back, d, 65), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemcpyDtoH(back, (CUdeviceptr)(uintptr_t)host, 8), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemcpyDtoH(back, d, 64), KUDA_SUCCESS);
    CHECK(memcmp(back, host, 64) == 0);

    /* overlapping device-to-device copy must behave like memmove */
    EXPECT(kuMemcpyDtoD(d + 8, d, 56), KUDA_SUCCESS);
    EXPECT(kuMemcpyDtoH(back, d, 64), KUDA_SUCCESS);
    CHECK(memcmp(back + 8, host, 56) == 0 && memcmp(back, host, 8) == 0);
    EXPECT(kuMemcpyDtoD(d + 8, d, 57), KUDA_ERROR_INVALID_VALUE);

    EXPECT(kuMemsetD32(d + 2, 0x11223344u, 1), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemsetD32(d, 0x11223344u, 17), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemsetD32(d, 0x11223344u, (size_t)-1 / 2), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemsetD32(d, 0x11223344u, 16), KUDA_SUCCESS);
    EXPECT(kuMemsetD8(d + 60, 0xab, 5), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemsetD8(d + 60, 0xab, 4), KUDA_SUCCESS);
    unsigned int words[16];
    EXPECT(kuMemcpyDtoH(words, d, 64), KUDA_SUCCESS);
    CHECK(words[0] == 0x11223344u && words[14] == 0x11223344u &&
          words[15] == 0xababababu);

    /* frees: interior pointer, foreign pointer, double free */
    EXPECT(kuMemAlloc(&e, 16), KUDA_SUCCESS);
    EXPECT(kuMemFree(d + 8), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemFree((CUdeviceptr)(uintptr_t)host), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemFree(0), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemFree(d), KUDA_SUCCESS);
    EXPECT(kuMemFree(d), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemcpyDtoH(back, d, 8), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemFree(e), KUDA_SUCCESS);
    EXPECT(kuMemGetInfo(&free1, &total), KUDA_SUCCESS);
    CHECK(free1 == free0);
}

static void test_launch(const char *ops_path)
{
    enum { N = 100 };
    CUmodule mod = NULL;
    CUfunction f = NULL, f2 = NULL, bad = NULL;
    CUdeviceptr da = 0, db = 0, dc = 0;
    float a[N], b[N], c[N];
    int n = N, v = 0;

    EXPECT(kuModuleLoad(&mod, "tests/no_such_file.cubin"), KUDA_ERROR_FILE_NOT_FOUND);
    EXPECT(kuModuleLoad(&mod, ops_path), KUDA_SUCCESS);
    EXPECT(kuModuleGetFunction(&f, mod, "vec_add"), KUDA_SUCCESS);
    EXPECT(kuModuleGetFunction(&f2, mod, "vec_add"), KUDA_SUCCESS);
    CHECK(f && f == f2);
    EXPECT(kuModuleGetFunction(&bad, mod, "no_such_kernel"), KUDA_ERROR_NOT_FOUND);

    for (int i = 0; i < N; i++) {
        a[i] = (float)i;
        b[i] = (float)(2 * i);
    }
    EXPECT(kuMemAlloc(&da, sizeof(a)), KUDA_SUCCESS);
    EXPECT(kuMemAlloc(&db, sizeof(b)), KUDA_SUCCESS);
    EXPECT(kuMemAlloc(&dc, sizeof(c)), KUDA_SUCCESS);
    EXPECT(kuMemcpyHtoD(da, a, sizeof(a)), KUDA_SUCCESS);
    EXPECT(kuMemcpyHtoD(db, b, sizeof(b)), KUDA_SUCCESS);
    EXPECT(kuMemsetD8(dc, 0, sizeof(c)), KUDA_SUCCESS);
    void *params[] = { &da, &db, &dc, &n };

    /* kernelParams path */
    EXPECT(kuLaunchKernel(f, 4, 1, 1, 32, 1, 1, 0, NULL, params, NULL), KUDA_SUCCESS);
    EXPECT(kuMemcpyDtoH(c, dc, sizeof(c)), KUDA_SUCCESS);
    int ok = 1;
    for (int i = 0; i < N; i++)
        ok &= c[i] == (float)(3 * i);
    CHECK(ok);

    /* extra-buffer path: caller-packed window, shorter than the cbank window */
    unsigned char packed[28];
    size_t packed_size = sizeof(packed);
    memcpy(packed + 0, &db, 8);
    memcpy(packed + 8, &db, 8);
    memcpy(packed + 16, &dc, 8);
    memcpy(packed + 24, &n, 4);
    void *extra[] = { KU_LAUNCH_PARAM_BUFFER_POINTER, packed,
                      KU_LAUNCH_PARAM_BUFFER_SIZE, &packed_size,
                      KU_LAUNCH_PARAM_END };
    EXPECT(kuLaunchKernel(f, 4, 1, 1, 32, 1, 1, 0, NULL, NULL, extra), KUDA_SUCCESS);
    EXPECT(kuMemcpyDtoH(c, dc, sizeof(c)), KUDA_SUCCESS);
    ok = 1;
    for (int i = 0; i < N; i++)
        ok &= c[i] == (float)(4 * i);
    CHECK(ok);

    void *extra_nosize[] = { KU_LAUNCH_PARAM_BUFFER_POINTER, packed,
                             KU_LAUNCH_PARAM_END };
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, extra_nosize), KUDA_ERROR_INVALID_VALUE);
    size_t too_big = 4096;
    void *extra_big[] = { KU_LAUNCH_PARAM_BUFFER_POINTER, packed,
                          KU_LAUNCH_PARAM_BUFFER_SIZE, &too_big,
                          KU_LAUNCH_PARAM_END };
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, extra_big), KUDA_ERROR_INVALID_VALUE);
    void *extra_tag[] = { (void *)0x7, packed, KU_LAUNCH_PARAM_END };
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, extra_tag), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(NULL, 1, 1, 1, 1, 1, 1, 0, NULL, params, NULL), KUDA_ERROR_INVALID_HANDLE);

    /* grid/block limits (sm_87: block 1024x1024x64, 1024 threads) */
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 16, 1, 64, 0, NULL, params, NULL), KUDA_SUCCESS);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1, 1, 65, 0, NULL, params, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1024, 2, 1, 0, NULL, params, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1025, 1, 1, 0, NULL, params, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(f, 0, 1, 1, 32, 1, 1, 0, NULL, params, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(f, 1, 65536, 1, 32, 1, 1, 0, NULL, params, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 32, 0, 1, 0, NULL, params, NULL), KUDA_ERROR_INVALID_VALUE);

    /* dynamic shared memory: default limit is the 48KB budget minus static,
     * raised explicitly up to the opt-in maximum */
    EXPECT(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f), KUDA_SUCCESS);
    CHECK(v == 0);
    EXPECT(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, f), KUDA_SUCCESS);
    CHECK(v == 48 * KB);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 48 * KB, NULL, params, NULL), KUDA_SUCCESS);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 48 * KB + 1, NULL, params, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0xffffffffu, NULL, params, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuFuncSetAttribute(f, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 163 * KB + 1), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuFuncSetAttribute(f, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, -1), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuFuncSetAttribute(f, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 163 * KB), KUDA_SUCCESS);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 163 * KB, NULL, params, NULL), KUDA_SUCCESS);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 163 * KB + 1, NULL, params, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuFuncSetAttribute(f, (CUfunction_attribute)77, 0), KUDA_ERROR_INVALID_VALUE);

    /* a kernel with static shared memory: the static part counts */
    CUfunction ft = NULL;
    int stat = 0;
    EXPECT(kuModuleGetFunction(&ft, mod, "tiled_gemm"), KUDA_SUCCESS);
    EXPECT(kuFuncGetAttribute(&stat, KU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, ft), KUDA_SUCCESS);
    CHECK(stat > 0);
    EXPECT(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ft), KUDA_SUCCESS);
    CHECK(v == 48 * KB - stat);
    EXPECT(kuFuncSetAttribute(ft, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 163 * KB - stat + 1), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuFuncSetAttribute(ft, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 163 * KB - stat), KUDA_SUCCESS);

    /* unloading the module invalidates its function handles */
    EXPECT(kuModuleUnload(mod), KUDA_SUCCESS);
    EXPECT(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_NUM_REGS, f), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuFuncSetAttribute(f, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 0), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, NULL, params, NULL), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuOccupancyMaxActiveBlocksPerMultiprocessor(&v, f, 256, 0), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuModuleGetFunction(&f2, mod, "vec_add"), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuModuleUnload(mod), KUDA_ERROR_INVALID_VALUE);

    EXPECT(kuMemFree(da), KUDA_SUCCESS);
    EXPECT(kuMemFree(db), KUDA_SUCCESS);
    EXPECT(kuMemFree(dc), KUDA_SUCCESS);
}

static size_t smem_per_thread(int block_size)
{
    return (size_t)block_size * 64;
}

/* Expected values are the output of NVIDIA's occupancy calculator
 * (kuda_occupancy.h) for the sm_87 device properties and each kernel's
 * register count / static shared memory in cubin/ops.cubin. */
static void test_occupancy(const char *ops_path)
{
    static const struct {
        const char *kernel;
        int max_dyn;      /* kuFuncSetAttribute value, -1 = default */
        int block;
        size_t dyn;
        int blocks;
    } active[] = {
        { "vec_add", -1, 1, 0, 16 },
        { "vec_add", -1, 96, 0, 16 },
        { "vec_add", -1, 160, 0, 9 },
        { "vec_add", -1, 224, 0, 6 },
        { "vec_add", -1, 352, 0, 4 },
        { "vec_add", -1, 700, 0, 2 },
        { "vec_add", -1, 1024, 0, 1 },
        { "vec_add", -1, 1025, 0, 0 },
        { "vec_add", -1, 96, 20000, 7 },
        { "vec_add", -1, 224, 40960, 4 },
        { "vec_add", -1, 700, 40960, 2 },
        { "vec_add", -1, 96, 48 * KB + 1, 0 },
        { "vec_add", 100 * KB, 96, 40960, 4 },
        { "tiled_gemm", -1, 96, 0, 5 },
        { "tiled_gemm", -1, 96, 40960, 0 },
        { "tiled_gemm", -1, 224, 40960, 0 },
        { "tiled_gemm", 100 * KB, 1, 40960, 2 },
        { "wmma_gemm", -1, 33, 0, 8 },
        { "wmma_gemm", -1, 96, 0, 5 },
        { "wmma_gemm", -1, 160, 0, 3 },
        { "wmma_gemm", -1, 224, 0, 2 },
        { "wmma_gemm", -1, 352, 0, 1 },
        { "wmma_gemm", -1, 700, 0, 0 },
        { "wmma_gemm", -1, 224, 20000, 2 },
        { "wmma_gemm", -1, 96, 40960, 4 },
    };
    static const struct {
        const char *kernel;
        int limit;
        int use_callback;
        int grid, block;
    } potential[] = {
        { "vec_add", 0, 0, 16, 768 },
        { "vec_add", 100, 0, 128, 96 },
        { "vec_add", 500, 0, 32, 384 },
        { "tiled_gemm", 0, 0, 8, 512 },
        { "tiled_gemm", 0, 1, 16, 256 },
        { "wmma_gemm", 0, 0, 8, 512 },
        { "wmma_gemm", 100, 0, 64, 64 },
        { "wmma_gemm", 500, 1, 16, 256 },
    };
    CUmodule mod = NULL;
    CUfunction f = NULL;
    int n = -1, g = -1, b = -1;

    EXPECT(kuModuleLoad(&mod, ops_path), KUDA_SUCCESS);
    for (unsigned i = 0; i < sizeof(potential) / sizeof(potential[0]); i++) {
        EXPECT(kuModuleGetFunction(&f, mod, potential[i].kernel), KUDA_SUCCESS);
        EXPECT(kuOccupancyMaxPotentialBlockSize(&g, &b, f,
                   potential[i].use_callback ? smem_per_thread : NULL, 0,
                   potential[i].limit), KUDA_SUCCESS);
        checks++;
        if (g != potential[i].grid || b != potential[i].block) {
            failures++;
            printf("FAIL occupancy potential %s limit=%d cb=%d: (%d,%d) want (%d,%d)\n",
                   potential[i].kernel, potential[i].limit,
                   potential[i].use_callback, g, b, potential[i].grid,
                   potential[i].block);
        }
    }
    for (unsigned i = 0; i < sizeof(active) / sizeof(active[0]); i++) {
        EXPECT(kuModuleGetFunction(&f, mod, active[i].kernel), KUDA_SUCCESS);
        if (active[i].max_dyn >= 0)
            EXPECT(kuFuncSetAttribute(f, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      active[i].max_dyn), KUDA_SUCCESS);
        EXPECT(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f, active[i].block,
                                                           active[i].dyn), KUDA_SUCCESS);
        checks++;
        if (n != active[i].blocks) {
            failures++;
            printf("FAIL occupancy active %s max_dyn=%d block=%d dyn=%zu: %d want %d\n",
                   active[i].kernel, active[i].max_dyn, active[i].block,
                   active[i].dyn, n, active[i].blocks);
        }
    }
    EXPECT(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f, 0, 0), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuOccupancyMaxActiveBlocksPerMultiprocessor(NULL, f, 32, 0), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&n, f, 32, 0, 0x80), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuOccupancyMaxPotentialBlockSize(NULL, NULL, f, NULL, 0, 0), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuOccupancyMaxPotentialBlockSize(&g, &b, f, NULL, 0, -1), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuModuleUnload(mod), KUDA_SUCCESS);
}

static void test_images(void)
{
    CUmodule mod = NULL;
    CUfunction f = NULL;
    CUdeviceptr d = 0;
    long long n = 1;
    int i0 = 0;
    float out = -1.0f;
    unsigned char garbage[128];
    memset(garbage, 0x5a, sizeof(garbage));

    EXPECT(kuModuleLoadData(&mod, garbage), KUDA_ERROR_INVALID_IMAGE);
    EXPECT(kuModuleLoadData(&mod, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuModuleLoad(&mod, "tests/fixtures/ops_compressed.fatbin"), KUDA_ERROR_NOT_SUPPORTED);
    EXPECT(kuModuleLoad(&mod, "tests/fixtures/kudatest.sm_75.cubin"), KUDA_ERROR_NO_BINARY_FOR_GPU);
    EXPECT(kuModuleLoadData(&mod, &bad_module), KUDA_ERROR_INVALID_IMAGE);

    EXPECT(kuMemAlloc(&d, 16 * sizeof(float)), KUDA_SUCCESS);
    EXPECT(kuMemsetD32(d, 0, 16), KUDA_SUCCESS);

    /* device globals / relocations do not matter to native twins, but a
     * kernel without a twin cannot run */
    EXPECT(kuModuleLoad(&mod, "tests/fixtures/reloc_probe.sm_87.cubin"), KUDA_SUCCESS);
    EXPECT(kuModuleGetFunction(&f, mod, "uses_global"), KUDA_SUCCESS);
    void *gparams[] = { &d, &i0 };
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, gparams, NULL), KUDA_ERROR_NOT_FOUND);
    EXPECT(kuModuleUnload(mod), KUDA_SUCCESS);

    /* same kernel name as a built-in twin, different parameter layout */
    EXPECT(kuModuleLoad(&mod, "tests/fixtures/abi_probe.sm_87.cubin"), KUDA_SUCCESS);
    EXPECT(kuModuleGetFunction(&f, mod, "vec_add"), KUDA_SUCCESS);
    void *vparams[] = { &d, &d, &d, &n };
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, vparams, NULL), KUDA_ERROR_NOT_SUPPORTED);
    EXPECT(kuModuleUnload(mod), KUDA_SUCCESS);
    EXPECT(kuMemcpyDtoH(&out, d, sizeof(out)), KUDA_SUCCESS);
    CHECK(out == 0.0f);
    EXPECT(kuMemFree(d), KUDA_SUCCESS);

    /* sim descriptor module: launch granularity and sub-word packing */
    EXPECT(kuModuleLoadData(&mod, &test_module), KUDA_SUCCESS);
    EXPECT(kuModuleGetFunction(&f, mod, "whole"), KUDA_SUCCESS);
    EXPECT(kuLaunchKernel(f, 3, 2, 1, 4, 2, 1, 0, NULL, NULL, NULL), KUDA_SUCCESS);
    CHECK(whole_calls == 1);
    EXPECT(kuModuleGetFunction(&f, mod, "thread"), KUDA_SUCCESS);
    EXPECT(kuLaunchKernel(f, 3, 2, 1, 4, 2, 1, 0, NULL, NULL, NULL), KUDA_SUCCESS);
    CHECK(thread_calls == 3 * 2 * 4 * 2);
    signed char pa = -7;
    short pb = -1234;
    int pc = 0x12345678;
    long long pd = 0x1122334455667788ll;
    void *mparams[] = { &pa, &pb, &pc, &pd };
    EXPECT(kuModuleGetFunction(&f, mod, "mixed"), KUDA_SUCCESS);
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, mparams, NULL), KUDA_SUCCESS);
    CHECK(mixed_got.a == pa && mixed_got.b == pb && mixed_got.c == pc &&
          mixed_got.d == pd);
    EXPECT(kuModuleUnload(mod), KUDA_SUCCESS);
}

static void test_streams_events(void)
{
    CUstream s = NULL;
    CUevent e0 = NULL, e1 = NULL, en = NULL;
    float ms = -1.0f;

    EXPECT(kuStreamCreate(&s, 0x80), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuStreamCreate(&s, KU_STREAM_NON_BLOCKING), KUDA_SUCCESS);
    EXPECT(kuStreamQuery(NULL), KUDA_SUCCESS);
    EXPECT(kuStreamSynchronize(NULL), KUDA_SUCCESS);
    EXPECT(kuStreamQuery(s), KUDA_SUCCESS);
    EXPECT(kuStreamSynchronize(s), KUDA_SUCCESS);

    EXPECT(kuEventCreate(&e0, 0x8), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuEventCreate(&e0, KU_EVENT_DEFAULT), KUDA_SUCCESS);
    EXPECT(kuEventCreate(&e1, KU_EVENT_BLOCKING_SYNC), KUDA_SUCCESS);
    EXPECT(kuEventCreate(&en, KU_EVENT_DISABLE_TIMING), KUDA_SUCCESS);
    EXPECT(kuEventElapsedTime(&ms, e0, e1), KUDA_ERROR_INVALID_HANDLE); /* not recorded */
    EXPECT(kuEventRecord(e0, s), KUDA_SUCCESS);
    EXPECT(kuEventRecord(e1, NULL), KUDA_SUCCESS);
    EXPECT(kuEventRecord(en, s), KUDA_SUCCESS);
    EXPECT(kuEventSynchronize(e1), KUDA_SUCCESS);
    EXPECT(kuEventQuery(e1), KUDA_SUCCESS);
    EXPECT(kuEventElapsedTime(&ms, e0, e1), KUDA_SUCCESS);
    CHECK(ms >= 0.0f);
    EXPECT(kuEventElapsedTime(&ms, e0, en), KUDA_ERROR_INVALID_HANDLE); /* no timing */
    EXPECT(kuEventElapsedTime(NULL, e0, e1), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuStreamWaitEvent(s, e0, 0), KUDA_SUCCESS);
    EXPECT(kuStreamWaitEvent(NULL, e0, 0), KUDA_SUCCESS);
    EXPECT(kuStreamWaitEvent(s, e0, 1), KUDA_ERROR_INVALID_VALUE);

    EXPECT(kuStreamDestroy(s), KUDA_SUCCESS);
    EXPECT(kuStreamDestroy(s), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuStreamSynchronize(s), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuStreamQuery(s), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventRecord(e0, s), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuStreamWaitEvent(s, e0, 0), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventDestroy(e0), KUDA_SUCCESS);
    EXPECT(kuEventDestroy(e0), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventRecord(e0, NULL), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventSynchronize(e0), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventElapsedTime(&ms, e0, e1), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuStreamDestroy(NULL), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventDestroy(NULL), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventDestroy(e1), KUDA_SUCCESS);
    EXPECT(kuEventDestroy(en), KUDA_SUCCESS);
}

/* Destroying a context takes its modules, functions, streams, events and
 * device memory with it; handles into it are rejected afterwards, and
 * handles of one context are not accepted while another is current. */
static void test_context_cascade(CUdevice dev, CUcontext ctx1, const char *ops_path)
{
    CUcontext ctx2 = NULL, cur = NULL;
    CUmodule m1 = NULL, m2 = NULL;
    CUfunction f1 = NULL, f2 = NULL;
    CUstream s1 = NULL, s2 = NULL;
    CUevent e2 = NULL;
    CUdeviceptr d1 = 0, d2 = 0;
    int n = 1, v = 0;
    float x = 0.0f;

    EXPECT(kuModuleLoad(&m1, ops_path), KUDA_SUCCESS);
    EXPECT(kuModuleGetFunction(&f1, m1, "vec_add"), KUDA_SUCCESS);
    EXPECT(kuStreamCreate(&s1, 0), KUDA_SUCCESS);
    EXPECT(kuMemAlloc(&d1, 16), KUDA_SUCCESS);
    void *p1[] = { &d1, &d1, &d1, &n };

    EXPECT(kuCtxCreate(&ctx2, 0, dev), KUDA_SUCCESS);
    EXPECT(kuCtxGetCurrent(&cur), KUDA_SUCCESS);
    CHECK(cur == ctx2);
    EXPECT(kuModuleLoad(&m2, ops_path), KUDA_SUCCESS);
    EXPECT(kuModuleGetFunction(&f2, m2, "vec_add"), KUDA_SUCCESS);
    EXPECT(kuStreamCreate(&s2, 0), KUDA_SUCCESS);
    EXPECT(kuEventCreate(&e2, 0), KUDA_SUCCESS);
    EXPECT(kuEventRecord(e2, s2), KUDA_SUCCESS);
    EXPECT(kuMemAlloc(&d2, 4096), KUDA_SUCCESS); /* deliberately leaked */

    /* ctx2 current: ctx1's objects are foreign */
    EXPECT(kuLaunchKernel(f1, 1, 1, 1, 1, 1, 1, 0, NULL, p1, NULL), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuStreamSynchronize(s1), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventRecord(e2, s1), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuMemcpyDtoH(&x, d1, sizeof(x)), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemFree(d1), KUDA_ERROR_INVALID_VALUE);

    EXPECT(kuCtxDestroy(ctx2), KUDA_SUCCESS);
    EXPECT(kuCtxGetCurrent(&cur), KUDA_SUCCESS);
    CHECK(cur == NULL);
    EXPECT(kuMemAlloc(&d2, 16), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuCtxDestroy(ctx2), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuCtxSetCurrent(ctx2), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuCtxSetCurrent(ctx1), KUDA_SUCCESS);

    EXPECT(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_NUM_REGS, f2), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuLaunchKernel(f2, 1, 1, 1, 1, 1, 1, 0, NULL, p1, NULL), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuModuleGetFunction(&f2, m2, "vec_add"), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuModuleUnload(m2), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuStreamDestroy(s2), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventDestroy(e2), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuLaunchKernel(f1, 1, 1, 1, 1, 1, 1, 0, s2, p1, NULL), KUDA_ERROR_INVALID_HANDLE);

    /* ctx1 is intact */
    EXPECT(kuLaunchKernel(f1, 1, 1, 1, 1, 1, 1, 0, s1, p1, NULL), KUDA_SUCCESS);
    EXPECT(kuStreamDestroy(s1), KUDA_SUCCESS);
    EXPECT(kuModuleUnload(m1), KUDA_SUCCESS);
    EXPECT(kuMemFree(d1), KUDA_SUCCESS);
}

int main(int argc, char **argv)
{
    const char *ops_path = argc > 1 ? argv[1] : "cubin/ops.cubin";
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUdeviceptr d = 0;
    int count = 0;

    EXPECT(kuDeviceGetCount(&count), KUDA_ERROR_NOT_INITIALIZED);
    EXPECT(kuInit(1), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuInit(0), KUDA_SUCCESS);
    EXPECT(kuDeviceGetCount(&count), KUDA_SUCCESS);
    CHECK(count == 1);
    EXPECT(kuDeviceGet(&dev, 1), KUDA_ERROR_INVALID_DEVICE);
    EXPECT(kuDeviceGet(&dev, 0), KUDA_SUCCESS);
    EXPECT(kuMemAlloc(&d, 16), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuCtxSynchronize(), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuCtxCreate(&ctx, 0, dev), KUDA_SUCCESS);

    test_device(dev);
    test_memory();
    test_launch(ops_path);
    test_occupancy(ops_path);
    test_images();
    test_streams_events();
    test_context_cascade(dev, ctx, ops_path);

    EXPECT(kuCtxDestroy(ctx), KUDA_SUCCESS);
    EXPECT(kuCtxDestroy(ctx), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuCtxDestroy(NULL), KUDA_ERROR_INVALID_CONTEXT);

    printf("api_test: %s: %d checks, %d failures\n", failures ? "FAIL" : "PASS",
           checks, failures);
    return failures ? 1 : 0;
}
