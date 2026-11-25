/*
 * orin_test.c - orin (GA10B) backend skeleton through the public API, with
 * the backend forced (no /dev/nvgpu on the build host): image acceptance
 * rules of the hardware path and the not-yet-implemented hardware entry
 * points.  Built and run by tests/run_sim_tests.sh.
 */
#include "internal.h"
#include <kuda_sim.h>
#include <stdio.h>
#include <string.h>

static int checks, failures;

#define EXPECT(call, want) do { \
    CUresult r_ = (call); \
    checks++; \
    if (r_ != (want)) { \
        failures++; \
        printf("FAIL %s:%d: %s = %d, want %s\n", __FILE__, __LINE__, #call, \
               (int)r_, #want); \
    } \
} while (0)

#define CHECK(x) do { \
    checks++; \
    if (!(x)) { \
        failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
    } \
} while (0)

int main(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    CUfunction f = NULL;
    CUstream s = NULL;
    CUevent ev = NULL;
    CUdeviceptr d = 0;
    char name[64];
    int v = 0, sim = 0, n = 1;
    float ms = 0.0f;
    size_t mfree = 0, mtotal = 0;

    kuda_be = kuda_backend_orin();
    kuda_ndev = 1;
    kuda_initialized = 1;

    EXPECT(kuDeviceGet(&dev, 0), KUDA_SUCCESS);
    EXPECT(kuDeviceGetName(name, sizeof(name), dev), KUDA_SUCCESS);
    CHECK(strstr(name, "GA10B") != NULL);
    /* same device model as the simulator */
    for (int a = 0; a < 128; a++) {
        CUresult ro = kuda_backend_orin()->device_attr(dev, (CUdevice_attribute)a, &v);
        CUresult rs = kuda_backend_sim()->device_attr(dev, (CUdevice_attribute)a, &sim);
        CHECK(ro == rs && (ro != KUDA_SUCCESS || v == sim));
    }
    EXPECT(kuCtxCreate(&ctx, 0, dev), KUDA_SUCCESS);

    /* images: sm_8x cubin/fatbin accepted; other majors, twin descriptors
     * and cubins needing device globals/relocation refused */
    EXPECT(kuModuleLoad(&mod, "tests/fixtures/kudatest.sm_75.cubin"), KUDA_ERROR_NO_BINARY_FOR_GPU);
    EXPECT(kuModuleLoadData(&mod, &kuda_sim_module_ops), KUDA_ERROR_NO_BINARY_FOR_GPU);
    EXPECT(kuModuleLoad(&mod, "tests/fixtures/reloc_probe.sm_87.cubin"), KUDA_ERROR_NOT_SUPPORTED);
    EXPECT(kuModuleLoad(&mod, "tests/fixtures/ops_compressed.fatbin"), KUDA_ERROR_NOT_SUPPORTED);
    EXPECT(kuModuleLoad(&mod, "tests/fixtures/abi_probe.sm_87.cubin"), KUDA_SUCCESS);
    EXPECT(kuModuleUnload(mod), KUDA_SUCCESS);
    EXPECT(kuModuleLoad(&mod, "cubin/ops.fatbin"), KUDA_SUCCESS);
    EXPECT(kuModuleUnload(mod), KUDA_SUCCESS);
    EXPECT(kuModuleLoad(&mod, "cubin/ops.cubin"), KUDA_SUCCESS);
    EXPECT(kuModuleGetFunction(&f, mod, "vec_add"), KUDA_SUCCESS);
    EXPECT(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_BINARY_VERSION, f), KUDA_SUCCESS);
    CHECK(v == 87);
    EXPECT(kuOccupancyMaxActiveBlocksPerMultiprocessor(&v, f, 256, 0), KUDA_SUCCESS);
    CHECK(v == 6);

    /* hardware entry points are not implemented yet */
    void *params[] = { &d, &d, &d, &n };
    EXPECT(kuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, NULL, params, NULL), KUDA_ERROR_NOT_SUPPORTED);
    EXPECT(kuMemAlloc(&d, 16), KUDA_ERROR_NOT_SUPPORTED);
    EXPECT(kuMemGetInfo(&mfree, &mtotal), KUDA_ERROR_NOT_SUPPORTED);
    EXPECT(kuStreamCreate(&s, 0), KUDA_SUCCESS);
    EXPECT(kuStreamQuery(s), KUDA_SUCCESS);
    EXPECT(kuStreamQuery(NULL), KUDA_SUCCESS);
    EXPECT(kuEventCreate(&ev, 0), KUDA_SUCCESS);
    EXPECT(kuEventQuery(ev), KUDA_SUCCESS);       /* never recorded */
    EXPECT(kuEventSynchronize(ev), KUDA_SUCCESS);
    EXPECT(kuEventRecord(ev, s), KUDA_ERROR_NOT_SUPPORTED);
    EXPECT(kuEventElapsedTime(&ms, ev, ev), KUDA_ERROR_NOT_SUPPORTED);
    EXPECT(kuCtxSynchronize(), KUDA_SUCCESS);

    /* the context takes module, stream and event with it */
    EXPECT(kuCtxDestroy(ctx), KUDA_SUCCESS);
    EXPECT(kuCtxSetCurrent(ctx), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_NUM_REGS, f), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuStreamDestroy(s), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventDestroy(ev), KUDA_ERROR_INVALID_HANDLE);

    printf("orin_test: %s: %d checks, %d failures\n", failures ? "FAIL" : "PASS",
           checks, failures);
    return failures ? 1 : 0;
}
