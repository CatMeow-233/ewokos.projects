/*
 * vectorAdd.c - canonical KUDA smoke test on the EwokOS driver-API port:
 * c[i] = a[i] + b[i] over a 1-D grid, self-checked against a host reference.
 *
 * The kernel comes from an offline-compiled cubin (no on-device JIT):
 *   nvcc -arch=sm_87 -cubin vectorAdd.cu -o vectorAdd.sm_87.cubin
 * Run:
 *   vectorAdd <vectorAdd.sm_87.cubin>
 *
 * Without /dev/nvgpu, kuInit routes to the CPU sim backend, which executes
 * the cubin's "vadd" kernel via its registered C twin; a real mismatch or API
 * failure exits non-zero so a test step can gate on it.
 */
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define N 1024
#define BLOCK 64

#define CHECK(x) do { \
    CUresult _r = (x); \
    if (_r != KUDA_SUCCESS) { \
        const char *s = NULL; \
        kuGetErrorString(_r, &s); \
        printf("vectorAdd: %s failed: %d (%s)\n", #x, _r, s ? s : "?"); \
        return 1; \
    } \
} while (0)

int main(int argc, char **argv)
{
    if (argc != 2) {
        printf("usage: vectorAdd <vectorAdd.sm_87.cubin>\n");
        printf("  (compile offline: nvcc -arch=sm_87 -cubin vectorAdd.cu)\n");
        return 1;
    }

    CHECK(kuInit(0));
    int count = 0;
    CHECK(kuDeviceGetCount(&count));
    if (count == 0) {
        printf("vectorAdd: SKIP - no KUDA device\n");
        return 0;
    }

    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn;
    CHECK(kuDeviceGet(&dev, 0));
    CHECK(kuCtxCreate(&ctx, 0, dev));
    CHECK(kuModuleLoad(&mod, argv[1]));
    CHECK(kuModuleGetFunction(&fn, mod, "vadd"));

    float *a = (float *)malloc(N * sizeof(float));
    float *b = (float *)malloc(N * sizeof(float));
    float *c = (float *)malloc(N * sizeof(float));
    if (!a || !b || !c) {
        printf("vectorAdd: host malloc failed\n");
        return 1;
    }
    for (int i = 0; i < N; i++) {
        a[i] = (float)i * 0.5f;
        b[i] = (float)i * 2.0f;
        c[i] = 0.0f;
    }

    CUdeviceptr da, db, dc;
    CHECK(kuMemAlloc(&da, N * sizeof(float)));
    CHECK(kuMemAlloc(&db, N * sizeof(float)));
    CHECK(kuMemAlloc(&dc, N * sizeof(float)));
    CHECK(kuMemcpyHtoD(da, a, N * sizeof(float)));
    CHECK(kuMemcpyHtoD(db, b, N * sizeof(float)));

    void *params[] = { &da, &db, &dc };
    CHECK(kuLaunchKernel(fn, N / BLOCK, 1, 1, BLOCK, 1, 1, 0, NULL, params, NULL));
    CHECK(kuCtxSynchronize());
    CHECK(kuMemcpyDtoH(c, dc, N * sizeof(float)));

    int bad = 0;
    for (int i = 0; i < N; i++) {
        float e = a[i] + b[i];
        if (fabsf(c[i] - e) > 1e-4f) {
            if (bad < 5)
                printf("vectorAdd: mismatch[%d] got %f want %f\n", i, c[i], e);
            bad++;
        }
    }
    if (bad)
        printf("vectorAdd FAIL (%d/%d)\n", bad, N);
    else
        printf("vectorAdd PASS (%d elements)\n", N);

    kuMemFree(da);
    kuMemFree(db);
    kuMemFree(dc);
    kuModuleUnload(mod);
    kuCtxDestroy(ctx);
    free(a);
    free(b);
    free(c);
    return bad ? 1 : 0;
}