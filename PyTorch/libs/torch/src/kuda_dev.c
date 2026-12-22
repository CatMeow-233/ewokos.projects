/*
 * kuda_dev.c - KUDA device plumbing for the torch subset.
 *
 * Lazy process-wide init: kuInit -> device 0 -> context -> stream -> module.
 * Module source follows the backend: the CPU sim backend loads the built-in
 * operator descriptor (kuda_sim_module_ops); a real BSP loads a cubin image
 * (TORCH_KUDA_IMAGE override, default /apps/kuda/cubin/ops.cubin).
 *
 * Every accelerated op is a synchronous upload -> launch -> download cycle
 * against the tensor's host master copy (torch.h storage model).
 */
#include "torch.h"
#include <kuda.h>
#include <kuda_sim.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int initialized;      /* 0 = not tried, 1 = ok, -1 = unavailable */
static CUcontext ctx;
static CUstream stream;
static CUmodule module;
static char kdev_name[128];

#define FN_CACHE 16
static struct {
    const char *name;
    CUfunction fn;
} fn_cache[FN_CACHE];
static int fn_cached;

static int fail(CUresult r, const char *what)
{
    const char *s = NULL;
    kuGetErrorString(r, &s);
    torch_set_error("kuda: %s failed: %s (%d)", what, s ? s : "?", (int)r);
    return -1;
}

static int setup(void)
{
    CUresult r = kuInit(0);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuInit");
    int ndev = 0;
    r = kuDeviceGetCount(&ndev);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuDeviceGetCount");
    if (ndev == 0) {
        torch_set_error("kuda: no device");
        return -1;
    }
    CUdevice dev;
    r = kuDeviceGet(&dev, 0);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuDeviceGet");
    r = kuDeviceGetName(kdev_name, sizeof(kdev_name), dev);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuDeviceGetName");
    r = kuCtxCreate(&ctx, 0, dev);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuCtxCreate");
    r = kuStreamCreate(&stream, KU_STREAM_DEFAULT);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuStreamCreate");
    if (strstr(kdev_name, "sim")) {
        r = kuModuleLoadData(&module, &kuda_sim_module_ops);
        if (r != KUDA_SUCCESS)
            return fail(r, "kuModuleLoadData(sim ops)");
    } else {
        const char *img = getenv("TORCH_KUDA_IMAGE");
        if (!img || !*img)
            img = "/apps/kuda/cubin/ops.cubin";
        r = kuModuleLoad(&module, img);
        if (r != KUDA_SUCCESS)
            return fail(r, img);
    }
    return 0;
}

int torch_kuda_ready(void)
{
    if (initialized == 0)
        initialized = setup() == 0 ? 1 : -1;
    return initialized == 1 ? 0 : -1;
}

int torch_kuda_available(void)
{
    return torch_kuda_ready() == 0;
}

const char *torch_kuda_device_name(void)
{
    if (torch_kuda_ready() != 0)
        return "";
    return kdev_name;
}

int torch_kuda_alloc(size_t bytes, torch_dptr *out)
{
    CUdeviceptr d = 0;
    CUresult r = kuMemAlloc(&d, bytes ? bytes : 1);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuMemAlloc");
    *out = (torch_dptr)d;
    return 0;
}

int torch_kuda_upload(const void *host, size_t bytes, torch_dptr *out)
{
    if (torch_kuda_alloc(bytes, out) != 0)
        return -1;
    if (bytes) {
        CUresult r = kuMemcpyHtoD((CUdeviceptr)*out, host, bytes);
        if (r != KUDA_SUCCESS) {
            kuMemFree((CUdeviceptr)*out);
            *out = 0;
            return fail(r, "kuMemcpyHtoD");
        }
    }
    return 0;
}

int torch_kuda_download(void *host, torch_dptr d, size_t bytes)
{
    CUresult r = kuMemcpyDtoH(host, (CUdeviceptr)d, bytes);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuMemcpyDtoH");
    return 0;
}

void torch_kuda_release(torch_dptr d)
{
    if (d)
        kuMemFree((CUdeviceptr)d);
}

int torch_kuda_launch(const char *kernel, int gridx, int blockx, void **params)
{
    CUfunction fn = NULL;
    for (int i = 0; i < fn_cached; i++) {
        if (strcmp(fn_cache[i].name, kernel) == 0) {
            fn = fn_cache[i].fn;
            break;
        }
    }
    if (!fn) {
        CUresult r = kuModuleGetFunction(&fn, module, kernel);
        if (r != KUDA_SUCCESS)
            return fail(r, kernel);
        if (fn_cached < FN_CACHE) {
            fn_cache[fn_cached].name = kernel;
            fn_cache[fn_cached].fn = fn;
            fn_cached++;
        }
    }
    if (gridx < 1)
        gridx = 1;
    CUresult r = kuLaunchKernel(fn, (unsigned)gridx, 1, 1,
                                (unsigned)blockx, 1, 1, 0, stream,
                                params, NULL);
    if (r != KUDA_SUCCESS)
        return fail(r, kernel);
    r = kuStreamSynchronize(stream);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuStreamSynchronize");
    return 0;
}