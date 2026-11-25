/*
 * backend_orin.c - GA10B (Jetson Orin Nano, sm_87) backend, M0 skeleton.
 *
 * Device properties come from the shared GA10B model (ga10b.c); probe()
 * checks for the nvgpu driver node.  Hardware paths (memory, launch, event
 * timing) return KUDA_ERROR_NOT_SUPPORTED until the nvgpu GR driver port
 * (M1) implements them against the signed L4T firmware chain.  Module load
 * validates cubin arch compatibility so the loader path is fully testable
 * without hardware.
 */
#include "internal.h"
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>

static int orin_probe(void)
{
    int fd = open("/dev/nvgpu", O_RDWR);
    if (fd < 0)
        return 0;
    close(fd);
    return 1;
}

static CUresult orin_device_name(CUdevice dev, char *name, int len)
{
    (void)dev;
    strncpy(name, "Orin Nano (GA10B)", len - 1);
    name[len - 1] = '\0';
    return KUDA_SUCCESS;
}

static CUresult orin_device_attr(CUdevice dev, CUdevice_attribute attrib, int *pi)
{
    (void)dev;
    return kuda_ga10b_device_attr(attrib, pi);
}

static CUresult orin_device_total_mem(CUdevice dev, size_t *bytes)
{
    (void)dev;
    /* 8GB LPDDR5 shared with the CPU; the GPU carveout is sized by the
     * nvgpu driver once M1 lands. */
    uint64_t total = (uint64_t)8 << 30;
    *bytes = total > SIZE_MAX ? SIZE_MAX : (size_t)total;
    return KUDA_SUCCESS;
}

static CUresult orin_ctx_create(CUcontext ctx)
{
    (void)ctx;
    return KUDA_SUCCESS;
}

static CUresult orin_ctx_destroy(CUcontext ctx)
{
    (void)ctx;
    return KUDA_SUCCESS;
}

static CUresult orin_ctx_sync(CUcontext ctx)
{
    (void)ctx;
    /* No work can be pending in M0 (launch is not implemented). */
    return KUDA_SUCCESS;
}

static CUresult orin_module_load(CUmodule mod)
{
    /* Sim descriptor modules have no SASS to upload. */
    if (!mod->image_copy)
        return KUDA_ERROR_NO_BINARY_FOR_GPU;
    /* Cubins are forward-compatible within a major compute capability:
     * sm_80..sm_89 images run on sm_87.  sm_90+ (Hopper QMD v4) does not. */
    if (mod->img.sm / 10 != KUDA_GA10B_SM / 10)
        return KUDA_ERROR_NO_BINARY_FOR_GPU;
    /* Module-scope device globals need .nv.global storage plus relocation
     * of the bank-4 address table; refuse them until the loader does that,
     * rather than run code that reads unrelocated addresses. */
    if (cubin_needs_relocation(&mod->img))
        return KUDA_ERROR_NOT_SUPPORTED;
    return KUDA_SUCCESS;
}

static CUresult orin_module_unload(CUmodule mod)
{
    (void)mod;
    return KUDA_SUCCESS;
}

static CUresult orin_not_supported(void)
{
    return KUDA_ERROR_NOT_SUPPORTED;
}

static CUresult orin_mem_alloc(CUcontext c, CUdeviceptr *p, size_t n)
{ (void)c; (void)p; (void)n; return orin_not_supported(); }
static CUresult orin_mem_free(CUcontext c, CUdeviceptr p)
{ (void)c; (void)p; return orin_not_supported(); }
static CUresult orin_mem_info(CUcontext c, size_t *f, size_t *t)
{ (void)c; (void)f; (void)t; return orin_not_supported(); }
static CUresult orin_memcpy_h2d(CUcontext c, CUdeviceptr d, const void *s, size_t n)
{ (void)c; (void)d; (void)s; (void)n; return orin_not_supported(); }
static CUresult orin_memcpy_d2h(CUcontext c, void *d, CUdeviceptr s, size_t n)
{ (void)c; (void)d; (void)s; (void)n; return orin_not_supported(); }
static CUresult orin_memcpy_d2d(CUcontext c, CUdeviceptr d, CUdeviceptr s, size_t n)
{ (void)c; (void)d; (void)s; (void)n; return orin_not_supported(); }
static CUresult orin_memset_d8(CUcontext c, CUdeviceptr d, unsigned char v, size_t n)
{ (void)c; (void)d; (void)v; (void)n; return orin_not_supported(); }
static CUresult orin_memset_d32(CUcontext c, CUdeviceptr d, unsigned int v, size_t n)
{ (void)c; (void)d; (void)v; (void)n; return orin_not_supported(); }
static CUresult orin_launch(CUcontext c, CUfunction f, const struct kuda_launch_cfg *cfg)
{ (void)c; (void)f; (void)cfg; return orin_not_supported(); }
static CUresult orin_event_record(CUevent ev, CUstream s)
{ (void)ev; (void)s; return orin_not_supported(); }
/* Recording is not implemented, so every event is in the never-recorded
 * state, for which NVIDIA's query/synchronize return success immediately. */
static CUresult orin_event_sync(CUevent ev)
{ (void)ev; return KUDA_SUCCESS; }
static CUresult orin_event_query(CUevent ev)
{ (void)ev; return KUDA_SUCCESS; }
static CUresult orin_event_elapsed(CUevent a, CUevent b, float *ms)
{ (void)a; (void)b; (void)ms; return orin_not_supported(); }

static CUresult orin_stream_create(CUstream s)
{ (void)s; return KUDA_SUCCESS; }
static CUresult orin_stream_destroy(CUstream s)
{ (void)s; return KUDA_SUCCESS; }
static CUresult orin_stream_sync(CUcontext c, CUstream s)
{ (void)c; (void)s; return KUDA_SUCCESS; }
static CUresult orin_stream_query(CUcontext c, CUstream s)
{ (void)c; (void)s; return KUDA_SUCCESS; }
static CUresult orin_stream_wait_event(CUcontext c, CUstream s, CUevent ev, unsigned f)
{ (void)c; (void)s; (void)ev; (void)f; return KUDA_SUCCESS; }
static CUresult orin_event_create(CUevent ev)
{ (void)ev; return KUDA_SUCCESS; }
static CUresult orin_event_destroy(CUevent ev)
{ (void)ev; return KUDA_SUCCESS; }

static const struct kuda_backend orin_backend = {
    .name = "orin-ga10b",
    .probe = orin_probe,
    .device_name = orin_device_name,
    .device_attr = orin_device_attr,
    .device_total_mem = orin_device_total_mem,
    .ctx_create = orin_ctx_create,
    .ctx_destroy = orin_ctx_destroy,
    .ctx_sync = orin_ctx_sync,
    .module_load = orin_module_load,
    .module_unload = orin_module_unload,
    .mem_alloc = orin_mem_alloc,
    .mem_free = orin_mem_free,
    .mem_info = orin_mem_info,
    .memcpy_h2d = orin_memcpy_h2d,
    .memcpy_d2h = orin_memcpy_d2h,
    .memcpy_d2d = orin_memcpy_d2d,
    .memset_d8 = orin_memset_d8,
    .memset_d32 = orin_memset_d32,
    .launch = orin_launch,
    .stream_create = orin_stream_create,
    .stream_destroy = orin_stream_destroy,
    .stream_sync = orin_stream_sync,
    .stream_query = orin_stream_query,
    .stream_wait_event = orin_stream_wait_event,
    .event_create = orin_event_create,
    .event_destroy = orin_event_destroy,
    .event_record = orin_event_record,
    .event_sync = orin_event_sync,
    .event_query = orin_event_query,
    .event_elapsed = orin_event_elapsed,
};

const struct kuda_backend *kuda_backend_orin(void)
{
    return &orin_backend;
}