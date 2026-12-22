/*
 * launch.c - kuLaunchKernel validation and parameter packing.
 *
 * Grid/block limits come from the backend's device attributes.  Parameters
 * are packed into the kernel's parameter window using the BSP-provided
 * offset/size table, or copied from the KU_LAUNCH_PARAM_BUFFER_POINTER/SIZE
 * extra list.  Either way the backend receives a full, zero-padded window.
 * While the target stream is capturing, the validated launch is recorded
 * as a graph node instead of reaching the backend (graph.c).
 */
#include "internal.h"
#include <stdlib.h>
#include <string.h>

/* Pack kernelParams (array of pointers to each argument, indexed by
 * ordinal) into the parameter window image.  Shared with graph.c: kernel
 * node creation snapshots its arguments through the same kmeta layout. */
CUresult kuda_pack_params(const struct kuda_kernel_info *k,
                          void *const *params, void *buf, size_t bufsize)
{
    if (k->nparams == 0)
        return KUDA_SUCCESS;
    if (!params || !buf || bufsize < k->param_total)
        return KUDA_ERROR_INVALID_VALUE;
    for (unsigned i = 0; i < k->nparams; i++) {
        const struct kuda_param *p = &k->params[i];
        if (p->size == 0)
            continue; /* unused parameter slot */
        if (!params[i])
            return KUDA_ERROR_INVALID_VALUE;
        memcpy((uint8_t *)buf + p->offset, params[i], p->size);
    }
    return KUDA_SUCCESS;
}

static CUresult parse_extra(void **extra, const void **buf, size_t *size)
{
    int have_size = 0;
    *buf = NULL;
    *size = 0;
    for (void **p = extra; *p != KU_LAUNCH_PARAM_END; p += 2) {
        if (*p == KU_LAUNCH_PARAM_BUFFER_POINTER) {
            *buf = p[1];
        } else if (*p == KU_LAUNCH_PARAM_BUFFER_SIZE) {
            if (!p[1])
                return KUDA_ERROR_INVALID_VALUE;
            *size = *(size_t *)p[1];
            have_size = 1;
        } else {
            return KUDA_ERROR_INVALID_VALUE;
        }
    }
    if (!*buf || !have_size)
        return KUDA_ERROR_INVALID_VALUE;
    return KUDA_SUCCESS;
}

static CUresult check_dims(CUcontext ctx, const unsigned *grid,
                           const unsigned *block)
{
    static const CUdevice_attribute grid_attr[3] = {
        KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
        KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
    };
    static const CUdevice_attribute block_attr[3] = {
        KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
        KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
    };
    int max;
    uint64_t threads = 1;
    for (int i = 0; i < 3; i++) {
        CUresult r = ctx->be->device_attr(ctx->dev, grid_attr[i], &max);
        if (r)
            return r;
        if (grid[i] == 0 || grid[i] > (unsigned)max)
            return KUDA_ERROR_INVALID_VALUE;
        r = ctx->be->device_attr(ctx->dev, block_attr[i], &max);
        if (r)
            return r;
        if (block[i] == 0 || block[i] > (unsigned)max)
            return KUDA_ERROR_INVALID_VALUE;
        threads *= block[i];
    }
    CUresult r = ctx->be->device_attr(ctx->dev,
        KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, &max);
    if (r)
        return r;
    return threads > (uint64_t)max ? KUDA_ERROR_INVALID_VALUE : KUDA_SUCCESS;
}

/* Grid/block limits plus the shared-memory budget of one launch of f.
 * *smem_total receives static + dynamic bytes.  Shared with graph.c so a
 * kernel node is validated exactly like the launch it stands for. */
CUresult kuda_check_launch(CUcontext ctx, CUfunction f,
                           const unsigned grid[3], const unsigned block[3],
                           unsigned sharedMemBytes, unsigned *smem_total)
{
    CUresult r = check_dims(ctx, grid, block);
    if (r)
        return r;
    /* The dynamic request is bounded by the function's limit (default: what
     * is left of the 48KB per-block budget; raised by kuFuncSetAttribute up
     * to the opt-in maximum).  Sum in 64 bits: sharedMemBytes is caller data. */
    const struct kuda_kernel_info *k = f->kernel;
    uint32_t max_dyn;
    r = kuda_func_max_dyn_smem(f, &max_dyn);
    if (r)
        return r;
    if (sharedMemBytes > max_dyn)
        return KUDA_ERROR_INVALID_VALUE;
    int optin;
    r = ctx->be->device_attr(ctx->dev,
        KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, &optin);
    if (r)
        return r;
    uint64_t total = (uint64_t)k->shared_size + sharedMemBytes;
    if (total > (uint64_t)optin)
        return KUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    *smem_total = (unsigned)total;
    return KUDA_SUCCESS;
}

CUresult kuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!kuda_func_live(f))
        return KUDA_ERROR_INVALID_HANDLE;
    if (f->mod->ctx != ctx)
        return KUDA_ERROR_INVALID_CONTEXT;
    if (hStream && (!kuda_stream_live(hStream) || hStream->ctx != ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    if (hStream && hStream->capture_id == 1)
        return KUDA_ERROR_STREAM_CAPTURE_INVALIDATED;

    struct kuda_launch_cfg cfg;
    cfg.func = f;
    cfg.grid[0] = gridDimX; cfg.grid[1] = gridDimY; cfg.grid[2] = gridDimZ;
    cfg.block[0] = blockDimX; cfg.block[1] = blockDimY; cfg.block[2] = blockDimZ;
    unsigned smem_total;
    r = kuda_check_launch(ctx, f, cfg.grid, cfg.block, sharedMemBytes,
                          &smem_total);
    if (r)
        return r;
    const struct kuda_kernel_info *k = f->kernel;

    /* a decode step is hundreds of launches: the usual small window lives
     * on the stack */
    uint64_t small[64];
    void *heap = NULL, *window = NULL;
    if (k->param_total) {
        window = small;
        if (k->param_total > sizeof(small)) {
            window = heap = malloc(k->param_total);
            if (!window)
                return KUDA_ERROR_OUT_OF_MEMORY;
        }
        memset(window, 0, k->param_total);
    }
    if (extra) {
        const void *buf;
        size_t size;
        r = parse_extra(extra, &buf, &size);
        if (!r && size > k->param_total)
            r = KUDA_ERROR_INVALID_VALUE;
        if (r) {
            free(heap);
            return r;
        }
        if (size)
            memcpy(window, buf, size);
    } else if (k->nparams > 0) {
        r = kuda_pack_params(k, kernelParams, window, k->param_total);
        if (r) {
            free(heap);
            return r;
        }
    }

    cfg.smem = smem_total;
    cfg.stream = hStream;
    cfg.params = window;
    cfg.params_size = k->param_total;
    /* Capture interception: the one launch entry records into the stream's
     * graph instead of submitting; the window snapshot moves to the node. */
    if (hStream && hStream->capture_graph) {
        r = kuda_capture_launch(ctx, f, hStream, &cfg);
        free(heap);
        return r;
    }
    r = ctx->be->launch(ctx, f, &cfg);
    free(heap);
    return r;
}
