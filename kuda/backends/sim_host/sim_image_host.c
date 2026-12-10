/*
 * sim_image_host.c - host-only BSP glue: binary image parser for the libkuda
 * CPU sim backend.
 *
 * Why this file exists, and why it lives here (off-core):
 *   The core loads binary images through the BSP hook
 *   kuda_sim_module_load_image (internal.h).  bsp_default.c only carries a
 *   weak fallback that returns KUDA_ERROR_NOT_SUPPORTED; the strong
 *   definition belongs to a machine BSP built from the hardwares/ submodule,
 *   which a plain host checkout (macOS/Linux, no board) does not have.
 *   Without a parser, `llm --selftest kuda/cubin` on the host stops at
 *   kuModuleLoad with "operation not supported".
 *   The core files are upstream-owned and must stay untouched, so the host
 *   parser is a separate, fork-owned object that host builds add to the link
 *   (llm/scripts/host/targets.sh).  When the upstream machine BSP sources
 *   (hardwares/nvidia/orin.nano/system/libs/kuda/src/image.c) are checked
 *   out, targets.sh links those instead and this file is not compiled: never
 *   link both, they define the same strong symbol.
 *
 * What it does:
 *   Accepts a raw cubin (ELF) or an nvcc fatbin container, keeps an owned copy
 *   of the selected cubin, parses it with the machine-independent cubin.c /
 *   fatbin.c and fills the format-neutral kernel table of the module.
 *   Launches then bind by kernel name to the C twins registered in
 *   kuda_sim_module_ops (ops/sim_kernels.c); backend_sim.c's sim_abi_matches()
 *   refuses a launch whose image parameter layout differs from the twin's.
 *   No code is uploaded: the twins are native C, so relocations and device
 *   globals are irrelevant here.
 *
 * Ownership contract with the core (module.c / backend_sim.c):
 *   on success mod->image_copy (the cubin copy) is owned by the module and
 *   freed by kuda_module_destroy; mod->be_priv (the parse state) is freed by
 *   sim_module_unload because image_copy is set.  On failure this function
 *   leaves mod->image_copy and mod->be_priv untouched (NULL) and frees
 *   everything it allocated.
 *
 * The other BSP symbols keep their bsp_default.c weak fallbacks
 * (kuda_backend_bsp -> CPU sim, generic device model, kuda_sim_arch_ok
 * accepting every arch); kuda_sim_module_ops comes from ops/sim_kernels.c.
 */
#include "internal.h"
#include "cubin.h"
#include "fatbin.h"
#include <stdlib.h>
#include <string.h>

/* Fatbin entry to pick: the shipped kuda/cubin/ops.fatbin is sm_87 (Orin).
 * fatbin_select also accepts a lower SM of the same major. */
#ifndef KUDA_SIM_HOST_SM
#define KUDA_SIM_HOST_SM 87
#endif

/* Translate a cubin.c parse status into a driver error code. */
static CUresult parse_error(int rc)
{
    if (rc == KUBIN_ERR_UNSUPPORTED)
        return KUDA_ERROR_NOT_SUPPORTED;
    return KUDA_ERROR_INVALID_IMAGE;
}

/* Locate the cubin inside image: the image itself, or the best entry of a
 * fatbin.  *out and *out_size point into the caller's buffer. */
static CUresult select_cubin(const void *image, size_t size_hint,
                             const uint8_t **out, size_t *out_size)
{
    if (fatbin_probe(image, size_hint)) {
        size_t fsz = fatbin_image_size(image);
        if (fsz == 0 || fsz > size_hint)
            return KUDA_ERROR_INVALID_IMAGE;
        int fr = fatbin_select(image, fsz, KUDA_SIM_HOST_SM, out, out_size);
        if (fr == FATBIN_ERR_NO_BINARY || fr == FATBIN_ERR_COMPRESSED)
            return KUDA_ERROR_NO_BINARY_FOR_GPU;
        if (fr != FATBIN_OK || *out_size == 0)
            return KUDA_ERROR_INVALID_IMAGE;
        return KUDA_SUCCESS;
    }
    size_t csz = cubin_image_size(image, size_hint);
    if (csz == 0 || csz > size_hint)
        return KUDA_ERROR_INVALID_IMAGE;
    *out = (const uint8_t *)image;
    *out_size = csz;
    return KUDA_SUCCESS;
}

/* Copy one parsed kernel into the format-neutral table. */
static CUresult fill_kernel(struct kuda_kernel_info *k,
                            const struct cubin_kernel *ck)
{
    if (ck->nparams > KUDA_MAX_PARAMS)
        return KUDA_ERROR_INVALID_IMAGE;
    size_t len = strlen(ck->name);
    if (len == 0 || len >= KUDA_NAME_MAX)
        return KUDA_ERROR_INVALID_IMAGE;

    memset(k, 0, sizeof(*k));
    memcpy(k->name, ck->name, len + 1);
    k->nparams = ck->nparams;
    for (unsigned p = 0; p < ck->nparams; p++) {
        k->params[p].ordinal = ck->params[p].ordinal;
        k->params[p].offset = ck->params[p].offset;
        k->params[p].size = ck->params[p].size;
    }
    k->param_base = ck->param_base;
    k->param_total = ck->param_total;
    k->shared_size = ck->shared_size;
    k->frame_size = ck->frame_size;
    k->reg_count = ck->reg_count;
    k->cbank0_size = ck->cbank[0].size;
    return KUDA_SUCCESS;
}

CUresult kuda_sim_module_load_image(CUmodule mod, const void *image,
                                    size_t size_hint)
{
    if (!mod || !image)
        return KUDA_ERROR_INVALID_VALUE;

    const uint8_t *src = NULL;
    size_t size = 0;
    CUresult r = select_cubin(image, size_hint, &src, &size);
    if (r)
        return r;

    /* The parse state references the bytes it parsed, so parse the owned
     * copy, never the caller's buffer (kuModuleLoad frees that one). */
    uint8_t *copy = (uint8_t *)malloc(size);
    struct cubin_image *img = (struct cubin_image *)calloc(1, sizeof(*img));
    if (!copy || !img) {
        r = KUDA_ERROR_OUT_OF_MEMORY;
        goto fail;
    }
    memcpy(copy, src, size);

    int pr = cubin_parse(img, copy, size);
    if (pr != KUBIN_OK) {
        r = parse_error(pr);
        goto fail;
    }
    if (!kuda_sim_arch_ok(img->sm)) {
        r = KUDA_ERROR_NO_BINARY_FOR_GPU;
        goto fail;
    }
    if (img->nkernels <= 0 || img->nkernels > KUDA_MAX_KERNELS) {
        r = KUDA_ERROR_INVALID_IMAGE;
        goto fail;
    }
    for (int i = 0; i < img->nkernels; i++) {
        r = fill_kernel(&mod->kernels[i], &img->kernels[i]);
        if (r)
            goto fail;
    }

    mod->image_copy = copy;   /* freed by kuda_module_destroy */
    mod->image_size = size;
    mod->arch = img->sm;
    mod->nkernels = img->nkernels;
    mod->be_priv = img;       /* freed by sim_module_unload */
    return KUDA_SUCCESS;

fail:
    /* Leave the module as the core handed it over: no half-filled table. */
    memset(mod->kernels, 0, sizeof(mod->kernels));
    free(copy);
    free(img);
    return r;
}
