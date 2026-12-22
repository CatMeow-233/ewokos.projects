/*
 * module.c - module loading and function query (machine-independent).
 *
 * Binary images (cubin, fatbin, ...) are validated, copied and parsed by the
 * BSP's module_load_image hook, which fills the format-neutral kernel table;
 * the core owns the image copy and the handle lifetime.  The CPU simulation
 * backend additionally accepts sim descriptor modules (kuda_sim.h): C kernel
 * tables converted into the same parameter-window layout so the launch
 * packing path is identical.
 */
#include "internal.h"
#include "fatbin.h"
#include "kfatbin.h"
#include <kuda_sim.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned sim_align(unsigned off, unsigned sz)
{
    return (off + sz - 1) & ~(sz - 1);
}

static void module_link(CUmodule mod, CUcontext ctx)
{
    mod->next = ctx->mods;
    ctx->mods = mod;
}

/* Arch for container entry selection: the backend's declared image_arch, or
 * the device's compute capability (the sim backend declares none). */
static int module_image_arch(CUcontext ctx)
{
    if (ctx->be->image_arch)
        return ctx->be->image_arch;
    int major = 0, minor = 0;
    if (ctx->be->device_attr(ctx->dev,
            KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, &major) != KUDA_SUCCESS ||
        ctx->be->device_attr(ctx->dev,
            KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, &minor) != KUDA_SUCCESS)
        return 0;
    return major * 10 + minor;
}

void kuda_module_destroy(CUmodule mod)
{
    CUmodule *pp = &mod->ctx->mods;
    while (*pp && *pp != mod)
        pp = &(*pp)->next;
    if (*pp)
        *pp = mod->next;
    while (mod->funcs) {
        CUfunction f = mod->funcs;
        mod->funcs = f->next;
        free(f);
    }
    mod->ctx->be->module_unload(mod);
    free(mod->image_copy);
    free(mod);
}

static CUresult module_load_sim(CUmodule *module, CUcontext ctx,
                                const struct kuda_sim_module *sm)
{
    if (sm->nkernels == 0 || sm->nkernels > KUDA_MAX_KERNELS || !sm->kernels)
        return KUDA_ERROR_INVALID_IMAGE;
    for (unsigned i = 0; i < sm->nkernels; i++) {
        const struct kuda_sim_kernel *sk = &sm->kernels[i];
        if (!sk->name || !sk->invoke || sk->nparams > KUDA_SIM_MAX_PARAMS)
            return KUDA_ERROR_INVALID_IMAGE;
        for (unsigned p = 0; p < sk->nparams; p++) {
            unsigned sz = sk->param_size[p];
            if (sz == 0 || sz > 16 || (sz & (sz - 1)))
                return KUDA_ERROR_INVALID_IMAGE;
        }
    }

    CUmodule mod = (CUmodule)calloc(1, sizeof(*mod));
    if (!mod)
        return KUDA_ERROR_OUT_OF_MEMORY;
    mod->ctx = ctx;
    mod->be_priv = (void *)sm;
    mod->nkernels = (int)sm->nkernels;
    for (unsigned i = 0; i < sm->nkernels; i++) {
        const struct kuda_sim_kernel *sk = &sm->kernels[i];
        struct kuda_kernel_info *k = &mod->kernels[i];
        strncpy(k->name, sk->name, KUDA_NAME_MAX - 1);
        k->name[KUDA_NAME_MAX - 1] = '\0';
        k->nparams = (uint16_t)sk->nparams;
        k->param_base = 0x160;
        unsigned off = 0;
        for (unsigned p = 0; p < sk->nparams; p++) {
            unsigned sz = sk->param_size[p];
            off = sim_align(off, sz);
            k->params[p].ordinal = (uint16_t)p;
            k->params[p].offset = (uint16_t)off;
            k->params[p].size = (uint16_t)sz;
            off += sz;
        }
        k->param_total = (uint16_t)sim_align(off, 4);
    }

    CUresult r = ctx->be->module_load(mod);
    if (r) {
        free(mod);
        return r;
    }
    module_link(mod, ctx);
    *module = mod;
    return KUDA_SUCCESS;
}

static CUresult module_load_data(CUmodule *module, const void *image,
                                 size_t size_hint)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!module || !image)
        return KUDA_ERROR_INVALID_VALUE;

    unsigned magic = 0;
    if (size_hint >= sizeof(magic))
        memcpy(&magic, image, sizeof(magic)); /* caller buffer may be unaligned */
    if (magic == KUDA_SIM_MODULE_MAGIC)
        return module_load_sim(module, ctx, (const struct kuda_sim_module *)image);

    /* kfatbin: pick the entry for this backend's arch, then load the extracted
     * payload through the normal binary-image path. */
    if (kfatbin_probe(image, size_hint < 12 ? size_hint : 12)) {
        size_t total = kfatbin_image_size(image);
        if (total == 0 || (size_hint != (size_t)-1 && total > size_hint))
            return KUDA_ERROR_INVALID_IMAGE;
        const uint8_t *payload;
        size_t payload_size;
        int arch = module_image_arch(ctx);
        int rc = arch ?
            kfatbin_select(image, total, arch,
                           &payload, &payload_size) : KFATBIN_ERR_NO_BINARY;
        if (rc == KFATBIN_ERR_IMAGE)
            return KUDA_ERROR_INVALID_IMAGE;
        if (rc != KFATBIN_OK)
            return KUDA_ERROR_NO_BINARY_FOR_GPU;
        image = payload;
        size_hint = payload_size;
    }

    /* NVIDIA fatbin (nvcc -fatbin): extract the cubin entry for this
     * backend's arch, then load it through the normal binary-image path. */
    if (fatbin_probe(image, size_hint < 16 ? size_hint : 16)) {
        size_t total = fatbin_image_size(image);
        if (total == 0 || (size_hint != (size_t)-1 && total > size_hint))
            return KUDA_ERROR_INVALID_IMAGE;
        const uint8_t *payload;
        size_t payload_size;
        int arch = module_image_arch(ctx);
        int rc = arch ?
            fatbin_select(image, total, arch,
                          &payload, &payload_size) : FATBIN_ERR_NO_BINARY;
        if (rc == FATBIN_ERR_IMAGE)
            return KUDA_ERROR_INVALID_IMAGE;
        if (rc != FATBIN_OK)
            return KUDA_ERROR_NO_BINARY_FOR_GPU;
        image = payload;
        size_hint = payload_size;
    }

    CUmodule mod = (CUmodule)calloc(1, sizeof(*mod));
    if (!mod)
        return KUDA_ERROR_OUT_OF_MEMORY;
    mod->ctx = ctx;
    r = ctx->be->module_load_image(mod, image, size_hint);
    if (r) {
        free(mod->image_copy);
        free(mod);
        return r;
    }
    module_link(mod, ctx);
    *module = mod;
    return KUDA_SUCCESS;
}

CUresult kuModuleLoadData(CUmodule *module, const void *image)
{
    /* No size argument: the BSP derives the extent from the image itself. */
    return module_load_data(module, image, (size_t)-1);
}

CUresult kuModuleLoad(CUmodule *module, const char *fname)
{
    CUresult r = kuda_check_init();
    if (r)
        return r;
    if (!module || !fname)
        return KUDA_ERROR_INVALID_VALUE;
    /* EwokOS vfs opens "" successfully; an empty path is never a module. */
    if (fname[0] == '\0')
        return KUDA_ERROR_FILE_NOT_FOUND;
    FILE *f = fopen(fname, "rb");
    if (!f)
        return KUDA_ERROR_FILE_NOT_FOUND;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return KUDA_ERROR_INVALID_IMAGE;
    }
    long sz = ftell(f);
    if (sz <= 0 || sz > (64L << 20)) {
        fclose(f);
        return KUDA_ERROR_INVALID_IMAGE;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        return KUDA_ERROR_INVALID_IMAGE;
    }
    r = module_load_data(module, buf, (size_t)sz);
    free(buf);
    return r;
}

CUresult kuModuleUnload(CUmodule hmod)
{
    if (!kuda_mod_live(hmod))
        return KUDA_ERROR_INVALID_VALUE;
    kuda_module_destroy(hmod);
    return KUDA_SUCCESS;
}

CUresult kuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name)
{
    if (!hfunc || !name)
        return KUDA_ERROR_INVALID_VALUE;
    if (!kuda_mod_live(hmod))
        return KUDA_ERROR_INVALID_VALUE;
    const struct kuda_kernel_info *k = NULL;
    for (int i = 0; i < hmod->nkernels; i++) {
        if (strcmp(hmod->kernels[i].name, name) == 0) {
            k = &hmod->kernels[i];
            break;
        }
    }
    if (!k)
        return KUDA_ERROR_NOT_FOUND;
    /* One handle per kernel: repeated lookups return the same object, and
     * the module frees it on unload. */
    for (CUfunction f = hmod->funcs; f; f = f->next) {
        if (f->kernel == k) {
            *hfunc = f;
            return KUDA_SUCCESS;
        }
    }
    CUfunction f = (CUfunction)calloc(1, sizeof(*f));
    if (!f)
        return KUDA_ERROR_OUT_OF_MEMORY;
    f->mod = hmod;
    f->kernel = k;
    f->be_id = -1;
    f->next = hmod->funcs;
    hmod->funcs = f;
    *hfunc = f;
    return KUDA_SUCCESS;
}

static CUresult func_smem_attrs(CUfunction f, int *per_block, int *optin)
{
    CUcontext ctx = f->mod->ctx;
    CUresult r = ctx->be->device_attr(ctx->dev,
        KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, per_block);
    if (r)
        return r;
    return ctx->be->device_attr(ctx->dev,
        KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, optin);
}

CUresult kuda_func_max_dyn_smem(CUfunction f, uint32_t *bytes)
{
    if (f->dyn_smem_set) {
        *bytes = f->max_dyn_smem;
        return KUDA_SUCCESS;
    }
    int per_block, optin;
    CUresult r = func_smem_attrs(f, &per_block, &optin);
    if (r)
        return r;
    uint32_t stat = f->kernel->shared_size;
    *bytes = stat > (uint32_t)per_block ? 0 : (uint32_t)per_block - stat;
    return KUDA_SUCCESS;
}

CUresult kuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc)
{
    if (!pi)
        return KUDA_ERROR_INVALID_VALUE;
    if (!kuda_func_live(hfunc))
        return KUDA_ERROR_INVALID_HANDLE;
    const struct kuda_kernel_info *k = hfunc->kernel;
    switch (attrib) {
    case KU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
        *pi = 1024;
        break;
    case KU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
        *pi = (int)k->shared_size;
        break;
    case KU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
        *pi = (int)k->cbank0_size;
        break;
    case KU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
        *pi = (int)k->frame_size;
        break;
    case KU_FUNC_ATTRIBUTE_NUM_REGS:
        *pi = (int)k->reg_count;
        break;
    case KU_FUNC_ATTRIBUTE_PTX_VERSION:
        *pi = 0; /* binary-only: no PTX embedded */
        break;
    case KU_FUNC_ATTRIBUTE_BINARY_VERSION:
        *pi = hfunc->mod->arch;
        break;
    case KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: {
        uint32_t dyn;
        CUresult r = kuda_func_max_dyn_smem(hfunc, &dyn);
        if (r)
            return r;
        *pi = (int)dyn;
        break;
    }
    default:
        return KUDA_ERROR_INVALID_VALUE;
    }
    return KUDA_SUCCESS;
}

CUresult kuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute attrib, int value)
{
    if (!kuda_func_live(hfunc))
        return KUDA_ERROR_INVALID_HANDLE;
    switch (attrib) {
    case KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: {
        /* Static + dynamic may grow up to the opt-in per-block maximum. */
        int per_block, optin;
        CUresult r = func_smem_attrs(hfunc, &per_block, &optin);
        if (r)
            return r;
        if (value < 0 ||
            (uint64_t)value + hfunc->kernel->shared_size > (uint64_t)optin)
            return KUDA_ERROR_INVALID_VALUE;
        hfunc->max_dyn_smem = (uint32_t)value;
        hfunc->dyn_smem_set = 1;
        return KUDA_SUCCESS;
    }
    case KU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
        return KUDA_SUCCESS; /* hint only; carveout chosen at launch */
    default:
        return KUDA_ERROR_INVALID_VALUE;
    }
}