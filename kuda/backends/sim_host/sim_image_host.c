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
 *   (llm/scripts/host/targets.sh, the default HOST_SIM_IMAGE=glue).  Only
 *   with HOST_SIM_IMAGE=bsp does targets.sh link the upstream machine BSP
 *   sources (hardwares/nvidia/orin.nano/system/libs/kuda/src/image.c)
 *   instead, and then this file is not compiled: never link both, they
 *   define the same strong symbol.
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
 * Fill mode (opt-in, host diagnostics only):
 *   With the environment variable KUDA_SIM_FILL_TWINS set to exactly "1",
 *   after a successful parse every kernel of the stable twins table
 *   (kuda_sim_module_ops) whose name the image does not contain is appended
 *   to the module's kernel table, with the parameter layout the core derives
 *   for sim descriptor modules (module.c module_load_sim: natural alignment
 *   per parameter, param_base 0x160, param_total rounded up to 4), which is
 *   exactly what sim_abi_matches() in backend_sim.c accepts.  This lets the
 *   CPU sim run a prebuilt image that predates the newest kernels (their C
 *   twins already exist in ops/sim_kernels.c).  At most KUDA_MAX_KERNELS
 *   entries; twins that do not fit or have an invalid descriptor are named
 *   as not filled.  One line on stderr names what was filled.  The filled
 *   entries live in mod->kernels like the parsed ones: nothing is allocated.
 *   Without the variable (or with any other value) the behaviour is the
 *   plain parser's.  An image that fails to parse is rejected in both modes.
 *   The machine BSP parser (image.c) has no fill mode.
 *
 * Drop mode (opt-in, host diagnostics only):
 *   With KUDA_SIM_DROP_UNTWINNED set to exactly "1", the image kernels that
 *   have no C twin in kuda_sim_module_ops are removed from the module's
 *   kernel table right after the parse (before fill mode, if both are set).
 *   The sim cannot run such a kernel: kept in the table, the engine finds it
 *   with kuModuleGetFunction and its first launch fails with "named item
 *   not found".  Left out, the lookup fails like for any kernel the image
 *   lacks, so the engine takes the fallback it has for a missing optional
 *   kernel.  The kernels left out are therefore NOT exercised by the sim;
 *   one line on stderr names them.  The machine BSP parser has no drop mode.
 *   Tested by tests/run.sh (test_sim_image.c): strict and fill tables, the
 *   filled layout against the core's descriptor conversion, real launches
 *   of filled twins, the table-full path, garbage images, unload/reload.
 *
 * Device model (kuda_sim_device_attr):
 *   The core now unwraps nvcc fatbins and kfatbin containers itself
 *   (module.c module_load_data) before this hook sees the bytes, and picks
 *   the entry for the device's compute capability.  The bsp_default.c weak
 *   model reports compute capability 0.0, so with it every fatbin and
 *   kfatbin (kuda/cubin/ops.fatbin, ops.kfatbin) failed with
 *   KUDA_ERROR_NO_BINARY_FOR_GPU.  The upstream Orin BSP gives its host
 *   simulator the GA10B model (hardwares/.../libs/kuda/src/ga10b_model.c).
 *   The table below reports NVIDIA's published compute capability 8.7
 *   limits, so container selection, occupancy and the engine's block-size
 *   choices see an sm_87 device like the one the shipped images are built
 *   for.  It was NOT compared with ga10b_model.c (the hardwares submodule
 *   was not checked out when it was written), and nothing here was measured
 *   on a board.
 *
 * The other BSP symbols keep their bsp_default.c weak fallbacks
 * (kuda_backend_bsp -> CPU sim, kuda_sim_arch_ok accepting every arch);
 * kuda_sim_module_ops comes from ops/sim_kernels.c.
 */
#include "internal.h"
#include "cubin.h"
#include "fatbin.h"
#include <kuda_sim.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Fatbin entry to pick and compute capability of the device model: the
 * shipped kuda/cubin/ops.fatbin is sm_87 (Orin).  fatbin_select also accepts
 * a lower SM of the same major. */
#ifndef KUDA_SIM_HOST_SM
#define KUDA_SIM_HOST_SM 87
#endif

/* ---- device model ------------------------------------------------------ */

/* sm_87 (Jetson Orin, GA10B): 8 SMs, 48 warps per SM, up to 164 KB of
 * shared memory per SM (163 KB opt-in per block). */
CUresult kuda_sim_device_attr(CUdevice_attribute attrib, int *pi)
{
    if (!pi)
        return KUDA_ERROR_INVALID_VALUE;
    switch (attrib) {
    case KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:          *pi = 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:                *pi = 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:                *pi = 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:                *pi = 64; break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:                 *pi = 0x7fffffff; break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:                 *pi = 65535; break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:                 *pi = 65535; break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:    *pi = 48 * 1024; break;
    case KU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY:          *pi = 64 * 1024; break;
    case KU_DEVICE_ATTRIBUTE_WARP_SIZE:                      *pi = 32; break;
    case KU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:        *pi = 65536; break;
    case KU_DEVICE_ATTRIBUTE_CLOCK_RATE:                     *pi = 625000; break;
    case KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:           *pi = 8; break;
    case KU_DEVICE_ATTRIBUTE_INTEGRATED:                     *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:            *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:             *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE:              *pi = 2133000; break;
    case KU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH:        *pi = 128; break;
    case KU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:                  *pi = 512 * 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = 48 * 32; break;
    case KU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:             *pi = 2; break;
    case KU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:             *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:       *pi = KUDA_SIM_HOST_SM / 10; break;
    case KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:       *pi = KUDA_SIM_HOST_SM % 10; break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: *pi = 164 * 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: *pi = 65536; break;
    case KU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:             *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: *pi = 163 * 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR:  *pi = 16; break;
    case KU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK: *pi = 1024; break;
    default:
        return KUDA_ERROR_INVALID_VALUE;
    }
    return KUDA_SUCCESS;
}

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

/* ---- fill mode ---------------------------------------------------------- */

static int fill_twins_requested(void)
{
    const char *v = getenv("KUDA_SIM_FILL_TWINS");
    return v && strcmp(v, "1") == 0;
}

static int module_has_kernel(const struct CUmod_st *mod, const char *name)
{
    for (int i = 0; i < mod->nkernels; i++)
        if (strcmp(mod->kernels[i].name, name) == 0)
            return 1;
    return 0;
}

/* Kernel entry for twin sk, laid out like module.c's module_load_sim (the
 * table sim_abi_matches compares against).  Returns 0, or -1 when the
 * descriptor is one module_load_sim would refuse. */
static int twin_entry(struct kuda_kernel_info *k, const struct kuda_sim_kernel *sk)
{
    if (!sk->name || !sk->invoke || sk->nparams > KUDA_SIM_MAX_PARAMS ||
        sk->nparams > KUDA_MAX_PARAMS)
        return -1;
    size_t len = strlen(sk->name);
    if (len == 0 || len >= KUDA_NAME_MAX)
        return -1;
    for (unsigned p = 0; p < sk->nparams; p++) {
        unsigned sz = sk->param_size[p];
        if (sz == 0 || sz > 16 || (sz & (sz - 1)))
            return -1;
    }

    memset(k, 0, sizeof(*k));
    memcpy(k->name, sk->name, len + 1);
    k->nparams = (uint16_t)sk->nparams;
    k->param_base = 0x160;
    unsigned off = 0;
    for (unsigned p = 0; p < sk->nparams; p++) {
        unsigned sz = sk->param_size[p];
        off = (off + sz - 1) & ~(sz - 1);
        k->params[p].ordinal = (uint16_t)p;
        k->params[p].offset = (uint16_t)off;
        k->params[p].size = (uint16_t)sz;
        off += sz;
    }
    k->param_total = (uint16_t)((off + 3) & ~3u);
    return 0;
}

/* ---- drop mode ---------------------------------------------------------- */

static int drop_untwinned_requested(void)
{
    const char *v = getenv("KUDA_SIM_DROP_UNTWINNED");
    return v && strcmp(v, "1") == 0;
}

static int has_twin(const char *name)
{
    const struct kuda_sim_module *sm = &kuda_sim_module_ops;

    for (unsigned i = 0; sm->kernels && i < sm->nkernels; i++)
        if (sm->kernels[i].name && strcmp(sm->kernels[i].name, name) == 0)
            return 1;
    return 0;
}

/* Removes the image kernels that have no C twin, keeping the order of the
 * others; prints one line naming them.  Runs before any lookup, so no
 * function handle points into the table yet. */
static void drop_untwinned(CUmodule mod)
{
    int kept = 0, dropped = 0;

    for (int i = 0; i < mod->nkernels; i++) {
        if (has_twin(mod->kernels[i].name)) {
            if (kept != i)
                mod->kernels[kept] = mod->kernels[i];
            kept++;
            continue;
        }
        if (dropped++ == 0)
            fprintf(stderr, "kuda sim: KUDA_SIM_DROP_UNTWINNED=1: image (sm_%d) "
                    "kernels without a C twin, left out of the module:", mod->arch);
        fprintf(stderr, " %s", mod->kernels[i].name);
    }
    if (dropped) {
        fputc('\n', stderr);
        memset(&mod->kernels[kept], 0,
               (size_t)(mod->nkernels - kept) * sizeof(mod->kernels[0]));
        mod->nkernels = kept;
    }
}

/* Appends the twins the image lacks; prints one line naming them. */
static void fill_missing_twins(CUmodule mod)
{
    const struct kuda_sim_module *sm = &kuda_sim_module_ops;
    int filled = 0, missed = 0;

    if (!sm->kernels)
        return;
    for (unsigned i = 0; i < sm->nkernels; i++) {
        const struct kuda_sim_kernel *sk = &sm->kernels[i];
        if (!sk->name || module_has_kernel(mod, sk->name))
            continue;
        if (mod->nkernels < KUDA_MAX_KERNELS &&
            twin_entry(&mod->kernels[mod->nkernels], sk) == 0) {
            if (filled++ == 0)
                fprintf(stderr, "kuda sim: KUDA_SIM_FILL_TWINS=1: image (sm_%d) "
                        "lacks kernels that have C twins; filled:", mod->arch);
            fprintf(stderr, " %s", sk->name);
            mod->nkernels++;
        } else {
            missed++;
        }
    }
    if (missed) {
        fprintf(stderr, "%s not filled (kernel table full or invalid twin "
                "descriptor):", filled ? ";" : "kuda sim: KUDA_SIM_FILL_TWINS=1:");
        for (unsigned i = 0; i < sm->nkernels; i++) {
            const struct kuda_sim_kernel *sk = &sm->kernels[i];
            if (sk->name && !module_has_kernel(mod, sk->name))
                fprintf(stderr, " %s", sk->name);
        }
    }
    if (filled || missed)
        fputc('\n', stderr);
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
    if (drop_untwinned_requested())
        drop_untwinned(mod);
    if (fill_twins_requested())
        fill_missing_twins(mod);
    return KUDA_SUCCESS;

fail:
    /* Leave the module as the core handed it over: no half-filled table. */
    memset(mod->kernels, 0, sizeof(mod->kernels));
    free(copy);
    free(img);
    return r;
}
