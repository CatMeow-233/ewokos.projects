/*
 * internal.h - libkuda core state and backend contract.
 *
 * The core (api/module/mem/launch/stream) owns handle validation, object
 * lifetime and the machine-independent cubin/QMD machinery; a backend owns
 * everything touching hardware.  M0 ships the orin backend skeleton: static
 * GA10B device properties + /dev/nvgpu probe, with hardware paths returning
 * KUDA_ERROR_NOT_SUPPORTED until the nvgpu GR driver (M1) plugs in here.
 *
 * Ownership: a context owns its modules, streams and events (intrusive
 * lists), a module owns the function handles it handed out.  Destroying the
 * owner destroys what it owns, so no handle outlives the object it points to.
 * A handle is valid iff it is reachable from the live context list
 * (kuda_*_live): validation never dereferences the handle, so a stale handle
 * to a destroyed object is rejected without touching freed memory.
 */
#ifndef KUDA_INTERNAL_H
#define KUDA_INTERNAL_H

#include <kuda.h>
#include <stdint.h>
#include "cubin.h"

struct CUctx_st {
    const struct kuda_backend *be;
    CUdevice dev;
    unsigned flags;
    void *be_priv;
    struct CUmod_st *mods;
    struct CUstream_st *streams;
    struct CUevent_st *events;
    struct CUctx_st *next;
};

struct CUmod_st {
    CUcontext ctx;
    uint8_t *image_copy;      /* owned cubin buffer */
    struct cubin_image img;   /* pointers into image_copy */
    void *be_priv;
    struct CUfunc_st *funcs;
    struct CUmod_st *next;
};

struct CUfunc_st {
    CUmodule mod;
    const struct cubin_kernel *kernel;
    uint32_t max_dyn_smem;    /* valid when dyn_smem_set */
    int dyn_smem_set;         /* kuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE) */
    int be_id;                /* backend kernel id, -1 until first launch */
    struct CUfunc_st *next;
};

struct CUstream_st {
    CUcontext ctx;
    unsigned flags;
    void *be_priv;
    struct CUstream_st *next;
};

struct CUevent_st {
    CUcontext ctx;
    unsigned flags;
    void *be_priv;
    struct CUevent_st *next;
};

struct kuda_launch_cfg {
    unsigned grid[3];
    unsigned block[3];
    unsigned smem;            /* static + dynamic bytes */
    CUstream stream;          /* NULL = default stream */
    const void *params;       /* cbank0 param window, k->param_total bytes */
    size_t params_size;
};

struct kuda_backend {
    const char *name;
    /* Number of devices present (0 when the driver node is absent). */
    int (*probe)(void);
    CUresult (*device_name)(CUdevice dev, char *name, int len);
    CUresult (*device_attr)(CUdevice dev, CUdevice_attribute attrib, int *pi);
    CUresult (*device_total_mem)(CUdevice dev, size_t *bytes);
    CUresult (*ctx_create)(CUcontext ctx);
    /* Releases every device allocation still owned by the context. */
    CUresult (*ctx_destroy)(CUcontext ctx);
    CUresult (*ctx_sync)(CUcontext ctx);
    /* img is already parsed; validate arch and upload code/constants. */
    CUresult (*module_load)(CUmodule mod);
    CUresult (*module_unload)(CUmodule mod);
    CUresult (*mem_alloc)(CUcontext ctx, CUdeviceptr *dptr, size_t bytes);
    CUresult (*mem_free)(CUcontext ctx, CUdeviceptr dptr);
    CUresult (*mem_info)(CUcontext ctx, size_t *free, size_t *total);
    CUresult (*memcpy_h2d)(CUcontext ctx, CUdeviceptr dst, const void *src, size_t n);
    CUresult (*memcpy_d2h)(CUcontext ctx, void *dst, CUdeviceptr src, size_t n);
    CUresult (*memcpy_d2d)(CUcontext ctx, CUdeviceptr dst, CUdeviceptr src, size_t n);
    CUresult (*memset_d8)(CUcontext ctx, CUdeviceptr dst, unsigned char v, size_t n);
    CUresult (*memset_d32)(CUcontext ctx, CUdeviceptr dst, unsigned int v, size_t n);
    CUresult (*launch)(CUcontext ctx, CUfunction f, const struct kuda_launch_cfg *cfg);
    CUresult (*stream_create)(CUstream s);
    CUresult (*stream_destroy)(CUstream s);
    /* s == NULL addresses the context's default stream. */
    CUresult (*stream_sync)(CUcontext ctx, CUstream s);
    CUresult (*stream_query)(CUcontext ctx, CUstream s);
    CUresult (*stream_wait_event)(CUcontext ctx, CUstream s, CUevent ev, unsigned flags);
    CUresult (*event_create)(CUevent ev);
    CUresult (*event_destroy)(CUevent ev);
    CUresult (*event_record)(CUevent ev, CUstream s);
    CUresult (*event_sync)(CUevent ev);
    CUresult (*event_query)(CUevent ev);
    CUresult (*event_elapsed)(CUevent start, CUevent end, float *ms);
};

const struct kuda_backend *kuda_backend_orin(void);
const struct kuda_backend *kuda_backend_sim(void);

/* GA10B (sm_87) device model shared by the orin backend and the simulator
 * (ga10b.c): attribute table and the SM shared-memory carveout list. */
#define KUDA_GA10B_SM               87
#define KUDA_GA10B_MAX_WARPS_PER_SM 48
#define KUDA_GA10B_NSMEM            8
extern const uint16_t kuda_ga10b_smem_kb[KUDA_GA10B_NSMEM];
CUresult kuda_ga10b_device_attr(CUdevice_attribute attrib, int *pi);

/* Core state (api.c) */
extern int kuda_initialized;
extern const struct kuda_backend *kuda_be;
extern int kuda_ndev;
extern CUcontext kuda_ctx_list;
extern CUcontext kuda_ctx_current;

CUresult kuda_check_init(void);
CUresult kuda_check_device(CUdevice dev);
CUresult kuda_check_ctx(CUcontext ctx);

/* Handle liveness across all contexts; false for NULL. */
int kuda_ctx_live(CUcontext ctx);
int kuda_mod_live(CUmodule mod);
int kuda_func_live(CUfunction f);
int kuda_stream_live(CUstream s);
int kuda_event_live(CUevent ev);
CUresult kuda_current_ctx(CUcontext *out);

/* Unlink from the owner, release backend state and free (module.c/stream.c). */
void kuda_module_destroy(CUmodule mod);
void kuda_stream_destroy(CUstream s);
void kuda_event_destroy(CUevent ev);

/* Dynamic shared memory a launch of f may request: the opt-in value set via
 * kuFuncSetAttribute, else MAX_SHARED_MEMORY_PER_BLOCK minus the kernel's
 * static shared memory (0 if the static part alone exceeds it). */
CUresult kuda_func_max_dyn_smem(CUfunction f, uint32_t *bytes);

#endif /* KUDA_INTERNAL_H */
