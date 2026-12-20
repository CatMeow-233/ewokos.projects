/*
 * kcaps.h - the single capability declaration contract shared by the kudacc
 * driver, both backend executables and the host verification tools.
 *
 * Three machine-readable surfaces, one vocabulary:
 *   --caps    backend declaration: target identity, layout/ABI, resources,
 *             per-feature status, runtime container contract.
 *   --report  per-kernel compile outcome (emitted / declined + feature id).
 *   --expect  kernel manifest: the independent expected-kernel list, one
 *             entry per __global__ in the TU, per target emit or decline.
 *
 * A feature carries four independent status dimensions (hardware present,
 * compiler implemented, runtime contract available, test verified).  A
 * hardware bit or a language switch alone never means "supported".
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDACC_KCAPS_H
#define KUDACC_KCAPS_H

#include <stdint.h>
#include <stdio.h>

#define KCAPS_VERSION      1u
#define KCAP_NAME_MAX      128u
#define KCAP_MSG_MAX       256u

/* Ledger vocabulary: the reason a kernel is not emitted.  Shared by the
 * declaration, the compile-time diagnostics and the kernel manifest so a
 * decline can never be silent or unattributed. */
enum kcap_feature {
    KCAP_SHARED_CAP = 0,     /* static shared exceeds the target cap        */
    KCAP_SSBO_ABI,           /* more pointer args than the sidecar ABI      */
    KCAP_WARP_SYNC,          /* __syncwarp / masked warp convergence        */
    KCAP_WARP_SHUFFLE,       /* mask/width-preserving shuffle               */
    KCAP_INLINE_PTX,         /* inline asm (mma.sync, ldmatrix, cp.async)   */
    KCAP_WMMA,               /* nvcuda::wmma fragment API                   */
    KCAP_INT64,              /* 64-bit integer arithmetic                   */
    KCAP_FP64,               /* double arithmetic                           */
    KCAP_FP16,               /* half arithmetic                             */
    KCAP_ATOMICS,            /* atomicAdd and friends                       */
    KCAP_TEMPLATES,          /* function/class templates                    */
    KCAP_REFERENCES,         /* C++ references                              */
    KCAP_DEVICE_MALLOC,      /* device-side malloc/new                      */
    KCAP_DYNAMIC_PARALLELISM,/* device-side kernel launch                   */
    KCAP_PRINTF,             /* device printf                               */
    KCAP_RDC,                /* relocatable device code / device link       */
    KCAP_RECURSION,          /* recursive device calls                      */
    KCAP_INDIRECT_CALL,      /* indirect / function-pointer calls           */
    KCAP_AGGREGATE_PTR,      /* pointer-to-array and aggregate pointer casts */
    KCAP_DYNAMIC_SHARED,     /* extern __shared__ dynamic shared array      */
    KCAP_POINTER_MODEL,      /* pointer index whose buffer binding is unknown */
    KCAP_FP_RESIDUAL,        /* emitted; bounded ULP residual vs nvcc, not bit-exact */
    KCAP_DIV_SHFL,           /* shuffle lowered inside lane-divergent control flow */
    KCAP_THREADFENCE,        /* __threadfence() device-scope memory fence   */
    KCAP_PREPROCESS,         /* macro-gated out of this target's own TU     */
    KCAP_FEATURE_COUNT
};

const char *kcap_feature_name(int f);
int         kcap_feature_id(const char *name);   /* -1 when unknown */

/* Map a codegen lowering diagnostic to the capability it is missing.  Returns
 * -1 when the diagnostic does not identify a declared feature, so an
 * unattributed decline can never be accepted silently. */
int         kcap_feature_from_reason(const char *reason);

struct kcap_status {
    uint8_t hw;          /* hardware has it                                  */
    uint8_t compiler;    /* this compiler implements it end to end           */
    uint8_t runtime;     /* loader/launch contract carries it                */
    uint8_t tested;      /* a test exercises it on the real target           */
};

struct kcaps {
    const char *target;       /* orin.nano | qcom8gen3                      */
    const char *arch;         /* sm_87 | a690                               */
    const char *backend;      /* kudacc-nv | kudacc-qc                      */
    const char *container;    /* cubin | q8b                                */
    const char *glsl_profile; /* GLSL version the frontend context accepts  */
    const char *hardware_profile;
    uint32_t hardware_profile_version;
    uint32_t pointer_bytes;
    uint32_t param_base;
    uint32_t max_params;
    uint32_t max_ssbo;
    uint32_t cb0_bytes;       /* 0 when the target has no cb0 window        */
    uint32_t shared_bytes;    /* static shared cap; 0 = not declared        */
    uint32_t warp_lanes;      /* CUDA logical warp the source programs for  */
    uint32_t subgroup_lanes;  /* physical wave; 0 = backend not declaring it */
    struct kcap_status feat[KCAP_FEATURE_COUNT];
};

void kcaps_emit_json(const struct kcaps *c, FILE *out);

/* ---- per-kernel compile report ------------------------------------------- */

#define KCAP_EMIT     0
#define KCAP_DECLINE  1
/* Emitted, but known to diverge numerically for a declared reason (e.g. fp64
 * narrowed to float).  Compiles and runs, yet is NOT counted as supported:
 * the four-dimensional status keeps "compiler emits" separate from "test
 * verified".  The gate requires it to be emitted and reports it separately. */
#define KCAP_DIVERGE  2

struct kcap_entry {
    char name[KCAP_NAME_MAX];
    int  state;                 /* KCAP_EMIT / KCAP_DECLINE                 */
    int  feature;               /* kcap_feature when declined, else -1      */
    char msg[KCAP_MSG_MAX];
};

struct kcap_list {
    struct kcap_entry *e;
    uint32_t n, cap;
};

void kcap_list_free(struct kcap_list *l);
int  kcap_list_add(struct kcap_list *l, const char *name, int state,
                   int feature, const char *msg);
const struct kcap_entry *kcap_list_find(const struct kcap_list *l,
                                        const char *name);
int  kcap_report_write(const struct kcap_list *l, const char *path);
int  kcap_report_read(struct kcap_list *l, const char *path,
                      char *err, size_t errsz);

/* ---- expected-kernel manifest -------------------------------------------- */

struct kcap_expect {
    char name[KCAP_NAME_MAX];
    int  nv_state, qc_state;    /* KCAP_EMIT / KCAP_DECLINE                 */
    int  nv_feature, qc_feature;
};

struct kcap_manifest {
    struct kcap_expect *e;
    uint32_t n, cap;
};

void kcap_manifest_free(struct kcap_manifest *m);
int  kcap_manifest_load(struct kcap_manifest *m, const char *path,
                        char *err, size_t errsz);
const struct kcap_expect *kcap_manifest_find(const struct kcap_manifest *m,
                                             const char *name);

/* Independent of kfe: scan preprocessed CUDA text for __global__ kernel
 * names, so a frontend that silently drops a declaration is still visible.
 * Returns the count, or -1 when max is exceeded. */
int  kcap_scan_kernels(const char *src, char (*names)[KCAP_NAME_MAX], int max);

#endif /* KUDACC_KCAPS_H */