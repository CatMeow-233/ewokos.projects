/*
 * rvk_image.h - Self-contained PIC RISC-V (RV64GCV + Zvfh) KUDA binary image
 * format and kernel invocation ABI.
 *
 * Shared between:
 *   - projects/kudacc (rv_c codegen + kudacc-rv backend packer)
 *   - projects/kudacc/tests/verify_rv.c (QEMU user-mode numerical verifier)
 *   - hardwares/spacemit/k3/system/libs/kuda (EwokOS K3 dynamic loader & A100 pool)
 *
 * Wire layout (all little-endian):
 *   [0 .. sizeof(rvk_header))                   struct rvk_header
 *   [header_bytes .. +count*sizeof(record))     struct rvk_kernel_record[kernel_count]
 *   [code_offset .. code_offset + code_size)    position-independent RV64 code + rodata
 *
 * Every compiled kernel is a position-independent function at
 * (exec_base + record.entry_offset) with signature kuda_rv_block_fn.
 * All external math helpers are invoked through the caller-supplied
 * kuda_rv_rt_t function-pointer table, so the code blob has zero undefined
 * external symbols and requires zero runtime relocations.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDA_RVK_IMAGE_H
#define KUDA_RVK_IMAGE_H

#include <stddef.h>
#include <stdint.h>

#define RVK_MAGIC       0x314B5652u /* "RVK1" little-endian */
#define RVK_VERSION     1u
#define RVK_MAX_KERNELS 128u
#define RVK_MAX_PARAMS  32u
#define RVK_NAME_MAX    128u

/* ISA feature bits required by the code blob */
#define RVK_ISA_RV64GC  (1u << 0)
#define RVK_ISA_RVV10   (1u << 1)
#define RVK_ISA_ZVFH    (1u << 2)
#define RVK_ISA_IME2    (1u << 3)

/* Per-kernel metadata flags */
#define RVK_FLAG_HAS_BARRIER   (1u << 0)
#define RVK_FLAG_HAS_SHUFFLE   (1u << 1)
#define RVK_FLAG_USES_SMEM     (1u << 2)
#define RVK_FLAG_COMPACT_SOA   (1u << 3) /* _smem layout is [_sh | _dyn_smem | _soa(_nt_pad)] */
#define RVK_FLAG_GRID_STRIDE   (1u << 4) /* contiguous [0..N) grid-stride partition (grid[0] coalescable) */
#define RVK_FLAG_LINEAR_1D     (1u << 5) /* pure 1D linear gid = bx*bdimx+tx (grid*block coalescable) */
#define RVK_FLAG_SPLIT_RED     (1u << 6) /* supports 2-phase multi-core split-reduction on grid=1 */

/* Split-reduction phase tags passed via kuda_rv_dim_t.grid[2] */
#define RVK_SPLIT_RED_PHASE1   0x80000001u
#define RVK_SPLIT_RED_PHASE2   0x80000002u

/* High bit of kuda_rv_dim_t.vlenb (legacy v4 compatibility; v5+ uses kuda_rv_rt_t.hw_caps) */
#define RVK_VLENB_IME2_FLAG    0x80000000u

/* Runtime hardware capability bits reported via kuda_rv_rt_t.hw_caps (v5+) */
#define RVK_CAP_RVV10          (1ULL << 0)
#define RVK_CAP_ZVFH           (1ULL << 1)
#define RVK_CAP_ZICBOP         (1ULL << 2)
#define RVK_CAP_IME2           (1ULL << 3)

/* Upper 16 bits of flags: compact SoA bytes per thread (0 on legacy images) */
#define RVK_FLAGS_SOA_SHIFT    16u
#define RVK_FLAGS_SOA_MASK     0xFFFFu

/* Parameter kind (low byte = base kind; bit 8 = writable pointer for cache coherence) */
#define RVK_ARG_POINTER   0u
#define RVK_ARG_SCALAR    1u
#define RVK_ARG_WRITABLE  0x100u

#define KUDA_RV_MAX_TILE_KEYS 4u

struct rvk_header {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t isa_flags;
    uint32_t kernel_count;
    uint32_t code_offset;   /* 64-byte aligned offset of PIC code blob */
    uint32_t code_size;     /* size of PIC .text + .rodata */
    uint32_t total_bytes;   /* full image extent */
};

struct rvk_param {
    uint16_t ordinal;
    uint16_t offset;        /* natural-aligned byte offset in params window */
    uint16_t size;          /* 8 for pointer, 4 for float/int/uint, etc. */
    uint16_t kind;          /* RVK_ARG_POINTER / RVK_ARG_SCALAR */
};

struct rvk_kernel_record {
    char     name[RVK_NAME_MAX];
    uint32_t entry_offset;  /* offset from exec_base to kuda_rv_block_fn */
    uint32_t shared_size;   /* static __shared__ bytes */
    uint32_t flags;         /* RVK_FLAG_* */
    uint16_t nparams;
    uint16_t param_total;   /* 4-byte aligned total param window bytes */
    struct rvk_param params[RVK_MAX_PARAMS];
};

/* Launch dimensions passed to each compiled block function */
typedef struct {
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t dyn_smem_bytes;
    uint32_t vlenb;         /* runtime RVV vlenb (A100 = 128, X100 = 32, scalar = 0) */
} kuda_rv_dim_t;

#define KUDA_RV_RT_VERSION 5u

/* Host/EwokOS-supplied math & generic layout runtime table (avoids external ELF relocations) */
typedef struct {
    uint32_t version;
    uint32_t reserved;
    float (*expf_fn)(float);
    float (*exp2f_fn)(float);
    float (*logf_fn)(float);
    float (*log2f_fn)(float);
    float (*log10f_fn)(float);
    float (*sinf_fn)(float);
    float (*cosf_fn)(float);
    float (*tanf_fn)(float);
    float (*asinf_fn)(float);
    float (*acosf_fn)(float);
    float (*atanf_fn)(float);
    float (*atan2f_fn)(float, float);
    float (*sinhf_fn)(float);
    float (*coshf_fn)(float);
    float (*tanhf_fn)(float);
    float (*powf_fn)(float, float);
    float (*erff_fn)(float);
    float (*cbrtf_fn)(float);
    float (*hypotf_fn)(float, float);
    float (*floorf_fn)(float);
    float (*ceilf_fn)(float);
    float (*roundf_fn)(float);
    float (*truncf_fn)(float);
    float (*rintf_fn)(float);
    float (*fmodf_fn)(float, float);
    float (*copysignf_fn)(float, float);
    /* v4: unified format-agnostic 32-row tile cache with multi-pointer key tracking
     * (1..KUDA_RV_MAX_TILE_KEYS), automatic write-invalidation coherence, and LRU memory cap. */
    void *rt_ctx;
    const void *(*get_tile_fn)(void *rt_ctx,
                               const void *const *keys, const size_t *key_spans,
                               uint32_t nkeys,
                               int32_t n_rows, int32_t n_tiles, uint32_t tile_bytes,
                               uint64_t tag,
                               void (*extract_strip_fn)(const void *params, int32_t row0,
                                                        uint8_t *strip_dst),
                               const void *params,
                               int32_t r0, int32_t r1);
    /* v5: explicit runtime hardware capability bitmap (RVK_CAP_*), keeping
     * kuda_rv_dim_t.vlenb as a pure vector-register byte length. */
    uint64_t hw_caps;
} kuda_rv_rt_t;

/* Compiled kernel block-level entry point signature */
typedef void (*kuda_rv_block_fn)(
    const void          *params,
    const kuda_rv_dim_t *dim,
    uint32_t             bx,
    uint32_t             by,
    uint32_t             bz,
    void                *smem,
    const kuda_rv_rt_t  *rt
);

#endif /* KUDA_RVK_IMAGE_H */
