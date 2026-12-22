/*
 * kmeta.h - the kernel-metadata sidecar shared by the kudacc GLSL code
 * generator and both backend executables (kudacc-nv / kudacc-qc).
 *
 * kfe parses a .cu translation unit; codegen emits one GLSL ES 3.10 compute
 * shader per __global__ kernel plus a single binary sidecar describing every
 * kernel's parameter layout, work-group shape, shared-memory size and the
 * Adreno/nv launch metadata.  The backends consume the sidecar (which embeds the
 * GLSL text) so they never re-parse CUDA: they compile the GLSL through
 * pglcompiler, reflect the scalar uniforms ("p<ordinal>") to dword offsets,
 * and pack the per-target artifact (sm_87 cubin / Adreno image).
 *
 * The parameter window mirrors q8b_kuda_record / nv_cubin_param rules:
 * pointer args occupy 8 bytes, scalar args 4 bytes, each aligned to its size,
 * laid out in declaration (ordinal) order starting at param_base 0x160.
 * Pointer args become std430 SSBOs in pointer-ordinal order; scalar args
 * become default-block uniforms named "p<ordinal>".
 *
 * This header is freestanding (stdint only) so the host backends and the
 * code generator include it identically.
 */
#ifndef KUDACC_KMETA_H
#define KUDACC_KMETA_H

#include <stdint.h>

#define KMETA_MAGIC        0x4154454du   /* "META" little-endian */
#define KMETA_VERSION      1u
#define KMETA_MAX_PARAMS   32u
#define KMETA_MAX_SSBO     16u
#define KMETA_NAME_MAX     128u
#define KMETA_PARAM_BASE   0x160u

/* Target scalar ABI shared by the frontend type system and codegen.  These
 * are the *target's* widths, never the host's sizeof: both current targets
 * (sm_87, a690) use 8-byte pointers and 8-byte size_t/ptrdiff_t.  64-bit
 * arithmetic has no lowering path yet, so codegen keeps the 32-bit mapping
 * but declares the narrowing per kernel instead of changing width silently. */
#define KMETA_PTR_BYTES    8u
#define KMETA_SIZE_T_BYTES 8u
#define KMETA_INT64_BYTES  8u
#define KMETA_FP64_BYTES   8u

/* GLSL profile codegen emits; the backend frontend context must match it. */
#define KMETA_GLSL_ES310    0u
#define KMETA_GLSL_DESK450  1u
#define KMETA_GLSL_ES320    2u

/* param flag bits (shared with q8b_kuda_image.h Q8B_KUDA_PARAM_ROWS) */
#define KMETA_PARAM_ROWS   1u            /* a row count; rows_per_group launch */
#define KMETA_PARAM_READONLY 2u          /* const pointee: readonly SSBO       */

/* argument kind */
#define KMETA_ARG_POINTER  0u
#define KMETA_ARG_SCALAR   1u

/* pointee / scalar element base, matching kfe_base low values so the backend
 * can choose the SSBO element type without including kfe.h. */
#define KMETA_ELEM_FLOAT   0u
#define KMETA_ELEM_INT     1u
#define KMETA_ELEM_UINT    2u
#define KMETA_ELEM_UINT8   3u            /* byte buffer: uint SSBO + extraction */
#define KMETA_ELEM_UINT16  4u            /* halfword buffer: uint SSBO + extract */
#define KMETA_ELEM_FLOAT4  5u            /* 16-byte vector pointee */

struct kmeta_param {
    uint16_t ordinal;        /* declaration order == param window order        */
    uint16_t kind;           /* KMETA_ARG_POINTER / KMETA_ARG_SCALAR           */
    uint16_t size;           /* bytes in the param window (8 pointer, 4 scalar)*/
    uint16_t offset;         /* byte offset within the param window            */
    uint16_t elem_size;      /* pointee element bytes (1/2/4/16); 0 for scalar */
    uint16_t elem_base;      /* KMETA_ELEM_* of pointee / scalar               */
    uint16_t flags;          /* KMETA_PARAM_ROWS etc.                          */
    uint16_t binding;        /* SSBO binding for pointers; 0xffff for scalars  */
    uint16_t uniform_dword;  /* backend-filled reflection offset; 0xffff init  */
    uint16_t reserved;
};

struct kmeta_kernel {
    char     name[KMETA_NAME_MAX];
    uint32_t local_size[3];          /* baked work-group shape                 */
    uint32_t shared_size;            /* static __shared__ bytes                */
    uint32_t glsl_offset;            /* offset of GLSL text in the payload     */
    uint32_t glsl_bytes;             /* GLSL text length (no NUL)              */
    uint16_t nparams;
    uint16_t pointer_count;
    uint16_t scalar_count;
    uint16_t rows_per_group;         /* "// q8b_rows_per_group N", 0 = none    */
    uint16_t grid_stride;            /* "// v3d_grid_stride": collapsible grid */
    uint16_t grid_dim_present;       /* kernel reads gridDim -> u_gdim{xyz}    */
    uint16_t null_mask_present;      /* q8b_null_mask uniform emitted          */
    uint16_t uses_shuffle;           /* warp shuffle -> shared emulation       */
    uint16_t block_dim_present;      /* kernel reads blockDim -> u_bdim{xyz}   */
    uint16_t pointer_ordinals[KMETA_MAX_SSBO];
    struct kmeta_param params[KMETA_MAX_PARAMS];
};

struct kmeta_header {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t kernel_count;
    uint32_t total_bytes;            /* header + records + GLSL payload        */
    uint32_t reserved[3];
};

#endif /* KUDACC_KMETA_H */