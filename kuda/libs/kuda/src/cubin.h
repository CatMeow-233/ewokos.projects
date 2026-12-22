/*
 * cubin.h - NVIDIA cubin (KUDA ELF) parser, machine-independent.
 *
 * Extracts per-kernel SASS text, register/local/shared usage and the constant
 * bank 0 parameter layout from a cubin produced by `nvcc -cubin`.  The ELF
 * container and .nv.info attribute stream are identical across SM versions;
 * only the SASS encoding differs, so this parser serves any arch.
 *
 * .nv.info attribute stream format (verified against real sm_75/sm_61 cubins
 * and CuAssembler's CuNVInfo.py): each entry is a little-endian u16 key
 * (attr<<8 | fmt) followed by a fmt-dependent value:
 *   fmt 1 (NVAL): 2 pad bytes; fmt 2/3 (BVAL/HVAL): u16 value;
 *   fmt 4 (SVAL): u16 byte length (multiple of 4) + u32 elements.
 */
#ifndef KUDA_CUBIN_H
#define KUDA_CUBIN_H

#include <stddef.h>
#include <stdint.h>

#define KUBIN_MAX_KERNELS 128
#define KUBIN_MAX_PARAMS  32
#define KUBIN_MAX_EXITS   32
#define KUBIN_NAME_MAX    128
#define KUBIN_NUM_CBANKS  8
#define KUBIN_MAX_RELOCS  64

#define KUBIN_OK            0
#define KUBIN_ERR_IMAGE     (-1)  /* malformed ELF / inconsistent metadata */
#define KUBIN_ERR_UNSUPPORTED (-2) /* encoding this loader does not handle */
#define KUBIN_ERR_RESOURCES (-3)  /* more kernels/params than the static caps */

struct cubin_param {
    uint16_t ordinal;
    uint16_t offset;  /* byte offset within the kernel's cbank0 param window */
    uint16_t size;    /* bytes (KPARAM_INFO carries 14 bits: by-value structs) */
};

/* Initial contents of one constant bank (.nv.constant<N>[.<kernel>]). */
struct cubin_cbank {
    const uint8_t *data;
    uint32_t size;
};

struct cubin_kernel {
    char name[KUBIN_NAME_MAX];
    uint32_t sym_index;
    const uint8_t *text;      /* SASS, 0x80-aligned within the image */
    uint32_t text_size;
    uint16_t reg_count;       /* GPRs per thread */
    uint16_t frame_size;      /* per-thread local memory (FRAME_SIZE) */
    uint16_t min_stack;       /* deepest frame chain incl. callees (MIN_STACK_SIZE) */
    uint16_t crs_size;        /* call-return stack (CRS_STACK_SIZE) */
    uint32_t shared_size;     /* static shared bytes (.nv.shared) */
    /* Per-kernel banks: [0] holds the param window plus compiler constants,
     * [2] literal constants (e.g. powf/cosf tables).  size 0 = bank unused. */
    struct cubin_cbank cbank[KUBIN_NUM_CBANKS];
    uint16_t param_base;      /* cbank0 offset of the param window (0x160 on sm75) */
    uint16_t param_total;     /* total param bytes (CBANK_PARAM_SIZE) */
    uint16_t nparams;
    struct cubin_param params[KUBIN_MAX_PARAMS]; /* indexed by ordinal */
    uint32_t exit_offsets[KUBIN_MAX_EXITS];
    uint16_t nexit;
};

/* One decoded relocation entry against a loaded section (.rel / .rela).
 * The supported pattern is a full 64-bit device address (R_CUDA_64, the
 * sm_8x type 2) patched into the module-wide bank-4 address table, resolving
 * to a module-scope device object in .nv.global.init / .nv.global. */
struct cubin_reloc {
    uint32_t sym_index;     /* ELF symbol whose device address is patched */
    uint32_t type;          /* r_info type (2 = R_CUDA_64) */
    uint32_t offset;        /* byte offset within the target constant bank */
    uint32_t global_offset; /* symbol offset within the uploaded global blob */
    uint64_t addend;        /* SHT_REL implicit addend (bytes already in place) */
    int bank;               /* module-wide constant bank index, -1 = other */
    int supported;          /* this loader implements this entry's pattern */
};

struct cubin_image {
    const uint8_t *data;      /* caller-owned buffer, must outlive the image */
    size_t size;
    int sm;                   /* e.g. 75, 87 (e_flags & 0xff) */
    int nkernels;
    struct cubin_kernel kernels[KUBIN_MAX_KERNELS];
    /* Module-wide banks (.nv.constant<N>): [3] shared literals, [4] the
     * address table of module-scope device globals (needs relocation). */
    struct cubin_cbank cbank[KUBIN_NUM_CBANKS];
    const uint8_t *global_init;   /* .nv.global.init (initialized globals) */
    uint32_t global_init_size;
    uint32_t global_bss_size;     /* .nv.global (zero-initialized globals) */
    uint32_t nrelocs;             /* relocation entries against loaded sections */
    uint32_t nreloc_entries;      /* decoded entries stored in relocs[] */
    struct cubin_reloc relocs[KUBIN_MAX_RELOCS];
};

/* 1 if the image needs load-time work beyond code/constant upload (device
 * globals or relocations); a loader without that support must refuse it. */
int cubin_needs_relocation(const struct cubin_image *img);

/* 1 if every load-time need of the image is a pattern this loader implements
 * (bank-4 R_CUDA_64 relocations of module-scope device objects, plus the
 * .nv.global storage upload).  A loader may accept needs_relocation images
 * only when this holds; everything else must still be refused. */
int cubin_reloc_supported(const struct cubin_image *img);

/* Bytes of device storage the module-scope globals need: .nv.global.init
 * contents followed by .nv.global zeroed, the BSS part 16-byte aligned.
 * Reloc global_offset values are relative to this one blob. */
uint32_t cubin_global_size(const struct cubin_image *img);

/* Parse a cubin.  img->data/size are set by the caller; on success the kernel
 * text pointers reference that buffer. */
int cubin_parse(struct cubin_image *img, const void *data, size_t size);

/* Total byte extent of the ELF image (sections + section table), or 0 if the
 * header is invalid.  Used by kuModuleLoadData, which gets no size argument. */
size_t cubin_image_size(const void *data, size_t probe_size);

const struct cubin_kernel *cubin_find_kernel(const struct cubin_image *img,
                                             const char *name);

/* Pack kuLaunchKernel-style kernelParams (array of pointers to each argument,
 * indexed by ordinal) into a cbank0 param window image.  buf must hold at
 * least k->param_total bytes. */
int cubin_pack_params(const struct cubin_kernel *k, void *const *params,
                      void *buf, size_t bufsize);

#endif /* KUDA_CUBIN_H */