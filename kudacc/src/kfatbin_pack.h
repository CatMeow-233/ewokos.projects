/*
 * kfatbin_pack.h - kudacc-side container writers.
 *
 * kfatbin: the KUDA multi-arch container (format owned by libkuda's
 * kfatbin.h, included via -I).  fatbin: a minimal NVIDIA fatbin wrapper for
 * -fatbin builds (single uncompressed sm_87 cubin entry, layout verified
 * against nvcc 13.5 output by libkuda's fatbin.c walker).
 */
#ifndef KUDACC_KFATBIN_PACK_H
#define KUDACC_KFATBIN_PACK_H

#include <stddef.h>
#include <stdint.h>

struct kudacc_image {
    uint32_t arch;          /* 87 = sm_87, 690 = Adreno */
    uint32_t kind;          /* KFATBIN_KIND_CUBIN / KFATBIN_KIND_Q8B */
    const uint8_t *data;
    size_t size;
};

/* Pack images into a kfatbin container (payloads 8-byte aligned, entry
 * order preserved).  Returns malloc'd bytes (caller frees) and sets
 * *out_bytes, or NULL on bad input / OOM. */
uint8_t *kudacc_kfatbin_pack(const struct kudacc_image *images, int count,
                             size_t *out_bytes);

/* Wrap one cubin in an NVIDIA fatbin (header 16 + entry header 64 + cubin
 * padded to 8).  Loads through libkuda fatbin_select for target_sm == sm. */
uint8_t *kudacc_fatbin_wrap(const uint8_t *cubin, size_t size, int sm,
                            size_t *out_bytes);

#endif /* KUDACC_KFATBIN_PACK_H */