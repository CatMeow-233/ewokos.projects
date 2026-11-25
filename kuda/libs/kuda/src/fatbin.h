/*
 * fatbin.h - NVIDIA fatbin container extraction (machine-independent).
 *
 * A fatbin wraps one or more PTX/cubin entries; nvcc's default -fatbin output
 * stores uncompressed cubins.  Layout verified against nvcc 13.5 sm_87 output:
 *   header: u32 magic 0xBA55ED50, u16 version, u16 header_size, u64 payload_size
 *   entry:  u16 kind (1=PTX, 2=cubin), u16 ver, u32 header_size,
 *           u64 padded_size, u64 comp_size, u32 pad, u32 sm,
 *           u64 pad, u32 flags (0x8000 = zstd compressed), u32 pad,
 *           u64 uncompressed_size, ... payload at entry + header_size
 */
#ifndef KUDA_FATBIN_H
#define KUDA_FATBIN_H

#include <stddef.h>
#include <stdint.h>

#define FATBIN_MAGIC 0xBA55ED50u

#define FATBIN_OK             0
#define FATBIN_ERR_IMAGE      (-1)  /* malformed container / truncated entry */
#define FATBIN_ERR_NO_BINARY  (-2)  /* no cubin entry compatible with the SM */
#define FATBIN_ERR_COMPRESSED (-3)  /* only zstd-compressed entries present */

/* 1 if the buffer starts with a plausible fatbin header. */
int fatbin_probe(const void *image, size_t size);

/* Total container extent (header + payload) from the header itself, or 0. */
size_t fatbin_image_size(const void *image);

/* Select the best uncompressed cubin entry for target_sm: exact SM match
 * preferred, else the highest SM of the same major <= target (cubins are
 * forward-compatible within a major).  *out points into image. */
int fatbin_select(const void *image, size_t size, int target_sm,
                  const uint8_t **out, size_t *out_size);

#endif /* KUDA_FATBIN_H */