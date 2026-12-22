/*
 * kfatbin.c - kfatbin container walker and per-arch payload selector.
 * Byte-wise reads like fatbin.c: the caller buffer may be unaligned and the
 * packer (kudacc, host) and the loader (EwokOS target) must agree on the
 * little-endian wire layout regardless of host alignment rules.
 */
#include "kfatbin.h"
#include <string.h>

#define KFATBIN_MAX_BYTES (64u << 20)
#define HDR_BYTES 12u
#define ENT_BYTES 24u

static uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t rd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int kfatbin_probe(const void *image, size_t size)
{
    const uint8_t *p = (const uint8_t *)image;
    if (!p || size < HDR_BYTES || rd32(p) != KFATBIN_MAGIC)
        return 0;
    return rd16(p + 4) == KFATBIN_VERSION;
}

size_t kfatbin_image_size(const void *image)
{
    const uint8_t *p = (const uint8_t *)image;
    if (!kfatbin_probe(p, HDR_BYTES))
        return 0;
    uint32_t total = rd32(p + 8);
    unsigned count = rd16(p + 6);
    if (total > KFATBIN_MAX_BYTES ||
        total < HDR_BYTES + (uint32_t)count * ENT_BYTES)
        return 0;
    return total;
}

unsigned kfatbin_entry_count(const void *image)
{
    const uint8_t *p = (const uint8_t *)image;
    if (!kfatbin_probe(p, HDR_BYTES))
        return 0;
    return rd16(p + 6);
}

/* Validate the entry table geometry: entries tile [HDR_BYTES + table, total)
 * with 8-byte-aligned, non-overlapping, in-bounds payloads. */
static int kfatbin_walk(const uint8_t *p, size_t size,
                        int target_arch, const uint8_t **out, size_t *out_size)
{
    unsigned count = rd16(p + 6);
    uint32_t total = rd32(p + 8);
    if (total > size)
        return KFATBIN_ERR_IMAGE;
    size_t pos = HDR_BYTES + (size_t)count * ENT_BYTES;
    const uint8_t *found = NULL;
    size_t found_size = 0;
    for (unsigned i = 0; i < count; i++) {
        const uint8_t *e = p + HDR_BYTES + (size_t)i * ENT_BYTES;
        uint32_t arch = rd32(e);
        uint32_t off = rd32(e + 8);
        uint32_t sz = rd32(e + 12);
        uint32_t flags = rd32(e + 16);
        if (flags != 0 || off < pos || (off & 7) || sz == 0 ||
            (uint64_t)off + sz > total)
            return KFATBIN_ERR_IMAGE;
        if ((int)arch == target_arch) {
            found = p + off;
            found_size = sz;
        }
        pos = (size_t)off + sz;
    }
    if (!found)
        return KFATBIN_ERR_NO_BINARY;
    *out = found;
    *out_size = found_size;
    return KFATBIN_OK;
}

int kfatbin_select(const void *image, size_t size, int target_arch,
                   const uint8_t **out, size_t *out_size)
{
    const uint8_t *p = (const uint8_t *)image;
    if (!kfatbin_probe(p, size < HDR_BYTES ? size : HDR_BYTES))
        return KFATBIN_ERR_IMAGE;
    size_t total = kfatbin_image_size(p);
    if (total == 0 || total > size)
        return KFATBIN_ERR_IMAGE;
    return kfatbin_walk(p, total, target_arch, out, out_size);
}