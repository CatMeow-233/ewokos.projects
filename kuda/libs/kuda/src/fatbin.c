/*
 * fatbin.c - fatbin container walker and cubin entry selector.
 * Field offsets verified against nvcc 13.5 -fatbin output (sm_87 cubin entry
 * header 64 bytes, PTX entry header 80 bytes; entries tile the payload exactly).
 */
#include "fatbin.h"
#include <string.h>

static uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t rd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t rd64(const uint8_t *p)
{
    return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32);
}

int fatbin_probe(const void *image, size_t size)
{
    const uint8_t *p = (const uint8_t *)image;
    if (!p || size < 16 || rd32(p) != FATBIN_MAGIC)
        return 0;
    unsigned hs = rd16(p + 6);
    return hs >= 16 && hs <= size;
}

size_t fatbin_image_size(const void *image)
{
    const uint8_t *p = (const uint8_t *)image;
    if (!fatbin_probe(p, 16))
        return 0;
    uint64_t payload = rd64(p + 8);
    unsigned hs = rd16(p + 6);
    if (payload > (64u << 20))
        return 0;
    return hs + (size_t)payload;
}

#define ENTRY_KIND_CUBIN 2
#define ENTRY_FLAG_COMPRESSED 0x8000u
#define ENTRY_MIN_HDR 56

int fatbin_select(const void *image, size_t size, int target_sm,
                  const uint8_t **out, size_t *out_size)
{
    const uint8_t *p = (const uint8_t *)image;
    if (!fatbin_probe(p, size))
        return FATBIN_ERR_IMAGE;
    size_t pos = rd16(p + 6);
    const uint8_t *best = NULL;
    size_t best_size = 0;
    int best_sm = -1;
    int compressed_cubin = 0;

    while (pos + ENTRY_MIN_HDR <= size) {
        const uint8_t *e = p + pos;
        unsigned kind = rd16(e);
        uint32_t ehsize = rd32(e + 4);
        uint64_t padded = rd64(e + 8);
        if (ehsize < ENTRY_MIN_HDR || padded > (64u << 20))
            return FATBIN_ERR_IMAGE;
        if (ehsize > size - pos || padded > size - pos - ehsize)
            return FATBIN_ERR_IMAGE;
        if (kind == ENTRY_KIND_CUBIN) {
            uint32_t flags = rd32(e + 40);
            int sm = (int)rd32(e + 28);
            if (flags & ENTRY_FLAG_COMPRESSED) {
                if (sm / 10 == target_sm / 10 && sm <= target_sm)
                    compressed_cubin = 1;
            } else if (sm / 10 == target_sm / 10 && sm <= target_sm) {
                if (sm > best_sm) {
                    best_sm = sm;
                    best = e + ehsize;
                    best_size = (size_t)padded;
                }
            }
        }
        pos += ehsize + (size_t)padded;
    }
    if (pos != size)
        return FATBIN_ERR_IMAGE;
    if (!best)
        return compressed_cubin ? FATBIN_ERR_COMPRESSED : FATBIN_ERR_NO_BINARY;
    *out = best;
    *out_size = best_size;
    return FATBIN_OK;
}