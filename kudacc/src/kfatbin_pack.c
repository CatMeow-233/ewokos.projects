/*
 * kfatbin_pack.c - kudacc-side container writers (see kfatbin_pack.h).
 * Byte-wise little-endian stores so the wire layout is host-independent,
 * matching the libkuda walkers (kfatbin.c / fatbin.c).
 */
#include "kfatbin_pack.h"
#include "kfatbin.h"
#include "fatbin.h"
#include <stdlib.h>
#include <string.h>

#define ALIGN8(x) (((x) + 7u) & ~(size_t)7u)

static void wr16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
}

static void wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static void wr64(uint8_t *p, uint64_t v)
{
    wr32(p, (uint32_t)v);
    wr32(p + 4, (uint32_t)(v >> 32));
}

uint8_t *kudacc_kfatbin_pack(const struct kudacc_image *images, int count,
                             size_t *out_bytes)
{
    size_t total, pos;
    uint8_t *buf;
    int i;

    if (!images || count <= 0 || count > 65535 || !out_bytes) return NULL;
    total = 12 + (size_t)count * 24;
    for (i = 0; i < count; i++) {
        if (!images[i].data || images[i].size == 0) return NULL;
        total = ALIGN8(total) + images[i].size;
    }
    buf = (uint8_t *)calloc(1, total);
    if (!buf) return NULL;
    wr32(buf, KFATBIN_MAGIC);
    wr16(buf + 4, (uint16_t)KFATBIN_VERSION);
    wr16(buf + 6, (uint16_t)count);
    wr32(buf + 8, (uint32_t)total);
    pos = 12 + (size_t)count * 24;
    for (i = 0; i < count; i++) {
        uint8_t *e = buf + 12 + (size_t)i * 24;
        pos = ALIGN8(pos);
        wr32(e, images[i].arch);
        wr32(e + 4, images[i].kind);
        wr32(e + 8, (uint32_t)pos);
        wr32(e + 12, (uint32_t)images[i].size);
        /* flags + reserved stay zero */
        memcpy(buf + pos, images[i].data, images[i].size);
        pos += images[i].size;
    }
    *out_bytes = total;
    return buf;
}

/* NVIDIA fatbin, single uncompressed cubin entry.  Field offsets mirror the
 * nvcc 13.5 layout documented in libkuda fatbin.h / parsed by fatbin.c:
 * container header 16 bytes, cubin entry header 64 bytes. */
uint8_t *kudacc_fatbin_wrap(const uint8_t *cubin, size_t size, int sm,
                            size_t *out_bytes)
{
    size_t padded, total;
    uint8_t *buf, *e;

    if (!cubin || size == 0 || !out_bytes) return NULL;
    padded = ALIGN8(size);
    total = 16 + 64 + padded;
    buf = (uint8_t *)calloc(1, total);
    if (!buf) return NULL;
    wr32(buf, FATBIN_MAGIC);
    wr16(buf + 4, 1);                 /* version */
    wr16(buf + 6, 16);                /* container header size */
    wr64(buf + 8, 64 + padded);       /* payload size */
    e = buf + 16;
    wr16(e, 2);                       /* kind = cubin */
    wr16(e + 2, 1);                   /* entry version */
    wr32(e + 4, 64);                  /* entry header size */
    wr64(e + 8, padded);              /* padded payload size */
    wr64(e + 16, padded);             /* compressed size (uncompressed) */
    wr32(e + 28, (uint32_t)sm);
    wr32(e + 40, 0);                  /* flags: uncompressed */
    wr64(e + 48, size);               /* uncompressed size */
    memcpy(e + 64, cubin, size);
    *out_bytes = total;
    return buf;
}