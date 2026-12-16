/* Host check: validate a kudacc v3d image against the EXACT structural contract
 * the raspi5 module loader applies (hardwares/raspi5/system/libs/kuda/src/
 * image.c v3d_module_parse with upload=0).  image.c itself pulls device
 * headers (g2dclient / ewokos), so this mirrors its validation verbatim using
 * the freestanding format header + the g2dclient wire header, then prints a
 * per-kernel table.
 *
 *   verify_v3d <out.v3d> [sidecar.kmeta]
 *
 * With a sidecar, cross-checks both directions of the V3D subset policy: every
 * image record resolves in the sidecar, and every sidecar kernel INSIDE the
 * subset (<=4 SSBO pointers, no shared memory, no shuffle, <=256 threads) is
 * present in the image - out-of-subset kernels are the only legal omissions.
 */
#include "v3d_kuda_image.h"
#include <g2dclient/g2dclient.h>
#include "kmeta.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KUDA_MAX_KERNELS 128
#define CK(cond) do { if (!(cond)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); \
} } while (0)

static uint8_t *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long s = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc(s);
    if (fread(b, 1, s, f) != (size_t)s) exit(1);
    fclose(f); *n = (size_t)s; return b;
}

static int range_ok(size_t size, uint32_t off, uint32_t bytes) {
    return off <= size && bytes <= size - off;
}

/* the kudacc-v3d subset gate (backends/v3d/main.c subset_skip) */
static int in_subset(const struct kmeta_kernel *k) {
    uint32_t local = k->local_size[0] * k->local_size[1] * k->local_size[2];
    return k->pointer_count <= V3D_KUDA_MAX_SSBO && k->shared_size == 0 &&
           !k->uses_shuffle && k->local_size[0] && k->local_size[1] &&
           k->local_size[2] && local <= 256u;
}

int main(int argc, char **argv) {
    CK(argc >= 2);
    size_t n = 0; uint8_t *buf = slurp(argv[1], &n);
    struct v3d_kuda_header hdr;
    CK(n >= sizeof hdr);
    memcpy(&hdr, buf, sizeof hdr);
    CK(hdr.magic == V3D_KUDA_MAGIC && hdr.version == V3D_KUDA_VERSION);
    CK(hdr.header_bytes == sizeof hdr);
    CK(hdr.total_bytes >= sizeof hdr && hdr.kernel_count != 0);
    CK(hdr.kernel_count <= KUDA_MAX_KERNELS);
    size_t size = hdr.total_bytes;
    CK(n >= size);
    size_t records_bytes = (size_t)hdr.kernel_count * sizeof(struct v3d_kuda_record);
    CK(records_bytes / sizeof(struct v3d_kuda_record) == hdr.kernel_count);
    CK(records_bytes <= size - sizeof hdr);

    if (argc >= 3) {
        size_t sn = 0; uint8_t *sc = slurp(argv[2], &sn);
        struct kmeta_header h; memcpy(&h, sc, sizeof h);
        CK(h.magic == KMETA_MAGIC && h.version == KMETA_VERSION);
        CK(hdr.kernel_count <= h.kernel_count);
        unsigned omitted = 0;
        for (uint32_t i = 0; i < h.kernel_count; i++) {
            const struct kmeta_kernel *k = (const struct kmeta_kernel *)
                (sc + sizeof h + (size_t)i * sizeof(struct kmeta_kernel));
            int found = 0;
            for (uint32_t j = 0; j < hdr.kernel_count; j++) {
                const struct v3d_kuda_record *r = (const struct v3d_kuda_record *)
                    (buf + sizeof hdr + (size_t)j * sizeof(*r));
                if (!strcmp(r->name, k->name)) { found = 1; break; }
            }
            if (!found) {
                CK(!in_subset(k)); /* only out-of-subset kernels may be absent */
                omitted++;
            }
        }
        CK(hdr.kernel_count + omitted == h.kernel_count);
        printf("sidecar: %u kernels, %u in image, %u out-of-subset omissions\n",
               h.kernel_count, hdr.kernel_count, omitted);
        free(sc);
    }

    const uint8_t *records = buf + sizeof hdr;
    for (uint32_t i = 0; i < hdr.kernel_count; i++) {
        struct v3d_kuda_record rec;
        memcpy(&rec, records + i * sizeof(rec), sizeof(rec));
        CK(rec.name[V3D_KUDA_NAME_MAX - 1] == '\0');
        CK(rec.nparams != 0 && rec.nparams <= V3D_KUDA_MAX_PARAMS);
        CK(rec.pointer_count <= V3D_KUDA_MAX_SSBO);
        CK(rec.scalar_count <= V3D_KUDA_MAX_PARAMS);
        CK(rec.local_size[0] && rec.local_size[1] && rec.local_size[2]);
        CK(rec.local_size[0] * rec.local_size[1] * rec.local_size[2] <= 256u);
        CK(rec.shared_size == 0);
        CK(rec.uniform_dwords <= G2D_CL_BATCH_UNIFORMS);
        CK((rec.blob_offset & 7u) == 0);
        CK(range_ok(size, rec.blob_offset, rec.blob_bytes));
        CK(rec.blob_bytes >= sizeof(g2d_pgl_program_blob_t));

        g2d_pgl_program_blob_t blob;
        memcpy(&blob, buf + rec.blob_offset, sizeof blob);
        CK(blob.magic == G2D_PGL_PROGRAM_MAGIC);
        CK(blob.version == G2D_PGL_PROGRAM_VERSION);
        CK(rec.blob_bytes == sizeof(blob) + blob.payload_bytes);
        CK(blob.vs_qpu_words == 0 && blob.fs_qpu_words == 0);
        CK(blob.coord_qpu_words == 0 && blob.cs2_qpu_words == 0);
        CK(blob.cs_qpu_words != 0 && blob.cs_is_geom == 0);
        CK(blob.cs_shared_size == 0);
        CK(blob.cs_num_uniforms <= 16384u); /* V3D_3D_PROG_MAX_UNIF */
        CK(blob.payload_bytes == (blob.cs_qpu_words +
                                  blob.cs_num_uniforms * 2u) * 4u);
        CK(memcmp(blob.cs_local_size, rec.local_size,
                  sizeof(rec.local_size)) == 0);
        CK(blob.cs_spill_size == rec.spill_size);

        unsigned scalar_count = 0;
        for (unsigned p = 0; p < rec.nparams; p++) {
            CK(rec.params[p].ordinal == p);
            CK(rec.params[p].size == 4 || rec.params[p].size == 8);
            CK((uint32_t)rec.params[p].offset + rec.params[p].size <=
               rec.param_total);
            if (rec.params[p].size == 4)
                scalar_count++;
        }
        CK(rec.scalar_count <= scalar_count);
        for (unsigned p = 0; p < rec.pointer_count; p++) {
            unsigned ordinal = rec.pointer_ordinals[p];
            CK(ordinal < rec.nparams && rec.params[ordinal].size == 8);
        }
        for (unsigned p = 0; p < rec.scalar_count; p++) {
            unsigned ordinal = rec.scalars[p].ordinal;
            CK(ordinal < rec.nparams && rec.params[ordinal].size == 4);
            CK(rec.scalars[p].uniform_dword < rec.uniform_dwords);
        }
        if (rec.null_mask_present)
            CK(rec.null_mask_dword < rec.uniform_dwords);
        for (unsigned a = 0; a < 3; a++) {
            CK(rec.gdim_dwords[a] == V3D_KUDA_NO_DWORD ||
               rec.gdim_dwords[a] < rec.uniform_dwords);
            CK(rec.bdim_dwords[a] == V3D_KUDA_NO_DWORD ||
               rec.bdim_dwords[a] < rec.uniform_dwords);
        }

        printf("  %-24s ssbo=%u scalars=%u unif=%3u local=%ux%ux%u "
               "spill=%uB pbase=0x%x ptotal=%u blob=%uB qpu=%u\n",
               rec.name, rec.pointer_count, rec.scalar_count,
               rec.uniform_dwords, rec.local_size[0], rec.local_size[1],
               rec.local_size[2], rec.spill_size, rec.param_base,
               rec.param_total, rec.blob_bytes, blob.cs_qpu_words / 2u);
    }
    printf("v3d OK: arch=%u, %u kernels, %zu bytes — ALL VALIDATED\n",
           V3D_KUDA_ARCH, hdr.kernel_count, size);
    free(buf);
    return 0;
}