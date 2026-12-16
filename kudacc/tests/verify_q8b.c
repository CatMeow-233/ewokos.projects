/* Host check: validate a kudacc Adreno image against the EXACT structural contract
 * the qcom8gen3 module loader applies (hardwares/qcom/8gen3/system/libs/kuda/
 * src/image.c q8b_module_parse with upload=0).  image.c itself pulls device
 * headers (g2dclient / ewokos), so this mirrors its validation verbatim using
 * the two freestanding format headers, then prints a per-kernel table.
 *
 *   verify_q8b <out.q8b> [sidecar.kmeta]
 *
 * With a sidecar, cross-checks the kernel count and that every sidecar kernel
 * name resolves in the image.
 */
#include "q8b_kuda_image.h"
#include <adreno/adreno_prog.h>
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

int main(int argc, char **argv) {
    CK(argc >= 2);
    size_t n = 0; uint8_t *buf = slurp(argv[1], &n);
    struct q8b_kuda_header hdr;
    CK(n >= sizeof hdr);
    memcpy(&hdr, buf, sizeof hdr);
    CK(hdr.magic == Q8B_KUDA_MAGIC && hdr.version == Q8B_KUDA_VERSION);
    CK(hdr.header_bytes == sizeof hdr);
    CK(hdr.total_bytes >= sizeof hdr && hdr.kernel_count != 0);
    CK(hdr.kernel_count <= KUDA_MAX_KERNELS);
    size_t size = hdr.total_bytes;
    CK(n >= size);
    size_t records_bytes = (size_t)hdr.kernel_count * sizeof(struct q8b_kuda_record);
    CK(records_bytes / sizeof(struct q8b_kuda_record) == hdr.kernel_count);
    CK(records_bytes <= size - sizeof hdr);

    if (argc >= 3) {
        size_t sn = 0; uint8_t *sc = slurp(argv[2], &sn);
        struct kmeta_header h; memcpy(&h, sc, sizeof h);
        CK(h.magic == KMETA_MAGIC && h.version == KMETA_VERSION);
        CK(hdr.kernel_count == h.kernel_count);
        for (uint32_t i = 0; i < h.kernel_count; i++) {
            const struct kmeta_kernel *k = (const struct kmeta_kernel *)
                (sc + sizeof h + (size_t)i * sizeof(struct kmeta_kernel));
            int found = 0;
            for (uint32_t j = 0; j < hdr.kernel_count; j++) {
                const struct q8b_kuda_record *r = (const struct q8b_kuda_record *)
                    (buf + sizeof hdr + (size_t)j * sizeof(*r));
                if (!strcmp(r->name, k->name)) {
                    found = 1;
                    /* The launcher allocates shared from the record, so it must
                     * never be less than the source-declared requirement. */
                    if (r->shared_size < k->shared_size) {
                        fprintf(stderr, "FAIL %s: record shared %u < sidecar %u\n",
                                k->name, r->shared_size, k->shared_size);
                        exit(1);
                    }
                    break;
                }
            }
            CK(found);
        }
        free(sc);
    }

    const uint8_t *records = buf + sizeof hdr;
    for (uint32_t i = 0; i < hdr.kernel_count; i++) {
        struct q8b_kuda_record rec;
        memcpy(&rec, records + i * sizeof(rec), sizeof(rec));
        CK(rec.name[Q8B_KUDA_NAME_MAX - 1] == '\0');
        CK(rec.nparams != 0 && rec.nparams <= Q8B_KUDA_MAX_PARAMS);
        CK(rec.pointer_count <= Q8B_KUDA_MAX_SSBO);
        CK(rec.scalar_count <= Q8B_KUDA_MAX_PARAMS);
        CK(rec.local_size[0] && rec.local_size[1] && rec.local_size[2]);
        CK(rec.local_size[0] * rec.local_size[1] * rec.local_size[2] <= 256u);
        CK((rec.blob_offset & 7u) == 0);
        CK(range_ok(size, rec.blob_offset, rec.blob_bytes));
        CK(rec.blob_bytes >= sizeof(adreno_prog_blob_t));

        adreno_prog_blob_t blob;
        memcpy(&blob, buf + rec.blob_offset, sizeof blob);
        CK(blob.magic == ADRENO_PROG_MAGIC);
        CK(blob.version == ADRENO_PROG_VERSION && blob.is_geom == 0);
        CK(rec.blob_bytes == sizeof(blob) + blob.payload_bytes);
        CK(blob.kern[0].binary_words != 0);
        CK(blob.kern[1].binary_words == 0);
        CK(blob.kern[0].num_ssbo == rec.pointer_count);
        CK(blob.kern[0].uniform_blob_dwords == rec.uniform_dwords);
        CK(memcmp(blob.kern[0].local_size, rec.local_size,
                  sizeof(rec.local_size)) == 0);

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

       printf("  %-24s ssbo=%u scalars=%u unif=%3u local=%ux%ux%u "
               "shared=%6uB regs=%3u pbase=0x%x ptotal=%u blob=%uB dp=%d/%u\n",
               rec.name, rec.pointer_count, rec.scalar_count,
               rec.uniform_dwords, rec.local_size[0], rec.local_size[1],
               rec.local_size[2], rec.shared_size, rec.reg_count,
               rec.param_base, rec.param_total, rec.blob_bytes,
               blob.kern[0].driver_params_vec4_off == ADRENO_PROG_NO_DRIVER_PARAMS
                   ? -1 : (int)blob.kern[0].driver_params_vec4_off,
               blob.kern[0].driver_params_dwords);
    }
    printf("q8b OK: arch=%u, %u kernels, %zu bytes — ALL VALIDATED\n",
           Q8B_KUDA_ARCH, hdr.kernel_count, size);
    free(buf);
    return 0;
}