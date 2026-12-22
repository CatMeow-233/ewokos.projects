/* Host check: parse a kudacc multi-kernel cubin with the real projects/kuda
 * cubin parser and validate the launch contract for every kernel.
 *
 *   verify_multi <out.cubin> [sidecar.kmeta] [backend-report]
 *
 * Coverage is exact, never a subset: with a report, the cubin kernel set must
 * equal the report's emitted set and every sidecar kernel must have an outcome;
 * without one, the cubin must carry every sidecar kernel.  A backend that drops
 * a kernel therefore fails this check instead of passing it.
 * For each kernel validates sm_87, no relocs,
 * text/reg/exit sanity, the cbank0 param-window fit (the cubin.c launch
 * check), and packs dummy args through the real cubin_pack_params path.
 */
#include "cubin.h"
#include "kmeta.h"
#include "kcaps.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(cond) do { if (!(cond)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); \
} } while (0)

static uint8_t* slurp(const char* p, size_t* n) {
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long s = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t* b = malloc(s); if (fread(b, 1, s, f) != (size_t)s) exit(1);
    fclose(f); *n = (size_t)s; return b;
}

int main(int argc, char** argv) {
    CK(argc >= 2);
    size_t n = 0; uint8_t* buf = slurp(argv[1], &n);
    struct cubin_image img;
    CK(cubin_parse(&img, buf, n) == KUBIN_OK);
    CK(img.sm == 87);
    CK(cubin_needs_relocation(&img) == 0);

    if (argc >= 3) {
        size_t sn = 0; uint8_t* sc = slurp(argv[2], &sn);
        struct kmeta_header h; memcpy(&h, sc, sizeof h);
        CK(h.magic == KMETA_MAGIC && h.version == KMETA_VERSION);
        CK(img.nkernels > 0 && (uint32_t)img.nkernels <= h.kernel_count);
        for (int i = 0; i < img.nkernels; i++) {
            uint32_t j;
            for (j = 0; j < h.kernel_count; j++) {
                const struct kmeta_kernel* k = (const struct kmeta_kernel*)
                    (sc + sizeof h + (size_t)j * sizeof(struct kmeta_kernel));
                const struct cubin_kernel* kernel = &img.kernels[i];
                if (strcmp(kernel->name, k->name)) continue;
                CK(kernel->nparams == k->nparams);
                if (k->null_mask_present) CK(kernel->param_base == 0);
                for (uint32_t p = 0; p < k->nparams; p++) {
                    const struct kmeta_param* src = &k->params[p];
                    CK(src->ordinal < kernel->nparams);
                    const struct cubin_param* dst = &kernel->params[src->ordinal];
                    CK(src->size == dst->size);
                    if (src->kind == KMETA_ARG_POINTER) {
                        uint32_t off = kernel->param_base + dst->offset;
                        CK(!(off & 7) && off >= (kernel->param_base ? 0x40 : 0x200));
                    }
                }
                break;
            }
            CK(j < h.kernel_count);
        }
        if (argc >= 4) {
            struct kcap_list rep; char err[512];
            memset(&rep, 0, sizeof rep);
            if (kcap_report_read(&rep, argv[3], err, sizeof err)) {
                fprintf(stderr, "FAIL %s\n", err); exit(1);
            }
            /* every sidecar kernel has an outcome, and the cubin carries
             * exactly the emitted ones */
            uint32_t nem = 0;
            for (uint32_t j = 0; j < h.kernel_count; j++) {
                const struct kmeta_kernel* k = (const struct kmeta_kernel*)
                    (sc + sizeof h + (size_t)j * sizeof(struct kmeta_kernel));
                const struct kcap_entry* e = kcap_list_find(&rep, k->name);
                if (!e) {
                    fprintf(stderr, "FAIL sidecar kernel %s has no outcome\n",
                            k->name);
                    exit(1);
                }
                if (e->state == KCAP_EMIT) nem++;
            }
            if ((uint32_t)img.nkernels != nem) {
                fprintf(stderr, "FAIL cubin has %d kernels, report emits %u\n",
                        img.nkernels, nem);
                exit(1);
            }
            for (int i = 0; i < img.nkernels; i++) {
                const struct kcap_entry* e =
                    kcap_list_find(&rep, img.kernels[i].name);
                if (!e || e->state != KCAP_EMIT) {
                    fprintf(stderr, "FAIL cubin kernel %s not emitted per report\n",
                            img.kernels[i].name);
                    exit(1);
                }
            }
            kcap_list_free(&rep);
        } else {
            CK((uint32_t)img.nkernels == h.kernel_count);
        }
        free(sc);
    }

    printf("cubin OK: sm=%d, %d kernels, %zu bytes, no relocs\n",
           img.sm, img.nkernels, n);
    for (int i = 0; i < img.nkernels; i++) {
        const struct cubin_kernel* k = &img.kernels[i];
        CK(k->text && k->text_size > 0 && (k->text_size % 16) == 0);
        CK(k->nexit >= 1);
        CK(k->reg_count >= 2 && k->reg_count <= 255);
        CK(k->param_base + k->param_total <= k->cbank[0].size);
        if (k->param_base) {
            CK(k->param_base == 0x40 && k->param_base + k->param_total <= 0x118);
            CK(k->cbank[0].size == 0x120);
        } else {
            CK(k->cbank[0].size >= 0x280);
        }
        uint8_t cb0[0x400] = {0}, dummy[KUBIN_MAX_PARAMS][8];
        void* args[KUBIN_MAX_PARAMS];
        CK(k->cbank[0].size <= sizeof cb0);
        for (int p = 0; p < k->nparams; p++) {
            const struct cubin_param* pp = &k->params[p];
            CK(pp->size > 0 && pp->size <= sizeof dummy[p]);
            CK((uint32_t)pp->offset + pp->size <= k->param_total);
            args[p] = memset(dummy[p], p + 1, sizeof dummy[p]);
        }
        uint8_t* window = cb0 + k->param_base;
        CK(cubin_pack_params(k, args, window, k->param_total) == KUBIN_OK);
        for (int p = 0; p < k->nparams; p++)
            CK(!memcmp(window + k->params[p].offset, args[p], k->params[p].size));
        CK(!memcmp(cb0 + 0x118, (uint8_t[8]){0}, 8));
        if (k->nparams)
            CK(cubin_pack_params(k, args, window, k->param_total - 1) == KUBIN_ERR_IMAGE);
        printf("  %-22s gprs=%3u text=%6uB shared=%6uB params=%u "
               "pbase=0x%x ptotal=%u exits=%u\n",
               k->name, k->reg_count, k->text_size, k->shared_size,
               k->nparams, k->param_base, k->param_total, k->nexit);
    }
    printf("ALL %d KERNELS VALIDATED\n", img.nkernels);
    free(buf);
    return 0;
}