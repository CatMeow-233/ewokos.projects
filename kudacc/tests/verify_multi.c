/* Host check: parse a kudacc multi-kernel cubin with the real projects/kuda
 * cubin parser and validate the launch contract for every kernel.
 *
 *   verify_multi <out.cubin> [sidecar.kmeta]
 *
 * With a sidecar, cross-checks that every cubin kernel came from the sidecar;
 * the backend may omit kernels whose resource use exceeds the target limits.
 * For each kernel validates sm_87, no relocs,
 * text/reg/exit sanity, the cbank0 param-window fit (the cubin.c launch
 * check), and packs dummy args through the real cubin_pack_params path.
 */
#include "cubin.h"
#include "kmeta.h"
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
                if (!strcmp(img.kernels[i].name, k->name)) break;
            }
            CK(j < h.kernel_count);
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
        for (int p = 0; p < k->nparams; p++) {
            const struct cubin_param* pp = &k->params[p];
            CK(pp->size > 0);
            CK((uint32_t)pp->offset + pp->size <= k->cbank[0].size);
        }
        void* args[KUBIN_MAX_PARAMS]; uint8_t dummy[8] = {0};
        for (int p = 0; p < k->nparams; p++) args[p] = dummy;
        uint8_t window[0x400]; memset(window, 0, sizeof window);
        CK(cubin_pack_params(k, args, window, sizeof window) == KUBIN_OK);
        printf("  %-22s gprs=%3u text=%6uB shared=%6uB params=%u "
               "pbase=0x%x ptotal=%u exits=%u\n",
               k->name, k->reg_count, k->text_size, k->shared_size,
               k->nparams, k->param_base, k->param_total, k->nexit);
    }
    printf("ALL %d KERNELS VALIDATED\n", img.nkernels);
    free(buf);
    return 0;
}