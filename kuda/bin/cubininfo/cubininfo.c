/*
 * cubininfo.c - cubin inspector built on libkuda's ELF/.nv.info parser.
 * Uses the internal cubin API directly (no KUDA context needed), so it works
 * on any machine, with or without a GPU:
 *   cubininfo <file.cubin>
 */
#include "cubin.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc != 2) {
        printf("usage: cubininfo <file.cubin>\n");
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        printf("cubininfo: cannot open %s\n", argv[1]);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz <= 0 || sz > (64L << 20)) {
        printf("cubininfo: bad size %ld\n", sz);
        fclose(f);
        return 1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        printf("cubininfo: read failed\n");
        fclose(f);
        free(buf);
        return 1;
    }
    fclose(f);

    struct cubin_image *img = (struct cubin_image *)calloc(1, sizeof(*img));
    if (!img) {
        free(buf);
        return 1;
    }
    int rc = cubin_parse(img, buf, (size_t)sz);
    if (rc != KUBIN_OK) {
        printf("cubininfo: parse failed (%d)%s\n", rc,
               rc == KUBIN_ERR_UNSUPPORTED ? " - unsupported encoding" : "");
        free(img);
        free(buf);
        return 1;
    }

    printf("cubin: %s\n", argv[1]);
    printf("  sm_%d, %d kernel(s), %ld bytes\n", img->sm, img->nkernels, sz);
    for (unsigned b = 0; b < KUBIN_NUM_CBANKS; b++)
        if (img->cbank[b].size)
            printf("  .nv.constant%u: %u bytes (module-wide)\n", b,
                   img->cbank[b].size);
    if (cubin_needs_relocation(img))
        printf("  device globals: %u init + %u bss bytes, %u relocation(s)"
               " - needs load-time relocation\n",
               img->global_init_size, img->global_bss_size, img->nrelocs);
    for (int i = 0; i < img->nkernels; i++) {
        const struct cubin_kernel *k = &img->kernels[i];
        printf("\n  %s\n", k->name);
        printf("    SASS:        %u bytes\n", k->text_size);
        printf("    registers:   %u\n", k->reg_count);
        printf("    local mem:   frame %u, min stack %u, crs %u bytes/thread\n",
               k->frame_size, k->min_stack, k->crs_size);
        printf("    shared mem:  %u bytes (static)\n", k->shared_size);
        for (unsigned b = 0; b < KUBIN_NUM_CBANKS; b++)
            if (k->cbank[b].size)
                printf("    const%u:      %u bytes\n", b, k->cbank[b].size);
        printf("    params:      %u total, cbank0 base 0x%x\n",
               k->param_total, k->param_base);
        for (unsigned j = 0; j < k->nparams; j++)
            printf("      [%u] offset 0x%03x size %u\n",
                   k->params[j].ordinal, k->params[j].offset, k->params[j].size);
        if (k->nexit) {
            printf("    exits:      ");
            for (unsigned j = 0; j < k->nexit; j++)
                printf(" 0x%x", k->exit_offsets[j]);
            printf("\n");
        }
    }
    free(img);
    free(buf);
    return 0;
}