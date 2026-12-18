#include "cubin.h"
#include "nv_emu.h"
#include "nv_meta.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(cond) do { if (!(cond)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); \
} } while (0)

static void probe(const struct cubin_kernel *k, uint64_t scratch, unsigned present)
{
    int bias = 13, input = 4, poison = 32, result = -1;
    uint64_t flag = present & 1 ? scratch ^ (1ull << 32) : 0;
    uint64_t data = present & 2 ? scratch ^ 0x1000 : 0;
    uint64_t out = 0x500000000ull;
    void *args[] = {&flag, &bias, &out, &data};
    uint8_t cb[NV_CB0_SIZE] = {0};
    CK(cubin_pack_params(k, args, cb, sizeof cb) == KUBIN_OK);
    /* Match gpud: even a speculative load through a NULL parameter is readable. */
    for (unsigned i = 0; i < NV_MAX_SSBO; i++) {
        uint8_t *slot = cb + NV_SSBO_BASE_OFF + 8 * i;
        uint64_t va;
        memcpy(&va, slot, sizeof va);
        if (!va) memcpy(slot, &scratch, sizeof scratch);
    }
    struct nv_emu_env env = {
        .code = (const void *)k->text, .ninstr = k->text_size / 16,
        .num_gprs = k->reg_count, .cb0 = cb, .cb0_size = k->cbank[0].size,
        .block = {1, 1, 1}, .nmem = data ? 3 : 2,
        .mem = {{out, (void *)&result, sizeof result},
                {scratch, (void *)&poison, sizeof poison},
                {data, (void *)&input, sizeof input}}
    };
    char err[512] = {0};
    struct nv_emu *emu = nv_emu_create(&env, err, sizeof err);
    if (!emu || nv_emu_run_cta(emu, (uint32_t[]){0, 0, 0}, err, sizeof err)) {
        fprintf(stderr, "null_probe: %s\n", err);
        exit(1);
    }
    nv_emu_destroy(emu);
    int expected = bias + !!flag + (data ? input : 0);
    if (result != expected) {
        fprintf(stderr, "null_probe: present=%u got %d, expected %d\n", present, result, expected);
        exit(1);
    }
}

int main(int argc, char **argv)
{
    CK(argc == 2);
    FILE *f = fopen(argv[1], "rb");
    CK(f && !fseek(f, 0, SEEK_END));
    long size = ftell(f);
    CK(size > 0 && !fseek(f, 0, SEEK_SET));
    void *bytes = malloc(size);
    CK(bytes && fread(bytes, size, 1, f) == 1);
    fclose(f);
    struct cubin_image img;
    CK(cubin_parse(&img, bytes, size) == KUBIN_OK);
    const struct cubin_kernel *k = cubin_find_kernel(&img, "null_probe");
    CK(k && k->nparams == 4 && k->param_base == 0);
    CK(k->cbank[0].size >= NV_TEXDESC_OFF && k->cbank[0].size <= NV_CB0_SIZE);
    CK(k->params[0].offset != NV_SSBO_BASE_OFF || k->params[3].offset != NV_SSBO_BASE_OFF + 16);
    for (unsigned i = 0; i < 4; i++) {
        probe(k, 0x310000000ull, i);
        probe(k, 0x20000000ull, i);
    }
    free(bytes);
    puts("NV NULL pointer checks passed (8 launches)");
    return 0;
}
