/*
 * fatbin_test.c - fatbin container extraction tests against real nvcc 13.5
 * output (cubin/ops.fatbin, cubin/vectorAdd.fatbin, and the -compress-all
 * negative fixture tests/fixtures/ops_compressed.fatbin).
 * Built and run by tests/run_host_tests.sh when the fatbins are present.
 */
#include "fatbin.h"
#include "cubin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks, failures;

#define CHECK(x) do { \
    checks++; \
    if (!(x)) { \
        failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
    } \
} while (0)

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("fatbin_test: cannot open %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz)
        exit(1);
    fclose(f);
    *size = (size_t)sz;
    return buf;
}

int main(void)
{
    size_t ops_size, va_size, comp_size;
    uint8_t *ops = read_file("cubin/ops.fatbin", &ops_size);
    uint8_t *va = read_file("cubin/vectorAdd.fatbin", &va_size);
    uint8_t *comp = read_file("tests/fixtures/ops_compressed.fatbin", &comp_size);

    CHECK(fatbin_probe(ops, ops_size) == 1);
    CHECK(fatbin_probe(ops, 15) == 0);
    CHECK(fatbin_image_size(ops) == ops_size);
    ops[0] ^= 0xff;
    CHECK(fatbin_probe(ops, ops_size) == 0);
    CHECK(fatbin_image_size(ops) == 0);
    ops[0] ^= 0xff;

    const uint8_t *cub = NULL;
    size_t cub_size = 0;
    CHECK(fatbin_select(ops, ops_size, 87, &cub, &cub_size) == FATBIN_OK);
    CHECK(cub && cub_size > 0);
    struct cubin_image img;
    CHECK(cubin_parse(&img, cub, cub_size) == KUBIN_OK);
    CHECK(img.sm == 87);
    CHECK(img.nkernels == 19);
    CHECK(cubin_find_kernel(&img, "vec_add") != NULL);
    CHECK(cubin_find_kernel(&img, "gemm") != NULL);
    CHECK(cubin_find_kernel(&img, "layernorm") != NULL);
    CHECK(cubin_find_kernel(&img, "softmax") != NULL);
    CHECK(cubin_find_kernel(&img, "gelu") != NULL);
    CHECK(cubin_find_kernel(&img, "rmsnorm") != NULL);
    CHECK(cubin_find_kernel(&img, "rope") != NULL);
    CHECK(cubin_find_kernel(&img, "silu") != NULL);
    CHECK(cubin_find_kernel(&img, "gemv") != NULL);
    CHECK(cubin_find_kernel(&img, "vec_mul") != NULL);
    CHECK(cubin_find_kernel(&img, "attention_decode") != NULL);
    CHECK(cubin_find_kernel(&img, "tiled_gemm") != NULL);
    CHECK(cubin_find_kernel(&img, "wmma_gemm") != NULL);
    CHECK(cubin_find_kernel(&img, "q4k_gemv") != NULL);
    CHECK(cubin_find_kernel(&img, "q6k_gemv") != NULL);
    CHECK(cubin_find_kernel(&img, "q4k_row") != NULL);
    CHECK(cubin_find_kernel(&img, "q6k_row") != NULL);
    CHECK(cubin_find_kernel(&img, "rope_neox") != NULL);
    CHECK(cubin_find_kernel(&img, "attention_decode_gqa") != NULL);
    /* extracted payload matches the standalone -cubin byte for byte */
    size_t raw_size;
    uint8_t *raw = read_file("cubin/ops.cubin", &raw_size);
    CHECK(cub_size == raw_size);
    CHECK(memcmp(cub, raw, raw_size) == 0);

    /* SM selection: same-major forward compat only */
    CHECK(fatbin_select(ops, ops_size, 90, &cub, &cub_size) == FATBIN_ERR_NO_BINARY);
    CHECK(fatbin_select(ops, ops_size, 75, &cub, &cub_size) == FATBIN_ERR_NO_BINARY);
    CHECK(fatbin_select(ops, ops_size, 80, &cub, &cub_size) == FATBIN_ERR_NO_BINARY);

    /* truncated container and entry bounds */
    CHECK(fatbin_select(ops, ops_size - 1, 87, &cub, &cub_size) == FATBIN_ERR_IMAGE);
    CHECK(fatbin_select(ops, 80, 87, &cub, &cub_size) == FATBIN_ERR_IMAGE);

    /* zstd-compressed cubin entries are rejected, not misparsed */
    CHECK(fatbin_probe(comp, comp_size) == 1);
    CHECK(fatbin_select(comp, comp_size, 87, &cub, &cub_size) == FATBIN_ERR_COMPRESSED);

    CHECK(fatbin_select(va, va_size, 87, &cub, &cub_size) == FATBIN_OK);
    CHECK(cubin_parse(&img, cub, cub_size) == KUBIN_OK);
    CHECK(img.sm == 87);
    CHECK(img.nkernels == 1);
    CHECK(cubin_find_kernel(&img, "vadd") != NULL);

    printf("fatbin_test: %d checks, %d failures\n", checks, failures);
    free(ops);
    free(va);
    free(comp);
    free(raw);
    return failures ? 1 : 0;
}