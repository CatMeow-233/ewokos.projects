/*
 * host_test.c - libkuda host unit tests (build with the host cc, no EwokOS).
 *
 * cubin expectations are measured from the real sm_75 fixture
 * (tests/fixtures/kudatest.sm_75.cubin, CuAssembler TestData) and the nvcc
 * 13.5 sm_87 ABI/relocation probes (tests/fixtures, abi_probe.cu and
 * reloc_probe.cu); QMD
 * expectations are hand-computed from the NVC7C0_QMDV03_00 bit positions,
 * independent of the setf() implementation under test.
 *
 * Run: tests/run_host_tests.sh
 */
#include "cubin.h"
#include "qmd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static int checks = 0;

#define CHECK(cond, ...) do { \
    checks++; \
    if (!(cond)) { \
        failures++; \
        printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        printf(__VA_ARGS__); \
        printf("\n"); \
    } \
} while (0)

static uint8_t *load_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("cannot open %s\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz)
        exit(2);
    fclose(f);
    *size = (size_t)sz;
    return buf;
}

static const struct cubin_kernel *must_kernel(const struct cubin_image *img,
                                              const char *name)
{
    const struct cubin_kernel *k = cubin_find_kernel(img, name);
    CHECK(k != NULL, "kernel %s missing", name);
    if (!k)
        exit(1);
    return k;
}

static void test_cubin(const char *path)
{
    size_t size;
    uint8_t *buf = load_file(path, &size);
    struct cubin_image *img = (struct cubin_image *)calloc(1, sizeof(*img));

    CHECK(cubin_image_size(buf, size) == size,
          "image extent %zu != file size %zu", cubin_image_size(buf, size), size);
    int rc = cubin_parse(img, buf, size);
    CHECK(rc == KUBIN_OK, "parse rc=%d", rc);
    if (rc != KUBIN_OK)
        exit(1);
    CHECK(img->sm == 75, "sm=%d", img->sm);
    CHECK(img->nkernels == 7, "nkernels=%d", img->nkernels);
    CHECK(img->cbank[3].size == 0x141 && img->cbank[3].data != NULL,
          "const3=%u", img->cbank[3].size);
    /* the fixture uses device globals, printf and texture/surface refs:
     * .rel/.rela.text (7+2+4+2) + .rel.nv.constant0 (4), debug relocs excluded */
    CHECK(img->nrelocs == 19, "nrelocs=%u", img->nrelocs);
    CHECK(img->global_init_size == 0x5c && img->global_bss_size == 0xa0,
          "globals init=%u bss=%u", img->global_init_size, img->global_bss_size);
    CHECK(cubin_needs_relocation(img), "relocation need not flagged");

    /* argtest(int[8] decays to ptr, int*, int*): 3 x 8B params */
    const struct cubin_kernel *k = must_kernel(img, "_Z7argtestPiS_S_");
    CHECK(k->reg_count == 24, "argtest regs=%u", k->reg_count);
    CHECK(k->frame_size == 0x28, "argtest frame=%u", k->frame_size);
    CHECK(k->text_size == 0xd80, "argtest text=%u", k->text_size);
    CHECK(k->cbank[0].size == 0x188 && k->cbank[0].data != NULL,
          "argtest const0=%u", k->cbank[0].size);
    CHECK(k->cbank[2].size == 0x48, "argtest const2=%u", k->cbank[2].size);
    CHECK(k->param_base == 0x160, "argtest base=0x%x", k->param_base);
    CHECK(k->param_total == 24, "argtest ptotal=%u", k->param_total);
    CHECK(k->nparams == 3, "argtest nparams=%u", k->nparams);
    for (unsigned i = 0; i < 3; i++) {
        CHECK(k->params[i].offset == i * 8 && k->params[i].size == 8,
              "argtest param[%u] off=%u size=%u", i,
              k->params[i].offset, k->params[i].size);
    }
    CHECK(k->nexit == 2 && k->exit_offsets[0] == 0x850 &&
          k->exit_offsets[1] == 0x930, "argtest exits");

    /* local_test(int, int, int*): 4+4+8, frame 72 (LocalV[17] rounded) */
    k = must_kernel(img, "_Z10local_testiiPi");
    CHECK(k->reg_count == 13, "local regs=%u", k->reg_count);
    CHECK(k->frame_size == 72, "local frame=%u", k->frame_size);
    CHECK(k->param_total == 16 && k->nparams == 3, "local params");
    CHECK(k->params[0].offset == 0 && k->params[0].size == 4, "local p0");
    CHECK(k->params[1].offset == 4 && k->params[1].size == 4, "local p1");
    CHECK(k->params[2].offset == 8 && k->params[2].size == 8, "local p2");

    /* child(int*, int): 8+4 */
    k = must_kernel(img, "_Z5childPii");
    CHECK(k->reg_count == 14, "child regs=%u", k->reg_count);
    CHECK(k->param_total == 12 && k->nparams == 2, "child params");
    CHECK(k->params[0].size == 8 && k->params[1].offset == 8 &&
          k->params[1].size == 4, "child layout");

    /* shared_test(float, float*): static smem 1025 floats -> 4112 aligned */
    k = must_kernel(img, "_Z11shared_testfPf");
    CHECK(k->shared_size == 4112, "shared smem=%u", k->shared_size);
    CHECK(k->params[0].size == 4 && k->params[1].offset == 8 &&
          k->params[1].size == 8, "shared params");

    /* test6(float4, float4*): 16+8 */
    k = must_kernel(img, "_Z4test6float4PS_");
    CHECK(k->param_total == 24, "test6 ptotal=%u", k->param_total);
    CHECK(k->params[0].offset == 0 && k->params[0].size == 16, "test6 p0");
    CHECK(k->params[1].offset == 16 && k->params[1].size == 8, "test6 p1");

    /* simpletest(int4, int*): 16+8 */
    k = must_kernel(img, "_Z10simpletest4int4Pi");
    CHECK(k->params[0].size == 16 && k->params[1].size == 8, "simple params");

    /* parameter packing: local_test(c=7, d=9, x=0xdeadbeefcafe) */
    k = must_kernel(img, "_Z10local_testiiPi");
    int c = 7, d = 9;
    uint64_t x = 0xdeadbeefcafeULL;
    void *params[3] = { &c, &d, &x };
    uint8_t pbuf[16];
    memset(pbuf, 0xAA, sizeof(pbuf));
    rc = cubin_pack_params(k, params, pbuf, sizeof(pbuf));
    CHECK(rc == KUBIN_OK, "pack rc=%d", rc);
    int got_c, got_d;
    uint64_t got_x;
    memcpy(&got_c, pbuf + 0, 4);
    memcpy(&got_d, pbuf + 4, 4);
    memcpy(&got_x, pbuf + 8, 8);
    CHECK(got_c == 7 && got_d == 9 && got_x == 0xdeadbeefcafeULL,
          "pack values c=%d d=%d x=0x%llx", got_c, got_d,
          (unsigned long long)got_x);
    CHECK(cubin_pack_params(k, params, pbuf, 8) != KUBIN_OK,
          "pack must reject short buffer");
    CHECK(cubin_pack_params(k, NULL, pbuf, 16) != KUBIN_OK,
          "pack must reject NULL params");

    /* malformed images */
    CHECK(cubin_parse(img, buf, 100) != KUBIN_OK, "truncated accepted");
    uint8_t bad[64];
    memcpy(bad, buf, 64);
    bad[0] = 0;
    CHECK(cubin_parse(img, bad, size) != KUBIN_OK, "bad magic accepted");
    memcpy(bad, buf, 64);
    bad[18] = 62; /* e_machine: EM_X86_64, not EM_KUDA */
    CHECK(cubin_parse(img, bad, size) != KUBIN_OK, "wrong machine accepted");
    CHECK(cubin_image_size(bad, size) == 0, "extent of bad image");

    free(img);
    free(buf);
}

/* nvcc 13.5 sm_87 parameter-ABI fixture (tests/fixtures/abi_probe.cu). */
static void test_abi(const char *path)
{
    size_t size;
    uint8_t *buf = load_file(path, &size);
    struct cubin_image *img = (struct cubin_image *)calloc(1, sizeof(*img));
    int rc = cubin_parse(img, buf, size);
    CHECK(rc == KUBIN_OK, "abi parse rc=%d", rc);
    if (rc != KUBIN_OK)
        exit(1);
    CHECK(img->sm == 87 && img->nkernels == 5, "abi sm=%d n=%d", img->sm,
          img->nkernels);
    CHECK(!cubin_needs_relocation(img), "abi fixture needs no relocation");

    /* abi_small(char, short, int, long long, float *): sub-word scalars */
    const struct cubin_kernel *k = must_kernel(img, "abi_small");
    static const struct { unsigned off, size; } small[5] = {
        { 0, 1 }, { 2, 2 }, { 4, 4 }, { 8, 8 }, { 16, 8 },
    };
    CHECK(k->nparams == 5 && k->param_total == 24, "small n=%u total=%u",
          k->nparams, k->param_total);
    for (unsigned i = 0; i < 5; i++)
        CHECK(k->params[i].offset == small[i].off &&
              k->params[i].size == small[i].size,
              "small[%u] off=%u size=%u", i, k->params[i].offset,
              k->params[i].size);

    /* abi_struct(abi_big 72B, float *, abi_huge 256B): by-value structs
     * beyond 63 bytes need the full 14-bit KPARAM size field */
    k = must_kernel(img, "abi_struct");
    CHECK(k->nparams == 3 && k->param_total == 0x150, "struct n=%u total=0x%x",
          k->nparams, k->param_total);
    CHECK(k->params[0].offset == 0 && k->params[0].size == 72,
          "big off=%u size=%u", k->params[0].offset, k->params[0].size);
    CHECK(k->params[1].offset == 0x48 && k->params[1].size == 8,
          "out off=%u size=%u", k->params[1].offset, k->params[1].size);
    CHECK(k->params[2].offset == 0x50 && k->params[2].size == 256,
          "huge off=%u size=%u", k->params[2].offset, k->params[2].size);
    float big[18], out_dummy = 0.0f;
    double huge[32];
    for (int i = 0; i < 18; i++) big[i] = (float)(i + 1);
    for (int i = 0; i < 32; i++) huge[i] = 100.0 + i;
    uint64_t outp = 0x1122334455667788ULL;
    (void)out_dummy;
    void *sp[3] = { big, &outp, huge };
    uint8_t win[0x150];
    rc = cubin_pack_params(k, sp, win, sizeof(win));
    CHECK(rc == KUBIN_OK, "struct pack rc=%d", rc);
    CHECK(memcmp(win, big, 72) == 0 && memcmp(win + 0x48, &outp, 8) == 0 &&
          memcmp(win + 0x50, huge, 256) == 0, "struct params packed whole");

    /* abi_unused(float *, int, double, int): nvcc keeps unused parameters */
    k = must_kernel(img, "abi_unused");
    CHECK(k->nparams == 4 && k->param_total == 0x1c, "unused n=%u total=0x%x",
          k->nparams, k->param_total);
    CHECK(k->params[1].size == 4 && k->params[2].offset == 16 &&
          k->params[2].size == 8 && k->params[3].offset == 24, "unused layout");

    /* abi_const2: per-kernel constant bank 2 and a callee frame */
    k = must_kernel(img, "abi_const2");
    CHECK(k->cbank[2].size == 8 && k->cbank[2].data != NULL, "const2=%u",
          k->cbank[2].size);
    CHECK(k->cbank[0].size == 0x170, "const0=0x%x", k->cbank[0].size);
    CHECK(k->frame_size == 0x20 && k->min_stack == 0x20, "frame=%u min=%u",
          k->frame_size, k->min_stack);
    free(img);
    free(buf);
}

/* Kernel using module-scope device globals (tests/fixtures/reloc_probe.cu):
 * parses, but is flagged as needing load-time relocation. */
static void test_reloc(const char *path)
{
    size_t size;
    uint8_t *buf = load_file(path, &size);
    struct cubin_image *img = (struct cubin_image *)calloc(1, sizeof(*img));
    int rc = cubin_parse(img, buf, size);
    CHECK(rc == KUBIN_OK, "reloc parse rc=%d", rc);
    if (rc == KUBIN_OK) {
        CHECK(img->global_init_size == 16 && img->global_init != NULL,
              "global init=%u", img->global_init_size);
        CHECK(img->global_bss_size == 4, "global bss=%u", img->global_bss_size);
        CHECK(img->cbank[4].size == 16, "const4=%u", img->cbank[4].size);
        CHECK(img->nrelocs == 2, "nrelocs=%u", img->nrelocs);
        CHECK(cubin_needs_relocation(img), "relocation need not flagged");
    }
    free(img);
    free(buf);
}

static void expect_word(const struct kuda_qmd *q, unsigned i, uint32_t want)
{
    CHECK(q->w[i] == want, "qmd w[%u] = 0x%08x, want 0x%08x", i, q->w[i], want);
}

static void test_qmd(void)
{
    struct kuda_qmd q;
    kuda_qmd_init(&q);
    /* major=3 @583:580 (w18 b4), caching @134 (w4 b6),
     * call-limit NO_CHECK @378 (w11 b26), sampler @382 = 0 */
    expect_word(&q, 4, 1u << 6);
    expect_word(&q, 11, 1u << 26);
    expect_word(&q, 18, 3u << 4);
    for (unsigned i = 0; i < 64; i++)
        if (i != 4 && i != 11 && i != 18)
            expect_word(&q, i, 0);

    kuda_qmd_set_grid(&q, 16, 2, 3);
    expect_word(&q, 12, 16);          /* WIDTH 415:384 */
    expect_word(&q, 13, 2);           /* HEIGHT 431:416 */
    expect_word(&q, 14, 3);           /* DEPTH 463:448 */

    kuda_qmd_set_block(&q, 64, 2, 1);
    expect_word(&q, 18, (3u << 4) | (64u << 16)); /* DIM0 607:592 */
    expect_word(&q, 19, 2u | (1u << 16));         /* DIM1 623:608, DIM2 639:624 */

    kuda_qmd_set_program(&q, 0x123456789aULL);
    expect_word(&q, 48, 0x3456789au); /* LOWER 1567:1536 */
    expect_word(&q, 49, 0x12u);       /* UPPER 1584:1568 */

    kuda_qmd_set_regs(&q, 24);
    expect_word(&q, 20, 24u << 8);    /* REGISTER_COUNT_V 656:648 */

    kuda_qmd_set_cbuf(&q, 0, 0xabcdef000ULL, 0x1000);
    expect_word(&q, 20, (24u << 8) | 1u);        /* VALID(0) @640 */
    expect_word(&q, 32, 0xbcdef000u);            /* ADDR_LO(0) 1055:1024 */
    expect_word(&q, 33, 0xau | (0x100u << 19));  /* ADDR_HI 1072:1056, SIZE>>4 1087:1075 (bit 19 of w33) */

    /* cbuf 1 lands 64 bits later: words 34/35, VALID bit 641 */
    kuda_qmd_set_cbuf(&q, 1, 0x100000000ULL, 0x40);
    expect_word(&q, 20, (24u << 8) | 3u);
    expect_word(&q, 34, 0u);
    expect_word(&q, 35, 1u | (4u << 19));

    /* 48KB smem, 256 threads: warps=8, wgs/SM=48/8=6, cap=100K/48K=2
     * min=pick(1wg)=64KB->17, target=pick(2wg)=100KB->26, max=100KB->26 */
    static const uint16_t sizes_kb[] = { 0, 8, 16, 32, 64, 100 };
    int rc = kuda_qmd_set_smem(&q, 49152, 256, 48, sizes_kb, 6);
    CHECK(rc == 0, "smem rc=%d", rc);
    expect_word(&q, 17, 0xC000u | (17u << 18) | (26u << 25));
    expect_word(&q, 20, (24u << 8) | 3u | (26u << 17));
    CHECK(kuda_qmd_set_smem(&q, 101 * 1024, 256, 48, sizes_kb, 6) != 0,
          "oversized smem accepted");

    kuda_qmd_set_local_mem(&q, 72);   /* rounds to 80 */
    expect_word(&q, 23, 80u);         /* LOW 759:736 */
    expect_word(&q, 50, 0u);          /* HIGH 1623:1600 */

    kuda_qmd_set_barriers(&q, 16);
    expect_word(&q, 23, 80u | (16u << 27)); /* BARRIER_COUNT 767:763 */

    kuda_qmd_set_release0(&q, 0x800000000ULL, 0x1234);
    expect_word(&q, 24, 0u);          /* ADDR_LOWER 799:768 */
    /* ADDR_UPPER=8 @807:800, MEMBAR @819, ENABLE @823, STRUCT_SIZE=1 @831:830 */
    expect_word(&q, 25, 8u | (1u << 19) | (1u << 23) | (1u << 30));
    expect_word(&q, 26, 0x1234u);     /* PAYLOAD_LOWER 863:832 */
    expect_word(&q, 27, 0u);          /* PAYLOAD_UPPER 895:864 */

    kuda_qmd_set_dependent(&q, 0x100000000ULL, 1);
    expect_word(&q, 15, 0x1000000u);  /* POINTER 511:480 = addr>>8 */
    expect_word(&q, 16, 1u | (3u << 1)); /* ENABLE @512, ACTION=3 @515:513 */
    kuda_qmd_set_dependent(&q, 0x100000000ULL, 0);
    expect_word(&q, 16, 1u | (4u << 1)); /* ACTION=4 (decrement dependence) */

    kuda_qmd_set_dependence_counter(&q, 5);
    expect_word(&q, 4, (1u << 6) | (5u << 14)); /* 157:142 */

    kuda_qmd_set_invalidate_all(&q);
    expect_word(&q, 5, 0xFC000000u);  /* bits 186..191 */

    /* DEPENDENT_QMD0_POINTER 511:480 is exactly word 15 (addr >> 8, 32-bit
     * field => VA up to 2^40); ENABLE/ACTION live in word 16 */
    kuda_qmd_init(&q);
    kuda_qmd_set_dependent(&q, 0xFEDCBA9800ULL, 1);
    expect_word(&q, 15, 0xFEDCBA98u);
    expect_word(&q, 16, 1u | (3u << 1));
}

int main(int argc, char **argv)
{
    const char *fixture = argc > 1 ? argv[1]
                                   : "tests/fixtures/kudatest.sm_75.cubin";
    test_cubin(fixture);
    test_abi("tests/fixtures/abi_probe.sm_87.cubin");
    test_reloc("tests/fixtures/reloc_probe.sm_87.cubin");
    test_qmd();
    printf("host_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}