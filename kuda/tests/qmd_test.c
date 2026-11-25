/*
 * qmd_test.c - cubin -> QMD v3.0 dry-run pipeline check.
 *
 * Loads a real nvcc -arch=sm_87 cubin, builds a launch QMD per kernel from
 * the parsed metadata (exactly what the M1 GPU launch path will do), and
 * verifies every field by read-back.  Also sanity-checks the nvcc-generated
 * KPARAM layout (natural alignment, no overlap) that the sim twins unpack.
 * Host-only; no GPU or EwokOS toolchain needed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "internal.h"
#include "qmd.h"

static int checks, failures;

#define CHECK(cond) do { \
    checks++; \
    if (!(cond)) { \
        failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

static uint64_t getf(const struct kuda_qmd *q, unsigned hi, unsigned lo)
{
    unsigned wlo = lo / 32, whi = hi / 32;
    unsigned blo = lo % 32;
    uint64_t v = q->w[wlo] >> blo;
    if (whi != wlo)
        v |= (uint64_t)q->w[whi] << (32 - blo);
    unsigned width = hi - lo + 1;
    return width >= 64 ? v : (v & ((1ULL << width) - 1));
}

static unsigned align_up(unsigned v, unsigned a)
{
    return (v + a - 1) & ~(a - 1);
}

static void test_kernel(const struct cubin_kernel *k, int idx)
{
    struct kuda_qmd q;
    struct kuda_qmd_launch l;
    memset(&l, 0, sizeof(l));
    l.program = 0x40000000ULL + (uint64_t)idx * 0x10000;
    for (unsigned b = 0; b < KUBIN_NUM_CBANKS; b++) {
        l.cbuf[b] = 0x150000000ULL + (uint64_t)idx * 0x100000 + b * 0x10000;
        l.cbuf_size[b] = k->cbank[b].size;
    }
    l.semaphore = 0x60000000ULL;
    l.payload = 0x1234u + (unsigned)idx;
    l.grid[0] = 16; l.grid[1] = 1; l.grid[2] = 1;
    l.block[0] = 256; l.block[1] = 1; l.block[2] = 1;
    l.dyn_smem = 1024;
    unsigned threads = 256;
    const uint16_t *sizes_kb = kuda_ga10b_smem_kb;
    const int nsizes = KUDA_GA10B_NSMEM;

    int rc = kuda_qmd_from_kernel(&q, k, &l, KUDA_GA10B_MAX_WARPS_PER_SM,
                                  sizes_kb, nsizes);
    CHECK(rc == 0);

    CHECK(getf(&q, 579, 576) == 0);            /* QMD_VERSION minor */
    CHECK(getf(&q, 583, 580) == 3);            /* QMD_VERSION major */
    CHECK(getf(&q, 134, 134) == 1);            /* SM_GLOBAL_CACHING_ENABLE */
    CHECK(getf(&q, 378, 378) == 1);            /* API_VISIBLE_CALL_LIMIT */
    CHECK(getf(&q, 415, 384) == 16);           /* CTA_RASTER_WIDTH */
    CHECK(getf(&q, 431, 416) == 1);            /* CTA_RASTER_HEIGHT */
    CHECK(getf(&q, 463, 448) == 1);            /* CTA_RASTER_DEPTH */
    CHECK(getf(&q, 607, 592) == threads);      /* CTA_THREAD_DIM0 */
    CHECK(getf(&q, 623, 608) == 1);            /* CTA_THREAD_DIM1 */
    CHECK(getf(&q, 639, 624) == 1);            /* CTA_THREAD_DIM2 */
    CHECK(getf(&q, 1584, 1536) == l.program);  /* PROGRAM_ADDRESS */
    CHECK(getf(&q, 656, 648) == k->reg_count); /* REGISTER_COUNT_V */
    CHECK(getf(&q, 767, 763) == 1);            /* BARRIER_COUNT */
    unsigned slm = k->frame_size > k->min_stack ? k->frame_size : k->min_stack;
    CHECK(getf(&q, 759, 736) == align_up(slm, 0x10)); /* SLM_LOW */
    CHECK(getf(&q, 1623, 1600) == 0);          /* SLM_HIGH */
    /* every constant bank the kernel owns is bound, the others stay invalid */
    CHECK(k->cbank[0].size >= (uint32_t)k->param_base + k->param_total);
    for (unsigned b = 0; b < KUBIN_NUM_CBANKS; b++) {
        unsigned base = 1024 + 64 * b;
        if (!k->cbank[b].size) {
            CHECK(getf(&q, 640 + b, 640 + b) == 0);
            continue;
        }
        CHECK(k->cbank[b].data != NULL);
        CHECK(getf(&q, 640 + b, 640 + b) == 1);              /* CBUF_VALID */
        CHECK(getf(&q, base + 48, base) == l.cbuf[b]);       /* ADDR, unshifted */
        CHECK(getf(&q, base + 63, base + 51) ==
              (((k->cbank[b].size + 15) & ~15u) >> 4));      /* SIZE_SHIFTED4 */
        /* dropping a bank the kernel owns must fail, not launch without it */
        struct kuda_qmd_launch miss = l;
        struct kuda_qmd q2;
        miss.cbuf_size[b] = 0;
        CHECK(kuda_qmd_from_kernel(&q2, k, &miss, KUDA_GA10B_MAX_WARPS_PER_SM,
                                   sizes_kb, nsizes) == -1);
    }
    CHECK(getf(&q, 561, 544) == align_up(k->shared_size + l.dyn_smem, 0x100));
    CHECK(getf(&q, 823, 823) == 1);            /* RELEASE0_ENABLE */
    CHECK(getf(&q, 807, 768) == l.semaphore);  /* RELEASE0_ADDR */
    CHECK(getf(&q, 863, 832) == l.payload);    /* PAYLOAD */
    CHECK(getf(&q, 191, 186) == 0x3f);         /* INVALIDATE_* all six */

    /* SM_CONFIG fields hold the hw encoding KB/4+1, not a table index */
    unsigned mn = (unsigned)getf(&q, 567, 562);
    unsigned mx = (unsigned)getf(&q, 574, 569);
    unsigned tg = (unsigned)getf(&q, 662, 657);
    CHECK(mn >= 1 && mx >= 1 && tg >= 1);
    unsigned mn_kb = (mn - 1) * 4, mx_kb = (mx - 1) * 4, tg_kb = (tg - 1) * 4;
    int mn_ok = 0, mx_ok = 0, tg_ok = 0;
    for (int i = 0; i < nsizes; i++) {
        if (sizes_kb[i] == mn_kb) mn_ok = 1;
        if (sizes_kb[i] == mx_kb) mx_ok = 1;
        if (sizes_kb[i] == tg_kb) tg_ok = 1;
    }
    CHECK(mn_ok && mx_ok && tg_ok);
    CHECK(mn_kb * 1024 >= k->shared_size + l.dyn_smem);
    CHECK(mx_kb == sizes_kb[nsizes - 1]);
    CHECK(mx >= mn && tg >= mn && tg <= mx);

    /* nvcc KPARAM ABI sanity: natural alignment, no overlap, within window */
    CHECK(k->nparams > 0);
    CHECK(k->param_total > 0);
    for (unsigned p = 0; p < k->nparams; p++) {
        const struct cubin_param *pp = &k->params[p];
        if (pp->size == 0)
            continue;
        CHECK(pp->offset % pp->size == 0);
        CHECK(pp->offset + pp->size <= k->param_total);
        for (unsigned o = 0; o < p; o++) {
            const struct cubin_param *po = &k->params[o];
            if (po->size == 0)
                continue;
            CHECK(pp->offset >= po->offset + po->size ||
                  po->offset >= pp->offset + pp->size);
        }
    }
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "cubin/ops.cubin";
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("qmd_test: cannot open %s\n", path);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        printf("qmd_test: read error\n");
        fclose(f);
        return 1;
    }
    fclose(f);

    struct cubin_image img;
    int rc = cubin_parse(&img, buf, (size_t)sz);
    CHECK(rc == KUBIN_OK);
    if (rc != KUBIN_OK) {
        printf("qmd_test: parse failed %d\n", rc);
        return 1;
    }
    CHECK(img.sm == 87);
    CHECK(img.nkernels >= 5);
    printf("qmd_test: %s sm_%d, %d kernels\n", path, img.sm, img.nkernels);
    for (int i = 0; i < img.nkernels; i++)
        test_kernel(&img.kernels[i], i);

    /* rope keeps its powf/cos literals in a per-kernel constant bank 2 */
    const struct cubin_kernel *rope = cubin_find_kernel(&img, "rope");
    CHECK(rope && rope->cbank[2].size == 8 && rope->cbank[2].data != NULL);
    CHECK(!cubin_needs_relocation(&img));

    /* shared memory: sm_87 carveouts reach 164KB, anything above is rejected */
    struct kuda_qmd q;
    const uint16_t *sizes_kb = kuda_ga10b_smem_kb;
    const int nsizes = KUDA_GA10B_NSMEM;
    kuda_qmd_init(&q);
    CHECK(kuda_qmd_set_smem(&q, 163 * 1024, 256, 48, sizes_kb, nsizes) == 0);
    CHECK(getf(&q, 561, 544) == 163 * 1024);
    CHECK(getf(&q, 567, 562) == 164 / 4 + 1);  /* MIN carveout = 164KB */
    CHECK(kuda_qmd_set_smem(&q, 200 * 1024, 256, 48, sizes_kb, nsizes) == -1);
    struct kuda_qmd_launch big;
    memset(&big, 0, sizeof(big));
    big.block[0] = 256; big.block[1] = 1; big.block[2] = 1;
    big.grid[0] = 1; big.grid[1] = 1; big.grid[2] = 1;
    for (unsigned b = 0; b < KUBIN_NUM_CBANKS; b++)
        big.cbuf_size[b] = img.kernels[0].cbank[b].size;
    CHECK(kuda_qmd_from_kernel(&q, &img.kernels[0], &big, 48, sizes_kb, nsizes) == 0);
    big.dyn_smem = 200 * 1024;
    CHECK(kuda_qmd_from_kernel(&q, &img.kernels[0], &big, 48, sizes_kb, nsizes) == -1);
    big.dyn_smem = 0xffffffffu; /* static + dynamic must not wrap */
    CHECK(kuda_qmd_from_kernel(&q, &img.kernels[0], &big, 48, sizes_kb, nsizes) == -1);
    CHECK(kuda_qmd_set_cbuf(&q, KUBIN_NUM_CBANKS, 0, 16) == -1);
    CHECK(kuda_qmd_set_cbuf(&q, 0, 0, 24) == -1);

    free(buf);
    printf("qmd_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}