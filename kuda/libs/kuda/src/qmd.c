/*
 * qmd.c - QMD v3.0 bit packing.  Field positions: NVC7C0_QMDV03_00 in Mesa's
 * vendored clc7c0qmd.h; semantics: Mesa NAK qmd.rs (Qmd3_0 + fill_qmd +
 * gv100_get_hw_smem_sizes).  Pure C, host-testable.
 */
#include "qmd.h"
#include <string.h>

/* NVC7C0_QMDV03_00 field positions, MW(hi:lo) */
#define F_SM_GLOBAL_CACHING_ENABLE      134, 134
#define F_DEPENDENCE_COUNTER            157, 142
#define F_INV_TEXTURE_HEADER            186, 186
#define F_INV_TEXTURE_SAMPLER           187, 187
#define F_INV_TEXTURE_DATA              188, 188
#define F_INV_SHADER_DATA               189, 189
#define F_INV_INSTRUCTION               190, 190
#define F_INV_SHADER_CONSTANT           191, 191
#define F_API_VISIBLE_CALL_LIMIT        378, 378
#define F_SAMPLER_INDEX                 382, 382
#define F_CTA_RASTER_WIDTH              415, 384
#define F_CTA_RASTER_HEIGHT             431, 416
#define F_CTA_RASTER_DEPTH              463, 448
#define F_DEPENDENT_QMD0_POINTER        511, 480
#define F_DEPENDENT_QMD0_ENABLE         512, 512
#define F_DEPENDENT_QMD0_ACTION         515, 513
#define F_SHARED_MEMORY_SIZE            561, 544
#define F_MIN_SM_CONFIG_SHARED_MEM      567, 562
#define F_MAX_SM_CONFIG_SHARED_MEM      574, 569
#define F_QMD_VERSION                   579, 576
#define F_QMD_MAJOR_VERSION             583, 580
#define F_CTA_THREAD_DIMENSION0         607, 592
#define F_CTA_THREAD_DIMENSION1         623, 608
#define F_CTA_THREAD_DIMENSION2         639, 624
#define F_REGISTER_COUNT_V              656, 648
#define F_TARGET_SM_CONFIG_SHARED_MEM   662, 657
#define F_SHADER_LOCAL_MEMORY_LOW_SIZE  759, 736
#define F_BARRIER_COUNT                 767, 763
#define F_RELEASE0_ADDRESS_LOWER        799, 768
#define F_RELEASE0_ADDRESS_UPPER        807, 800
#define F_RELEASE0_MEMBAR_TYPE          819, 819
#define F_RELEASE0_ENABLE               823, 823
#define F_RELEASE0_REDUCTION_ENABLE     826, 826
#define F_RELEASE0_TRAP_TYPE            828, 827
#define F_RELEASE0_PAYLOAD64B           829, 829
#define F_RELEASE0_STRUCTURE_SIZE       831, 830
#define F_RELEASE0_PAYLOAD_LOWER        863, 832
#define F_RELEASE0_PAYLOAD_UPPER        895, 864
#define F_PROGRAM_ADDRESS_LOWER         1567, 1536
#define F_PROGRAM_ADDRESS_UPPER         1584, 1568
#define F_SHADER_LOCAL_MEMORY_HIGH_SIZE 1623, 1600

/* CONSTANT_BUFFER_VALID(i): bit 640+i; per-cbuf descriptor i occupies bits
 * 1024+64i .. 1087+64i (addr lower 32, addr upper 17, size>>4 13). */
#define F_CBUF_VALID(i)   (640 + (i)), (640 + (i))
#define F_CBUF_ADDR_LO(i) (1055 + 64 * (i)), (1024 + 64 * (i))
#define F_CBUF_ADDR_HI(i) (1072 + 64 * (i)), (1056 + 64 * (i))
#define F_CBUF_SIZE(i)    (1087 + 64 * (i)), (1075 + 64 * (i))

/* Set a field of up to 32 bits, possibly straddling two words. */
static void setf(struct kuda_qmd *q, unsigned hi, unsigned lo, uint64_t v)
{
    unsigned width = hi - lo + 1;
    if (width < 64)
        v &= (1ULL << width) - 1;
    unsigned word = lo >> 5, bit = lo & 31;
    unsigned n = 32 - bit;
    if (n > width)
        n = width;
    uint32_t mask = (n == 32) ? 0xFFFFFFFFu : ((1u << n) - 1);
    q->w[word] = (q->w[word] & ~(mask << bit)) | ((uint32_t)v << bit);
    if (width > n) {
        unsigned rem = width - n;
        uint32_t m2 = (rem == 32) ? 0xFFFFFFFFu : ((1u << rem) - 1);
        q->w[word + 1] = (q->w[word + 1] & ~m2) | (uint32_t)(v >> n);
    }
}

void kuda_qmd_init(struct kuda_qmd *q)
{
    memset(q, 0, sizeof(*q));
    setf(q, F_QMD_MAJOR_VERSION, 3);
    setf(q, F_QMD_VERSION, 0);
    setf(q, F_SM_GLOBAL_CACHING_ENABLE, 1);
    setf(q, F_API_VISIBLE_CALL_LIMIT, 1); /* NO_CHECK */
    setf(q, F_SAMPLER_INDEX, 0);          /* INDEPENDENTLY */
}

void kuda_qmd_set_grid(struct kuda_qmd *q, uint32_t x, uint32_t y, uint32_t z)
{
    setf(q, F_CTA_RASTER_WIDTH, x);
    setf(q, F_CTA_RASTER_HEIGHT, y);
    setf(q, F_CTA_RASTER_DEPTH, z);
}

void kuda_qmd_set_block(struct kuda_qmd *q, uint32_t x, uint32_t y, uint32_t z)
{
    setf(q, F_CTA_THREAD_DIMENSION0, x);
    setf(q, F_CTA_THREAD_DIMENSION1, y);
    setf(q, F_CTA_THREAD_DIMENSION2, z);
}

void kuda_qmd_set_program(struct kuda_qmd *q, uint64_t addr)
{
    setf(q, F_PROGRAM_ADDRESS_LOWER, (uint32_t)addr);
    setf(q, F_PROGRAM_ADDRESS_UPPER, addr >> 32);
}

void kuda_qmd_set_regs(struct kuda_qmd *q, uint32_t gprs)
{
    setf(q, F_REGISTER_COUNT_V, gprs);
}

void kuda_qmd_set_barriers(struct kuda_qmd *q, uint32_t n)
{
    setf(q, F_BARRIER_COUNT, n);
}

void kuda_qmd_set_local_mem(struct kuda_qmd *q, uint32_t bytes)
{
    uint32_t low = (bytes + 0xf) & ~0xfu;
    setf(q, F_SHADER_LOCAL_MEMORY_HIGH_SIZE, 0);
    setf(q, F_SHADER_LOCAL_MEMORY_LOW_SIZE, low);
}

int kuda_qmd_set_cbuf(struct kuda_qmd *q, unsigned idx, uint64_t addr,
                      uint32_t size)
{
    if (idx >= KUBIN_NUM_CBANKS || (size & 15) || (size >> 4) > 0x1fff)
        return -1;
    setf(q, F_CBUF_ADDR_LO(idx), (uint32_t)addr);
    setf(q, F_CBUF_ADDR_HI(idx), addr >> 32);
    setf(q, F_CBUF_SIZE(idx), size >> 4);
    setf(q, F_CBUF_VALID(idx), 1);
    return 0;
}

/* NAK gv100_smem_size_to_hw: carveout KB must be a multiple of 4. */
static uint16_t smem_hw(uint16_t kb)
{
    return (kb / 4) + 1;
}

/* NAK gv100_pick_smem_size_kb: smallest carveout fitting size*workgroups,
 * with workgroups capped by what the largest carveout can hold. */
static uint16_t pick_kb(uint32_t size, const uint16_t *kb, int n, uint32_t wgs)
{
    uint32_t highest = kb[n - 1];
    uint32_t cap = highest * 1024 / (size ? size : 1);
    if (wgs > cap)
        wgs = cap;
    for (int i = 0; i < n; i++)
        if ((uint32_t)kb[i] * 1024 >= size * wgs)
            return kb[i];
    return kb[n - 1];
}

int kuda_qmd_set_smem(struct kuda_qmd *q, uint32_t bytes, uint32_t block_threads,
                      uint32_t max_warps_per_sm, const uint16_t *sizes_kb,
                      int nsizes)
{
    if (nsizes <= 0 || bytes > (uint32_t)sizes_kb[nsizes - 1] * 1024)
        return -1;
    uint32_t smem = (bytes + 0xff) & ~0xffu;
    setf(q, F_SHARED_MEMORY_SIZE, smem);

    uint32_t warps = (block_threads + 31) / 32;
    if (warps == 0)
        warps = 1;
    uint32_t wgs_per_sm = max_warps_per_sm / warps;
    uint16_t min = pick_kb(smem, sizes_kb, nsizes, 1);
    uint16_t target = pick_kb(smem, sizes_kb, nsizes, wgs_per_sm);
    uint16_t max = sizes_kb[nsizes - 1];
    setf(q, F_MIN_SM_CONFIG_SHARED_MEM, smem_hw(min));
    setf(q, F_TARGET_SM_CONFIG_SHARED_MEM, smem_hw(target));
    setf(q, F_MAX_SM_CONFIG_SHARED_MEM, smem_hw(max));
    return 0;
}

void kuda_qmd_set_release0(struct kuda_qmd *q, uint64_t addr, uint32_t payload)
{
    setf(q, F_RELEASE0_ADDRESS_LOWER, (uint32_t)addr);
    setf(q, F_RELEASE0_ADDRESS_UPPER, addr >> 32);
    setf(q, F_RELEASE0_MEMBAR_TYPE, 1);      /* FE_SYSMEMBAR */
    setf(q, F_RELEASE0_REDUCTION_ENABLE, 0);
    setf(q, F_RELEASE0_TRAP_TYPE, 0);        /* TRAP_NONE */
    setf(q, F_RELEASE0_PAYLOAD64B, 0);
    setf(q, F_RELEASE0_STRUCTURE_SIZE, 1);   /* SEMAPHORE_ONE_WORD */
    setf(q, F_RELEASE0_PAYLOAD_LOWER, payload);
    setf(q, F_RELEASE0_PAYLOAD_UPPER, 0);
    setf(q, F_RELEASE0_ENABLE, 1);
}

void kuda_qmd_set_dependent(struct kuda_qmd *q, uint64_t addr, int schedule)
{
    setf(q, F_DEPENDENT_QMD0_POINTER, addr >> 8);
    setf(q, F_DEPENDENT_QMD0_ENABLE, 1);
    /* QMD_INVALIDATE_COPY_SCHEDULE=3, QMD_DECREMENT_DEPENDENCE=4 */
    setf(q, F_DEPENDENT_QMD0_ACTION, schedule ? 3 : 4);
}

void kuda_qmd_set_dependence_counter(struct kuda_qmd *q, uint16_t count)
{
    setf(q, F_DEPENDENCE_COUNTER, count);
}

void kuda_qmd_set_invalidate_all(struct kuda_qmd *q)
{
    setf(q, F_INV_TEXTURE_HEADER, 1);
    setf(q, F_INV_TEXTURE_SAMPLER, 1);
    setf(q, F_INV_TEXTURE_DATA, 1);
    setf(q, F_INV_SHADER_DATA, 1);
    setf(q, F_INV_INSTRUCTION, 1);
    setf(q, F_INV_SHADER_CONSTANT, 1);
}

int kuda_qmd_from_kernel(struct kuda_qmd *q, const struct cubin_kernel *k,
                         const struct kuda_qmd_launch *l,
                         uint32_t max_warps_per_sm,
                         const uint16_t *sizes_kb, int nsizes)
{
    kuda_qmd_init(q);
    kuda_qmd_set_grid(q, l->grid[0], l->grid[1], l->grid[2]);
    kuda_qmd_set_block(q, l->block[0], l->block[1], l->block[2]);
    kuda_qmd_set_program(q, l->program);
    kuda_qmd_set_regs(q, k->reg_count);
    kuda_qmd_set_barriers(q, 1);
    kuda_qmd_set_local_mem(q, k->frame_size > k->min_stack ? k->frame_size
                                                           : k->min_stack);
    for (unsigned b = 0; b < KUBIN_NUM_CBANKS; b++) {
        if (l->cbuf_size[b] < k->cbank[b].size)
            return -1; /* kernel-owned bank not uploaded (or truncated) */
        if (l->cbuf_size[b] == 0)
            continue;
        if (kuda_qmd_set_cbuf(q, b, l->cbuf[b], (l->cbuf_size[b] + 15) & ~15u))
            return -1;
    }
    uint64_t smem = (uint64_t)k->shared_size + l->dyn_smem;
    if (smem > 0xffffffffu)
        return -1;
    uint32_t threads = l->block[0] * l->block[1] * l->block[2];
    int rc = kuda_qmd_set_smem(q, (uint32_t)smem, threads,
                               max_warps_per_sm, sizes_kb, nsizes);
    if (rc)
        return rc;
    kuda_qmd_set_release0(q, l->semaphore, l->payload);
    kuda_qmd_set_invalidate_all(q);
    return 0;
}