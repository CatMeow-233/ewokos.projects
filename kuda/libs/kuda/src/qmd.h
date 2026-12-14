/*
 * qmd.h - Queue Meta Data v3.0 builder for Ampere compute classes
 * (c6c0/c7c0, incl. GA10B sm_87).  256 bytes = 64 u32 words.
 * Note: Volta (GV100) is compute class c3c0 and uses QMD v2.2
 * (QMDV02_02), a different layout -- this builder does not apply to it.
 *
 * Bit positions follow NVC7C0_QMDV03_00 in Mesa's vendored clc7c0qmd.h
 * (identical to clc6c0 for every field used here); packing semantics follow
 * Mesa NAK's qmd.rs Qmd3_0/fill_qmd: cbuf addresses unshifted, cbuf size >>4,
 * program address unshifted 64-bit, SLM low size rounded to 0x10 unshifted,
 * SMEM_CONFIG hw encoding = KB/4 + 1, dependent QMD pointer = addr >> 8.
 */
#ifndef KUDA_QMD_H
#define KUDA_QMD_H

#include <stdint.h>
#include "cubin.h"

#define KUDA_QMD_WORDS 64

struct kuda_qmd {
    uint32_t w[KUDA_QMD_WORDS];
};

/* Zero + version 3.0, SM_GLOBAL_CACHING_ENABLE, API_VISIBLE_CALL_LIMIT=
 * NO_CHECK, SAMPLER_INDEX=INDEPENDENTLY (NAK Qmd3_0::new). */
void kuda_qmd_init(struct kuda_qmd *q);

void kuda_qmd_set_grid(struct kuda_qmd *q, uint32_t x, uint32_t y, uint32_t z);
void kuda_qmd_set_block(struct kuda_qmd *q, uint32_t x, uint32_t y, uint32_t z);
void kuda_qmd_set_program(struct kuda_qmd *q, uint64_t addr);
void kuda_qmd_set_regs(struct kuda_qmd *q, uint32_t gprs);
void kuda_qmd_set_barriers(struct kuda_qmd *q, uint32_t n);

/* Per-thread local memory: low size rounded up to 0x10, high size 0. */
void kuda_qmd_set_local_mem(struct kuda_qmd *q, uint32_t bytes);

/* Constant buffer idx (0..7): address unshifted, size must be 16-aligned.
 * Returns -1 for an out-of-range index or a size the 13-bit field cannot hold. */
int kuda_qmd_set_cbuf(struct kuda_qmd *q, unsigned idx, uint64_t addr,
                      uint32_t size);

/* Shared memory: SHARED_MEMORY_SIZE rounded to 0x100 plus the MIN/TARGET/MAX
 * SM_CONFIG carveout triple.  sizes_kb is the device's ascending carveout
 * list (sm_87: 0,8,16,32,64,100,132,164), max_warps_per_sm its warp capacity (48).
 * Returns 0 on success, -1 if the request exceeds the largest carveout. */
int kuda_qmd_set_smem(struct kuda_qmd *q, uint32_t bytes, uint32_t block_threads,
                      uint32_t max_warps_per_sm, const uint16_t *sizes_kb,
                      int nsizes);

/* Completion semaphore release: one-word payload store + system membar. */
void kuda_qmd_set_release0(struct kuda_qmd *q, uint64_t addr, uint32_t payload);

/* Dependent QMD (addr must be 256-aligned): schedule=1 -> invalidate+copy+
 * schedule, schedule=0 -> decrement dependence counter. */
void kuda_qmd_set_dependent(struct kuda_qmd *q, uint64_t addr, int schedule);
void kuda_qmd_set_dependence_counter(struct kuda_qmd *q, uint16_t count);

/* Invalidate all six shader caches (first launch after code upload). */
void kuda_qmd_set_invalidate_all(struct kuda_qmd *q);

/* One-shot launch QMD from parsed cubin metadata -- the assembly the GPU
 * launch path performs after code/constant upload.  cbuf[b]/cbuf_size[b]
 * describe the uploaded constant bank b (GPU VA, bytes; size 0 = not bound).
 * Bank 0 carries the kernel params at k->param_base; every bank the kernel
 * owns (k->cbank[b].size != 0, e.g. bank 2 literals) must be bound at least
 * that large, module-wide banks (3/4) are bound when the caller supplies them.
 * Local memory is the larger of FRAME_SIZE and MIN_STACK_SIZE.
 * semaphore/payload drive the release0 completion store.  Returns 0, or -1
 * if a required bank is missing/short or shared memory (static + dyn_smem)
 * exceeds the largest carveout. */
struct kuda_qmd_launch {
    uint64_t program;
    uint64_t cbuf[KUBIN_NUM_CBANKS];
    uint32_t cbuf_size[KUBIN_NUM_CBANKS];
    uint64_t semaphore;
    uint32_t payload;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t dyn_smem;
};

int kuda_qmd_from_kernel(struct kuda_qmd *q, const struct cubin_kernel *k,
                         const struct kuda_qmd_launch *l,
                         uint32_t max_warps_per_sm,
                         const uint16_t *sizes_kb, int nsizes);

#endif /* KUDA_QMD_H */