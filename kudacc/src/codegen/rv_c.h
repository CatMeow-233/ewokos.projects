/*
 * rv_c.h - kudacc CUDA AST (kfe_program) -> freestanding RV64 C/RVV codegen.
 *
 * Unlike glsl.c (which lowers pointers to 32-bit SSBO offsets for GPU shader
 * compilers), rv_c.c lowers the kfe AST directly to freestanding C99/RVV with
 * native 64-bit pointers, native structs/unions, and a uniform block-level
 * entry ABI (rvk_image.h).  The resulting C TU + binary metadata sidecar
 * (.rvmeta) is compiled by bin/kudacc-rv into a self-contained PIC .rvk image.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDACC_RV_C_H
#define KUDACC_RV_C_H

#include <stddef.h>
#include <stdint.h>
#include "../kfe/kfe.h"
#include "rvk_image.h"

#define RVMETA_MAGIC   0x4D56524Bu /* "KRVM" little-endian */
#define RVMETA_VERSION 1u

#define RVMETA_FLAG_STRICT_FP32 (1u << 0)

struct rvmeta_header {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t kernel_count;
    uint32_t c_offset;      /* byte offset of generated C source in sidecar */
    uint32_t c_bytes;       /* length of C source (without trailing NUL) */
    uint32_t total_bytes;
    uint32_t flags;         /* RVMETA_FLAG_* bitmask */
};

/*
 * Emit a binary .rvmeta sidecar containing:
 *   struct rvmeta_header
 *   struct rvk_kernel_record[kernel_count]  (entry_offset = 0, filled by kudacc-rv)
 *   char c_source[c_bytes]                  (freestanding RV64 C/RVV TU)
 *
 * Kernels outside the current subset (e.g. unsupported features) are skipped
 * with warnings written to warnbuf (if non-NULL).  Returns malloc'd buffer and
 * sets *out_size, or NULL on hard error (message in errbuf).
 */
/*
 * Select the RISC-V target profile before calling kudacc_rv_sidecar():
 *   "riscv64"     : pure portable standard RV64GCV (zero vendor matrix ISA / prefetch, default)
 *   "spacemit.k3" : SpacemiT K3 A100 (VLEN=1024 + Zvfh + Zicbop + IME2)
 */
void kudacc_rv_set_target(const char *target_name);
const char *kudacc_rv_default_march(void);

/*
 * Control precision contract for RV64 codegen:
 *   strict_fp32 == 0 (default): allow target matrix-ISA dynamic-quantized
 *                               activation lowering (when supported by target).
 *   strict_fp32 == 1 (--strict-fp32): disable all lossy quantized-activation lowering
 *                               at compile time; emit bit-accurate FP32 RVV only.
 */
void kudacc_rv_set_strict_fp32(int enable);

/*
 * Enable structured per-kernel pass match/reject diagnostics to stderr.
 * Also automatically enabled if environment variable KUDACC_TRACE is non-empty/non-zero.
 */
void kudacc_rv_set_trace(int enable);

uint8_t *kudacc_rv_sidecar(kfe_program *prog, size_t *out_size,
                           char *errbuf, size_t errsz,
                           char *warnbuf, size_t warnsz);

#endif /* KUDACC_RV_C_H */
