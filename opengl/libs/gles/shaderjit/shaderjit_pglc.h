/*
 * shaderjit_pglc.h - internal frontend-driver helpers of the CPU shader JIT.
 *
 * These are the NIR-preparation steps sjit_compile_* runs before emission.
 * They are exposed (internal header, NOT installed to the SDK) so a verification
 * harness can drive the exact same frontend + lowering + emitter pipeline while
 * keeping the lowered NIR alive for a scalar reference interpreter.  They are
 * platform-level and application-agnostic (no shader/app knowledge).
 */
#ifndef SJIT_PGLC_H
#define SJIT_PGLC_H

#include <stdint.h>
#include "shaderjit_abi.h"

struct nir_shader;
struct nir_shader_compiler_options;

/* NIR compiler options the frontend lowers against (stable singleton). */
const struct nir_shader_compiler_options *sjit_nir_options(void);

/* Backend-side lowering: compute system values, bool->int32, cleanup. */
void sjit_lower_for_simd(struct nir_shader *nir, uint32_t kind);

/* Sampler reflection: NIR sampler index -> declared binding (identity). */
void sjit_fill_samplers(struct nir_shader *nir, sjit_stage_meta *meta);

#endif /* SJIT_PGLC_H */