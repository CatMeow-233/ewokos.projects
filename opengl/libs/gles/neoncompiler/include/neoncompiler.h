/*
 * neoncompiler.h - public compile API of the CPU NEON shader JIT backend.
 *
 * Mirrors pglcompiler.h's backend-driver-frontend pattern, but the product is
 * aarch64 NEON machine code executed IN-PROCESS (no daemon, no wire blob):
 * pglc_stage.code holds the instruction words, pglc_stage.backend a
 * neon_stage_meta (neon_abi.h).  The engine loads a stage with neon_jit_load()
 * and calls it through the neon_*_kernel typedefs.
 *
 * Decline contract: any shader the emitter cannot handle returns
 * res->success = false with a reason in res->log; the caller keeps its
 * interpreter path.  Never mis-render: decline is always safe.
 *
 * Platform-level, application-agnostic (no shader/app knowledge here).
 */
#ifndef NEONCOMPILER_H
#define NEONCOMPILER_H

#include <stdbool.h>
#include "pglcompiler.h"
#include "neon_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Compile a linked VS+FS GLSL pair.  Fills stage[PGLC_STAGE_VERTEX] and
 * stage[PGLC_STAGE_FRAGMENT]; either may decline independently (code_words
 * == 0) while the other succeeds - res->success is true when at least one
 * stage compiled. */
bool neonc_compile_glsl(const char *vert_src, const char *frag_src,
                        struct pglc_program *res);

/* Compile an eligible fullscreen FS to one pixel per compute invocation.
 * SSBO 0 receives top-down ARGB8; neon_extent (ivec2) and neon_zw (vec2)
 * are engine-owned uniforms. Caller proves coverage and excludes user varyings,
 * discard and depth writes. Sources using the reserved neon_ prefix decline. */
bool neonc_compile_compute(const char *frag_src, struct pglc_program *res);

/* Compile a verbatim GLSL ES 3.10 compute shader. */
bool neonc_compile_compute_raw(const char *cs_src, struct pglc_program *res);

/* Workgroup shape for the fragment->compute wrapper (default 4x1). */
void neonc_compile_set_cs_local_size(unsigned x, unsigned y);

/* Release everything neonc_compile_* allocated (code, uniform bindings,
 * neon_stage_meta).  Does NOT unmap JIT-loaded code: the engine owns its
 * neon_jit_load/neon_jit_free lifecycle.  Safe on a zeroed/failed result. */
void neonc_program_free(struct pglc_program *res);

#ifdef __cplusplus
}
#endif

#endif /* NEONCOMPILER_H */