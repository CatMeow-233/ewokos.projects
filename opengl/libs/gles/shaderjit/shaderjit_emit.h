/*
 * shaderjit_emit.h - internal NIR -> SIMD machine-code emitter interface.
 *
 * Implemented per ISA: neon_emit.c (aarch64 NEON) or x86_emit.c (x86-64
 * SSE2).  Consumes a linked, lowered NIR shader (the frontend + shaderjit_pglc.c
 * run the mesa lowering passes: system values, function inline, vars->SSA,
 * loop unroll, bool->int32, focused algebraic, dce) and produces a 4-lane SoA
 * kernel per shaderjit_abi.h.  The emitter itself only validates the NIR shape it
 * can handle (acyclic masked CFG, 32-bit components, supported ALU/intrinsic
 * subset) and declines anything else so the caller falls back to the
 * interpreter - it never mis-renders.
 *
 * Codegen model: every NIR SSA component lives in a 16-byte stack "plane"
 * (4 lanes).  Operations load operand planes into q-registers, compute, and
 * store the result plane.  Planes are reused via compile-time use-count
 * liveness so the frame stays small even for heavily unrolled shaders.
 * Control flow is if-converted: blocks run in reverse-post-order with a
 * per-lane mask; both sides of a branch compute, bsl selects per lane;
 * discard/terminate clears a global "alive" mask.
 */
#ifndef SJIT_EMIT_H
#define SJIT_EMIT_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include "shaderjit_abi.h"
#include "pglcompiler.h"

struct nir_shader;

typedef struct sjit_emit_result {
   uint32_t *code;          /* malloc()ed A64 instruction words */
   uint32_t  code_words;
   sjit_reloc *relocs;      /* malloc()ed helper-call relocations */
   uint32_t  num_relocs;
   uint32_t  frame_bytes;   /* kernel stack frame size */
} sjit_emit_result;

/* Emit one stage.  kind is enum pglc_stage_id (VERTEX / FRAGMENT / COMPUTE).
 * Fills meta (I/O reflection, samplers, ssbo bindings, local_size, flags) and
 * out (code + relocs).  Returns false and appends a reason to log on decline
 * or OOM; out is zeroed on failure. */
bool sjit_emit_stage(struct nir_shader *nir, uint32_t kind,
                     sjit_stage_meta *meta, sjit_emit_result *out,
                     char *log, size_t logsz);

void sjit_emit_result_free(sjit_emit_result *r);

#endif /* SJIT_EMIT_H */