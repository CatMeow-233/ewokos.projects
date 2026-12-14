/*
 * neon_abi.h - stable kernel ABI of the CPU NEON shader JIT (neoncompiler).
 *
 * The NEON backend compiles GLSL/SPIR-V-derived NIR into aarch64 machine code
 * in the calling process (on-device JIT, isomorphic to the raspi5 GLSL->NIR->
 * V3D route).  A compiled stage is a plain C function over 4-lane SoA batches:
 * every NIR value is vectorised across 4 invocations (pixels / vertices /
 * workitems), one NEON q-register lane each.  The engine drives the kernels
 * per 4-pixel span / 4-vertex batch / 4-invocation compute group and passes a
 * lane_mask for partial batches; inactive lanes compute garbage but never
 * write observable state.
 *
 * SoA layout ("component planes")
 * -----------------------------
 * I/O surfaces are arrays of 16-byte planes; plane p holds 4 consecutive
 * floats, one per lane.  A variable assigned slot s with C components occupies
 * planes s*4 .. s*4+C-1 (fixed stride of 4 planes per slot, so slot indexing is
 * uniform regardless of component count).  Plane p starts at float offset
 * p*4, i.e. byte offset p*16 - always 16-byte aligned for ld1/st1.
 *
 * Uniforms are a per-draw dword blob packed BY NAME through the neutral
 * pglc_stage uniform_bindings reflection (same contract as the GPU backends):
 * a load_uniform at byte offset B reads unif[B/4] and broadcasts it to all
 * 4 lanes.
 *
 * Textures go through a per-lane scalar bridge (neon_samp_ctx) supplied by the
 * engine, so sampling semantics (filter/wrap/format) stay exactly the
 * interpreter's; the JIT only calls the bridge for active lanes.
 *
 * Precision contract: GPU-level tolerance, NOT bit-identity with the scalar
 * interpreter.  Transcendentals are 4-wide polynomial approximations
 * (neon_math.c); the interpreter remains the reference and the decline
 * fallback.
 */
#ifndef NEON_ABI_H
#define NEON_ABI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Per-lane texture bridge.  `unit` is the sampler's declared binding
 * (textureN / layout(binding=N)); (u,v) are normalised coordinates; the
 * callback writes linear-space RGBA floats (the engine's own sampler, same
 * result the interpreter's texture2D produces for one invocation). */
typedef struct neon_samp_ctx {
   void *user;
   void (*sample2D)(void *user, uint32_t unit, float u, float v, float rgba[4]);
} neon_samp_ctx;

/* Fragment kernel: one 4-pixel batch.
 *   vary_soa  - input planes (meta->inputs: gl_FragCoord, varyings, ...)
 *   unif      - per-draw uniform dword blob
 *   samp      - texture bridge (NULL when the FS samples nothing)
 *   out_soa   - output planes (meta->outputs: gl_FragData[0], gl_FragDepth)
 *   lane_mask - bit i set = lane i is a real pixel
 *   alive_out - optional; receives lane_mask minus discarded lanes (bit i set
 *               = lane i survived).  NULL when the caller does not care.
 * The kernel never writes out_soa planes of killed lanes' observables: the
 * engine must consult alive_out (discard) before committing colour/depth. */
typedef void (*neon_fs_kernel)(const float *vary_soa, const uint32_t *unif,
                               const neon_samp_ctx *samp, float *out_soa,
                               uint32_t lane_mask, uint32_t *alive_out);

/* Vertex kernel: one 4-vertex batch.  attr_soa planes are meta->inputs
 * (dense attribute slots), vout_soa planes meta->outputs (gl_Position +
 * varyings).  No discard exists in a VS. */
typedef void (*neon_vs_kernel)(const float *attr_soa, const uint32_t *unif,
                               float *vout_soa, uint32_t lane_mask);

/* Compute kernel: one 4-invocation group inside one workgroup.
 *   unif - per-dispatch uniform dword blob
 *   ssbo - array of buffer base pointers indexed BY DECLARED BINDING
 *          (meta->ssbo_bindings remaps NIR block indices)
 *   samp - texture bridge (NULL when unused)
 *   ids  - uint32[7]: [0..2] workgroup id xyz, [3] local invocation index of
 *          lane 0 (lanes are consecutive local indices), [4..6] num workgroups
 *          xyz.  local_size is baked into the code (meta->local_size).
 *   lane_mask - bit i set = lane i is a real invocation */
typedef void (*neon_cs_kernel)(const uint32_t *unif, void *const *ssbo,
                               const neon_samp_ctx *samp, const uint32_t *ids,
                               uint32_t lane_mask);

/* I/O reflection: one NIR variable's SoA placement.  `location` is the NIR
 * semantic location (VARYING_SLOT_POS / VARYING_SLOT_VAR0+n for FS inputs,
 * FRAG_RESULT_DATA0+n / FRAG_RESULT_DEPTH for FS outputs, VERT_ATTRIB_GENERIC0+n
 * for VS inputs, ...); the engine fills/reads planes by semantics, the kernel
 * addresses them by `slot`.  `name` is the GLSL identifier (empty for builtins
 * lowered to system values): the engine maps user varyings/attributes BY NAME
 * because the NIR linker compacts unused producer outputs, so generic slot
 * indices need not match the client-side declaration order. */
typedef struct neon_io_map {
   uint32_t location;
   uint32_t slot;
   uint32_t num_components;
   uint32_t flat;          /* FS input: 1 = flat (provoking vertex), 0 = interp */
   char     name[64];
} neon_io_map;

#define NEON_MAX_IO       32
#define NEON_MAX_SAMPLERS 16
#define NEON_MAX_SSBOS    16

/* Backend-private stage snapshot (pglc_stage.backend).  Owned by the neon
 * backend; released by neonc_program_free(). */
typedef struct neon_stage_meta {
   uint32_t kind;                 /* enum pglc_stage_id */
   uint32_t frame_bytes;          /* kernel stack frame (informational) */

   uint32_t num_inputs;
   neon_io_map inputs[NEON_MAX_IO];
   uint32_t num_outputs;
   neon_io_map outputs[NEON_MAX_IO];

   uint32_t num_samplers;
   uint32_t sampler_units[NEON_MAX_SAMPLERS]; /* NIR sampler index -> binding */
   char sampler_names[NEON_MAX_SAMPLERS][64]; /* identity after linker compaction */

   uint32_t local_size[3];        /* compute workgroup shape */
   uint32_t num_ssbos;
   uint32_t ssbo_bindings[NEON_MAX_SSBOS];    /* NIR block index -> binding */

   uint32_t uses_discard;         /* FS: kernel reports alive_out */
   uint32_t writes_depth;         /* FS: gl_FragDepth output present */
} neon_stage_meta;

/* ---- JIT executable loader (neon_jit.c) ---------------------------------
 * code is a little-endian aarch64 instruction stream (pglc_stage.code).
 * relocs patch helper calls: each reloc names the first word of a 4-instruction
 * movz/movk x16 sequence the emitter left as a placeholder; the loader writes
 * the absolute address of neon helper `helper` (NEON_HLP_*) into it.  The
 * following blr x16 then reaches the helper regardless of text/JIT distance. */
enum neon_helper {
   NEON_HLP_SIN = 0,
   NEON_HLP_COS,
   NEON_HLP_EXP2,
   NEON_HLP_LOG2,
   NEON_HLP_ATAN2,
   NEON_HLP_TRACE,   /* diagnostic only: emitted under NEON_EMIT_TRACE */
   NEON_HLP_COUNT
};

typedef struct neon_reloc {
   uint32_t word_offset;   /* index of the movz word in code[] */
   uint32_t helper;        /* enum neon_helper */
} neon_reloc;

/* Map RW, copy+patch code, switch to RX, sync the instruction cache.  Returns
 * the executable entry (code[0]) or NULL on failure.  EwokOS: kernel
 * SYS_MMAP_ANON/MPROTECT (W^X dl_window) + SYS_CACHE_SYNC; host harness: POSIX
 * mmap/mprotect (MAP_JIT + pthread_jit_write_protect on macOS arm64). */
void *neon_jit_load(const uint32_t *code, uint32_t code_words,
                    const neon_reloc *relocs, uint32_t num_relocs);
void  neon_jit_free(void *entry, uint32_t code_words);

/* 4-wide GPU-tolerance transcendental helpers (neon_math.c).  The JIT calls
 * them through the patched movz/movk+blr sequence; they are plain AAPCS64
 * functions taking/returning a float32x4 in v0.  Declared here as void* so
 * this header stays includable from TUs without <arm_neon.h>. */
void *neon_helper_addr(uint32_t helper);

#ifdef __cplusplus
}
#endif

#endif /* NEON_ABI_H */