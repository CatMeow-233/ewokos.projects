/*
 * shaderjit_pglc.c - frontend driver + pglc_stage packing for the CPU shader JIT.
 *
 * Mirrors v3d_pglc.cpp / adreno_pglc.cpp's backend-driver-frontend pattern,
 * but the product is aarch64 machine code executed IN-PROCESS: pglc_stage.code
 * holds the instruction words (helper-call relocations already patched, since
 * the sjit_math helpers live in the same address space), pglc_stage.backend a
 * sjit_stage_meta.  No daemon, no wire blob, no serialize.
 *
 * The shared frontend (pglcompiler_frontend.h) already runs mesa's GLSL->NIR
 * link AND gl_nir_opts (vars->SSA, function inline, returns, the focused
 * algebraic lower, loop unroll, dce).  What is left for this backend:
 *   - compute system values -> load_* intrinsics the emitter understands,
 *   - 1-bit bools -> int32 (the emitter is a 32-bit-only machine),
 *   - a final constant-fold/dce cleanup,
 *   - NIR -> SIMD emission (neon_emit.c / x86_emit.c) and stage packing.
 *
 * Decline contract: anything the emitter cannot handle leaves that stage's
 * code_words == 0 with a reason in res->log; the caller keeps its interpreter.
 * Platform-level, application-agnostic.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shaderjit.h"
#include "shaderjit_emit.h"
#include "shaderjit_pglc.h"
#include "pglcompiler_frontend.h"

#include "compiler/nir/nir.h"

/* ---------------------------------------------------------------------------
 * NIR compiler options the frontend lowers against.  The SIMD backends have
 * native vector fdiv/fsqrt (NEON also fma), so those stay; the focused
 * frontend algebraic pass still rewrites fdiv->fmul+frcp / fsqrt->fmul+frsq
 * (GPU-tolerance contract, matching the GPU backends), which the emitters
 * handle via native vector divide.  Small loops are unrolled; bounded counted
 * loops use per-lane masks and carry phis.
 * Unbounded or unsupported control flow declines to the interpreter.
 * ------------------------------------------------------------------------- */
static struct nir_shader_compiler_options s_nir_options;

const struct nir_shader_compiler_options *
sjit_nir_options(void)
{
   static bool done = false;
   if (!done) {
      memset(&s_nir_options, 0, sizeof(s_nir_options));
      s_nir_options.has_fsub = true;
      s_nir_options.has_isub = true;
      s_nir_options.float_mul_add32 = nir_float_muladd_support_has_ffma;
      s_nir_options.lower_mul_high = true;   /* no imul_high/umul_high in emitter */
      s_nir_options.lower_fpow = true;       /* -> exp2/log2 helpers */
      s_nir_options.lower_fmod = true;
      s_nir_options.lower_ffract = true;
      s_nir_options.lower_fsat = false;      /* emitter has a native fsat path */
      s_nir_options.lower_fsign = false;     /* emitter handles fsign */
      s_nir_options.lower_fdiv = false;      /* native vdiv */
      s_nir_options.lower_fsqrt = false;     /* native fsqrt */
      s_nir_options.lower_flrp32 = false;    /* emitter handles flrp */
      s_nir_options.lower_to_scalar = false; /* keep vector ALU for the 4 lanes */
      s_nir_options.max_unroll_iterations = 32;
      done = true;
   }
   return &s_nir_options;
}

/* ---------------------------------------------------------------------------
 * Helper-call relocation patching.  The emitter leaves an architecture-specific
 * placeholder before each helper call (aarch64: 4-word movz/movk x16 sequence;
 * x86: the imm64 of a movabs r11); the sjit_math helpers are plain functions in
 * THIS process, so their absolute addresses are known at compile time and we
 * patch them straight into the code stream.  sjit_jit_load() then needs no
 * relocs (pass NULL/0).  reloc.word_offset semantics follow shaderjit_abi.h.
 * ------------------------------------------------------------------------- */
static void
patch_helper_relocs(uint32_t *code, uint32_t code_words,
                    const sjit_reloc *relocs, uint32_t num_relocs)
{
   for (uint32_t i = 0; i < num_relocs; i++) {
      uint32_t at = relocs[i].word_offset;
      if (relocs[i].helper >= SJIT_HLP_COUNT)
         continue;
      uint64_t addr = (uint64_t)(uintptr_t)sjit_helper_addr(relocs[i].helper);
#if defined(__x86_64__) || defined(__i386__)
      /* byte offset of the movabs imm64 */
      if (at + 8u > code_words * 4u)
         continue;
      memcpy((uint8_t *)code + at, &addr, 8);
#else
      /* aarch64 word index of the movz; rewrite the movz/movk sequence */
      if (at + 4u > code_words)
         continue;
      uint32_t *w = code + at;
      w[0] = 0xD2800000u | (((addr >>  0) & 0xFFFFu) << 5) | 16u;
      w[1] = 0xF2A00000u | (((addr >> 16) & 0xFFFFu) << 5) | 16u;
      w[2] = 0xF2C00000u | (((addr >> 32) & 0xFFFFu) << 5) | 16u;
      w[3] = 0xF2E00000u | (((addr >> 48) & 0xFFFFu) << 5) | 16u;
#endif
   }
}

/* ---------------------------------------------------------------------------
 * Backend-side lowering.  Direct pass calls (NOT the NIR_PASS macro): that
 * macro wraps every pass in a should_print_nir() path referencing printf /
 * stdout (_impure_ptr), which no EwokOS app archive defines -- the same reason
 * v3d_backend.c calls the compute sysval passes directly.  Each pass requires
 * and preserves its own metadata.
 * ------------------------------------------------------------------------- */
void
sjit_lower_for_simd(nir_shader *nir, uint32_t kind)
{
   if (kind == PGLC_STAGE_COMPUTE) {
      nir_lower_compute_system_values_options sv;
      memset(&sv, 0, sizeof(sv));
      sv.has_base_global_invocation_id = false;
      sv.has_base_workgroup_id = false;
      sv.global_id_is_32bit = true;
      /* the emitter computes x/y/z from the local index itself, so keep the
       * vector local_invocation_id rather than lowering it to the index */
      sv.lower_cs_local_id_to_index = false;
      (void)nir_lower_system_values(nir);
      (void)nir_lower_compute_system_values(nir, &sv);
   }

   /* 1-bit bools -> 0/1 int32 (the emitter's compare/bcsel/discard model) */
   (void)nir_lower_bool_to_int32(nir);

   /* cleanup after the bool rewrite */
   (void)nir_opt_algebraic(nir);
   (void)nir_opt_constant_folding(nir);
   (void)nir_opt_dce(nir);

   /* Populate loop info (induction variables + break terminators) so the
    * emitter can derive a literal trip-count bound for masked counted loops.
    * The shared FE does not run loop analysis on the CPU route; this is a
    * CPU-JIT-only requirement and does not affect the GPU back ends. */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (impl)
      nir_metadata_require(impl, nir_metadata_loop_analysis, nir_var_all, 0);
}

/* Sampler reflection: after gl_nir_lower_samplers each tex instr's
 * sampler_index IS the declared texture-unit binding (the linker assigns
 * opaque units densely).  The bridge is called with that binding, so the
 * NIR-index -> binding map is the identity over the used range. */
void
sjit_fill_samplers(nir_shader *nir, sjit_stage_meta *meta)
{
   uint32_t max_index = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *block;
   nir_foreach_block(block, impl) {
      nir_instr *instr;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->sampler_index + 1u > max_index)
            max_index = tex->sampler_index + 1u;
      }
   }
   if (max_index > SJIT_MAX_SAMPLERS)
      max_index = SJIT_MAX_SAMPLERS;
   meta->num_samplers = max_index;
   for (uint32_t i = 0; i < max_index; i++)
      meta->sampler_units[i] = i;
   nir_foreach_variable_with_modes(var, nir, nir_var_uniform) {
      if (!glsl_type_is_sampler(var->type) || !var->name ||
          var->data.binding >= SJIT_MAX_SAMPLERS) continue;
      snprintf(meta->sampler_names[var->data.binding],
               sizeof(meta->sampler_names[0]), "%s", var->name);
   }
}

/* ---------------------------------------------------------------------------
 * One stage: lower -> emit -> patch -> pack.  Returns true on success; on
 * decline/OOM returns false, appends a reason to log and leaves st zeroed.
 * Takes ownership of nothing the FE owns; st->code / st->backend are fresh
 * allocations released by sjit_program_free().
 * ------------------------------------------------------------------------- */
static bool
compile_one_stage(nir_shader *nir, uint32_t kind,
                  const struct pglc_fe_shaders *sh, struct pglc_stage *st,
                  char *log, size_t logsz)
{
   sjit_stage_meta *meta = NULL;
   sjit_emit_result er;
   memset(&er, 0, sizeof(er));
   memset(st, 0, sizeof(*st));

   sjit_lower_for_simd(nir, kind);

   meta = (sjit_stage_meta *)calloc(1, sizeof(*meta));
   if (!meta) {
      pglc_fe_log_append(log, logsz, "sjit: oom stage meta");
      return false;
   }
   meta->kind = kind;

   if (kind == PGLC_STAGE_COMPUTE) {
      meta->local_size[0] = nir->info.workgroup_size[0];
      meta->local_size[1] = nir->info.workgroup_size[1];
      meta->local_size[2] = nir->info.workgroup_size[2];
      memcpy(st->local_size, meta->local_size, sizeof(st->local_size));

      uint32_t nblk = pglc_fe_num_ssbos(sh);
      if (nblk > SJIT_MAX_SSBOS) {
         pglc_fe_log_append(log, logsz, "sjit: too many SSBO blocks");
         goto fail;
      }
      meta->num_ssbos = nblk;
      for (uint32_t i = 0; i < nblk; i++)
         meta->ssbo_bindings[i] = pglc_fe_ssbo_binding(sh, i);
   }

   sjit_fill_samplers(nir, meta);

   if (!sjit_emit_stage(nir, kind, meta, &er, log, logsz))
      goto fail;   /* emitter appended the decline reason */

   /* helper addresses are process-local: patch now, drop the reloc table */
   patch_helper_relocs(er.code, er.code_words, er.relocs, er.num_relocs);
   free(er.relocs);
   er.relocs = NULL;

   st->code = er.code;            /* transfer ownership */
   st->code_words = er.code_words;
   st->backend = meta;
   er.code = NULL;

   if (!pglc_fe_build_uniform_bindings(nir, st)) {
      pglc_fe_log_append(log, logsz, "sjit: oom uniform reflection");
      goto fail;
   }
   return true;

fail:
   free(er.code);
   free(er.relocs);
   if (st->backend == meta)
      st->backend = NULL;
   free(meta);
   pglc_fe_stage_free_common(st);   /* frees code + bindings, zeroes st */
   return false;
}

/* ---------------------------------------------------------------------------
 * GLSL profile fallback.  The CPU interpreter accepts GLSL ES 1.00 sources that
 * use ES 3.00-only constructs (uint/uvec, bitwise ops, floatBitsToUint, ...) as
 * an EwokOS extension, with no #version directive.  The shared mesa frontend
 * defaults a #version-less source to ES 1.00 and rejects those constructs.  To
 * stay transparent to such apps, when the ES 1.00 parse fails AND neither stage
 * declares a #version, retry both stages as GLSL ES 3.00: the frontend enables
 * ARB_ES3_compatibility, so ES 1.00 constructs (attribute/varying/gl_FragColor/
 * texture2D/precision) stay legal while uint/bitwise ops become available.
 * Anything that still fails declines to the interpreter.  Platform-level,
 * application-agnostic.
 * ------------------------------------------------------------------------- */
static bool
src_has_version(const char *s)
{
   return s && strstr(s, "#version") != NULL;
}

static char *
prepend_version_300es(const char *s)
{
   static const char hdr[] = "#version 300 es\n";
   size_t n = strlen(s);
   char *out = (char *)malloc(sizeof(hdr) - 1 + n + 1);
   if (!out)
      return NULL;
   memcpy(out, hdr, sizeof(hdr) - 1);
   memcpy(out + sizeof(hdr) - 1, s, n + 1);
   return out;
}

/* ---------------------------------------------------------------------------
 * Graphics route: VS + FS, each may decline independently.
 * ------------------------------------------------------------------------- */
bool
sjit_compile_glsl(const char *vert_src, const char *frag_src,
                   struct pglc_program *res)
{
   struct pglc_fe_shaders *sh = NULL;
   nir_shader *vs_nir, *fs_nir;
   bool vs_ok, fs_ok;

   if (!res)
      return false;
   memset(res, 0, sizeof(*res));
   if (!vert_src || !frag_src) {
      snprintf(res->log, sizeof(res->log),
               "sjit_compile_glsl: both VS and FS source required");
      return false;
   }

   if (!pglc_fe_compile_glsl(vert_src, frag_src, sjit_nir_options(), &sh,
                             res->log, sizeof(res->log))) {
      /* ES 1.00 parse failed on a #version-less source: retry as ES 3.00 with
       * ARB_ES3_compatibility (covers the interpreter's uint/bitwise extension
       * while keeping attribute/varying/gl_FragColor/texture2D legal). */
      if (!src_has_version(vert_src) && !src_has_version(frag_src)) {
         char *v300 = prepend_version_300es(vert_src);
         char *f300 = prepend_version_300es(frag_src);
         bool ok300 = false;
         if (v300 && f300) {
            res->log[0] = '\0';
            ok300 = pglc_fe_compile_glsl(v300, f300, sjit_nir_options(), &sh,
                                         res->log, sizeof(res->log));
         }
         free(v300);
         free(f300);
         if (!ok300)
            goto fail;
      } else {
         goto fail;
      }
   }
   vs_nir = pglc_fe_nir(sh, PGLC_STAGE_VERTEX);
   fs_nir = pglc_fe_nir(sh, PGLC_STAGE_FRAGMENT);
   if (!vs_nir || !fs_nir) {
      pglc_fe_log_append(res->log, sizeof(res->log),
                         "sjit: linked program lacks VS/FS NIR");
      goto fail;
   }

   vs_ok = compile_one_stage(vs_nir, PGLC_STAGE_VERTEX, sh,
                             &res->stage[PGLC_STAGE_VERTEX],
                             res->log, sizeof(res->log));
   fs_ok = compile_one_stage(fs_nir, PGLC_STAGE_FRAGMENT, sh,
                             &res->stage[PGLC_STAGE_FRAGMENT],
                             res->log, sizeof(res->log));

   pglc_fe_shaders_free(sh);
   res->success = vs_ok || fs_ok;
   if (!res->success)
      goto fail_nofree;
   return true;

fail:
   pglc_fe_shaders_free(sh);
fail_nofree:
   {
      char keep[sizeof(res->log)];
      memcpy(keep, res->log, sizeof(keep));
      sjit_program_free(res);
      memcpy(res->log, keep, sizeof(keep));
   }
   return false;
}

/* ---------------------------------------------------------------------------
 * Compute route
 * ------------------------------------------------------------------------- */
static bool
compile_compute_source(const char *cs_src, struct pglc_program *res)
{
   struct pglc_fe_shaders *sh = NULL;
   nir_shader *cs_nir;
   bool ok;

   if (!res)
      return false;
   memset(res, 0, sizeof(*res));
   if (!cs_src) {
      snprintf(res->log, sizeof(res->log),
               "sjit_compile_compute: compute source required");
      return false;
   }

   if (!pglc_fe_compile_compute(cs_src, sjit_nir_options(), &sh,
                                res->log, sizeof(res->log)))
      goto fail;
   cs_nir = pglc_fe_nir(sh, PGLC_STAGE_COMPUTE);
   if (!cs_nir) {
      pglc_fe_log_append(res->log, sizeof(res->log),
                         "sjit: linked program lacks CS NIR");
      goto fail;
   }

   ok = compile_one_stage(cs_nir, PGLC_STAGE_COMPUTE, sh,
                          &res->stage[PGLC_STAGE_COMPUTE],
                          res->log, sizeof(res->log));
   pglc_fe_shaders_free(sh);
   res->success = ok;
   if (!ok)
      goto fail_nofree;
   return true;

fail:
   pglc_fe_shaders_free(sh);
fail_nofree:
   {
      char keep[sizeof(res->log)];
      memcpy(keep, res->log, sizeof(keep));
      sjit_program_free(res);
      memcpy(res->log, keep, sizeof(keep));
   }
   return false;
}

static unsigned fullscreen_local_x = 4, fullscreen_local_y = 1;

bool
sjit_compile_compute(const char *frag_src, struct pglc_program *res)
{
   char *cs_src;
   const char *body = frag_src;
   bool ok;
   /* Engine-owned extent and clip-space depth, never application uniforms.
    * The caller proves fullscreen coverage and excludes varying/depth/discard
    * inputs before requesting this transformation. */
   static const char header[] =
      "#version 310 es\nprecision highp float;\nprecision highp int;\n"
      "layout(local_size_x=%u,local_size_y=%u) in;\n"
      "layout(std430,binding=0) buffer SjitPixels { uint sjit_px[]; };\n"
      "uniform ivec2 sjit_extent;\nuniform vec2 sjit_zw;\n"
      "vec4 sjit_coord;\nvec4 sjit_color=vec4(0,0,0,1);\n"
      "#define gl_FragCoord sjit_coord\n#define gl_FragColor sjit_color\n"
      "#define texture2D texture\n#define main sjit_fragment_main\n#line 1\n";
   static const char tail[] =
      "\n#undef main\nvoid main(){\n"
      "uvec2 p=gl_GlobalInvocationID.xy;\n"
      "if(p.x>=uint(sjit_extent.x)||p.y>=uint(sjit_extent.y)) return;\n"
      "sjit_coord=vec4(float(p.x)+0.5,float(sjit_extent.y)-float(p.y)-0.5,sjit_zw);\n"
      "sjit_fragment_main();\n"
      "uvec4 c=uvec4(clamp(sjit_color,0.0,1.0)*255.0+0.5);\n"
      "sjit_px[p.y*uint(sjit_extent.x)+p.x]=(c.a<<24u)|(c.r<<16u)|(c.g<<8u)|c.b;\n}\n";

   if (!frag_src || strstr(frag_src, "sjit_")) {
      if (res) {
         memset(res, 0, sizeof(*res));
         snprintf(res->log, sizeof(res->log),
                  "sjit_compile_compute: missing source or reserved identifier");
      }
      return false;
   }
   while (*body == ' ' || *body == '\t' || *body == '\r' || *body == '\n') body++;
   if (!strncmp(body, "#version", 8)) {
      const char *nl = strchr(body, '\n');
      body = nl ? nl + 1 : body + strlen(body);
   }
   size_t size = sizeof(header) + strlen(body) + sizeof(tail) + 32;
   cs_src = malloc(size);
   if (cs_src) {
      int used = snprintf(cs_src, size, header, fullscreen_local_x, fullscreen_local_y);
      snprintf(cs_src + used, size - used, "%s%s", body, tail);
   }
   if (!cs_src) {
      if (res) {
         memset(res, 0, sizeof(*res));
         snprintf(res->log, sizeof(res->log),
                  "sjit_compile_compute: oom building compute source");
      }
      return false;
   }
   ok = compile_compute_source(cs_src, res);
   free(cs_src);
   return ok;
}

bool
sjit_compile_compute_raw(const char *cs_src, struct pglc_program *res)
{
   return compile_compute_source(cs_src, res);
}

void
sjit_compile_set_cs_local_size(unsigned x, unsigned y)
{
   if (x && y && x <= 256 && y <= 256 / x) {
      fullscreen_local_x = x;
      fullscreen_local_y = y;
   }
}

/* ---------------------------------------------------------------------------
 * Release
 * ------------------------------------------------------------------------- */
void
sjit_program_free(struct pglc_program *res)
{
   if (!res)
      return;
   for (int i = 0; i < PGLC_STAGE_COUNT; i++) {
      struct pglc_stage *st = &res->stage[i];
      free(st->backend);          /* sjit_stage_meta (NULL-safe) */
      st->backend = NULL;
      pglc_fe_stage_free_common(st);   /* code + uniform_bindings, then zero */
   }
   res->success = false;
}