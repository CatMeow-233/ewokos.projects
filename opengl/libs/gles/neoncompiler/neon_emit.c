/*
 * neon_emit.c - NIR -> aarch64 NEON machine-code emitter (see shaderjit_emit.h).
 *
 * Stack-slot codegen: every SSA component is a 16-byte plane (4 lanes) in the
 * kernel frame; ops load planes into q-regs, compute, store back.  Planes are
 * reused by compile-time use-count liveness.  Masked acyclic CFG: blocks emit
 * in RPO with per-lane masks, bsl selects branch results, a global alive mask
 * tracks discard.  Anything outside the supported subset declines cleanly.
 */
#include "shaderjit_emit.h"
#include "neon_asm.h"

#include "compiler/nir/nir.h"
#include "compiler/glsl_types.h"
#include "compiler/shader_enums.h"
#include "util/hash_table.h"
#include "util/list.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ---- frame layout (byte offsets from x27 = frame base) ------------------- */
#define OFF_ARG0    0     /* x0 */
#define OFF_ARG1    8     /* x1 */
#define OFF_ARG2    16    /* x2 */
#define OFF_ARG3    24    /* x3 */
#define OFF_ARG4    32    /* w4 (FS/CS lane_mask) */
#define OFF_ARG5    40    /* x5 (FS alive_out) */
#define OFF_ALIVE   48    /* 0/1 int32 alive vector */
#define OFF_SCRATCH 64    /* texture bridge rgba return */
#define OFF_TMP     80    /* scratch / dead-def sink */
#define OFF_TMP2    96
#define OFF_MASKS   112   /* block masks, then edge masks, then SSA planes */

#define DEAD_PLANE  UINT32_MAX
#define MAX_FRAME   (2u * 1024u * 1024u)

/* vector working regs: v0 result, v1..v3 operands, v4 mask, v5..v7 temp.
 * scalar temps: w9..w14, x15 (large offset), x16 (call target). x27 frame. */

typedef struct {
   nir_block *b;
   uint32_t   rpo;          /* position in emission order */
} blk_ref;

/* A carry phi lives in a stable plane: initialised from the preheader source
 * before the loop and updated from the latch source each iteration (masked by
 * the still-active lanes, so a broken lane freezes its carried value). */
typedef struct {
   nir_def *phi;
   nir_def *init;       /* preheader source */
   nir_def *next;       /* latch source */
} neon_carry;

/* Masked counted loop: a hardware counter wraps the (acyclic) loop body.  A
 * per-lane active mask (la) tracks which lanes still iterate; break clears a
 * lane via the latch mask, and the exit block runs the lanes that entered
 * (la0) and survived discard.  Non-phi values computed in the body that are
 * read after the loop (live-out) are frozen at the break block and restored at
 * loop exit, so later masked iterations cannot clobber a broken lane's result. */
typedef struct {
   nir_loop  *loop;
   nir_block *header;       /* first body block (carry phis) */
   nir_block *latch;        /* last body block (back-edge source) */
   nir_block *preheader;    /* forward predecessor of header */
   nir_block *exit;         /* block after the loop (break target) */
   uint32_t   bound;        /* literal upper bound on iterations */
   uint32_t   la0_off;      /* initial active mask plane (byte offset) */
   uint32_t   la_off;       /* current active mask plane */
   uint32_t   cnt_off;      /* hardware counter word */
   uint32_t   top_pos;      /* code word offset of loop top */
   uint32_t   exit_fix;     /* active-check branch fixup -> restore */
   neon_carry *carry;
   uint32_t   ncarry, capcarry;
   uint32_t   carry_comps;  /* total carry components (snapshot sizing) */
   nir_def  **liveout;      /* non-phi defs read after the loop */
   uint32_t  *lo_foff;      /* per-liveout freeze plane byte offset */
   uint32_t   nliveout, capliveout;
} neon_loop;

typedef struct {
   nir_shader *nir;
   nir_function_impl *impl;
   uint32_t kind;
   sjit_stage_meta *meta;
   neon_code code;
   sjit_reloc *relocs;
   uint32_t nrelocs, caprelocs;
   char *log; size_t logsz;
   int failed;

   uint32_t nblocks;
   blk_ref *rpo;            /* emission order (reachable blocks) */
   uint32_t nrpo;
   uint32_t *block_mask_off;   /* [block index] */
   uint32_t *edge_mask_off;    /* [block index*2 + k] */
   uint32_t  ssa_start;
   nir_def **branch_cond_def;  /* [block index] -> if condition (or NULL) */
   uint32_t *block_rpo;        /* [block index] -> emission position */

   uint32_t ssa_alloc;
   uint32_t *slot_base;     /* [def index] -> base plane (or DEAD_PLANE) */
   uint8_t  *slot_nc;
   int32_t  *use_count;

   /* plane allocator */
   uint32_t next_plane;
   uint32_t free_head[5];   /* free_head[len] -> base plane or DEAD_PLANE */
   uint32_t *plane_next;    /* [plane] -> next free plane in its run list */
   uint32_t plane_cap;

   uint32_t frame_bytes;

   /* I/O: location -> slot, built from variables */
   uint32_t num_inputs, num_outputs;

   /* loops */
   int        has_loop;
   neon_loop *loops;
   uint32_t   nloops, caploops;
   int32_t   *block_loop;      /* [block index] -> loop idx if header, else -1 */
   int32_t   *block_loop_exit; /* [block index] -> loop idx if loop exit, else -1 */
   int32_t   *block_break;     /* [block index] -> loop idx if break block, else -1 */
   int32_t   *block_in_loop;   /* [block index] -> loop idx if inside body, else -1 */
   uint8_t   *block_latch;     /* [block index] -> 1 if a loop latch */
   uint32_t  *break_acc_off;   /* [block index] -> accumulated break-mask plane
                                * (per-lane "ever broke via this block"), or
                                * DEAD_PLANE if not a break block */
   uint32_t   snap_off;        /* carry-phi latch snapshot region (shared) */
   uint32_t   snap_comps;      /* max carry components over all loops */
} emit_ctx;

static void
efail(emit_ctx *c, const char *msg)
{
   if (!c->failed) {
      c->failed = 1;
      if (c->log && c->logsz)
         snprintf(c->log, c->logsz, "neon: %s", msg);
   }
}

static void
add_reloc(emit_ctx *c, uint32_t word_offset, uint32_t helper)
{
   if (c->nrelocs == c->caprelocs) {
      uint32_t nc = c->caprelocs ? c->caprelocs * 2 : 64;
      sjit_reloc *nr = realloc(c->relocs, (size_t)nc * sizeof(*nr));
      if (!nr) { efail(c, "oom relocs"); return; }
      c->relocs = nr; c->caprelocs = nc;
   }
   c->relocs[c->nrelocs].word_offset = word_offset;
   c->relocs[c->nrelocs].helper = helper;
   c->nrelocs++;
}

/* ---- plane load / store -------------------------------------------------- */
static void
load_plane_base(emit_ctx *c, int v, int base, uint32_t off)
{
   if (off <= 65520) {
      nc_ldr_q(&c->code, v, base, off);
   } else {
      nc_mov_imm32(&c->code, 15, off);
      nc_ldr_q_reg(&c->code, v, base, 15);
   }
}
static void
store_plane_base(emit_ctx *c, int v, int base, uint32_t off)
{
   if (off <= 65520) {
      nc_str_q(&c->code, v, base, off);
   } else {
      nc_mov_imm32(&c->code, 15, off);
      nc_str_q_reg(&c->code, v, base, 15);
   }
}
/* word (32-bit) frame access: unsigned imm12 scaled by 4 reaches only 16380
 * bytes, so large offsets (e.g. loop counter past the SSA planes) materialise
 * the byte offset in x15 and use register addressing. */
static void
load_word_base(emit_ctx *c, int rt, int base, uint32_t off)
{
   if (off <= 16380) {
      nc_ldr_w(&c->code, rt, base, off);
   } else {
      nc_mov_imm32(&c->code, 15, off);
      nc_ldr_w_byte(&c->code, rt, base, 15);
   }
}
static void
store_word_base(emit_ctx *c, int rt, int base, uint32_t off)
{
   if (off <= 16380) {
      nc_str_w(&c->code, rt, base, off);
   } else {
      nc_mov_imm32(&c->code, 15, off);
      nc_str_w_byte(&c->code, rt, base, 15);
   }
}
static void
load_plane(emit_ctx *c, int v, uint32_t plane)
{
   load_plane_base(c, v, 27, c->ssa_start + plane * 16);
}
static void
store_plane(emit_ctx *c, int v, uint32_t plane)
{
   if (plane == DEAD_PLANE)
      nc_str_q(&c->code, v, 27, OFF_TMP);
   else
      store_plane_base(c, v, 27, c->ssa_start + plane * 16);
}
/* byte offset of component comp of a def's plane run */
static uint32_t
def_plane(emit_ctx *c, nir_def *def, unsigned comp)
{
   return c->slot_base[def->index] + comp;
}

/* Resolve a nir_src to a compile-time constant uint, walking through mov and
 * vecN component extraction.  The FE may wrap the ssbo block index in a
 * vec2/mov chain (block index = const component of a partly-dynamic vec), which
 * nir_src_is_const does not see through.  Returns false if not static. */
static bool
src_const_uint(nir_src src, unsigned comp, uint32_t *out)
{
   if (nir_src_is_const(src)) {
      *out = (uint32_t)nir_src_comp_as_uint(src, comp);
      return true;
   }
   nir_instr *instr = nir_def_instr(src.ssa);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_mov)
      return src_const_uint(alu->src[0].src, alu->src[0].swizzle[comp], out);
   if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4)
      return src_const_uint(alu->src[comp].src, alu->src[comp].swizzle[0], out);
   return false;
}

static void
mov_u32_vec(emit_ctx *c, int v, uint32_t u)
{
   nc_mov_imm32(&c->code, 9, u);
   nc_dup_w(&c->code, v, 9);
}
static void
mov_f32_vec(emit_ctx *c, int v, float f)
{
   uint32_t u; memcpy(&u, &f, 4);
   mov_u32_vec(c, v, u);
}

/* helper call: 4-word movz/movk x16 placeholder + blr x16 (loader patches) */
static void
emit_helper(emit_ctx *c, uint32_t helper)
{
   uint32_t at = c->code.n;
   nc_movz_x(&c->code, 16, 0, 0);
   nc_movk_x(&c->code, 16, 0, 1);
   nc_movk_x(&c->code, 16, 0, 2);
   nc_movk_x(&c->code, 16, 0, 3);
   nc_blr(&c->code, 16);
   add_reloc(c, at, helper);
}

/* ---- plane allocator (compile-time) -------------------------------------- */
static uint32_t
alloc_run(emit_ctx *c, uint32_t len)
{
   uint32_t base = c->free_head[len];
   if (base != DEAD_PLANE) {
      c->free_head[len] = c->plane_next[base];
      return base;
   }
   base = c->next_plane;
   c->next_plane += len;
   if (c->next_plane > c->plane_cap) {
      uint32_t nc = c->plane_cap ? c->plane_cap * 2 : 256;
      while (nc < c->next_plane) nc *= 2;
      uint32_t *nn = realloc(c->plane_next, (size_t)nc * sizeof(*nn));
      if (!nn) { efail(c, "oom planes"); return base; }
      c->plane_next = nn; c->plane_cap = nc;
   }
   return base;
}
static void
free_run(emit_ctx *c, uint32_t base, uint32_t len)
{
   c->plane_next[base] = c->free_head[len];
   c->free_head[len] = base;
}
static void
alloc_def(emit_ctx *c, nir_def *def)
{
   uint32_t nc = def->num_components;
   if (nc < 1) nc = 1;
   if (nc > 4) { efail(c, "def >4 components"); nc = 4; }
   c->slot_nc[def->index] = (uint8_t)nc;
   if (c->use_count[def->index] <= 0) {
      c->slot_base[def->index] = DEAD_PLANE;
      return;
   }
   c->slot_base[def->index] = alloc_run(c, nc);
}
static void
dec_use(emit_ctx *c, nir_def *def)
{
   uint32_t idx = def->index;
   if (c->slot_base[idx] == DEAD_PLANE)
      return;
   /* With loops, carry phis and live-out values must keep stable planes across
    * iterations, so plane reuse is disabled (frame grows to total SSA size). */
   if (--c->use_count[idx] <= 0 && !c->has_loop)
      free_run(c, c->slot_base[idx], c->slot_nc[idx]);
}

/* ---- I/O reflection ------------------------------------------------------ */
static int
io_slot_for_location(emit_ctx *c, uint32_t location, int is_output)
{
   sjit_io_map *m = is_output ? c->meta->outputs : c->meta->inputs;
   uint32_t n = is_output ? c->meta->num_outputs : c->meta->num_inputs;
   for (uint32_t i = 0; i < n; i++)
      if (m[i].location == location)
         return (int)m[i].slot;
   return -1;
}

static void
build_io_map(emit_ctx *c)
{
   nir_shader *nir = c->nir;
   uint32_t in_slot = 0, out_slot = 0;
   nir_variable *var;
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      const struct glsl_type *t = var->type;
      if (glsl_type_is_array(t) || glsl_type_is_matrix(t)) {
         efail(c, "array/matrix I/O unsupported");
         return;
      }
      unsigned ncomp = glsl_get_vector_elements(t);
      if (ncomp < 1 || ncomp > 4) {
         efail(c, "I/O component count");
         return;
      }
      int is_out = (var->data.mode == nir_var_shader_out);
      sjit_io_map *m;
      uint32_t slot;
      if (is_out) {
         if (out_slot >= SJIT_MAX_IO) { efail(c, "too many outputs"); return; }
         m = &c->meta->outputs[out_slot];
         slot = out_slot++;
      } else {
         if (in_slot >= SJIT_MAX_IO) { efail(c, "too many inputs"); return; }
         m = &c->meta->inputs[in_slot];
         slot = in_slot++;
      }
      m->location = (uint32_t)var->data.location;
      m->slot = slot;
      m->num_components = ncomp;
      m->flat = (var->data.interpolation == INTERP_MODE_FLAT) ? 1 : 0;
      if (var->name) {
         strncpy(m->name, var->name, sizeof(m->name) - 1);
         m->name[sizeof(m->name) - 1] = '\0';
      }
      if (c->kind == PGLC_STAGE_FRAGMENT && is_out &&
          var->data.location == FRAG_RESULT_DEPTH)
         c->meta->writes_depth = 1;
   }
   c->meta->num_inputs = in_slot;
   c->meta->num_outputs = out_slot;
   c->num_inputs = in_slot;
   c->num_outputs = out_slot;
}
/* ---- CFG analysis -------------------------------------------------------- */
static nir_op
fold_cmp_op(nir_op op)
{
   switch (op) {
   case nir_op_ilt32: return nir_op_ilt;
   case nir_op_ige32: return nir_op_ige;
   case nir_op_ieq32: return nir_op_ieq;
   case nir_op_ine32: return nir_op_ine;
   case nir_op_ult32: return nir_op_ult;
   case nir_op_uge32: return nir_op_uge;
   default: return op;
   }
}

static nir_loop_induction_variable *
induction_var(nir_loop *l, nir_def *d)
{
   if (!l->info || !l->info->induction_vars)
      return NULL;
   struct hash_entry *e = _mesa_hash_table_search(l->info->induction_vars, d);
   return e ? (nir_loop_induction_variable *)e->data : NULL;
}

static bool
identity_swizzle(nir_alu_instr *alu, unsigned s)
{
   for (unsigned i = 0; i < alu->def.num_components; i++)
      if (alu->src[s].swizzle[i] != i)
         return false;
   return true;
}

/* Walk a break-gating condition expression for an integer compare of a basic
 * induction variable against a literal limit; return a generous upper bound on
 * the iterations until that compare forces exit.  Only gating conditions are
 * scanned (the loop terminator list), so a non-gating shading compare can never
 * shrink the bound.  The hardware loop also evaluates the real exit condition
 * each iteration and stops early once every lane has broken, so an over-estimate
 * is safe; an under-estimate would mis-render, hence the +2 margin. */
static uint32_t
cond_bound(nir_loop *l, nir_def *cond, int depth)
{
   if (depth > 48 || !cond)
      return 0;
   nir_instr *instr = nir_def_instr(cond);
   if (instr->type != nir_instr_type_alu)
      return 0;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_op op = fold_cmp_op(alu->op);
   if (op == nir_op_ilt || op == nir_op_ige || op == nir_op_ult ||
       op == nir_op_uge || op == nir_op_ieq || op == nir_op_ine) {
      uint32_t best = 0;
      for (int orient = 0; orient < 2; orient++) {
         nir_alu_src *ind = &alu->src[orient];
         nir_alu_src *lim = &alu->src[1 - orient];
         nir_loop_induction_variable *iv = induction_var(l, ind->src.ssa);
         if (!iv || ind->src.ssa->num_components != 1)
            continue;
         if (!identity_swizzle(alu, orient))
            continue;
         if (!nir_src_is_const(lim->src) ||
             !nir_src_is_const(*iv->init_src) ||
             !nir_src_is_const(iv->update_src->src))
            continue;
         int32_t c0 = (int32_t)nir_src_comp_as_int(*iv->init_src, 0);
         int32_t step = (int32_t)nir_src_comp_as_int(iv->update_src->src, 0);
         int32_t k = (int32_t)nir_src_comp_as_int(lim->src, 0);
         if (step <= 0 || k <= c0)
            continue;
         uint32_t cand = (uint32_t)((k - c0) / step) + 2;
         if (cand > best)
            best = cand;
      }
      return best;
   }
   /* logical op (ior/and/inot/...) or mov: recurse into operands */
   uint32_t best = 0;
   unsigned n = nir_op_infos[alu->op].num_inputs;
   for (unsigned s = 0; s < n; s++) {
      uint32_t b = cond_bound(l, alu->src[s].src.ssa, depth + 1);
      if (b > best)
         best = b;
   }
   return best;
}

static uint32_t
loop_bound(nir_loop *l)
{
   if (!l->info || l->info->complex_loop)
      return 0;
   if (l->info->max_trip_count)
      return l->info->max_trip_count + 1;
   uint32_t best = 0;
   nir_loop_terminator *t;
   list_for_each_entry(nir_loop_terminator, t,
                       &l->info->loop_terminator_list, loop_terminator_link) {
      if (!t->nif)
         continue;
      uint32_t b = cond_bound(l, t->nif->condition.ssa, 0);
      if (b > best)
         best = b;
   }
   return best;
}

#ifdef SJIT_EMIT_PROBE
/* scratch-harness introspection: the literal bound the emitter would pick */
uint32_t neonc_probe_loop_bound(nir_loop *l) { return loop_bound(l); }
#endif

#ifdef SJIT_EMIT_TRACE
/* diagnostic: extra defs to trace at each latch (tag = 4096 + ssa*4 + comp) */
nir_def *neonc_trace_defs[32];
unsigned neonc_trace_ndefs;
/* when set, also trace the registered defs at this block's entry (iter = 0) */
nir_block *neonc_trace_block;
/* when set, trace the conditional edge split only at this block */
nir_block *neonc_trace_edge_block;
#endif

static void
record_loop(emit_ctx *c, nir_loop *l)
{
   if (nir_loop_has_continue_construct(l)) { efail(c, "loop continue construct"); return; }
   nir_block *header = nir_loop_first_block(l);
   nir_block *latch = nir_loop_last_block(l);
   if (header == latch) { efail(c, "single-block loop"); return; }
   if (latch->successors[0] != header || latch->successors[1]) {
      efail(c, "loop latch not unconditional back edge"); return;
   }
   if (util_dynarray_num_elements(&header->predecessors, nir_block *) != 2) {
      efail(c, "loop header pred count"); return;
   }
   nir_block *preheader = NULL;
   util_dynarray_foreach(&header->predecessors, nir_block *, p) {
      if (*p != latch) preheader = *p;
   }
   if (!preheader || preheader == latch) { efail(c, "loop preheader"); return; }
   nir_cf_node *nx = nir_cf_node_next(&l->cf_node);
   if (!nx || nx->type != nir_cf_node_block) { efail(c, "loop exit missing"); return; }
   nir_block *exit = nir_cf_node_as_block(nx);
   uint32_t bound = loop_bound(l);
   if (!bound) { efail(c, "loop has no literal bound"); return; }

   if (c->nloops == c->caploops) {
      uint32_t nc = c->caploops ? c->caploops * 2 : 4;
      neon_loop *nl = realloc(c->loops, (size_t)nc * sizeof(*nl));
      if (!nl) { efail(c, "oom loops"); return; }
      c->loops = nl; c->caploops = nc;
   }
   uint32_t li = c->nloops++;
   neon_loop *L = &c->loops[li];
   memset(L, 0, sizeof(*L));
   L->loop = l; L->header = header; L->latch = latch;
   L->preheader = preheader; L->exit = exit; L->bound = bound;

   /* carry phis: header phis sourced from preheader (init) and latch (next) */
   nir_instr *hi;
   nir_foreach_instr(hi, header) {
      if (hi->type != nir_instr_type_phi) break;
      nir_phi_instr *phi = nir_instr_as_phi(hi);
      nir_def *init = NULL, *next = NULL;
      nir_phi_src *ps;
      nir_foreach_phi_src(ps, phi) {
         if (ps->pred == preheader) init = ps->src.ssa;
         else if (ps->pred == latch) next = ps->src.ssa;
      }
      if (!init || !next) { efail(c, "loop carry phi sources"); return; }
      if (L->ncarry == L->capcarry) {
         uint32_t nc = L->capcarry ? L->capcarry * 2 : 8;
         neon_carry *nc2 = realloc(L->carry, (size_t)nc * sizeof(*nc2));
         if (!nc2) { efail(c, "oom carry"); return; }
         L->carry = nc2; L->capcarry = nc;
      }
      L->carry[L->ncarry].phi = &phi->def;
      L->carry[L->ncarry].init = init;
      L->carry[L->ncarry].next = next;
      L->ncarry++;
      L->carry_comps += phi->def.num_components;
   }

   c->block_loop[header->index] = (int32_t)li;
   c->block_latch[latch->index] = 1;
   c->block_loop_exit[exit->index] = (int32_t)li;
   c->has_loop = 1;
}

static void
walk_cf(emit_ctx *c, struct exec_list *list, int in_loop)
{
   nir_cf_node *node;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (c->failed) return;
      if (node->type == nir_cf_node_loop) {
         if (in_loop) { efail(c, "nested loop"); return; }
         record_loop(c, nir_cf_node_as_loop(node));
         if (c->failed) return;
         walk_cf(c, &nir_cf_node_as_loop(node)->body, 1);
         continue;
      }
      if (node->type == nir_cf_node_if) {
         nir_if *ifs = nir_cf_node_as_if(node);
         nir_cf_node *prev = nir_cf_node_prev(node);
         if (!prev || prev->type != nir_cf_node_block) {
            efail(c, "if not preceded by block");
            return;
         }
         nir_block *bb = nir_cf_node_as_block(prev);
         c->branch_cond_def[bb->index] = ifs->condition.ssa;
         walk_cf(c, &ifs->then_list, in_loop);
         walk_cf(c, &ifs->else_list, in_loop);
      }
   }
}

static void
count_instr_uses(emit_ctx *c, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned n = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < n; i++)
         c->use_count[alu->src[i].src.ssa->index]++;
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      unsigned n = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      for (unsigned i = 0; i < n; i++)
         c->use_count[intr->src[i].ssa->index]++;
      break;
   }
   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      for (unsigned i = 0; i < tex->num_srcs; i++)
         c->use_count[tex->src[i].src.ssa->index]++;
      break;
   }
   case nir_instr_type_phi: {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_phi_src *ps;
      nir_foreach_phi_src(ps, phi)
         c->use_count[ps->src.ssa->index]++;
      break;
   }
   default:
      break;
   }
}

/* validate instruction shape; detailed opcode support checked at emission */
static void
validate_instr(emit_ctx *c, nir_instr *instr)
{
   if (instr->type == nir_instr_type_deref ||
       instr->type == nir_instr_type_call) {
      efail(c, "deref/call survived lowering");
      return;
   }
   if (instr->type == nir_instr_type_jump) {
      nir_jump_instr *j = nir_instr_as_jump(instr);
      if (j->type == nir_jump_continue) {
         efail(c, "continue survived lowering");
         return;
      }
      if (j->type == nir_jump_break) {
         /* handled by the masked counted-loop machinery (record_loop) */
      }
      if (j->type == nir_jump_goto || j->type == nir_jump_goto_if) {
         /* unstructured edges: goto_if links successors[0]=else, which the
          * masked emitter's then/else convention can't represent */
         efail(c, "unstructured jump");
         return;
      }
   }
   nir_def *def = nir_instr_def(instr);
   if (def && def->bit_size != 32 && def->num_components > 0) {
      /* undef may carry bit_size 0; load_const must be 32 */
      if (instr->type != nir_instr_type_undef) {
         efail(c, "non-32-bit value");
         return;
      }
   }
}

static void
record_liveout(emit_ctx *c, uint32_t li, nir_def *d)
{
   neon_loop *L = &c->loops[li];
   if (!d || c->block_in_loop[nir_def_instr(d)->block->index] != (int32_t)li)
      return;
   for (uint32_t ci = 0; ci < L->ncarry; ci++)
      if (L->carry[ci].phi == d) return;
   for (uint32_t k = 0; k < L->nliveout; k++)
      if (L->liveout[k] == d) return;
   if (L->nliveout == L->capliveout) {
      uint32_t nc = L->capliveout ? L->capliveout * 2 : 8;
      nir_def **nd = realloc(L->liveout, (size_t)nc * sizeof(*nd));
      if (!nd) { efail(c, "oom liveout"); return; }
      L->liveout = nd;
      uint32_t *nf = realloc(L->lo_foff, (size_t)nc * sizeof(*nf));
      if (!nf) { efail(c, "oom liveout"); return; }
      L->lo_foff = nf;
      L->capliveout = nc;
   }
   L->liveout[L->nliveout++] = d;
}

static bool
analyze(emit_ctx *c)
{
   nir_function_impl *impl = c->impl;
   nir_index_blocks(impl);
   c->nblocks = impl->num_blocks;
   c->ssa_alloc = impl->ssa_alloc;

   c->block_mask_off = calloc(c->nblocks, sizeof(uint32_t));
   c->edge_mask_off = calloc((size_t)c->nblocks * 2, sizeof(uint32_t));
   c->branch_cond_def = calloc(c->nblocks, sizeof(nir_def *));
   c->block_rpo = calloc(c->nblocks, sizeof(uint32_t));
   c->rpo = calloc(c->nblocks, sizeof(blk_ref));
   c->slot_base = malloc((size_t)c->ssa_alloc * sizeof(uint32_t));
   c->slot_nc = calloc(c->ssa_alloc, 1);
   c->use_count = calloc(c->ssa_alloc, sizeof(int32_t));
   c->block_loop = malloc((size_t)c->nblocks * sizeof(int32_t));
   c->block_loop_exit = malloc((size_t)c->nblocks * sizeof(int32_t));
   c->block_break = malloc((size_t)c->nblocks * sizeof(int32_t));
   c->block_in_loop = malloc((size_t)c->nblocks * sizeof(int32_t));
   c->block_latch = calloc(c->nblocks, 1);
   c->break_acc_off = malloc((size_t)c->nblocks * sizeof(uint32_t));
   if (!c->block_mask_off || !c->edge_mask_off || !c->branch_cond_def ||
       !c->block_rpo || !c->rpo || !c->slot_base || !c->slot_nc || !c->use_count ||
       !c->block_loop || !c->block_loop_exit || !c->block_break ||
       !c->block_in_loop || !c->block_latch || !c->break_acc_off) {
      efail(c, "oom analysis");
      return false;
   }
   for (uint32_t i = 0; i < c->nblocks; i++) {
      c->block_loop[i] = -1;
      c->block_loop_exit[i] = -1;
      c->block_break[i] = -1;
      c->block_in_loop[i] = -1;
      c->break_acc_off[i] = DEAD_PLANE;
   }
   for (uint32_t i = 0; i < c->ssa_alloc; i++)
      c->slot_base[i] = DEAD_PLANE;
   for (int l = 0; l < 5; l++)
      c->free_head[l] = DEAD_PLANE;

   walk_cf(c, &impl->body, 0);
   if (c->failed) return false;

   /* emission order = structured CF tree order (topological for acyclic CF) */
   nir_block *b;
   uint32_t pos = 0;
   nir_foreach_block(b, impl) {
      c->block_rpo[b->index] = pos;
      c->rpo[pos].b = b;
      c->rpo[pos].rpo = pos;
      pos++;
   }
   c->nrpo = pos;

   /* mark loop body blocks (contiguous header..latch in structured order) and
    * find break blocks; verify each break targets the loop exit */
   for (uint32_t li = 0; li < c->nloops; li++) {
      neon_loop *L = &c->loops[li];
      uint32_t h = c->block_rpo[L->header->index];
      uint32_t l = c->block_rpo[L->latch->index];
      for (uint32_t i = h; i <= l; i++) {
         nir_block *bb = c->rpo[i].b;
         c->block_in_loop[bb->index] = (int32_t)li;
         nir_instr *last = nir_block_last_instr(bb);
         if (last && last->type == nir_instr_type_jump &&
             nir_instr_as_jump(last)->type == nir_jump_break) {
            if (bb->successors[0] != L->exit) {
               efail(c, "loop break target mismatch");
               return false;
            }
            c->block_break[bb->index] = (int32_t)li;
         }
      }
   }

   /* verify topological: every predecessor emitted earlier, except the loop
    * latch->header back edge which the hardware counter implements */
   for (uint32_t i = 0; i < c->nrpo; i++) {
      nir_block *bb = c->rpo[i].b;
      int li = c->block_loop[bb->index];
      util_dynarray_foreach(&bb->predecessors, nir_block *, pred) {
         if (li >= 0 && c->loops[li].latch == *pred)
            continue;   /* loop back edge */
         if (c->block_rpo[(*pred)->index] >= i) {
            efail(c, "CFG not topological (back edge)");
            return false;
         }
      }
   }

   /* live-out defs: non-phi values defined inside a loop but read outside it.
    * These are frozen at break and restored at loop exit. */
   for (uint32_t li = 0; li < c->nloops && !c->failed; li++) {
      neon_loop *L = &c->loops[li];
      nir_block *ub;
      nir_foreach_block(ub, impl) {
         if (c->block_in_loop[ub->index] == (int32_t)li)
            continue;   /* use inside this loop: not live-out */
         /* Structured if conditions are CF-node uses, not instruction sources. */
         record_liveout(c, li, c->branch_cond_def[ub->index]);
         nir_instr *instr;
         nir_foreach_instr(instr, ub) {
            /* gather src defs of this instruction */
            nir_def *srcs[8]; unsigned ns = 0;
            switch (instr->type) {
            case nir_instr_type_alu: {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               ns = nir_op_infos[alu->op].num_inputs;
               for (unsigned s = 0; s < ns && s < 8; s++) srcs[s] = alu->src[s].src.ssa;
               break;
            }
            case nir_instr_type_intrinsic: {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               ns = nir_intrinsic_infos[intr->intrinsic].num_srcs;
               for (unsigned s = 0; s < ns && s < 8; s++) srcs[s] = intr->src[s].ssa;
               break;
            }
            case nir_instr_type_tex: {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               ns = tex->num_srcs;
               for (unsigned s = 0; s < ns && s < 8; s++) srcs[s] = tex->src[s].src.ssa;
               break;
            }
            case nir_instr_type_phi: {
               nir_phi_instr *phi = nir_instr_as_phi(instr);
               nir_phi_src *ps;
               nir_foreach_phi_src(ps, phi) {
                  if (ns < 8) srcs[ns++] = ps->src.ssa;
               }
               break;
            }
            default: break;
            }
            for (unsigned s = 0; s < ns && s < 8; s++)
               record_liveout(c, li, srcs[s]);
         }
      }
   }
   if (c->failed) return false;

   /* validate + use counts */
   for (uint32_t i = 0; i < c->nrpo; i++) {
      nir_instr *instr;
      nir_foreach_instr(instr, c->rpo[i].b) {
         validate_instr(c, instr);
         if (c->failed) return false;
         count_instr_uses(c, instr);
      }
   }
   for (uint32_t i = 0; i < c->nblocks; i++)
      if (c->branch_cond_def[i])
         c->use_count[c->branch_cond_def[i]->index]++;

   /* frame offsets */
   for (uint32_t i = 0; i < c->nblocks; i++)
      c->block_mask_off[i] = OFF_MASKS + i * 16;
   uint32_t edge_base = OFF_MASKS + c->nblocks * 16;
   for (uint32_t i = 0; i < c->nblocks * 2; i++)
      c->edge_mask_off[i] = edge_base + i * 16;
   c->ssa_start = edge_base + c->nblocks * 2 * 16;

   /* slot allocation in emission order (mirrors emit pass) */
   for (uint32_t i = 0; i < c->nrpo && !c->failed; i++) {
      nir_block *bb = c->rpo[i].b;
      nir_instr *instr;
      nir_foreach_instr(instr, bb) {
         if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            alloc_def(c, &phi->def);
            nir_phi_src *ps;
            nir_foreach_phi_src(ps, phi)
               dec_use(c, ps->src.ssa);
         } else {
            /* decrement src uses first so dest may reuse a dead src plane */
            switch (instr->type) {
            case nir_instr_type_alu: {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               unsigned n = nir_op_infos[alu->op].num_inputs;
               for (unsigned s = 0; s < n; s++)
                  dec_use(c, alu->src[s].src.ssa);
               break;
            }
            case nir_instr_type_intrinsic: {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               unsigned n = nir_intrinsic_infos[intr->intrinsic].num_srcs;
               for (unsigned s = 0; s < n; s++)
                  dec_use(c, intr->src[s].ssa);
               break;
            }
            case nir_instr_type_tex: {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned s = 0; s < tex->num_srcs; s++)
                  dec_use(c, tex->src[s].src.ssa);
               break;
            }
            default: break;
            }
            nir_def *def = nir_instr_def(instr);
            if (def && def->num_components > 0)
               alloc_def(c, def);
         }
      }
      if (c->branch_cond_def[bb->index])
         dec_use(c, c->branch_cond_def[bb->index]);
   }
   if (c->failed) return false;

   /* loop control + freeze regions, then the shared carry snapshot region */
   uint32_t cur = c->ssa_start + c->next_plane * 16;
   cur = (cur + 15) & ~15u;
   for (uint32_t li = 0; li < c->nloops; li++) {
      neon_loop *L = &c->loops[li];
      L->la0_off = cur; cur += 16;
      L->la_off = cur; cur += 16;
      L->cnt_off = cur; cur += 16;
      uint32_t fcomps = 0;
      for (uint32_t k = 0; k < L->nliveout; k++) {
         L->lo_foff[k] = cur + fcomps * 16;
         fcomps += L->liveout[k]->num_components;
      }
      cur += fcomps * 16;
      if (L->carry_comps > c->snap_comps) c->snap_comps = L->carry_comps;
   }
   /* per-break-block accumulated break mask (per-lane "ever broke via here"),
    * used by exit phis to select each lane's break-time source path */
   for (uint32_t i = 0; i < c->nblocks; i++) {
      if (c->block_break[i] >= 0) {
         c->break_acc_off[i] = cur;
         cur += 16;
      }
   }
   c->snap_off = cur;
   cur += c->snap_comps * 16;

   c->frame_bytes = (cur + 15) & ~15u;
   if (c->frame_bytes > MAX_FRAME) {
      efail(c, "frame too large");
      return false;
   }
   return true;
}

/* ---- ALU emission -------------------------------------------------------- */
static uint32_t
alu_src_plane(emit_ctx *c, nir_alu_instr *alu, unsigned s, unsigned comp)
{
   unsigned sw = alu->src[s].swizzle[comp];
   return def_plane(c, alu->src[s].src.ssa, sw);
}

/* per-lane scalar integer div/mod (no vector integer divide on NEON) */
static void
emit_int_divmod(emit_ctx *c, nir_op op, uint32_t p0, uint32_t p1, uint32_t dp)
{
   load_plane(c, 1, p0);
   load_plane(c, 2, p1);
   nc_movi_zero(&c->code, 0);
   for (int l = 0; l < 4; l++) {
      nc_umov(&c->code, 9, 1, l);
      nc_umov(&c->code, 10, 2, l);
      if (op == nir_op_udiv || op == nir_op_umod)
         nc_udiv_w(&c->code, 11, 9, 10);
      else
         nc_sdiv_w(&c->code, 11, 9, 10);
      if (op == nir_op_umod || op == nir_op_irem || op == nir_op_imod) {
         /* remainder = a - q*b */
         nc_msub_w(&c->code, 11, 11, 10, 9);
         if (op == nir_op_imod) {
            /* GLSL mod: result has sign of divisor; adjust if r!=0 and
             * sign(r)!=sign(b) */
            uint32_t fix = nc_cbz_w(&c->code, 11);   /* r==0 -> done */
            nc_eor_w(&c->code, 12, 11, 10);
            nc_lsr_w_imm(&c->code, 12, 12, 31);
            uint32_t same = nc_cbz_w(&c->code, 12);  /* same sign -> done */
            nc_add_w(&c->code, 11, 11, 10);
            nc_patch_branch(&c->code, fix, c->code.n);
            nc_patch_branch(&c->code, same, c->code.n);
         }
      }
      nc_ins_w(&c->code, 0, l, 11);
   }
   store_plane(c, 0, dp);
}

static void
emit_alu(emit_ctx *c, nir_alu_instr *alu)
{
   nir_def *dst = &alu->def;
   unsigned nc = dst->num_components;
   nir_op op = alu->op;
   /* The FE algebraic/bool-lowering passes emit explicit 32-bit-sized compare
    * and select variants; fold them to the generic op the selector handles. */
   switch (op) {
   case nir_op_feq32:  op = nir_op_feq;  break;
   case nir_op_fneu32: op = nir_op_fneu; break;
   case nir_op_flt32:  op = nir_op_flt;  break;
   case nir_op_fge32:  op = nir_op_fge;  break;
   case nir_op_ilt32:  op = nir_op_ilt;  break;
   case nir_op_ige32:  op = nir_op_ige;  break;
   case nir_op_ieq32:  op = nir_op_ieq;  break;
   case nir_op_ine32:  op = nir_op_ine;  break;
   case nir_op_ult32:  op = nir_op_ult;  break;
   case nir_op_uge32:  op = nir_op_uge;  break;
   case nir_op_b32csel: op = nir_op_bcsel; break;
   default: break;
   }
   uint32_t db = c->slot_base[dst->index];
   if (db == DEAD_PLANE)
      return;   /* unused result: nothing to compute (uses already counted) */

   /* dot products: single output component from full vector inputs */
   if (op == nir_op_fdot2 || op == nir_op_fdot3 || op == nir_op_fdot4 ||
       op == nir_op_fdot2_replicated || op == nir_op_fdot3_replicated ||
       op == nir_op_fdot4_replicated) {
      unsigned n = (op == nir_op_fdot2 || op == nir_op_fdot2_replicated) ? 2 :
                   (op == nir_op_fdot3 || op == nir_op_fdot3_replicated) ? 3 : 4;
      nc_movi_zero(&c->code, 0);
      for (unsigned i = 0; i < n; i++) {
         load_plane(c, 1, def_plane(c, alu->src[0].src.ssa, alu->src[0].swizzle[i]));
         load_plane(c, 2, def_plane(c, alu->src[1].src.ssa, alu->src[1].swizzle[i]));
         nc_fmla(&c->code, 0, 1, 2);
      }
      store_plane(c, 0, db);
      return;
   }

   /* vector construction: dest comp i = src[i].  Read ALL sources before any
    * store: the dest run may reuse a freed source run (e.g. the tex result),
    * so writing comp i in-place could clobber a source plane read at comp j>i. */
   if (op == nir_op_vec2 || op == nir_op_vec3 || op == nir_op_vec4) {
      for (unsigned i = 0; i < nc; i++)
         load_plane(c, 1 + (int)i, def_plane(c, alu->src[i].src.ssa, alu->src[i].swizzle[0]));
      for (unsigned i = 0; i < nc; i++)
         store_plane(c, 1 + (int)i, db + i);
      return;
   }

   /* vector boolean reductions: any(!=)/all(==) across the source
    * components; the dest is a single 0/1 bool lane vector. */
   if (op == nir_op_b32any_inequal2 || op == nir_op_b32any_inequal3 ||
       op == nir_op_b32any_inequal4 || op == nir_op_b32all_iequal2 ||
       op == nir_op_b32all_iequal3 || op == nir_op_b32all_iequal4 ||
       op == nir_op_b32any_fnequal2 || op == nir_op_b32any_fnequal3 ||
       op == nir_op_b32any_fnequal4 || op == nir_op_b32all_fequal2 ||
       op == nir_op_b32all_fequal3 || op == nir_op_b32all_fequal4) {
      unsigned n = (op == nir_op_b32any_inequal2 || op == nir_op_b32all_iequal2 ||
                    op == nir_op_b32any_fnequal2 || op == nir_op_b32all_fequal2) ? 2 :
                   (op == nir_op_b32any_inequal3 || op == nir_op_b32all_iequal3 ||
                    op == nir_op_b32any_fnequal3 || op == nir_op_b32all_fequal3) ? 3 : 4;
      int is_all = (op == nir_op_b32all_iequal2 || op == nir_op_b32all_iequal3 ||
                    op == nir_op_b32all_iequal4 || op == nir_op_b32all_fequal2 ||
                    op == nir_op_b32all_fequal3 || op == nir_op_b32all_fequal4);
      int is_float = (op == nir_op_b32any_fnequal2 || op == nir_op_b32any_fnequal3 ||
                      op == nir_op_b32any_fnequal4 || op == nir_op_b32all_fequal2 ||
                      op == nir_op_b32all_fequal3 || op == nir_op_b32all_fequal4);
      for (unsigned i = 0; i < n; i++) {
         load_plane(c, 1, alu_src_plane(c, alu, 0, i));
         load_plane(c, 2, alu_src_plane(c, alu, 1, i));
         if (is_float) nc_fcmeq(&c->code, 0, 1, 2);
         else nc_cmeq(&c->code, 0, 1, 2);
         if (!is_all) nc_not_v(&c->code, 0, 0);   /* != (unordered counts) */
         nc_ushr_imm(&c->code, 0, 0, 31);         /* mask -> 0/1 */
         if (i == 0) nc_orr_v(&c->code, 3, 0, 0);
         else if (is_all) nc_and_v(&c->code, 3, 3, 0);
         else nc_orr_v(&c->code, 3, 3, 0);
      }
      store_plane(c, 3, db);
      return;
   }

   for (unsigned comp = 0; comp < nc && !c->failed; comp++) {
      uint32_t dp = db + comp;
      uint32_t p0 = alu_src_plane(c, alu, 0, comp);
      switch (op) {
      case nir_op_mov:
      case nir_op_f2f32:
      case nir_op_i2i32:
      case nir_op_u2u32:
      case nir_op_b2i32:
         load_plane(c, 1, p0);
         store_plane(c, 1, dp);
         break;

      case nir_op_fadd: case nir_op_fsub: case nir_op_fmul:
      case nir_op_fdiv: case nir_op_fmin: case nir_op_fmax: {
         load_plane(c, 1, p0);
         load_plane(c, 2, alu_src_plane(c, alu, 1, comp));
         if (op == nir_op_fadd) nc_fadd(&c->code, 0, 1, 2);
         else if (op == nir_op_fsub) nc_fsub(&c->code, 0, 1, 2);
         else if (op == nir_op_fmul) nc_fmul(&c->code, 0, 1, 2);
         else if (op == nir_op_fdiv) nc_fdiv(&c->code, 0, 1, 2);
         /* NM variants: NaN-suppressing, matching the interpreter's fminf/
          * fmaxf (NIR leaves NaN behaviour undefined; masked-off lanes can
          * produce 0*inf NaNs that must not poison the rendered result). */
         else if (op == nir_op_fmin) nc_fminnm(&c->code, 0, 1, 2);
         else nc_fmaxnm(&c->code, 0, 1, 2);
         store_plane(c, 0, dp);
         break;
      }

      case nir_op_ffma: case nir_op_ffma_weak: {
         load_plane(c, 1, p0);                       /* a */
         load_plane(c, 2, alu_src_plane(c, alu, 1, comp)); /* b */
         load_plane(c, 3, alu_src_plane(c, alu, 2, comp)); /* c */
         nc_orr_v(&c->code, 0, 3, 3);                /* v0 = c */
         nc_fmla(&c->code, 0, 1, 2);                 /* c + a*b */
         store_plane(c, 0, dp);
         break;
      }
      case nir_op_flrp: {
         load_plane(c, 1, p0);                       /* a */
         load_plane(c, 2, alu_src_plane(c, alu, 1, comp)); /* b */
         load_plane(c, 3, alu_src_plane(c, alu, 2, comp)); /* c */
         nc_orr_v(&c->code, 0, 1, 1);                /* v0 = a */
         nc_fsub(&c->code, 4, 2, 1);                 /* b-a */
         nc_fmla(&c->code, 0, 3, 4);                 /* a + c*(b-a) */
         store_plane(c, 0, dp);
         break;
      }

      case nir_op_fneg:
         load_plane(c, 1, p0); nc_fneg(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_fabs:
         load_plane(c, 1, p0); nc_fabs(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_fsqrt:
         load_plane(c, 1, p0); nc_fsqrt(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_ffloor:
         load_plane(c, 1, p0); nc_frintm(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_fceil:
         load_plane(c, 1, p0); nc_frintp(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_ftrunc:
         load_plane(c, 1, p0); nc_frintz(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_fround_even:
         load_plane(c, 1, p0); nc_frintn(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_frcp:
         load_plane(c, 1, p0); mov_f32_vec(c, 0, 1.0f);
         nc_fdiv(&c->code, 0, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_frsq:
         load_plane(c, 1, p0); nc_fsqrt(&c->code, 0, 1);
         mov_f32_vec(c, 2, 1.0f); nc_fdiv(&c->code, 0, 2, 0); store_plane(c, 0, dp); break;
      case nir_op_fsat:
         load_plane(c, 1, p0); nc_movi_zero(&c->code, 2);
         nc_fmaxnm(&c->code, 0, 1, 2); mov_f32_vec(c, 2, 1.0f);
         nc_fminnm(&c->code, 0, 0, 2); store_plane(c, 0, dp); break;
      case nir_op_fsat_signed:
         load_plane(c, 1, p0); mov_f32_vec(c, 2, -1.0f);
         nc_fmaxnm(&c->code, 0, 1, 2); mov_f32_vec(c, 2, 1.0f);
         nc_fminnm(&c->code, 0, 0, 2); store_plane(c, 0, dp); break;
      case nir_op_fsign:
         load_plane(c, 1, p0);
         nc_movi_zero(&c->code, 2);
         nc_fcmgt(&c->code, 3, 1, 2);   /* x>0 */
         nc_fcmgt(&c->code, 4, 2, 1);   /* x<0 */
         mov_f32_vec(c, 5, 1.0f);
         mov_f32_vec(c, 6, -1.0f);
         nc_bsl_v(&c->code, 4, 6, 1);   /* lt ? -1 : x */
         nc_bsl_v(&c->code, 3, 5, 4);   /* gt ? 1 : (lt?-1:x) */
         nc_fcmeq(&c->code, 0, 1, 1);   /* not-NaN mask */
         nc_bsl_v(&c->code, 0, 3, 2);   /* notNaN ? r : 0 */
         store_plane(c, 0, dp);
         break;

      case nir_op_fexp2:
         load_plane(c, 0, p0); emit_helper(c, SJIT_HLP_EXP2); store_plane(c, 0, dp); break;
      case nir_op_flog2:
         load_plane(c, 0, p0); emit_helper(c, SJIT_HLP_LOG2); store_plane(c, 0, dp); break;
      case nir_op_fsin:
         load_plane(c, 0, p0); emit_helper(c, SJIT_HLP_SIN); store_plane(c, 0, dp); break;
      case nir_op_fcos:
         load_plane(c, 0, p0); emit_helper(c, SJIT_HLP_COS); store_plane(c, 0, dp); break;

      /* float compares -> 0/1 int32 */
      case nir_op_flt: case nir_op_fge: case nir_op_feq: case nir_op_fneu: {
         load_plane(c, 1, p0);
         load_plane(c, 2, alu_src_plane(c, alu, 1, comp));
         if (op == nir_op_flt) nc_fcmgt(&c->code, 0, 2, 1);
         else if (op == nir_op_fge) nc_fcmge(&c->code, 0, 1, 2);
         else nc_fcmeq(&c->code, 0, 1, 2);
         if (op == nir_op_fneu) nc_not_v(&c->code, 0, 0);
         nc_ushr_imm(&c->code, 0, 0, 31);
         store_plane(c, 0, dp);
         break;
      }
      /* integer compares -> 0/1 int32 */
      case nir_op_ilt: case nir_op_ige: case nir_op_ieq: case nir_op_ine:
      case nir_op_ult: case nir_op_uge: {
         load_plane(c, 1, p0);
         load_plane(c, 2, alu_src_plane(c, alu, 1, comp));
         if (op == nir_op_ilt) nc_cmgt(&c->code, 0, 2, 1);
         else if (op == nir_op_ige) nc_cmge(&c->code, 0, 1, 2);
         else if (op == nir_op_ieq || op == nir_op_ine) nc_cmeq(&c->code, 0, 1, 2);
         else if (op == nir_op_ult) nc_cmhi(&c->code, 0, 2, 1);
         else nc_cmhs(&c->code, 0, 1, 2);
         if (op == nir_op_ine) nc_not_v(&c->code, 0, 0);
         nc_ushr_imm(&c->code, 0, 0, 31);
         store_plane(c, 0, dp);
         break;
      }

      case nir_op_bcsel: {
         load_plane(c, 1, p0);                 /* bool may be 1 or ~0 */
         nc_cmeq_zero(&c->code, 1, 1);
         nc_not_v(&c->code, 1, 1);             /* nonzero -> all-ones mask */
         load_plane(c, 2, alu_src_plane(c, alu, 1, comp));
         load_plane(c, 3, alu_src_plane(c, alu, 2, comp));
         nc_bsl_v(&c->code, 1, 2, 3);
         store_plane(c, 1, dp);
         break;
      }

      /* conversions */
      case nir_op_f2i32:
         load_plane(c, 1, p0); nc_fcvtzs(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_f2i32_rtne:
         load_plane(c, 1, p0); nc_frintn(&c->code, 0, 1);
         nc_fcvtzs(&c->code, 0, 0); store_plane(c, 0, dp); break;
      case nir_op_f2u32:
         load_plane(c, 1, p0); nc_fcvtzu(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_i2f32:
         load_plane(c, 1, p0); nc_scvtf(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_u2f32:
         load_plane(c, 1, p0); nc_ucvtf(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_b2f32:
         load_plane(c, 1, p0); nc_scvtf(&c->code, 0, 1); store_plane(c, 0, dp); break;
      /* i2b/f2b ops don't exist in this NIR; bool lowering emits comparisons */

      /* integer binary */
      case nir_op_iadd: case nir_op_isub: case nir_op_imul:
      case nir_op_iand: case nir_op_ior: case nir_op_ixor: {
         load_plane(c, 1, p0);
         load_plane(c, 2, alu_src_plane(c, alu, 1, comp));
         if (op == nir_op_iadd) nc_add_v(&c->code, 0, 1, 2);
         else if (op == nir_op_isub) nc_sub_v(&c->code, 0, 1, 2);
         else if (op == nir_op_imul) nc_mul_v(&c->code, 0, 1, 2);
         else if (op == nir_op_iand) nc_and_v(&c->code, 0, 1, 2);
         else if (op == nir_op_ior) nc_orr_v(&c->code, 0, 1, 2);
         else nc_eor_v(&c->code, 0, 1, 2);
         store_plane(c, 0, dp);
         break;
      }
      case nir_op_ineg:
         load_plane(c, 1, p0); nc_neg_v(&c->code, 0, 1); store_plane(c, 0, dp); break;
      case nir_op_inot:
         /* NIR bools are 0/1; bitwise ~ would yield ~1 (0xFFFFFFFE), which is
          * neither 0/1 nor an all-ones mask and corrupts bcsel/edge selects.
          * Emit boolean inversion: (x == 0) -> 0/1. */
         load_plane(c, 1, p0); nc_movi_zero(&c->code, 2);
         nc_cmeq(&c->code, 0, 1, 2); nc_ushr_imm(&c->code, 0, 0, 31);
         store_plane(c, 0, dp); break;
      case nir_op_iabs:
         load_plane(c, 1, p0); nc_sshr_imm(&c->code, 2, 1, 31);
         nc_eor_v(&c->code, 0, 1, 2); nc_sub_v(&c->code, 0, 0, 2);
         store_plane(c, 0, dp); break;
      case nir_op_imin: case nir_op_imax: case nir_op_umin: case nir_op_umax: {
         load_plane(c, 1, p0);
         load_plane(c, 2, alu_src_plane(c, alu, 1, comp));
         int is_min = (op == nir_op_imin || op == nir_op_umin);
         int is_u = (op == nir_op_umin || op == nir_op_umax);
         /* mask = (a<b) for min, (a>b) for max */
         if (is_u) {
            if (is_min) nc_cmhi(&c->code, 0, 2, 1); else nc_cmhi(&c->code, 0, 1, 2);
         } else {
            if (is_min) nc_cmgt(&c->code, 0, 2, 1); else nc_cmgt(&c->code, 0, 1, 2);
         }
         nc_bsl_v(&c->code, 0, 1, 2);
         store_plane(c, 0, dp);
         break;
      }

      case nir_op_ishl: case nir_op_ishr: case nir_op_ushr: {
         load_plane(c, 1, p0);
         if (nir_src_is_const(alu->src[1].src)) {
            unsigned imm = (unsigned)nir_src_comp_as_uint(alu->src[1].src, 0) & 31;
            if (imm == 0) { store_plane(c, 1, dp); break; }
            if (op == nir_op_ishl) nc_shl_imm(&c->code, 0, 1, imm);
            else if (op == nir_op_ushr) nc_ushr_imm(&c->code, 0, 1, imm);
            else nc_sshr_imm(&c->code, 0, 1, imm);
            store_plane(c, 0, dp);
         } else {
            load_plane(c, 2, alu_src_plane(c, alu, 1, comp));
            mov_u32_vec(c, 3, 31);
            nc_and_v(&c->code, 2, 2, 3);
            if (op == nir_op_ishl) {
               nc_sshl(&c->code, 0, 1, 2);
            } else {
               nc_neg_v(&c->code, 2, 2);
               if (op == nir_op_ushr) nc_ushl(&c->code, 0, 1, 2);
               else nc_sshl(&c->code, 0, 1, 2);
            }
            store_plane(c, 0, dp);
         }
         break;
      }

      case nir_op_idiv: case nir_op_udiv: case nir_op_imod:
      case nir_op_umod: case nir_op_irem:
         emit_int_divmod(c, op, p0, alu_src_plane(c, alu, 1, comp), dp);
         break;

      case nir_op_extract_u8: case nir_op_extract_i8:
      case nir_op_extract_u16: case nir_op_extract_i16: {
         load_plane(c, 1, p0);
         unsigned idx = (unsigned)nir_src_comp_as_uint(alu->src[1].src, 0);
         if (op == nir_op_extract_u8) {
            nc_ushr_imm(&c->code, 0, 1, (idx & 3) * 8);
            mov_u32_vec(c, 2, 0xFF); nc_and_v(&c->code, 0, 0, 2);
         } else if (op == nir_op_extract_i8) {
            nc_shl_imm(&c->code, 0, 1, 24 - (idx & 3) * 8);
            nc_sshr_imm(&c->code, 0, 0, 24);
         } else if (op == nir_op_extract_u16) {
            nc_ushr_imm(&c->code, 0, 1, (idx & 1) * 16);
            mov_u32_vec(c, 2, 0xFFFF); nc_and_v(&c->code, 0, 0, 2);
         } else {
            nc_shl_imm(&c->code, 0, 1, 16 - (idx & 1) * 16);
            nc_sshr_imm(&c->code, 0, 0, 16);
         }
         store_plane(c, 0, dp);
         break;
      }
      case nir_op_pack_32_2x16_split: {
         load_plane(c, 1, p0);
         load_plane(c, 2, alu_src_plane(c, alu, 1, comp));
         mov_u32_vec(c, 3, 0xFFFF);
         nc_and_v(&c->code, 1, 1, 3);
         nc_shl_imm(&c->code, 2, 2, 16);
         nc_orr_v(&c->code, 0, 1, 2);
         store_plane(c, 0, dp);
         break;
      }
      case nir_op_unpack_32_2x16_split_x:
         load_plane(c, 1, p0); mov_u32_vec(c, 2, 0xFFFF);
         nc_and_v(&c->code, 0, 1, 2); store_plane(c, 0, dp); break;
      case nir_op_unpack_32_2x16_split_y:
         load_plane(c, 1, p0); nc_ushr_imm(&c->code, 0, 1, 16);
         store_plane(c, 0, dp); break;

      default: {
         char m[64];
         snprintf(m, sizeof m, "unsupported ALU op %s",
                  nir_op_infos[op].name ? nir_op_infos[op].name : "?");
         efail(c, m);
         break;
      }
      }
   }
}

/* ---- I/O pointer helpers (load base ptr into x28 or x14) ----------------- */
static void
load_unif_ptr(emit_ctx *c)
{
   nc_ldr_x(&c->code, 14, 27, (c->kind == PGLC_STAGE_COMPUTE) ? OFF_ARG0 : OFF_ARG1);
}
static void
load_in_ptr(emit_ctx *c)
{
   nc_ldr_x(&c->code, 28, 27, OFF_ARG0);
}
static void
load_out_ptr(emit_ctx *c)
{
   nc_ldr_x(&c->code, 28, 27,
            (c->kind == PGLC_STAGE_FRAGMENT) ? OFF_ARG3 : OFF_ARG2);
}

/* compute local invocation id components for lane l, idx in w10.
 * local_size in w11(ls0), w12(ls1), w13(ls0*ls1).  Emits x->v0,y->v1,z->v2
 * lane inserts.  Clobbers w15,w16. */
static void
emit_local_id_lane(emit_ctx *c, int l)
{
   nc_add_w_imm(&c->code, 10, 9, l);          /* idx = base + l */
   nc_udiv_w(&c->code, 15, 10, 11);           /* q0 = idx/ls0 */
   nc_msub_w(&c->code, 16, 15, 11, 10);       /* x = idx%ls0 */
   nc_ins_w(&c->code, 0, l, 16);
   nc_udiv_w(&c->code, 16, 15, 12);           /* z = q0/ls1 */
   nc_ins_w(&c->code, 2, l, 16);
   nc_msub_w(&c->code, 16, 16, 12, 15);       /* y = q0%ls1 */
   nc_ins_w(&c->code, 1, l, 16);
}

static void
emit_intrinsic(emit_ctx *c, nir_intrinsic_instr *intr, nir_block *b)
{
   nir_intrinsic_op op = intr->intrinsic;
   nir_def *dst = nir_instr_def(&intr->instr);
   uint32_t db = dst ? c->slot_base[dst->index] : DEAD_PLANE;
   unsigned ncomp = intr->num_components;
   /* some sysval intrinsics (e.g. load_local_invocation_id) carry num_components
    * == 0 while their def is a vec3; the def is authoritative for loads. */
   if (dst && ncomp == 0)
      ncomp = dst->num_components;
   if (dst && db == DEAD_PLANE)
      return;   /* pure load with unused result; side-effect ops have no dst */

   switch (op) {
   case nir_intrinsic_load_uniform: {
      unsigned base = (unsigned)nir_intrinsic_base(intr);
      load_unif_ptr(c);
      int off_const = nir_src_is_const(intr->src[0]);
      unsigned off_bytes = off_const ?
         (unsigned)nir_src_comp_as_uint(intr->src[0], 0) : 0;
      if (!off_const)
         load_plane(c, 1, def_plane(c, intr->src[0].ssa, 0));
      for (unsigned cc = 0; cc < ncomp; cc++) {
         if (off_const) {
            nc_mov_imm32(&c->code, 10, (base + off_bytes) / 4 + cc);
         } else {
            nc_umov(&c->code, 10, 1, 0);
            nc_lsr_w_imm(&c->code, 10, 10, 2);
            nc_mov_imm32(&c->code, 11, base / 4 + cc);
            nc_add_w(&c->code, 10, 10, 11);
         }
         nc_ldr_w_reg(&c->code, 9, 14, 10);
         nc_dup_w(&c->code, 0, 9);
         store_plane(c, 0, db + cc);
      }
      break;
   }

   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input: {
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      int slot = io_slot_for_location(c, sem.location, 0);
      if (slot < 0) { efail(c, "input location unmapped"); break; }
      unsigned comp_base = (unsigned)nir_intrinsic_component(intr);
      nir_src offsrc = (op == nir_intrinsic_load_interpolated_input) ?
                       intr->src[1] : intr->src[0];
      if (!nir_src_is_const(offsrc)) { efail(c, "indirect input offset"); break; }
      unsigned off_slots = (unsigned)nir_src_comp_as_uint(offsrc, 0);
      load_in_ptr(c);
      for (unsigned cc = 0; cc < ncomp; cc++) {
         uint32_t plane = (uint32_t)slot * 4 + off_slots * 4 + comp_base + cc;
         load_plane_base(c, 0, 28, plane * 16);
         store_plane(c, 0, db + cc);
      }
      break;
   }

   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample: {
      /* dummy: engine interpolates varyings before the kernel runs */
      nc_movi_zero(&c->code, 0);
      for (unsigned cc = 0; cc < dst->num_components; cc++)
         store_plane(c, 0, db + cc);
      break;
   }

   case nir_intrinsic_store_output: {
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      int slot = io_slot_for_location(c, sem.location, 1);
      if (slot < 0) { efail(c, "output location unmapped"); break; }
      unsigned comp_base = (unsigned)nir_intrinsic_component(intr);
      unsigned wm = nir_intrinsic_write_mask(intr);
      if (!nir_src_is_const(intr->src[1])) { efail(c, "indirect output offset"); break; }
      unsigned off_slots = (unsigned)nir_src_comp_as_uint(intr->src[1], 0);
      load_out_ptr(c);
      /* masked merge: inactive lanes (other branch side, early return,
       * discard) keep the caller-initialized output value */
      load_plane_base(c, 3, 27, c->block_mask_off[b->index]);
      load_plane_base(c, 4, 27, OFF_ALIVE);
      nc_and_v(&c->code, 3, 3, 4);
      nc_neg_v(&c->code, 3, 3);                  /* all-ones where active */
      for (unsigned cc = 0; cc < ncomp; cc++) {
         if (!(wm & (1u << cc))) continue;
         uint32_t plane = (uint32_t)slot * 4 + off_slots * 4 + comp_base + cc;
         load_plane_base(c, 1, 28, plane * 16);  /* old value */
         load_plane(c, 2, def_plane(c, intr->src[0].ssa, cc));
         nc_orr_v(&c->code, 4, 3, 3);
         nc_bsl_v(&c->code, 4, 2, 1);            /* active ? new : old */
         store_plane_base(c, 4, 28, plane * 16);
      }
      break;
   }
   case nir_intrinsic_load_output: {
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      int slot = io_slot_for_location(c, sem.location, 1);
      if (slot < 0) { efail(c, "output location unmapped"); break; }
      unsigned comp_base = (unsigned)nir_intrinsic_component(intr);
      if (!nir_src_is_const(intr->src[0])) { efail(c, "indirect output offset"); break; }
      unsigned off_slots = (unsigned)nir_src_comp_as_uint(intr->src[0], 0);
      load_out_ptr(c);
      for (unsigned cc = 0; cc < ncomp; cc++) {
         uint32_t plane = (uint32_t)slot * 4 + off_slots * 4 + comp_base + cc;
         load_plane_base(c, 0, 28, plane * 16);
         store_plane(c, 0, db + cc);
      }
      break;
   }

   case nir_intrinsic_terminate:
   case nir_intrinsic_demote: {
      load_plane_base(c, 1, 27, OFF_ALIVE);
      load_plane_base(c, 2, 27, c->block_mask_off[b->index]);
      nc_bic_v(&c->code, 1, 1, 2);
      store_plane_base(c, 1, 27, OFF_ALIVE);
      c->meta->uses_discard = 1;
      break;
   }
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote_if: {
      load_plane_base(c, 1, 27, OFF_ALIVE);
      load_plane_base(c, 2, 27, c->block_mask_off[b->index]);
      load_plane(c, 3, def_plane(c, intr->src[0].ssa, 0));
      nc_and_v(&c->code, 2, 2, 3);
      nc_bic_v(&c->code, 1, 1, 2);
      store_plane_base(c, 1, 27, OFF_ALIVE);
      c->meta->uses_discard = 1;
      break;
   }

   case nir_intrinsic_load_ssbo: {
      if (c->kind != PGLC_STAGE_COMPUTE) { efail(c, "ssbo in non-compute"); break; }
      uint32_t blk;
      if (!src_const_uint(intr->src[0], 0, &blk) || blk >= c->meta->num_ssbos) {
         efail(c, "ssbo block range"); break;
      }
      unsigned binding = c->meta->ssbo_bindings[blk];
      nc_ldr_x(&c->code, 14, 27, OFF_ARG1);          /* ssbo array */
      nc_ldr_x(&c->code, 11, 14, binding * 8);       /* base ptr */
      load_plane(c, 2, def_plane(c, intr->src[1].ssa, 0)); /* byte offset */
      load_plane_base(c, 4, 27, c->block_mask_off[b->index]); /* eff */
      for (unsigned cc = 0; cc < ncomp; cc++) {
         nc_movi_zero(&c->code, 0);
         for (int l = 0; l < 4; l++) {
            nc_umov(&c->code, 13, 4, l);
            uint32_t skip = nc_cbz_w(&c->code, 13);
            nc_umov(&c->code, 12, 2, l);
            nc_add_x_uxtw(&c->code, 12, 11, 12);
            if (cc) nc_add_x_imm(&c->code, 12, 12, cc * 4);
            nc_ldr_w(&c->code, 9, 12, 0);
            nc_ins_w(&c->code, 0, l, 9);
            nc_patch_branch(&c->code, skip, c->code.n);
         }
         store_plane(c, 0, db + cc);
      }
      break;
   }
   case nir_intrinsic_store_ssbo: {
      if (c->kind != PGLC_STAGE_COMPUTE) { efail(c, "ssbo in non-compute"); break; }
      /* store_ssbo src[] = { value, block_index, offset } */
      uint32_t blk;
      if (!src_const_uint(intr->src[1], 0, &blk) || blk >= c->meta->num_ssbos) {
         efail(c, "ssbo block range"); break;
      }
      unsigned binding = c->meta->ssbo_bindings[blk];
      unsigned wm = nir_intrinsic_write_mask(intr);
      nc_ldr_x(&c->code, 14, 27, OFF_ARG1);
      nc_ldr_x(&c->code, 11, 14, binding * 8);
      load_plane(c, 2, def_plane(c, intr->src[2].ssa, 0));   /* offset */
      load_plane_base(c, 4, 27, c->block_mask_off[b->index]);
      for (unsigned cc = 0; cc < ncomp; cc++) {
         if (!(wm & (1u << cc))) continue;
         load_plane(c, 3, def_plane(c, intr->src[0].ssa, cc));   /* value */
         for (int l = 0; l < 4; l++) {
            nc_umov(&c->code, 13, 4, l);
            uint32_t skip = nc_cbz_w(&c->code, 13);
            nc_umov(&c->code, 12, 2, l);
            nc_add_x_uxtw(&c->code, 12, 11, 12);
            if (cc) nc_add_x_imm(&c->code, 12, 12, cc * 4);
            nc_umov(&c->code, 9, 3, l);
            nc_str_w(&c->code, 9, 12, 0);
            nc_patch_branch(&c->code, skip, c->code.n);
         }
      }
      break;
   }

   case nir_intrinsic_load_workgroup_id: {
      nc_ldr_x(&c->code, 14, 27, OFF_ARG3);          /* ids */
      for (unsigned cc = 0; cc < ncomp; cc++) {
         nc_ldr_w(&c->code, 9, 14, cc * 4);
         nc_dup_w(&c->code, 0, 9);
         store_plane(c, 0, db + cc);
      }
      break;
   }
   case nir_intrinsic_load_num_workgroups: {
      nc_ldr_x(&c->code, 14, 27, OFF_ARG3);
      for (unsigned cc = 0; cc < ncomp; cc++) {
         nc_ldr_w(&c->code, 9, 14, (4 + cc) * 4);
         nc_dup_w(&c->code, 0, 9);
         store_plane(c, 0, db + cc);
      }
      break;
   }
   case nir_intrinsic_load_local_invocation_index: {
      nc_ldr_x(&c->code, 14, 27, OFF_ARG3);
      nc_ldr_w(&c->code, 9, 14, 12);
      nc_movi_zero(&c->code, 0);
      for (int l = 0; l < 4; l++) {
         nc_add_w_imm(&c->code, 10, 9, l);
         nc_ins_w(&c->code, 0, l, 10);
      }
      store_plane(c, 0, db);
      break;
   }
   case nir_intrinsic_load_local_invocation_id: {
      uint32_t ls0 = c->meta->local_size[0], ls1 = c->meta->local_size[1];
      if (!ls0 || !ls1) { efail(c, "local_size unset"); break; }
      nc_ldr_x(&c->code, 14, 27, OFF_ARG3);
      nc_ldr_w(&c->code, 9, 14, 12);
      nc_mov_imm32(&c->code, 11, ls0);
      nc_mov_imm32(&c->code, 12, ls1);
      nc_movi_zero(&c->code, 0);
      nc_movi_zero(&c->code, 1);
      nc_movi_zero(&c->code, 2);
      for (int l = 0; l < 4; l++)
         emit_local_id_lane(c, l);
      for (unsigned cc = 0; cc < ncomp && cc < 3; cc++)
         store_plane(c, cc, db + cc);
      break;
   }
   case nir_intrinsic_load_global_invocation_id: {
      uint32_t ls0 = c->meta->local_size[0], ls1 = c->meta->local_size[1];
      uint32_t ls2 = c->meta->local_size[2];
      if (!ls0 || !ls1 || !ls2) { efail(c, "local_size unset"); break; }
      nc_ldr_x(&c->code, 14, 27, OFF_ARG3);          /* ids */
      nc_ldr_w(&c->code, 9, 14, 12);                 /* base local idx */
      nc_mov_imm32(&c->code, 11, ls0);
      nc_mov_imm32(&c->code, 12, ls1);
      nc_movi_zero(&c->code, 0);
      nc_movi_zero(&c->code, 1);
      nc_movi_zero(&c->code, 2);
      for (int l = 0; l < 4; l++) {
         emit_local_id_lane(c, l);                   /* v0=x,v1=y,v2=z local */
         /* global_c = wg_c * ls_c + local_c ; wg in ids[0..2] */
         nc_ldr_w(&c->code, 15, 14, 0);
         nc_mov_imm32(&c->code, 16, ls0);
         nc_madd_w(&c->code, 15, 15, 16, 31);        /* w15 = wg0*ls0 */
         nc_umov(&c->code, 16, 0, l);
         nc_add_w(&c->code, 15, 15, 16);
         nc_ins_w(&c->code, 0, l, 15);
         nc_ldr_w(&c->code, 15, 14, 4);
         nc_mov_imm32(&c->code, 16, ls1);
         nc_madd_w(&c->code, 15, 15, 16, 31);
         nc_umov(&c->code, 16, 1, l);
         nc_add_w(&c->code, 15, 15, 16);
         nc_ins_w(&c->code, 1, l, 15);
         nc_ldr_w(&c->code, 15, 14, 8);
         nc_mov_imm32(&c->code, 16, ls2);
         nc_madd_w(&c->code, 15, 15, 16, 31);
         nc_umov(&c->code, 16, 2, l);
         nc_add_w(&c->code, 15, 15, 16);
         nc_ins_w(&c->code, 2, l, 15);
      }
      for (unsigned cc = 0; cc < ncomp && cc < 3; cc++)
         store_plane(c, cc, db + cc);
      break;
   }

   default:
      efail(c, "unsupported intrinsic");
      break;
   }
}

/* ---- texture (per-lane scalar bridge) ------------------------------------ */
static void
emit_tex(emit_ctx *c, nir_tex_instr *tex, nir_block *b)
{
   if (tex->op != nir_texop_tex) { efail(c, "unsupported tex op"); return; }
   if (tex->coord_components != 2 || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_array || tex->is_shadow || tex->num_srcs != 1 ||
       nir_alu_type_get_base_type(tex->dest_type) != nir_type_float) {
      efail(c, "unsupported texture shape or operands"); return;
   }
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0) { efail(c, "tex coord missing"); return; }
   if (tex->sampler_index >= c->meta->num_samplers) { efail(c, "sampler range"); return; }
   unsigned binding = c->meta->sampler_units[tex->sampler_index];
   nir_def *coord = tex->src[ci].src.ssa;
   uint32_t uplane = def_plane(c, coord, 0);
   uint32_t vplane = def_plane(c, coord, 1);
   uint32_t db = c->slot_base[tex->def.index];
   if (db == DEAD_PLANE)
      return;   /* unused tex result; fetch has no required side effect */
   unsigned ncomp = tex->def.num_components;

   for (int l = 0; l < 4; l++) {
      load_plane_base(c, 4, 27, c->block_mask_off[b->index]); /* eff */
      nc_umov(&c->code, 13, 4, l);
      uint32_t skip = nc_cbz_w(&c->code, 13);
      nc_ldr_x(&c->code, 14, 27, OFF_ARG2);          /* samp ctx */
      load_plane(c, 1, uplane);
      nc_umov(&c->code, 9, 1, l);
      nc_fmov_s_w(&c->code, 0, 9);                   /* s0 = u */
      load_plane(c, 2, vplane);
      nc_umov(&c->code, 9, 2, l);
      nc_fmov_s_w(&c->code, 1, 9);                   /* s1 = v */
      nc_ldr_x(&c->code, 0, 14, 0);                  /* x0 = user */
      nc_mov_imm32(&c->code, 1, binding);            /* w1 = unit */
      nc_add_x_imm(&c->code, 2, 27, OFF_SCRATCH);    /* x2 = rgba out */
      nc_ldr_x(&c->code, 16, 14, 8);                 /* fn */
      nc_blr(&c->code, 16);
      load_plane_base(c, 0, 27, OFF_SCRATCH);        /* v0 = rgba */
      for (unsigned cc = 0; cc < ncomp && cc < 4; cc++) {
         load_plane(c, 1, db + cc);
         nc_ins_lane(&c->code, 1, l, 0, cc);
         store_plane(c, 1, db + cc);
      }
      nc_patch_branch(&c->code, skip, c->code.n);
   }
}

/* ---- load_const / undef -------------------------------------------------- */
static void
emit_load_const(emit_ctx *c, nir_load_const_instr *lc)
{
   uint32_t db = c->slot_base[lc->def.index];
   if (db == DEAD_PLANE)
      return;
   for (unsigned cc = 0; cc < lc->def.num_components; cc++) {
      uint32_t u = lc->value[cc].u32;
      mov_u32_vec(c, 0, u);
      store_plane(c, 0, db + cc);
   }
}
static void
emit_undef(emit_ctx *c, nir_undef_instr *u)
{
   uint32_t db = c->slot_base[u->def.index];
   if (db == DEAD_PLANE)
      return;
   nc_movi_zero(&c->code, 0);
   for (unsigned cc = 0; cc < u->def.num_components; cc++)
      store_plane(c, 0, db + cc);
}

/* ---- phi ----------------------------------------------------------------- */
static int
succ_index(nir_block *pred, nir_block *target)
{
   for (int k = 0; k < 2; k++)
      if (pred->successors[k] == target) return k;
   return -1;
}
static void
emit_phi(emit_ctx *c, nir_phi_instr *phi, nir_block *b)
{
   uint32_t db = c->slot_base[phi->def.index];
   if (db == DEAD_PLANE)
      return;
   for (unsigned cc = 0; cc < phi->def.num_components; cc++) {
      nc_movi_zero(&c->code, 0);                 /* accumulator */
      nir_phi_src *ps;
      nir_foreach_phi_src(ps, phi) {
         uint32_t eoff;
         if (c->block_break[ps->pred->index] >= 0 &&
             c->break_acc_off[ps->pred->index] != DEAD_PLANE) {
            /* pred is a loop break block: its per-iteration edge mask is
             * overwritten each masked iteration, so select by the accumulated
             * per-lane "ever broke via here" mask captured at break time */
            eoff = c->break_acc_off[ps->pred->index];
         } else {
            int k = succ_index(ps->pred, b);
            if (k < 0) { efail(c, "phi pred edge"); return; }
            eoff = c->edge_mask_off[ps->pred->index * 2 + k];
         }
         load_plane_base(c, 1, 27, eoff);        /* 0/1 edge mask */
         nc_neg_v(&c->code, 1, 1);               /* all-ones select mask */
         load_plane(c, 2, def_plane(c, ps->src.ssa, cc));
         nc_bsl_v(&c->code, 1, 2, 0);            /* mask ? src : acc */
         nc_orr_v(&c->code, 0, 1, 1);
      }
      store_plane(c, 0, db + cc);
   }
}

/* ---- block entry / edges ------------------------------------------------- */
static void
emit_block_entry(emit_ctx *c, nir_block *b, uint32_t pos)
{
   uint32_t mask_off = c->block_mask_off[b->index];
   int li = c->block_loop[b->index];
   int lx = c->block_loop_exit[b->index];
   if (li >= 0) {
      /* loop header: active lanes still iterating (la), not the OR of preds */
      load_plane_base(c, 1, 27, c->loops[li].la_off);
   } else if (lx >= 0) {
      /* loop exit: every lane that entered the loop (la0) */
      load_plane_base(c, 1, 27, c->loops[lx].la0_off);
   } else if (pos == 0) {
      load_plane_base(c, 1, 27, OFF_ALIVE);      /* start: lane_mask */
   } else {
      nc_movi_zero(&c->code, 1);
      nir_block *pred;
      util_dynarray_foreach(&b->predecessors, nir_block *, pred) {
         int k = succ_index(*pred, b);
         if (k < 0) { efail(c, "pred edge missing"); return; }
         load_plane_base(c, 2, 27, c->edge_mask_off[(*pred)->index * 2 + k]);
         nc_orr_v(&c->code, 1, 1, 2);
      }
   }
   load_plane_base(c, 2, 27, OFF_ALIVE);
   nc_and_v(&c->code, 1, 1, 2);                  /* eff = entry & alive */
   store_plane_base(c, 1, 27, mask_off);
}

static void
emit_block_edges(emit_ctx *c, nir_block *b)
{
   uint32_t mask_off = c->block_mask_off[b->index];
   nir_instr *last = nir_block_last_instr(b);
   nir_jump_instr *jump = (last && last->type == nir_instr_type_jump) ?
                          nir_instr_as_jump(last) : NULL;
   load_plane_base(c, 4, 27, mask_off);          /* eff */

   if (jump && jump->type == nir_jump_return)
      return;                                    /* no outgoing edges */

   nir_def *cond = NULL;
   if (jump && jump->type == nir_jump_goto_if)
      cond = jump->condition.ssa;
   else if (!jump && c->branch_cond_def[b->index])
      cond = c->branch_cond_def[b->index];

   if (cond && b->successors[0] && b->successors[1]) {
      load_plane(c, 5, def_plane(c, cond, 0));   /* bool: 0/1 or 0/~0 (inot) */
      nc_movi_zero(&c->code, 6);
      nc_cmhi(&c->code, 5, 5, 6);               /* unsigned nonzero, including ~0 */
      nc_ushr_imm(&c->code, 5, 5, 31);          /* normalise to 0/1 */
      nc_and_v(&c->code, 6, 4, 5);               /* then = eff & cond */
      store_plane_base(c, 6, 27, c->edge_mask_off[b->index * 2 + 0]);
      nc_bic_v(&c->code, 7, 4, 5);               /* else = eff & ~cond */
      store_plane_base(c, 7, 27, c->edge_mask_off[b->index * 2 + 1]);
#ifdef SJIT_EMIT_TRACE
      /* diagnostic: conditional edge split — eff/cond/then/else lane bits */
      if (b == neonc_trace_edge_block) {
         int li = c->block_in_loop[b->index];
         fprintf(stderr, "[edgecfg] b%u cond=%%%u slot=%u jump=%d\n",
                 b->index, cond->index, c->slot_base[cond->index],
                 (int)(jump ? jump->type : -1));
         neon_loop *L = li >= 0 ? &c->loops[li] : NULL;
         uint32_t planes[4] = {
            c->block_mask_off[b->index],
            c->ssa_start + def_plane(c, cond, 0) * 16,
            c->edge_mask_off[b->index * 2 + 0],
            c->edge_mask_off[b->index * 2 + 1]
         };
         for (int p = 0; p < 4; p++) {
            for (int l = 0; l < 4; l++) {
               load_plane_base(c, 0, 27, planes[p]);   /* reload: dup clobbers v0 */
               nc_umov(&c->code, 9, 0, l);
               nc_dup_w(&c->code, 0, 9);
               if (L) {
                  load_word_base(c, 9, 27, L->cnt_off);
                  nc_mov_imm32(&c->code, 10, L->bound + 1);
                  nc_sub_w(&c->code, 1, 10, 9);
               } else {
                  nc_mov_imm32(&c->code, 1, b->index);
               }
               nc_mov_imm32(&c->code, 0, 3840 + (uint32_t)(li < 0 ? 0 : li) * 32 + p * 8 + l);
               emit_helper(c, SJIT_HLP_TRACE);
            }
         }
      }
#endif
   } else if (b->successors[0]) {
      store_plane_base(c, 4, 27, c->edge_mask_off[b->index * 2 + 0]);
   }
}

/* ---- masked counted-loop control ----------------------------------------- */
/* At a break block: accumulate the per-lane "ever broke via here" mask (used by
 * exit phis to pick each lane's break-time source), then freeze live-out values
 * so a lane breaking this iteration captures its current body-computed results
 * before later masked iterations clobber them. */
static void
emit_loop_freeze(emit_ctx *c, int li, nir_block *b)
{
   neon_loop *L = &c->loops[li];
   load_plane_base(c, 0, 27, c->block_mask_off[b->index]);  /* 0/1 breaking */
   uint32_t acc = c->break_acc_off[b->index];
   if (acc != DEAD_PLANE) {
      load_plane_base(c, 1, 27, acc);
      nc_orr_v(&c->code, 1, 1, 0);             /* acc |= breaking this iter */
      store_plane_base(c, 1, 27, acc);
   }
   if (!L->nliveout) return;
   nc_neg_v(&c->code, 1, 0);                     /* all-ones where breaking */
   for (uint32_t k = 0; k < L->nliveout; k++) {
      nir_def *d = L->liveout[k];
      uint32_t db = c->slot_base[d->index];
      if (db == DEAD_PLANE) continue;
      for (unsigned cc = 0; cc < d->num_components; cc++) {
         load_plane(c, 2, db + cc);
         load_plane_base(c, 3, 27, L->lo_foff[k] + cc * 16);
         nc_orr_v(&c->code, 4, 1, 1);
         nc_bsl_v(&c->code, 4, 2, 3);            /* breaking ? cur : freeze */
         store_plane_base(c, 4, 27, L->lo_foff[k] + cc * 16);
      }
   }
}

/* Emitted immediately before the header block: latch the entering lanes, set
 * the iteration cap, initialise carry phis, and open the hardware loop. */
static void
emit_loop_pre(emit_ctx *c, int li)
{
   neon_loop *L = &c->loops[li];
   int k = succ_index(L->preheader, L->header);
   if (k < 0) { efail(c, "loop preheader edge"); return; }
   load_plane_base(c, 0, 27, c->edge_mask_off[L->preheader->index * 2 + k]);
   store_plane_base(c, 0, 27, L->la0_off);
   store_plane_base(c, 0, 27, L->la_off);
   nc_mov_imm32(&c->code, 9, L->bound);
   store_word_base(c, 9, 27, L->cnt_off);
   /* clear per-break-block accumulated masks before iterating */
   nc_movi_zero(&c->code, 0);
   for (uint32_t bi = 0; bi < c->nblocks; bi++) {
      if (c->block_break[bi] == (int32_t)li && c->break_acc_off[bi] != DEAD_PLANE)
         store_plane_base(c, 0, 27, c->break_acc_off[bi]);
   }
   for (uint32_t i = 0; i < L->ncarry; i++) {
      neon_carry *cy = &L->carry[i];
      uint32_t pb = c->slot_base[cy->phi->index];
      uint32_t ib = c->slot_base[cy->init->index];
      if (pb == DEAD_PLANE || ib == DEAD_PLANE) continue;
      for (unsigned cc = 0; cc < cy->phi->num_components; cc++) {
         load_plane(c, 0, ib + cc);
         store_plane(c, 0, pb + cc);
      }
   }
   L->top_pos = c->code.n;
   load_plane_base(c, 0, 27, L->la_off);
   nc_umov(&c->code, 9, 0, 0);
   nc_umov(&c->code, 10, 0, 1); nc_orr_w(&c->code, 9, 9, 10);
   nc_umov(&c->code, 10, 0, 2); nc_orr_w(&c->code, 9, 9, 10);
   nc_umov(&c->code, 10, 0, 3); nc_orr_w(&c->code, 9, 9, 10);
   L->exit_fix = nc_cbz_w(&c->code, 9);          /* no active lane -> restore */
}

/* Emitted immediately after the latch block: commit carry phis for continuing
 * lanes, advance the active mask and counter, branch back, then restore the
 * frozen live-out values for lanes that broke. */
static void
emit_loop_post(emit_ctx *c, int li)
{
   neon_loop *L = &c->loops[li];
   uint32_t back_off = c->edge_mask_off[L->latch->index * 2 + 0];
#ifdef SJIT_EMIT_TRACE
   /* diagnostic: %1544 plane at latch entry (before carry snapshot/commit) */
   if (li == 0 && c->slot_base[1544] != DEAD_PLANE) {
      for (int l = 0; l < 4; l++) {
         load_plane(c, 0, c->slot_base[1544]);   /* reload: dup clobbers v0 */
         nc_umov(&c->code, 9, 0, l);
         nc_dup_w(&c->code, 0, 9);
         load_word_base(c, 9, 27, L->cnt_off);
         nc_mov_imm32(&c->code, 10, L->bound + 1);
         nc_sub_w(&c->code, 1, 10, 9);
         nc_mov_imm32(&c->code, 0, 3976 + l);
         emit_helper(c, SJIT_HLP_TRACE);
      }
   }
#endif
   /* snapshot carry next sources first (parallel-copy safe) */
   uint32_t sk = 0;
   for (uint32_t i = 0; i < L->ncarry; i++) {
      neon_carry *cy = &L->carry[i];
      uint32_t pb = c->slot_base[cy->phi->index];
      uint32_t nb = c->slot_base[cy->next->index];
      if (pb == DEAD_PLANE || nb == DEAD_PLANE) continue;
      for (unsigned cc = 0; cc < cy->phi->num_components; cc++) {
         load_plane(c, 0, nb + cc);
         store_plane_base(c, 0, 27, c->snap_off + sk * 16);
         sk++;
      }
   }
   load_plane_base(c, 1, 27, back_off);
   nc_neg_v(&c->code, 1, 1);                     /* all-ones where continuing */
   sk = 0;
   for (uint32_t i = 0; i < L->ncarry; i++) {
      neon_carry *cy = &L->carry[i];
      uint32_t pb = c->slot_base[cy->phi->index];
      uint32_t nb = c->slot_base[cy->next->index];
      if (pb == DEAD_PLANE || nb == DEAD_PLANE) continue;
      for (unsigned cc = 0; cc < cy->phi->num_components; cc++) {
         load_plane_base(c, 2, 27, c->snap_off + sk * 16);
         load_plane(c, 3, pb + cc);
         nc_orr_v(&c->code, 4, 1, 1);
         nc_bsl_v(&c->code, 4, 2, 3);            /* continuing ? next : old */
         store_plane(c, 4, pb + cc);
         sk++;
      }
   }
   load_plane_base(c, 0, 27, back_off);
   store_plane_base(c, 0, 27, L->la_off);
#ifdef SJIT_EMIT_TRACE
   if (li == 0) {
      fprintf(stderr, "[slots] loop0 carry slots:");
      for (uint32_t i = 0; i < L->ncarry; i++)
         fprintf(stderr, " %%%u=%u(next %%%u=%u)", L->carry[i].phi->index,
                 c->slot_base[L->carry[i].phi->index], L->carry[i].next->index,
                 c->slot_base[L->carry[i].next->index]);
      fprintf(stderr, "\n[slots] liveout:");
      for (uint32_t k = 0; k < L->nliveout; k++)
         fprintf(stderr, " %%%u=%u", L->liveout[k]->index,
                 c->slot_base[L->liveout[k]->index]);
      fprintf(stderr, "\n[slots] ssa_start=%u snap_off=%u\n", c->ssa_start, c->snap_off);
   }
   /* diagnostic: continuing mask (la next) as 4 lane bits in comp0..3 */
   {
      for (int l = 0; l < 4; l++) {
         load_plane_base(c, 0, 27, back_off);   /* reload: dup clobbers v0 */
         nc_umov(&c->code, 9, 0, l);
         nc_dup_w(&c->code, 0, 9);
         nc_mov_imm32(&c->code, 10, L->bound);
         load_word_base(c, 9, 27, L->cnt_off);
         nc_sub_w(&c->code, 1, 10, 9);
         nc_mov_imm32(&c->code, 0, 3072 + (uint32_t)li * 8 + l);
         emit_helper(c, SJIT_HLP_TRACE);
      }
   }
#endif
   load_word_base(c, 9, 27, L->cnt_off);
   nc_mov_imm32(&c->code, 10, 1);
   nc_sub_w(&c->code, 9, 9, 10);
   store_word_base(c, 9, 27, L->cnt_off);
#ifdef SJIT_EMIT_TRACE
   /* diagnostic: trace each carry's committed value (entering next iter).
    * w0 = tag (loop*256 + carry*4 + comp), w1 = 0-based latch index, v0 = comp.
    * Emitted AFTER all frame updates: the helper clobbers v0-v7/x0-x18. */
   for (uint32_t i = 0; i < L->ncarry; i++) {
      neon_carry *cy = &L->carry[i];
      uint32_t pb = c->slot_base[cy->phi->index];
      if (pb == DEAD_PLANE) continue;
      for (unsigned cc = 0; cc < cy->phi->num_components; cc++) {
         load_word_base(c, 9, 27, L->cnt_off);
         nc_mov_imm32(&c->code, 10, L->bound);
         nc_sub_w(&c->code, 1, 10, 9);
         nc_mov_imm32(&c->code, 0, (uint32_t)li * 256 + i * 4 + cc);
         load_plane(c, 0, pb + cc);
         emit_helper(c, SJIT_HLP_TRACE);
      }
   }
   for (unsigned di = 0; di < neonc_trace_ndefs; di++) {
      nir_def *d = neonc_trace_defs[di];
      if (!d) continue;
      nir_block *db = nir_def_instr(d)->block;
      if (c->block_in_loop[db->index] != li) continue;
      uint32_t pb = c->slot_base[d->index];
      if (pb == DEAD_PLANE) continue;
      for (unsigned cc = 0; cc < d->num_components; cc++) {
         load_word_base(c, 9, 27, L->cnt_off);
         nc_mov_imm32(&c->code, 10, L->bound);
         nc_sub_w(&c->code, 1, 10, 9);
         nc_mov_imm32(&c->code, 0, 4096 + d->index * 4 + cc);
         load_plane(c, 0, pb + cc);
         emit_helper(c, SJIT_HLP_TRACE);
      }
   }
   load_word_base(c, 9, 27, L->cnt_off);   /* trace clobbered w9 */
#endif
   uint32_t back = nc_cbnz_w(&c->code, 9);
   nc_patch_branch(&c->code, back, L->top_pos);
   /* both exit paths (all-broken and cap) land here: restore live-out values */
   nc_patch_branch(&c->code, L->exit_fix, c->code.n);
   if (L->nliveout) {
      load_plane_base(c, 1, 27, L->la0_off);
      load_plane_base(c, 2, 27, L->la_off);
      nc_bic_v(&c->code, 1, 1, 2);               /* broke = la0 & ~la */
      nc_neg_v(&c->code, 1, 1);
      for (uint32_t k = 0; k < L->nliveout; k++) {
         nir_def *d = L->liveout[k];
         uint32_t db = c->slot_base[d->index];
         if (db == DEAD_PLANE) continue;
         for (unsigned cc = 0; cc < d->num_components; cc++) {
            load_plane_base(c, 2, 27, L->lo_foff[k] + cc * 16);
            load_plane(c, 3, db + cc);
            nc_orr_v(&c->code, 4, 1, 1);
            nc_bsl_v(&c->code, 4, 2, 3);         /* broke ? freeze : cur */
            store_plane(c, 4, db + cc);
         }
      }
   }
#ifdef SJIT_EMIT_TRACE
   /* diagnostic: post-restore live-out values (tag 5000 + li*256 + k*4 + cc) */
   if (li == 0) {
      fprintf(stderr, "[restmap] loop0 liveout:");
      for (uint32_t k = 0; k < L->nliveout; k++)
         fprintf(stderr, " k%u=%%%u", k, L->liveout[k]->index);
      fprintf(stderr, "\n");
   }
   for (uint32_t k = 0; k < L->nliveout; k++) {
      nir_def *d = L->liveout[k];
      uint32_t db = c->slot_base[d->index];
      if (db == DEAD_PLANE) continue;
      for (unsigned cc = 0; cc < d->num_components; cc++) {
         nc_mov_imm32(&c->code, 0, 5000 + (uint32_t)li * 256 + k * 4 + cc);
         nc_mov_imm32(&c->code, 1, 0);
         load_plane(c, 0, db + cc);
         emit_helper(c, SJIT_HLP_TRACE);
      }
   }
#endif
}

static void
emit_block(emit_ctx *c, nir_block *b, uint32_t pos)
{
   emit_block_entry(c, b, pos);
   if (c->failed) return;

   /* empty-mask fast path: skip body, zero outgoing edges */
   load_plane_base(c, 1, 27, c->block_mask_off[b->index]);
   nc_umov(&c->code, 9, 1, 0);
   nc_umov(&c->code, 10, 1, 1); nc_orr_w(&c->code, 9, 9, 10);
   nc_umov(&c->code, 10, 1, 2); nc_orr_w(&c->code, 9, 9, 10);
   nc_umov(&c->code, 10, 1, 3); nc_orr_w(&c->code, 9, 9, 10);
   uint32_t skipfix = nc_cbz_w(&c->code, 9);

   nir_instr *instr;
   nir_foreach_instr(instr, b) {
      if (c->failed) return;
      switch (instr->type) {
      case nir_instr_type_alu:
         emit_alu(c, nir_instr_as_alu(instr)); break;
      case nir_instr_type_intrinsic:
         emit_intrinsic(c, nir_instr_as_intrinsic(instr), b); break;
      case nir_instr_type_tex:
         emit_tex(c, nir_instr_as_tex(instr), b); break;
      case nir_instr_type_load_const:
         emit_load_const(c, nir_instr_as_load_const(instr)); break;
      case nir_instr_type_undef:
         emit_undef(c, nir_instr_as_undef(instr)); break;
      case nir_instr_type_phi:
         /* loop-header carry phis are initialised/updated by the loop control,
          * not emitted as ordinary merge phis */
         if (c->block_loop[b->index] < 0)
            emit_phi(c, nir_instr_as_phi(instr), b);
         break;
      case nir_instr_type_jump:
         break;                                  /* handled in edges */
      default:
         efail(c, "unsupported instr type"); break;
      }
   }
   if (c->failed) return;
#ifdef SJIT_EMIT_TRACE
   /* after all instrs (incl. merge phis): helper clobbers v0-v7/x9-x18, but
    * emit_block_edges reloads everything it needs from the frame */
   {
      int hit = (b == neonc_trace_block);
      for (unsigned di = 0; di < neonc_trace_ndefs && !hit; di++) {
         nir_def *d = neonc_trace_defs[di];
         if (d && nir_def_instr(d)->block == b) hit = 1;
      }
      if (hit) {
      for (unsigned di = 0; di < neonc_trace_ndefs; di++) {
         nir_def *d = neonc_trace_defs[di];
         if (!d) continue;
         /* only at the defining block, and only outside loop bodies (the
          * latch trace covers per-iteration values; block-end records here
          * would otherwise collide across iterations) */
         if (nir_def_instr(d)->block != b) continue;
         if (c->block_in_loop[b->index] >= 0) continue;
         uint32_t pb = c->slot_base[d->index];
         if (pb == DEAD_PLANE) continue;
         for (unsigned cc = 0; cc < d->num_components; cc++) {
            nc_mov_imm32(&c->code, 0, 4096 + d->index * 4 + cc);
            nc_mov_imm32(&c->code, 1, 1000 + b->index);
            load_plane(c, 0, pb + cc);
            emit_helper(c, SJIT_HLP_TRACE);
         }
      }
      }
   }
#endif
   if (c->block_break[b->index] >= 0) {
      emit_loop_freeze(c, c->block_break[b->index], b);
#ifdef SJIT_EMIT_TRACE
      /* diagnostic: breaking mask at this break block, per-lane bits */
      {
         int li = c->block_break[b->index];
         neon_loop *L = &c->loops[li];
         for (int l = 0; l < 4; l++) {
            load_plane_base(c, 0, 27, c->block_mask_off[b->index]); /* reload */
            nc_umov(&c->code, 9, 0, l);
            nc_dup_w(&c->code, 0, 9);
            load_word_base(c, 9, 27, L->cnt_off);
            nc_mov_imm32(&c->code, 10, L->bound + 1);
            nc_sub_w(&c->code, 1, 10, 9);
            nc_mov_imm32(&c->code, 0, 3584 + (uint32_t)li * 8 + l);
            emit_helper(c, SJIT_HLP_TRACE);
         }
      }
#endif
   }
#ifdef SJIT_EMIT_TRACE
   /* diagnostic: cond plane value right before edge split (pre-edge), to
    * compare against the latch trace of the same def */
   if (b == neonc_trace_edge_block && c->block_in_loop[b->index] >= 0) {
      int li = c->block_in_loop[b->index];
      neon_loop *L = &c->loops[li];
      nir_def *cond = c->branch_cond_def[b->index];
      nir_instr *last = nir_block_last_instr(b);
      if (last && last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_goto_if)
         cond = nir_instr_as_jump(last)->condition.ssa;
      if (cond) {
         uint32_t pb = c->slot_base[cond->index];
         for (int l = 0; l < 4; l++) {
            load_plane(c, 0, pb);   /* reload: dup below clobbers v0 */
            nc_umov(&c->code, 9, 0, l);
            nc_dup_w(&c->code, 0, 9);
            load_word_base(c, 9, 27, L->cnt_off);
            nc_mov_imm32(&c->code, 10, L->bound + 1);
            nc_sub_w(&c->code, 1, 10, 9);
            nc_mov_imm32(&c->code, 0, 3968 + (uint32_t)li * 8 + l);
            emit_helper(c, SJIT_HLP_TRACE);
         }
      }
   }
#endif
   emit_block_edges(c, b);
   uint32_t endfix = nc_b(&c->code);

   nc_patch_branch(&c->code, skipfix, c->code.n);
   nc_movi_zero(&c->code, 0);
   if (b->successors[0])
    store_plane_base(c, 0, 27, c->edge_mask_off[b->index * 2 + 0]);
   if (b->successors[1])
    store_plane_base(c, 0, 27, c->edge_mask_off[b->index * 2 + 1]);
   nc_patch_branch(&c->code, endfix, c->code.n);
}

/* ---- prologue / epilogue ------------------------------------------------- */
static void
emit_prologue(emit_ctx *c)
{
   nc_stp_fp_pre(&c->code);
   nc_stp_callee_pre(&c->code);                  /* preserve x27/x28 for caller */
   nc_add_x_imm(&c->code, 29, 31, 0);            /* mov x29, sp */
   nc_mov_imm32(&c->code, 9, c->frame_bytes);
   nc_sub_sp_x(&c->code, 9);
   nc_add_x_imm(&c->code, 27, 31, 0);            /* mov x27, sp */
   nc_str_x(&c->code, 0, 27, OFF_ARG0);
   nc_str_x(&c->code, 1, 27, OFF_ARG1);
   nc_str_x(&c->code, 2, 27, OFF_ARG2);
   nc_str_x(&c->code, 3, 27, OFF_ARG3);
   nc_str_w(&c->code, 4, 27, OFF_ARG4);
   nc_str_x(&c->code, 5, 27, OFF_ARG5);

   /* ALIVE = per-lane (lane_mask >> l) & 1 */
   uint32_t mask_off = (c->kind == PGLC_STAGE_VERTEX) ? OFF_ARG3 : OFF_ARG4;
   nc_ldr_w(&c->code, 9, 27, mask_off);
   nc_movi_zero(&c->code, 0);
   for (int l = 0; l < 4; l++) {
      if (l == 0) nc_mov_w(&c->code, 10, 9);
      else nc_lsr_w_imm(&c->code, 10, 9, l);
      nc_and_w_imm1(&c->code, 10, 10);
      nc_ins_w(&c->code, 0, l, 10);
   }
   nc_str_q(&c->code, 0, 27, OFF_ALIVE);
}

static void
emit_epilogue(emit_ctx *c)
{
   if (c->kind == PGLC_STAGE_FRAGMENT) {
      nc_ldr_x(&c->code, 10, 27, OFF_ARG5);      /* alive_out */
      uint32_t nullfix = nc_cbz_x(&c->code, 10);
      load_plane_base(c, 0, 27, OFF_ALIVE);
      nc_umov(&c->code, 9, 0, 0);
      nc_umov(&c->code, 11, 0, 1); nc_lsl_w_imm(&c->code, 11, 11, 1);
      nc_orr_w(&c->code, 9, 9, 11);
      nc_umov(&c->code, 11, 0, 2); nc_lsl_w_imm(&c->code, 11, 11, 2);
      nc_orr_w(&c->code, 9, 9, 11);
      nc_umov(&c->code, 11, 0, 3); nc_lsl_w_imm(&c->code, 11, 11, 3);
      nc_orr_w(&c->code, 9, 9, 11);
      nc_str_w(&c->code, 9, 10, 0);
      nc_patch_branch(&c->code, nullfix, c->code.n);
   }
   nc_add_x_imm(&c->code, 31, 29, 0);            /* mov sp, x29 */
   nc_ldp_callee_post(&c->code);                 /* restore x27/x28 */
   nc_ldp_fp_post(&c->code);
   nc_ret(&c->code);
}

/* ---- public entry -------------------------------------------------------- */
void
sjit_emit_result_free(sjit_emit_result *r)
{
   if (!r) return;
   free(r->code);
   free(r->relocs);
   memset(r, 0, sizeof(*r));
}

bool
sjit_emit_stage(nir_shader *nir, uint32_t kind, sjit_stage_meta *meta,
                sjit_emit_result *out, char *log, size_t logsz)
{
   emit_ctx c;
   memset(&c, 0, sizeof(c));
   memset(out, 0, sizeof(*out));
   c.nir = nir;
   c.kind = kind;
   c.meta = meta;
   c.log = log;
   c.logsz = logsz;
   meta->kind = kind;

   c.impl = nir_shader_get_entrypoint(nir);
   if (!c.impl) { efail(&c, "no entrypoint"); goto fail; }

   build_io_map(&c);
   if (c.failed) goto fail;
   if (!analyze(&c)) goto fail;

   emit_prologue(&c);
   for (uint32_t i = 0; i < c.nrpo && !c.failed; i++) {
      nir_block *b = c.rpo[i].b;
      if (c.block_loop[b->index] >= 0)
         emit_loop_pre(&c, c.block_loop[b->index]);
      if (c.failed) break;
      emit_block(&c, b, i);
      if (c.failed) break;
      if (c.block_latch[b->index])
         emit_loop_post(&c, c.block_in_loop[b->index]);
   }
   if (!c.failed)
      emit_epilogue(&c);
   if (c.failed || c.code.oom) goto fail;

   meta->frame_bytes = c.frame_bytes;
   out->code = c.code.w;
   out->code_words = c.code.n;
   out->relocs = c.relocs;
   out->num_relocs = c.nrelocs;
   out->frame_bytes = c.frame_bytes;
   /* transfer ownership; clear ctx pointers so fail path won't free them */
   c.code.w = NULL;
   c.relocs = NULL;
   goto done;

fail:
   free(c.code.w);
   free(c.relocs);
   memset(out, 0, sizeof(*out));
done:
   free(c.block_mask_off);
   free(c.edge_mask_off);
   free(c.branch_cond_def);
   free(c.block_rpo);
   free(c.rpo);
   free(c.slot_base);
   free(c.slot_nc);
   free(c.use_count);
   free(c.plane_next);
   for (uint32_t li = 0; li < c.nloops; li++) {
      free(c.loops[li].carry);
      free(c.loops[li].liveout);
      free(c.loops[li].lo_foff);
   }
   free(c.loops);
   free(c.block_loop);
   free(c.block_loop_exit);
   free(c.block_break);
   free(c.block_in_loop);
   free(c.block_latch);
   free(c.break_acc_off);
   return !c.failed;
}
