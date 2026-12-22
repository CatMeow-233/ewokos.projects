/*
 * neon_asm.h - minimal aarch64 (A64) instruction encoders for the NEON JIT.
 *
 * Only the subset the emitter needs: integer scalar mov/add/sub/ldp/stp/blr,
 * 4-wide NEON float/int ALU, compares, selects, shifts, lane insert/extract,
 * q-register loads/stores (immediate + register offset) and branches.
 * Every encoder is verified against the clang integrated assembler by the
 * host harness (tools/asmcheck) - do not hand-edit encodings without re-running
 * it.  All vector ops are .4s / .16b (Q=1); lanes are fp32 or u32/i32.
 */
#ifndef NEON_ASM_H
#define NEON_ASM_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct neon_code {
   uint32_t *w;
   uint32_t n, cap;
   int oom;
} neon_code;

static inline void
nc_emit(neon_code *c, uint32_t word)
{
   if (c->n == c->cap) {
      uint32_t ncap = c->cap ? c->cap * 2 : 4096;
      uint32_t *nw = (uint32_t *)realloc(c->w, (size_t)ncap * 4);
      if (!nw) { c->oom = 1; return; }
      c->w = nw; c->cap = ncap;
   }
   c->w[c->n++] = word;
}

/* ---- scalar integer ------------------------------------------------------ */

/* movz/movk Xd|Wd, #imm16, lsl (hw*16) */
static inline void nc_movz_x(neon_code *c, int rd, uint16_t imm, int hw)
{ nc_emit(c, 0xD2800000u | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | rd); }
static inline void nc_movk_x(neon_code *c, int rd, uint16_t imm, int hw)
{ nc_emit(c, 0xF2800000u | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | rd); }
static inline void nc_movz_w(neon_code *c, int rd, uint16_t imm, int hw)
{ nc_emit(c, 0x52800000u | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | rd); }
static inline void nc_movk_w(neon_code *c, int rd, uint16_t imm, int hw)
{ nc_emit(c, 0x72800000u | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | rd); }

/* materialise a 64-bit constant into Xd (movz + up to 3 movk) */
static inline void nc_mov_imm64(neon_code *c, int rd, uint64_t v)
{
   nc_movz_x(c, rd, (uint16_t)(v & 0xFFFF), 0);
   if (v >> 16) nc_movk_x(c, rd, (uint16_t)(v >> 16), 1);
   if (v >> 32) nc_movk_x(c, rd, (uint16_t)(v >> 32), 2);
   if (v >> 48) nc_movk_x(c, rd, (uint16_t)(v >> 48), 3);
}
static inline void nc_mov_imm32(neon_code *c, int rd, uint32_t v)
{
   nc_movz_w(c, rd, (uint16_t)(v & 0xFFFF), 0);
   if (v >> 16) nc_movk_w(c, rd, (uint16_t)(v >> 16), 1);
}

/* mov Xd, Xm (orr xd, xzr, xm) */
static inline void nc_mov_x(neon_code *c, int rd, int rm)
{ nc_emit(c, 0xAA0003E0u | ((uint32_t)rm << 16) | rd); }
/* mov Wd, Wm */
static inline void nc_mov_w(neon_code *c, int rd, int rm)
{ nc_emit(c, 0x2A0003E0u | ((uint32_t)rm << 16) | rd); }
/* mov sp, Xn  (add sp, xn, #0) */
static inline void nc_mov_sp(neon_code *c, int rn)
{ nc_emit(c, 0x91000000u | ((uint32_t)rn << 5) | 31); }

static inline void nc_add_x_imm(neon_code *c, int rd, int rn, uint32_t imm12)
{ nc_emit(c, 0x91000000u | (imm12 << 10) | ((uint32_t)rn << 5) | rd); }
static inline void nc_sub_x_imm(neon_code *c, int rd, int rn, uint32_t imm12)
{ nc_emit(c, 0xD1000000u | (imm12 << 10) | ((uint32_t)rn << 5) | rd); }
static inline void nc_add_x(neon_code *c, int rd, int rn, int rm)
{ nc_emit(c, 0x8B000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rd); }
/* add Xd, Xn, Wm, uxtw (32-bit index zero-extended) */
static inline void nc_add_x_uxtw(neon_code *c, int rd, int rn, int rm)
{ nc_emit(c, 0x8B204000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rd); }
/* sub sp, sp, Xm (extended-register form; Rd=31 is SP here, not ZR) */
static inline void nc_sub_sp_x(neon_code *c, int rm)
{ nc_emit(c, 0xCB206000u | ((uint32_t)rm << 16) | (31u << 5) | 31); }

static inline void nc_and_w_imm1(neon_code *c, int rd, int rn)
{ nc_emit(c, 0x12000000u | ((uint32_t)rn << 5) | rd); } /* and wd, wn, #1 */
static inline void nc_neg_w(neon_code *c, int rd, int rm)
{ nc_emit(c, 0x4B0003E0u | ((uint32_t)rm << 16) | rd); } /* sub wd, wzr, wm */
static inline void nc_lsr_w_imm(neon_code *c, int rd, int rn, int imm)
{ nc_emit(c, 0x53000000u | ((uint32_t)imm << 16) | (31u << 10) | ((uint32_t)rn << 5) | rd); }
static inline void nc_lsl_w_imm(neon_code *c, int rd, int rn, int imm)
{ nc_emit(c, 0x53000000u | ((uint32_t)(32 - imm) << 16) | ((uint32_t)(31 - imm) << 10) | ((uint32_t)rn << 5) | rd); }
static inline void nc_orr_w(neon_code *c, int rd, int rn, int rm)
{ nc_emit(c, 0x2A000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rd); }
static inline void nc_madd_w(neon_code *c, int rd, int rn, int rm, int ra)
{ nc_emit(c, 0x1B000000u | ((uint32_t)rm << 16) | ((uint32_t)ra << 10) | ((uint32_t)rn << 5) | rd); }
/* msub Wd, Wn, Wm, Wa: wd = wa - wn*wm */
static inline void nc_msub_w(neon_code *c, int rd, int rn, int rm, int ra)
{ nc_emit(c, 0x1B008000u | ((uint32_t)rm << 16) | ((uint32_t)ra << 10) | ((uint32_t)rn << 5) | rd); }
static inline void nc_udiv_w(neon_code *c, int rd, int rn, int rm)
{ nc_emit(c, 0x1AC00800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rd); }
static inline void nc_sdiv_w(neon_code *c, int rd, int rn, int rm)
{ nc_emit(c, 0x1AC00C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rd); }
static inline void nc_add_w(neon_code *c, int rd, int rn, int rm)
{ nc_emit(c, 0x0B000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rd); }
static inline void nc_sub_w(neon_code *c, int rd, int rn, int rm)
{ nc_emit(c, 0x4B000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rd); }
static inline void nc_add_w_imm(neon_code *c, int rd, int rn, uint32_t imm12)
{ nc_emit(c, 0x11000000u | (imm12 << 10) | ((uint32_t)rn << 5) | rd); }
/* eor Wd, Wn, Wm */
static inline void nc_eor_w(neon_code *c, int rd, int rn, int rm)
{ nc_emit(c, 0x4A000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rd); }

/* ldr/str Wt|Xt, [Xn, #imm] (unsigned offset, scaled) */
static inline void nc_ldr_w(neon_code *c, int rt, int rn, uint32_t off)
{ nc_emit(c, 0xB9400000u | ((off / 4) << 10) | ((uint32_t)rn << 5) | rt); }
static inline void nc_str_w(neon_code *c, int rt, int rn, uint32_t off)
{ nc_emit(c, 0xB9000000u | ((off / 4) << 10) | ((uint32_t)rn << 5) | rt); }
static inline void nc_ldr_x(neon_code *c, int rt, int rn, uint32_t off)
{ nc_emit(c, 0xF9400000u | ((off / 8) << 10) | ((uint32_t)rn << 5) | rt); }
static inline void nc_str_x(neon_code *c, int rt, int rn, uint32_t off)
{ nc_emit(c, 0xF9000000u | ((off / 8) << 10) | ((uint32_t)rn << 5) | rt); }
/* ldr Wt, [Xn, Xm, lsl #2] (register offset, scaled) */
static inline void nc_ldr_w_reg(neon_code *c, int rt, int rn, int rm)
{ nc_emit(c, 0xB8607800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rt); }
/* ldr/str Wt, [Xn, Xm] (Xm = byte offset, unscaled) */
static inline void nc_ldr_w_byte(neon_code *c, int rt, int rn, int rm)
{ nc_emit(c, 0xB8606800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rt); }
static inline void nc_str_w_byte(neon_code *c, int rt, int rn, int rm)
{ nc_emit(c, 0xB8206800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | rt); }

/* stp x29, x30, [sp, #-16]! / ldp x29, x30, [sp], #16 */
static inline void nc_stp_fp_pre(neon_code *c)
{ nc_emit(c, 0xA9BF7BFDu); }
static inline void nc_ldp_fp_post(neon_code *c)
{ nc_emit(c, 0xA8C17BFDu); }
/* x27/x28 are the kernel's frame/IO base registers; AAPCS64 callee-saved, so
 * they must be preserved for the caller alongside x29/x30. */
static inline void nc_stp_callee_pre(neon_code *c)
{ nc_emit(c, 0xA9BF73FBu); }   /* stp x27, x28, [sp, #-16]! */
static inline void nc_ldp_callee_post(neon_code *c)
{ nc_emit(c, 0xA8C173FBu); }   /* ldp x27, x28, [sp], #16 */
static inline void nc_ret(neon_code *c)
{ nc_emit(c, 0xD65F03C0u); }
static inline void nc_blr(neon_code *c, int rn)
{ nc_emit(c, 0xD63F0000u | ((uint32_t)rn << 5)); }

/* cbz/cbnz Wt, <off words> (off = target - here, signed 19-bit word offset) */
static inline uint32_t nc_cbz_w(neon_code *c, int rt)
{ uint32_t at = c->n; nc_emit(c, 0x34000000u | rt); return at; }
static inline uint32_t nc_cbnz_w(neon_code *c, int rt)
{ uint32_t at = c->n; nc_emit(c, 0x35000000u | rt); return at; }
static inline uint32_t nc_cbz_x(neon_code *c, int rt)
{ uint32_t at = c->n; nc_emit(c, 0xB4000000u | rt); return at; }
static inline uint32_t nc_b(neon_code *c)
{ uint32_t at = c->n; nc_emit(c, 0x14000000u); return at; }
/* b.cond (cond: 0=eq 1=ne 2=hs 3=lo 4=mi 5=pl 6=vs 7=vc 8=hi 9=ls a=ge b=lt c=gt d=le) */
static inline uint32_t nc_bcond(neon_code *c, int cond)
{ uint32_t at = c->n; nc_emit(c, 0x54000000u | cond); return at; }
static inline void nc_patch_branch(neon_code *c, uint32_t at, uint32_t target)
{
   int32_t off = (int32_t)target - (int32_t)at;
   uint32_t w = c->w[at];
   if ((w & 0xFC000000u) == 0x14000000u)          /* b: imm26 */
      c->w[at] = w | ((uint32_t)off & 0x03FFFFFFu);
   else                                          /* cbz/cbnz/b.cond: imm19<<5 */
      c->w[at] = w | (((uint32_t)off & 0x7FFFFu) << 5);
}

/* ---- NEON lane insert / extract / dup ------------------------------------ */

/* dup Vd.4s, Wn */
static inline void nc_dup_w(neon_code *c, int vd, int rn)
{ nc_emit(c, 0x4E040C00u | ((uint32_t)rn << 5) | vd); }
/* dup Vd.4s, Vn.s[lane] */
static inline void nc_dup_lane(neon_code *c, int vd, int rn, int lane)
{ nc_emit(c, 0x4E000400u | (((uint32_t)(lane * 8 + 4)) << 16) | ((uint32_t)rn << 5) | vd); }
/* ins Vd.s[lane], Wn */
static inline void nc_ins_w(neon_code *c, int vd, int lane, int rn)
{ nc_emit(c, 0x4E001C00u | (((uint32_t)(lane * 8 + 4)) << 16) | ((uint32_t)rn << 5) | vd); }
/* ins Vd.s[dst], Vn.s[src] */
static inline void nc_ins_lane(neon_code *c, int vd, int dst, int rn, int src)
{ nc_emit(c, 0x6E000400u | (((uint32_t)(dst * 8 + 4)) << 16) | ((uint32_t)src << 13) | ((uint32_t)rn << 5) | vd); }
/* umov Wd, Vn.s[lane] */
static inline void nc_umov(neon_code *c, int rd, int rn, int lane)
{ nc_emit(c, 0x0E003C00u | (((uint32_t)(lane * 8 + 4)) << 16) | ((uint32_t)rn << 5) | rd); }
/* fmov Sd, Wn / fmov Wd, Sn */
static inline void nc_fmov_s_w(neon_code *c, int sd, int rn)
{ nc_emit(c, 0x1E270000u | ((uint32_t)rn << 5) | sd); }
static inline void nc_fmov_w_s(neon_code *c, int rd, int sn)
{ nc_emit(c, 0x1E260000u | ((uint32_t)sn << 5) | rd); }
/* movi Vd.4s, #0 */
static inline void nc_movi_zero(neon_code *c, int vd)
{ nc_emit(c, 0x4F000400u | vd); }

/* ---- q-register memory ---------------------------------------------------- */

/* ldr/str Qt, [Xn, #imm] (imm multiple of 16, <= 65520) */
static inline void nc_ldr_q(neon_code *c, int vt, int rn, uint32_t off)
{ nc_emit(c, 0x3DC00000u | ((off / 16) << 10) | ((uint32_t)rn << 5) | vt); }
static inline void nc_str_q(neon_code *c, int vt, int rn, uint32_t off)
{ nc_emit(c, 0x3D800000u | ((off / 16) << 10) | ((uint32_t)rn << 5) | vt); }
/* ldr/str Qt, [Xn, Xm] (Xm = byte offset, scaled by 16) */
static inline void nc_ldr_q_reg(neon_code *c, int vt, int rn, int rm)
{ nc_emit(c, 0x3CE06800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | vt); }
static inline void nc_str_q_reg(neon_code *c, int vt, int rn, int rm)
{ nc_emit(c, 0x3CA06800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | vt); }

/* ---- NEON 3-same float (.4s) ---------------------------------------------- */

static inline void nc_fadd(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4E20D400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_fsub(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4EA0D400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_fmul(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6E20DC00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
/* fmla Vd, Vn, Vm: vd += vn*vm */
static inline void nc_fmla(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4E20CC00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_fmin(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4EA0F400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_fmax(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4E20F400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
/* NaN-suppressing min/max (return the non-NaN operand, like C fminf/fmaxf);
 * NIR leaves fmin/fmax NaN behaviour undefined and the engine interpreter
 * uses fminf/fmaxf, so the JIT matches that to never mis-render vs it. */
static inline void nc_fminnm(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4EA0C400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_fmaxnm(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4E20C400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_fdiv(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6E20FC00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }

/* ---- NEON 2-same-misc float ----------------------------------------------- */

static inline void nc_fsqrt(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x6EA1F800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_fabs(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x4EA0F800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_fneg(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x6EA0F800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_frintn(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x4E218800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_frintm(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x4E219800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_frintp(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x4EA18800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_frintz(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x4EA19800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_scvtf(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x4E21D800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_ucvtf(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x6E21D800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_fcvtzs(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x4EA1B800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_fcvtzu(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x6EA1B800u | ((uint32_t)vn << 5) | vd); }

/* ---- NEON compares (result: all-ones / zero per lane) --------------------- */

static inline void nc_fcmeq(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4E20E400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_fcmgt(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6EA0E400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_fcmge(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6E20E400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_cmeq(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6EA08C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_cmgt(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4EA03400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_cmge(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4EA03C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_cmhi(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6EA03400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_cmhs(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6EA03C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
/* cmgt Vd.4s, Vn.4s, #0 */
static inline void nc_cmgt_zero(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x4EA08800u | ((uint32_t)vn << 5) | vd); }
/* cmeq Vd.4s, Vn.4s, #0 */
static inline void nc_cmeq_zero(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x4EA09800u | ((uint32_t)vn << 5) | vd); }

/* ---- NEON bitwise / integer (.16b / .4s) ---------------------------------- */

static inline void nc_and_v(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4E201C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_orr_v(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4EA01C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_eor_v(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6E201C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
/* bic Vd, Vn, Vm: vd = vn & ~vm */
static inline void nc_bic_v(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4E601C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
/* bsl Vd, Vn, Vm: vd = (vn & vd) | (vm & ~vd) - vd holds the mask on entry */
static inline void nc_bsl_v(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6E601C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_not_v(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x6E205800u | ((uint32_t)vn << 5) | vd); }
static inline void nc_add_v(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4EA08400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_sub_v(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6EA08400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_mul_v(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4EA09C00u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
/* neg Vd.4s, Vn.4s (sub vd, vzr, vn) */
static inline void nc_neg_v(neon_code *c, int vd, int vn)
{ nc_emit(c, 0x6EA0B800u | ((uint32_t)vn << 5) | vd); }

/* ---- NEON immediate shifts (.4s) ------------------------------------------ */

/* shl Vd.4s, Vn.4s, #imm (0..31) */
static inline void nc_shl_imm(neon_code *c, int vd, int vn, int imm)
{
   uint32_t v = 32 + imm;
   nc_emit(c, 0x4F005400u | ((v >> 3) << 19) | ((v & 7) << 16) | ((uint32_t)vn << 5) | vd);
}
/* ushr Vd.4s, Vn.4s, #imm (1..32) */
static inline void nc_ushr_imm(neon_code *c, int vd, int vn, int imm)
{
   uint32_t v = 64 - imm;
   nc_emit(c, 0x6F000400u | ((v >> 3) << 19) | ((v & 7) << 16) | ((uint32_t)vn << 5) | vd);
}
/* sshr Vd.4s, Vn.4s, #imm (1..32) */
static inline void nc_sshr_imm(neon_code *c, int vd, int vn, int imm)
{
   uint32_t v = 64 - imm;
   nc_emit(c, 0x4F000400u | ((v >> 3) << 19) | ((v & 7) << 16) | ((uint32_t)vn << 5) | vd);
}
/* shl/usshr by per-lane register count: sshl/usshl Vd, Vn, Vm (negative counts
 * shift the other way; the emitter passes positive counts) */
static inline void nc_sshl(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x4EA04400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }
static inline void nc_ushl(neon_code *c, int vd, int vn, int vm)
{ nc_emit(c, 0x6EA04400u | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | vd); }

#endif /* NEON_ASM_H */