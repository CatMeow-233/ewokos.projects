/*
 * x86_asm.h - minimal x86-64 / SSE2 byte-stream encoders for the x86 JIT.
 *
 * Only the instruction subset the emitter uses; every encoder is verified
 * against the clang integrated assembler by the host differential harness.
 * SSE2 baseline (x86-64 guarantees it): no SSE4.1 pinsrd/pextrd/pmulld/roundps,
 * no FMA, no AVX.  Variable per-lane dword shifts (pslld/psrld/psrad xmm,xmm)
 * ARE SSE2.  Code is a growable byte buffer; the emitter packs it into the
 * ABI's uint32_t code[] container at the end (little-endian dwords).
 *
 * GPR numbers follow the hardware encoding: rax0 rcx1 rdx2 rbx3 rsp4 rbp5
 * rsi6 rdi7 r8..r15.  XMM numbers 0..15.  Frame base is rbx, scratch pointer
 * base r12 (both callee-saved); r11 is the helper call target.
 */
#ifndef X86_ASM_H
#define X86_ASM_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
   uint8_t *b;
   uint32_t n, cap;
   int oom;
} x86_code;

static inline void
xb(x86_code *c, uint8_t v)
{
   if (c->oom) return;
   if (c->n == c->cap) {
      uint32_t nc = c->cap ? c->cap * 2 : 4096;
      uint8_t *nb = realloc(c->b, nc);
      if (!nb) { c->oom = 1; return; }
      c->b = nb; c->cap = nc;
   }
   c->b[c->n++] = v;
}

static inline void
ximm32(x86_code *c, uint32_t u)
{
   xb(c, (uint8_t)u); xb(c, (uint8_t)(u >> 8));
   xb(c, (uint8_t)(u >> 16)); xb(c, (uint8_t)(u >> 24));
}

static inline void
ximm64(x86_code *c, uint64_t u)
{
   ximm32(c, (uint32_t)u); ximm32(c, (uint32_t)(u >> 32));
}

/* REX: W=64-bit op, R=reg field ext, B=rm/base ext (X unused: no indexed SIB
 * with extended index here).  Emitted only when needed. */
static inline void
xrex(x86_code *c, int w, int r, int b)
{
   uint8_t v = 0x40 | (w ? 8 : 0) | (r >= 8 ? 4 : 0) | (b >= 8 ? 1 : 0);
   if (v != 0x40) xb(c, v);
}

/* ModRM + disp for [base + disp]; base is a GPR number.  r12/rsp (rm=100)
 * needs a SIB byte (no index); rbp/r13 (rm=101) has no mod=00 form. */
static inline void
xmodrm_mem(x86_code *c, int reg, int base, int32_t disp)
{
   int rm = base & 7;
   int mod;
   if (disp == 0 && rm != 5) mod = 0;
   else if (disp >= -128 && disp <= 127) mod = 1;
   else mod = 2;
   xb(c, (uint8_t)((mod << 6) | ((reg & 7) << 3) | rm));
   if (rm == 4) xb(c, 0x24);           /* SIB: scale0, no index, base=r12/rsp */
   if (mod == 1) xb(c, (uint8_t)disp);
   else if (mod == 2) ximm32(c, (uint32_t)disp);
}

static inline void
xmodrm_rr(x86_code *c, int reg, int rm)
{
   xb(c, (uint8_t)(0xC0 | ((reg & 7) << 3) | (rm & 7)));
}

/* ---- GPR ---------------------------------------------------------------- */
static inline void xa_mov_r_imm32(x86_code *c, int r, uint32_t u)
{ xrex(c, 0, 0, r); xb(c, (uint8_t)(0xB8 + (r & 7))); ximm32(c, u); }

static inline void xa_mov_rr64(x86_code *c, int dst, int src)
{ xrex(c, 1, src, dst); xb(c, 0x89); xmodrm_rr(c, src, dst); }

static inline void xa_mov_rr32(x86_code *c, int dst, int src)
{ xrex(c, 0, src, dst); xb(c, 0x89); xmodrm_rr(c, src, dst); }

static inline void xa_load64(x86_code *c, int r, int base, int32_t disp)
{ xrex(c, 1, r, base); xb(c, 0x8B); xmodrm_mem(c, r, base, disp); }

static inline void xa_store64(x86_code *c, int r, int base, int32_t disp)
{ xrex(c, 1, r, base); xb(c, 0x89); xmodrm_mem(c, r, base, disp); }

static inline void xa_load32(x86_code *c, int r, int base, int32_t disp)
{ xrex(c, 0, r, base); xb(c, 0x8B); xmodrm_mem(c, r, base, disp); }

static inline void xa_store32(x86_code *c, int r, int base, int32_t disp)
{ xrex(c, 0, r, base); xb(c, 0x89); xmodrm_mem(c, r, base, disp); }

/* mov r32, [base + idx<<scale] (SIB; base r12, idx any non-rsp GPR) */
static inline void xa_load32_sib(x86_code *c, int r, int base, int idx, int scale)
{
   xrex(c, 0, r, base);
   xb(c, 0x8B);
   xb(c, (uint8_t)((r & 7) << 3 | 4));            /* mod00, rm=100 -> SIB */
   xb(c, (uint8_t)((scale << 6) | ((idx & 7) << 3) | (base & 7)));
}

static inline void xa_lea(x86_code *c, int r, int base, int32_t disp)
{ xrex(c, 1, r, base); xb(c, 0x8D); xmodrm_mem(c, r, base, disp); }

/* ALU r32 <- r32: op is the MR opcode (add01 sub29 and21 or09 xor31 cmp39) */
static inline void xa_alu_rr32(x86_code *c, uint8_t op, int dst, int src)
{ xrex(c, 0, src, dst); xb(c, op); xmodrm_rr(c, src, dst); }

static inline void xa_add_rr64(x86_code *c, int dst, int src)
{ xrex(c, 1, src, dst); xb(c, 0x01); xmodrm_rr(c, src, dst); }

/* grp1 r32, imm8: /0 add, /5 sub, /7 cmp */
static inline void xa_alu_r_imm8(x86_code *c, int ext, int r, int8_t imm)
{ xrex(c, 0, 0, r); xb(c, 0x83); xmodrm_rr(c, ext, r); xb(c, (uint8_t)imm); }

/* shift r32, imm8: /4 shl, /5 shr, /7 sar */
static inline void xa_shift_r_imm8(x86_code *c, int ext, int r, uint8_t imm)
{ xrex(c, 0, 0, r); xb(c, 0xC1); xmodrm_rr(c, ext, r); xb(c, imm); }

static inline void xa_imul_rr32(x86_code *c, int dst, int src)
{ xrex(c, 0, dst, src); xb(c, 0x0F); xb(c, 0xAF); xmodrm_rr(c, dst, src); }

/* unsigned edx:eax / r32 (F7 /6); signed F7 /7; cdq 99 */
static inline void xa_div32(x86_code *c, int r)
{ xrex(c, 0, 0, r); xb(c, 0xF7); xmodrm_rr(c, 6, r); }
static inline void xa_idiv32(x86_code *c, int r)
{ xrex(c, 0, 0, r); xb(c, 0xF7); xmodrm_rr(c, 7, r); }
static inline void xa_cdq(x86_code *c) { xb(c, 0x99); }

static inline void xa_test_rr32(x86_code *c, int a, int b)
{ xrex(c, 0, b, a); xb(c, 0x85); xmodrm_rr(c, b, a); }
static inline void xa_test_rr64(x86_code *c, int a, int b)
{ xrex(c, 1, b, a); xb(c, 0x85); xmodrm_rr(c, b, a); }

/* branches: rel32 with placeholder; return the byte offset of the rel32
 * field; xa_patch_branch resolves it against a byte position target. */
static inline uint32_t xa_jz(x86_code *c)
{ xb(c, 0x0F); xb(c, 0x84); uint32_t at = c->n; ximm32(c, 0); return at; }
static inline uint32_t xa_jnz(x86_code *c)
{ xb(c, 0x0F); xb(c, 0x85); uint32_t at = c->n; ximm32(c, 0); return at; }
static inline uint32_t xa_jmp(x86_code *c)
{ xb(c, 0xE9); uint32_t at = c->n; ximm32(c, 0); return at; }
static inline void xa_patch_branch(x86_code *c, uint32_t at, uint32_t target)
{
   if (c->oom) return;
   uint32_t rel = target - (at + 4);
   memcpy(c->b + at, &rel, 4);
}

static inline void xa_push(x86_code *c, int r)
{ if (r >= 8) xb(c, 0x41); xb(c, (uint8_t)(0x50 + (r & 7))); }
static inline void xa_pop(x86_code *c, int r)
{ if (r >= 8) xb(c, 0x41); xb(c, (uint8_t)(0x58 + (r & 7))); }
static inline void xa_ret(x86_code *c) { xb(c, 0xC3); }

/* helper call: movabs r11, imm64 (49 BB) then call r11 (41 FF D3).
 * Returns the BYTE offset of the imm64 (the reloc target). */
static inline uint32_t xa_movabs_r11(x86_code *c, uint64_t imm)
{
   xb(c, 0x49); xb(c, 0xBB);
   uint32_t at = c->n; ximm64(c, imm); return at;
}
static inline void xa_call_r11(x86_code *c)
{ xb(c, 0x41); xb(c, 0xFF); xb(c, 0xD3); }

/* ---- SSE2 --------------------------------------------------------------- */
/* prefix: 0 none, 0x66, 0xF2, 0xF3.  reg-reg form. */
static inline void xa_sse(x86_code *c, uint8_t pfx, uint8_t op, int dst, int src)
{
   if (pfx) xb(c, pfx);
   xrex(c, 0, dst, src);
   xb(c, 0x0F); xb(c, op); xmodrm_rr(c, dst, src);
}
/* reg <- [base+disp] (load) or [base+disp] <- reg (store, op_store) */
static inline void xa_sse_ld(x86_code *c, uint8_t pfx, uint8_t op,
                             int v, int base, int32_t disp)
{
   if (pfx) xb(c, pfx);
   xrex(c, 0, v, base);
   xb(c, 0x0F); xb(c, op); xmodrm_mem(c, v, base, disp);
}
static inline void xa_sse_st(x86_code *c, uint8_t pfx, uint8_t op,
                             int v, int base, int32_t disp)
{
   if (pfx) xb(c, pfx);
   xrex(c, 0, v, base);
   xb(c, 0x0F); xb(c, op); xmodrm_mem(c, v, base, disp);
}

static inline void xa_movaps_rr(x86_code *c, int d, int s)
{ xa_sse(c, 0, 0x28, d, s); }
static inline void xa_movaps_ld(x86_code *c, int v, int base, int32_t disp)
{ xa_sse_ld(c, 0, 0x28, v, base, disp); }
static inline void xa_movaps_st(x86_code *c, int v, int base, int32_t disp)
{ xa_sse_st(c, 0, 0x29, v, base, disp); }
static inline void xa_movups_ld(x86_code *c, int v, int base, int32_t disp)
{ xa_sse_ld(c, 0, 0x10, v, base, disp); }
static inline void xa_movups_st(x86_code *c, int v, int base, int32_t disp)
{ xa_sse_st(c, 0, 0x11, v, base, disp); }

static inline void xa_movd_to_x(x86_code *c, int v, int r)
{ xa_sse(c, 0x66, 0x6E, v, r); }
static inline void xa_movd_from_x(x86_code *c, int r, int v)
{ xa_sse(c, 0x66, 0x7E, v, r); }

static inline void xa_addps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x58, d, s); }
static inline void xa_subps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x5C, d, s); }
static inline void xa_mulps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x59, d, s); }
static inline void xa_divps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x5E, d, s); }
static inline void xa_minps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x5D, d, s); }
static inline void xa_maxps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x5F, d, s); }
static inline void xa_sqrtps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x51, d, s); }
static inline void xa_andps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x54, d, s); }
static inline void xa_andnps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x55, d, s); }
static inline void xa_orps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x56, d, s); }
static inline void xa_xorps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x57, d, s); }

/* cmpps predicates */
#define X86_CMP_EQ    0
#define X86_CMP_LT    1
#define X86_CMP_LE    2
#define X86_CMP_UNORD 3
#define X86_CMP_NEQ   4
#define X86_CMP_NLT   5   /* >= or unordered */
#define X86_CMP_NLE   6   /* >  or unordered */
#define X86_CMP_ORD   7
static inline void xa_cmpps(x86_code *c, int d, int s, uint8_t pred)
{ xa_sse(c, 0, 0xC2, d, s); xb(c, pred); }

static inline void xa_pxor(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xEF, d, s); }
static inline void xa_pand(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xDB, d, s); }
static inline void xa_pandn(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xDF, d, s); }
static inline void xa_por(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xEB, d, s); }
static inline void xa_paddd(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xFE, d, s); }
static inline void xa_psubd(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xFA, d, s); }
static inline void xa_pcmpeqd(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0x76, d, s); }
static inline void xa_pcmpgtd(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0x66, d, s); }
static inline void xa_pmuludq(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xF4, d, s); }

/* variable per-lane dword shifts (SSE2): count from the low dword lanes */
static inline void xa_pslld_rr(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xF2, d, s); }
static inline void xa_psrld_rr(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xD2, d, s); }
static inline void xa_psrad_rr(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0xE2, d, s); }

/* immediate shifts: 66 0F 72 /6 pslld, /2 psrld, /4 psrad;
 *                   66 0F 73 /6 psllq, /2 psrlq, /7 pslldq, /3 psrldq */
static inline void xa_shiftq_imm(x86_code *c, int ext, int v, uint8_t imm)
{ xa_sse(c, 0x66, 0x73, ext, v); xb(c, imm); }
static inline void xa_shiftd_imm(x86_code *c, int ext, int v, uint8_t imm)
{ xa_sse(c, 0x66, 0x72, ext, v); xb(c, imm); }
static inline void xa_pslld_imm(x86_code *c, int v, uint8_t i) { xa_shiftd_imm(c, 6, v, i); }
static inline void xa_psrld_imm(x86_code *c, int v, uint8_t i) { xa_shiftd_imm(c, 2, v, i); }
static inline void xa_psrad_imm(x86_code *c, int v, uint8_t i) { xa_shiftd_imm(c, 4, v, i); }
static inline void xa_psrlq_imm(x86_code *c, int v, uint8_t i) { xa_shiftq_imm(c, 2, v, i); }
static inline void xa_psllq_imm(x86_code *c, int v, uint8_t i) { xa_shiftq_imm(c, 6, v, i); }
static inline void xa_psrldq_imm(x86_code *c, int v, uint8_t i) { xa_shiftq_imm(c, 3, v, i); }

static inline void xa_pshufd(x86_code *c, int d, int s, uint8_t imm)
{ xa_sse(c, 0x66, 0x70, d, s); xb(c, imm); }

static inline void xa_cvttps2dq(x86_code *c, int d, int s) { xa_sse(c, 0xF3, 0x5B, d, s); }
static inline void xa_cvtps2dq(x86_code *c, int d, int s) { xa_sse(c, 0x66, 0x5B, d, s); }
static inline void xa_cvtdq2ps(x86_code *c, int d, int s) { xa_sse(c, 0, 0x5B, d, s); }

#endif /* X86_ASM_H */