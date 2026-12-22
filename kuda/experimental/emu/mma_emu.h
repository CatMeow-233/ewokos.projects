/*
 * mma_emu.h - exact host emulation of the integer warp MMA instructions the
 * ops_x GPU bodies use (kuda/experimental/ops/x_gpu.h):
 *
 *   mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32   (MMA_U4S4_16864)
 *   mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32   (MMA_U8S8_16832)
 *   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32   (MMA_S8S8_16832)
 *
 * D = A * B + C over the integers, accumulated modulo 2^32 (no .satfinite),
 * which is what the instruction computes.  The fragment layout is the one of
 * the PTX ISA ("Matrix Fragments for mma.m16n8k32" and "... m16n8k64", for
 * the 8-bit and 4-bit integer types).  With gid = lane >> 2 and
 * tig = lane & 3, E = elements per 32-bit register (4 for 8-bit, 8 for
 * 4-bit types) and K = 32 or 64:
 *
 *   A (16 x K, row): registers a0..a3, element j of a register sits in bits
 *       [j*b, j*b + b) (b = 8 or 4, j = 0 in the least significant bits)
 *       row = gid + 8 * (r & 1)
 *       col = tig * E + j + (K / 2) * (r >> 1)
 *   B (K x 8, col): registers b0, b1
 *       row = tig * E + j + (K / 2) * r,  col = gid
 *   C, D (16 x 8, s32): registers c0..c3
 *       row = gid + 8 * (r >> 1),  col = 2 * tig + (r & 1)
 *
 * This header is self-contained C++ (no emulator state): mma_warp() takes the
 * fragments of all 32 lanes and returns all 32 result fragments.
 */
#ifndef KUDA_MMA_EMU_H
#define KUDA_MMA_EMU_H

#include <stdint.h>

namespace emu {

enum mma_kind { MMA_U4S4_16864 = 1, MMA_U8S8_16832 = 2, MMA_S8S8_16832 = 3 };

struct mma_shape {
    int k;      /* K of the instruction */
    int bits;   /* element width of A and B */
    int a_sgn;  /* A elements signed */
    int b_sgn;  /* B elements signed */
};

static inline mma_shape mma_shape_of(int kind)
{
    switch (kind) {
    case MMA_U4S4_16864: return mma_shape{64, 4, 0, 1};
    case MMA_U8S8_16832: return mma_shape{32, 8, 0, 1};
    case MMA_S8S8_16832: return mma_shape{32, 8, 1, 1};
    default: return mma_shape{0, 0, 0, 0};
    }
}

/* element j (0 = least significant) of a 32-bit register */
static inline int32_t mma_elem(uint32_t reg, int j, int bits, int sgn)
{
    uint32_t m = (1u << bits) - 1u;
    uint32_t v = (reg >> (j * bits)) & m;
    if (sgn && (v >> (bits - 1)))
        return (int32_t)v - (int32_t)(1u << bits);
    return (int32_t)v;
}

/* Gathers the 32 lanes' fragments into full matrices and multiplies. */
static inline void mma_warp(int kind, const uint32_t a[32][4], const uint32_t b[32][2],
                            const int32_t c[32][4], int32_t d[32][4])
{
    mma_shape s = mma_shape_of(kind);
    const int K = s.k, E = 32 / s.bits;
    int32_t A[16][64], B[64][8];
    uint32_t C[16][8];
    for (int lane = 0; lane < 32; lane++) {
        int gid = lane >> 2, tig = lane & 3;
        for (int r = 0; r < 4; r++)
            for (int j = 0; j < E; j++)
                A[gid + 8 * (r & 1)][tig * E + j + (K / 2) * (r >> 1)] =
                    mma_elem(a[lane][r], j, s.bits, s.a_sgn);
        for (int r = 0; r < 2; r++)
            for (int j = 0; j < E; j++)
                B[tig * E + j + (K / 2) * r][gid] = mma_elem(b[lane][r], j, s.bits, s.b_sgn);
        for (int r = 0; r < 4; r++)
            C[gid + 8 * (r >> 1)][2 * tig + (r & 1)] = (uint32_t)c[lane][r];
    }
    for (int m = 0; m < 16; m++)
        for (int n = 0; n < 8; n++) {
            uint32_t acc = C[m][n];
            for (int k = 0; k < K; k++)
                acc += (uint32_t)(A[m][k] * B[k][n]); /* |A*B| < 2^15: exact */
            C[m][n] = acc;
        }
    for (int lane = 0; lane < 32; lane++) {
        int gid = lane >> 2, tig = lane & 3;
        for (int r = 0; r < 4; r++)
            d[lane][r] = (int32_t)C[gid + 8 * (r >> 1)][2 * tig + (r & 1)];
    }
}

} /* namespace emu */

#endif /* KUDA_MMA_EMU_H */
