//! AArch64 Advanced SIMD (NEON), 4 lanes.  Bucket lookups and the x fetch
//! of up to 16 entries use the byte table lookups tbl1/tbl2/tbl4 with the
//! byte index 4k + {0, 1, 2, 3}; larger tables use four lane loads.
//!
//! NEON arithmetic is IEEE binary32 (AArch64 Linux runs with FPCR.FZ and
//! FPCR.DN clear), vfmaq_f32 is a fused multiply-add, so the lanes compute
//! exactly the scalar operations.

use super::{entry_points, Isa};
use crate::compiled::{Compiled, Lut};
use crate::Mode;
use std::arch::aarch64::*;

pub(crate) fn available() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

#[derive(Clone, Copy)]
pub(crate) struct Neon;

#[inline(always)]
unsafe fn byte_index(k: uint32x4_t) -> uint8x16_t {
    vreinterpretq_u8_u32(vmlaq_u32(vdupq_n_u32(0x0302_0100), k, vdupq_n_u32(0x0404_0404)))
}

#[inline(always)]
unsafe fn lane_bits() -> uint32x4_t {
    let b: [u32; 4] = [1, 2, 4, 8];
    vld1q_u32(b.as_ptr())
}

impl Isa for Neon {
    const L: usize = 4;
    type F = float32x4_t;
    type I = uint32x4_t;
    type T = [uint8x16_t; 4];

    #[inline(always)]
    unsafe fn splat(v: f32) -> float32x4_t {
        vdupq_n_f32(v)
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> float32x4_t {
        vld1q_f32(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: float32x4_t) {
        vst1q_f32(p, v)
    }
    #[inline(always)]
    unsafe fn load_part(p: *const f32, n: usize) -> float32x4_t {
        let mut b = [0.0f32; 4];
        std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), n);
        vld1q_f32(b.as_ptr())
    }
    #[inline(always)]
    unsafe fn store_part(p: *mut f32, n: usize, v: float32x4_t) {
        let mut b = [0.0f32; 4];
        vst1q_f32(b.as_mut_ptr(), v);
        std::ptr::copy_nonoverlapping(b.as_ptr(), p, n);
    }
    #[inline(always)]
    unsafe fn add(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        vaddq_f32(a, b)
    }
    #[inline(always)]
    unsafe fn mul(a: float32x4_t, b: float32x4_t) -> float32x4_t {
        vmulq_f32(a, b)
    }
    #[inline(always)]
    unsafe fn fma(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
        // vfmaq_f32(c, a, b) = c + a * b, one rounding
        vfmaq_f32(c, a, b)
    }
    #[inline(always)]
    unsafe fn select(m: u32, a: float32x4_t, b: float32x4_t) -> float32x4_t {
        vbslq_f32(vtstq_u32(vdupq_n_u32(m), lane_bits()), a, b)
    }
    #[inline(always)]
    unsafe fn mask_gt0(g: float32x4_t) -> u64 {
        vaddvq_u32(vandq_u32(vcgtq_f32(g, vdupq_n_f32(0.0)), lane_bits())) as u64
    }
    #[inline(always)]
    unsafe fn izero() -> uint32x4_t {
        vdupq_n_u32(0)
    }
    #[inline(always)]
    unsafe fn iload(p: *const i32) -> uint32x4_t {
        vld1q_u32(p as *const u32)
    }
    #[inline(always)]
    unsafe fn set_bit_gt0(k: uint32x4_t, g: float32x4_t, bit: u32) -> uint32x4_t {
        vorrq_u32(k, vandq_u32(vcgtq_f32(g, vdupq_n_f32(0.0)), vdupq_n_u32(1 << bit)))
    }
    #[inline(always)]
    unsafe fn tab_load(kind: Lut, p: *const f32) -> [uint8x16_t; 4] {
        let q = p as *const u8;
        let z = vdupq_n_u8(0);
        match kind {
            Lut::P1 => [vld1q_u8(q), z, z, z],
            Lut::P2 => [vld1q_u8(q), vld1q_u8(q.add(16)), z, z],
            Lut::P4 => [vld1q_u8(q), vld1q_u8(q.add(16)), vld1q_u8(q.add(32)), vld1q_u8(q.add(48))],
            Lut::Bcast | Lut::Gather => [z; 4],
        }
    }
    #[inline(always)]
    unsafe fn tab_from(v: [float32x4_t; 4]) -> [uint8x16_t; 4] {
        [
            vreinterpretq_u8_f32(v[0]),
            vreinterpretq_u8_f32(v[1]),
            vreinterpretq_u8_f32(v[2]),
            vreinterpretq_u8_f32(v[3]),
        ]
    }
    #[inline(always)]
    unsafe fn lut(kind: Lut, t: &[uint8x16_t; 4], p: *const f32, k: uint32x4_t) -> float32x4_t {
        match kind {
            Lut::Bcast => vdupq_n_f32(*p),
            Lut::P1 => vreinterpretq_f32_u8(vqtbl1q_u8(t[0], byte_index(k))),
            Lut::P2 => vreinterpretq_f32_u8(vqtbl2q_u8(uint8x16x2_t(t[0], t[1]), byte_index(k))),
            Lut::P4 => vreinterpretq_f32_u8(vqtbl4q_u8(uint8x16x4_t(t[0], t[1], t[2], t[3]), byte_index(k))),
            Lut::Gather => {
                let mut kb = [0u32; 4];
                vst1q_u32(kb.as_mut_ptr(), k);
                let v = [*p.add(kb[0] as usize), *p.add(kb[1] as usize), *p.add(kb[2] as usize), *p.add(kb[3] as usize)];
                vld1q_f32(v.as_ptr())
            }
        }
    }
}

entry_points!(Neon, crate::Path::Neon, "neon", single, batch);
