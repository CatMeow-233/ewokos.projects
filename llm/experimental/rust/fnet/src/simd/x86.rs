//! x86-64: AVX2 + FMA (8 lanes) and AVX-512F (16 lanes).
//!
//! The AVX-512 part needs Rust 1.89 or later (stabilisation of the
//! AVX-512 intrinsics); build.rs sets `fnet_avx512` only for such
//! compilers, older ones get the AVX2 path alone.

use super::{entry_points, Isa};
use crate::compiled::{Compiled, Lut};
use crate::Mode;
use std::arch::x86_64::*;

pub(crate) fn avx2_available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

pub(crate) fn avx512_available() -> bool {
    #[cfg(fnet_avx512)]
    {
        avx2_available() && is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(fnet_avx512))]
    {
        false
    }
}

/* ---------------- 8x8 transposes (AVX) ---------------- */

/// Transposes the 8x8 block r[c] (row r, column c) into columns.
#[inline(always)]
unsafe fn tr8(r: [__m256; 8]) -> [__m256; 8] {
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);
    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm256_shuffle_ps::<0xee>(t0, t2);
    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm256_shuffle_ps::<0xee>(t1, t3);
    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm256_shuffle_ps::<0xee>(t4, t6);
    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm256_shuffle_ps::<0xee>(t5, t7);
    [
        _mm256_permute2f128_ps::<0x20>(u0, u4),
        _mm256_permute2f128_ps::<0x20>(u1, u5),
        _mm256_permute2f128_ps::<0x20>(u2, u6),
        _mm256_permute2f128_ps::<0x20>(u3, u7),
        _mm256_permute2f128_ps::<0x31>(u0, u4),
        _mm256_permute2f128_ps::<0x31>(u1, u5),
        _mm256_permute2f128_ps::<0x31>(u2, u6),
        _mm256_permute2f128_ps::<0x31>(u3, u7),
    ]
}

/// AoS -> SoA with 8x8 blocks; remainders element by element.
#[inline(always)]
unsafe fn transpose_in_avx(src: *const f32, n: usize, nt: usize, dst: *mut f32, ds: usize) {
    let s8 = nt / 8 * 8;
    let i8 = n / 8 * 8;
    let mut s = 0;
    while s < s8 {
        let mut i = 0;
        while i < i8 {
            let mut r = [_mm256_setzero_ps(); 8];
            for (q, v) in r.iter_mut().enumerate() {
                *v = _mm256_loadu_ps(src.add((s + q) * n + i));
            }
            let c = tr8(r);
            for (q, v) in c.iter().enumerate() {
                _mm256_storeu_ps(dst.add((i + q) * ds + s), *v);
            }
            i += 8;
        }
        for q in 0..8 {
            for i in i8..n {
                *dst.add(i * ds + s + q) = *src.add((s + q) * n + i);
            }
        }
        s += 8;
    }
    for s in s8..nt {
        for i in 0..n {
            *dst.add(i * ds + s) = *src.add(s * n + i);
        }
    }
}

/// SoA -> AoS with 8x8 blocks; remainders element by element.
#[inline(always)]
unsafe fn transpose_out_avx(src: *const f32, ss: usize, k: usize, nt: usize, dst: *mut f32) {
    if k == 1 {
        std::ptr::copy_nonoverlapping(src, dst, nt);
        return;
    }
    let s8 = nt / 8 * 8;
    let o8 = k / 8 * 8;
    let mut s = 0;
    while s < s8 {
        let mut o = 0;
        while o < o8 {
            let mut r = [_mm256_setzero_ps(); 8];
            for (q, v) in r.iter_mut().enumerate() {
                *v = _mm256_loadu_ps(src.add((o + q) * ss + s));
            }
            let c = tr8(r);
            for (q, v) in c.iter().enumerate() {
                _mm256_storeu_ps(dst.add((s + q) * k + o), *v);
            }
            o += 8;
        }
        for q in 0..8 {
            for o in o8..k {
                *dst.add((s + q) * k + o) = *src.add(o * ss + s + q);
            }
        }
        s += 8;
    }
    for s in s8..nt {
        for o in 0..k {
            *dst.add(s * k + o) = *src.add(o * ss + s);
        }
    }
}

/* ---------------- AVX2 ---------------- */

#[derive(Clone, Copy)]
pub(crate) struct Avx2;

impl Isa for Avx2 {
    const L: usize = 8;
    type F = __m256;
    type I = __m256i;
    type T = [__m256; 4];

    #[inline(always)]
    unsafe fn splat(v: f32) -> __m256 {
        _mm256_set1_ps(v)
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> __m256 {
        _mm256_loadu_ps(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: __m256) {
        _mm256_storeu_ps(p, v)
    }
    #[inline(always)]
    unsafe fn load_part(p: *const f32, n: usize) -> __m256 {
        _mm256_maskload_ps(p, lane_mask(n))
    }
    #[inline(always)]
    unsafe fn store_part(p: *mut f32, n: usize, v: __m256) {
        _mm256_maskstore_ps(p, lane_mask(n), v)
    }
    #[inline(always)]
    unsafe fn add(a: __m256, b: __m256) -> __m256 {
        _mm256_add_ps(a, b)
    }
    #[inline(always)]
    unsafe fn mul(a: __m256, b: __m256) -> __m256 {
        _mm256_mul_ps(a, b)
    }
    #[inline(always)]
    unsafe fn fma(a: __m256, b: __m256, c: __m256) -> __m256 {
        _mm256_fmadd_ps(a, b, c)
    }
    #[inline(always)]
    unsafe fn select(m: u32, a: __m256, b: __m256) -> __m256 {
        let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let sel = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(m as i32), bits), bits);
        _mm256_blendv_ps(b, a, _mm256_castsi256_ps(sel))
    }
    #[inline(always)]
    unsafe fn mask_gt0(g: __m256) -> u64 {
        _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(g, _mm256_setzero_ps())) as u32 as u64
    }
    #[inline(always)]
    unsafe fn izero() -> __m256i {
        _mm256_setzero_si256()
    }
    #[inline(always)]
    unsafe fn iload(p: *const i32) -> __m256i {
        _mm256_loadu_si256(p as *const __m256i)
    }
    #[inline(always)]
    unsafe fn set_bit_gt0(k: __m256i, g: __m256, bit: u32) -> __m256i {
        let c = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(g, _mm256_setzero_ps()));
        _mm256_or_si256(k, _mm256_and_si256(c, _mm256_set1_epi32(1 << bit)))
    }
    #[inline(always)]
    unsafe fn tab_load(kind: Lut, p: *const f32) -> [__m256; 4] {
        let z = _mm256_setzero_ps();
        match kind {
            Lut::P1 => [_mm256_loadu_ps(p), z, z, z],
            Lut::P2 => [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)), z, z],
            Lut::P4 => [
                _mm256_loadu_ps(p),
                _mm256_loadu_ps(p.add(8)),
                _mm256_loadu_ps(p.add(16)),
                _mm256_loadu_ps(p.add(24)),
            ],
            Lut::Bcast | Lut::Gather => [z; 4],
        }
    }
    #[inline(always)]
    unsafe fn tab_from(v: [__m256; 4]) -> [__m256; 4] {
        v
    }
    #[inline(always)]
    unsafe fn lut(kind: Lut, t: &[__m256; 4], p: *const f32, k: __m256i) -> __m256 {
        match kind {
            Lut::Bcast => _mm256_broadcast_ss(&*p),
            Lut::P1 => _mm256_permutevar8x32_ps(t[0], k),
            Lut::P2 => {
                let lo = _mm256_permutevar8x32_ps(t[0], k);
                let hi = _mm256_permutevar8x32_ps(t[1], k);
                // bit 3 of k moved to the sign bit selects the upper half
                _mm256_blendv_ps(lo, hi, _mm256_castsi256_ps(_mm256_slli_epi32::<28>(k)))
            }
            Lut::P4 => {
                let b3 = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(k));
                let b4 = _mm256_castsi256_ps(_mm256_slli_epi32::<27>(k));
                let a = _mm256_blendv_ps(
                    _mm256_permutevar8x32_ps(t[0], k),
                    _mm256_permutevar8x32_ps(t[1], k),
                    b3,
                );
                let b = _mm256_blendv_ps(
                    _mm256_permutevar8x32_ps(t[2], k),
                    _mm256_permutevar8x32_ps(t[3], k),
                    b3,
                );
                _mm256_blendv_ps(a, b, b4)
            }
            Lut::Gather => _mm256_i32gather_ps::<4>(p, k),
        }
    }
    #[inline(always)]
    unsafe fn transpose_in(src: *const f32, n: usize, nt: usize, dst: *mut f32, ds: usize) {
        transpose_in_avx(src, n, nt, dst, ds)
    }
    #[inline(always)]
    unsafe fn transpose_out(src: *const f32, ss: usize, k: usize, nt: usize, dst: *mut f32) {
        transpose_out_avx(src, ss, k, nt, dst)
    }
}

#[inline(always)]
unsafe fn lane_mask(n: usize) -> __m256i {
    _mm256_cmpgt_epi32(_mm256_set1_epi32(n as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7))
}

mod avx2_entry {
    use super::*;
    entry_points!(Avx2, crate::Path::Avx2, "avx2,fma", single_avx2, batch_avx2);
}
pub(crate) use avx2_entry::{batch_avx2, single_avx2};

/* ---------------- AVX-512 ---------------- */

// The AVX-512 items are stable since Rust 1.89 (the vector types since
// 1.72), above the crate's rust-version; build.rs enables this block only
// for such compilers, so clippy's MSRV lint does not apply here.
#[cfg(fnet_avx512)]
#[derive(Clone, Copy)]
pub(crate) struct Avx512;

#[cfg(fnet_avx512)]
#[allow(clippy::incompatible_msrv)]
impl Isa for Avx512 {
    const L: usize = 16;
    type F = __m512;
    type I = __m512i;
    type T = [__m512; 4];

    #[inline(always)]
    unsafe fn splat(v: f32) -> __m512 {
        _mm512_set1_ps(v)
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> __m512 {
        _mm512_loadu_ps(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: __m512) {
        _mm512_storeu_ps(p, v)
    }
    #[inline(always)]
    unsafe fn load_part(p: *const f32, n: usize) -> __m512 {
        _mm512_maskz_loadu_ps(((1u32 << n) - 1) as __mmask16, p)
    }
    #[inline(always)]
    unsafe fn store_part(p: *mut f32, n: usize, v: __m512) {
        _mm512_mask_storeu_ps(p, ((1u32 << n) - 1) as __mmask16, v)
    }
    #[inline(always)]
    unsafe fn add(a: __m512, b: __m512) -> __m512 {
        _mm512_add_ps(a, b)
    }
    #[inline(always)]
    unsafe fn mul(a: __m512, b: __m512) -> __m512 {
        _mm512_mul_ps(a, b)
    }
    #[inline(always)]
    unsafe fn fma(a: __m512, b: __m512, c: __m512) -> __m512 {
        _mm512_fmadd_ps(a, b, c)
    }
    #[inline(always)]
    unsafe fn select(m: u32, a: __m512, b: __m512) -> __m512 {
        _mm512_mask_blend_ps(m as __mmask16, b, a)
    }
    #[inline(always)]
    unsafe fn mask_gt0(g: __m512) -> u64 {
        _mm512_cmp_ps_mask::<_CMP_GT_OQ>(g, _mm512_setzero_ps()) as u64
    }
    #[inline(always)]
    unsafe fn izero() -> __m512i {
        _mm512_setzero_si512()
    }
    #[inline(always)]
    unsafe fn iload(p: *const i32) -> __m512i {
        _mm512_loadu_epi32(p)
    }
    #[inline(always)]
    unsafe fn set_bit_gt0(k: __m512i, g: __m512, bit: u32) -> __m512i {
        let m = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(g, _mm512_setzero_ps());
        _mm512_mask_or_epi32(k, m, k, _mm512_set1_epi32(1 << bit))
    }
    #[inline(always)]
    unsafe fn tab_load(kind: Lut, p: *const f32) -> [__m512; 4] {
        let z = _mm512_setzero_ps();
        match kind {
            Lut::P1 => [_mm512_loadu_ps(p), z, z, z],
            Lut::P2 => [_mm512_loadu_ps(p), _mm512_loadu_ps(p.add(16)), z, z],
            Lut::P4 => [
                _mm512_loadu_ps(p),
                _mm512_loadu_ps(p.add(16)),
                _mm512_loadu_ps(p.add(32)),
                _mm512_loadu_ps(p.add(48)),
            ],
            Lut::Bcast | Lut::Gather => [z; 4],
        }
    }
    #[inline(always)]
    unsafe fn tab_from(v: [__m512; 4]) -> [__m512; 4] {
        v
    }
    #[inline(always)]
    unsafe fn lut(kind: Lut, t: &[__m512; 4], p: *const f32, k: __m512i) -> __m512 {
        match kind {
            Lut::Bcast => _mm512_set1_ps(*p),
            Lut::P1 => _mm512_permutexvar_ps(k, t[0]),
            Lut::P2 => _mm512_permutex2var_ps(t[0], k, t[1]),
            Lut::P4 => {
                let lo = _mm512_permutex2var_ps(t[0], k, t[1]);
                let hi = _mm512_permutex2var_ps(t[2], k, t[3]);
                _mm512_mask_blend_ps(_mm512_test_epi32_mask(k, _mm512_set1_epi32(32)), lo, hi)
            }
            Lut::Gather => _mm512_i32gather_ps::<4>(k, p),
        }
    }
    #[inline(always)]
    unsafe fn transpose_in(src: *const f32, n: usize, nt: usize, dst: *mut f32, ds: usize) {
        transpose_in_avx(src, n, nt, dst, ds)
    }
    #[inline(always)]
    unsafe fn transpose_out(src: *const f32, ss: usize, k: usize, nt: usize, dst: *mut f32) {
        transpose_out_avx(src, ss, k, nt, dst)
    }
}

#[cfg(fnet_avx512)]
#[allow(clippy::incompatible_msrv)]
mod avx512_entry {
    use super::*;
    entry_points!(Avx512, crate::Path::Avx512, "avx512f,avx2,fma", single_avx512, batch_avx512);
}
#[cfg(fnet_avx512)]
pub(crate) use avx512_entry::{batch_avx512, single_avx512};
