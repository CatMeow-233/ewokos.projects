//! Shared helpers of the integration tests: a deterministic generator of
//! model texts with irregular shapes and special values, and special
//! inputs.
#![allow(dead_code)]

use fnet::parse::format_hex;
use std::fmt::Write;

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    pub fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len())]
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as i64 - 8_388_608) as f32 / 8_388_608.0
    }
    pub fn chance(&mut self, p_percent: usize) -> bool {
        self.below(100) < p_percent
    }
}

/// A finite model value: mostly uniform, sometimes 0, -0, subnormal,
/// tiny, huge or exactly representable small integers.
pub fn coef(r: &mut Rng) -> f32 {
    match r.below(20) {
        0 => 0.0,
        1 => -0.0,
        2 => f32::from_bits(1 + r.below(0x7f_ffff) as u32) * if r.chance(50) { 1.0 } else { -1.0 },
        3 => 3.0e38 * r.unit(),
        4 => 1.0e-30 * r.unit(),
        5 => (r.below(9) as f32) - 4.0,
        _ => 2.0 * r.unit(),
    }
}

/// An input value: mostly uniform in [-2, 2), sometimes special.
pub fn input(r: &mut Rng) -> f32 {
    if r.chance(85) {
        return 2.0 * r.unit();
    }
    r.pick(&[
        0.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        -f32::from_bits(0x0040_0000),
        1.0e-40,
        f32::MIN_POSITIVE,
        3.0e38,
        -3.0e38,
        1.0,
        -1.0,
        0.5,
    ])
}

/// Floats are written in hexadecimal or in the shortest decimal form.
fn num(r: &mut Rng, v: f32, b: &mut String) {
    if r.chance(70) {
        b.push_str(&format_hex(v));
    } else {
        let _ = write!(b, "{:e}", v);
    }
}

pub struct Spec {
    pub n: usize,
    pub k: usize,
    pub m: usize,
    pub dmax: usize,
    pub smax: usize,
    pub zmax: usize,
    /// Percent of gates that list every input (0: none; the random
    /// stream is then the same as without this field).
    pub long: usize,
}

/// A random shape: D 0..16, K 1..64, n 1..100, empty supports, segments of
/// more than 1024 gates now and then.
pub fn spec(r: &mut Rng) -> Spec {
    let n = r.pick(&[1, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 100]);
    match r.below(12) {
        0 => Spec { n, k: r.pick(&[1, 2]), m: r.pick(&[1, 2]), dmax: 16, smax: 1.min(n), zmax: 3.min(n), long: 0 },
        1 => Spec { n, k: r.pick(&[1, 3]), m: 300 + r.below(40), dmax: 4, smax: 2.min(n), zmax: 3.min(n), long: 0 },
        2 => Spec { n, k: r.pick(&[33, 64]), m: 1 + r.below(4), dmax: 6, smax: 6.min(n), zmax: 4.min(n), long: 0 },
        3 => Spec { n, k: 1 + r.below(17), m: 0, dmax: 0, smax: 0, zmax: 0, long: 0 },
        _ => Spec {
            n,
            k: r.pick(&[1, 1, 2, 3, 5, 8, 9, 15, 16, 17, 24]),
            m: 1 + r.below(12),
            dmax: r.pick(&[0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 10]),
            smax: r.pick(&[0, 1, 2, 4, 8, 16]).min(n),
            zmax: r.pick(&[0, 1, 2, 4, 6, 16, 64]).min(n),
            long: 0,
        },
    }
}

/// Text of a random model of the given shape bounds.
pub fn model_text(r: &mut Rng, sp: &Spec) -> String {
    let mut b = String::new();
    let _ = writeln!(b, "fnet 1\ninputs {}\noutputs {}\ntables {}", sp.n, sp.k, sp.m);
    let mut perm: Vec<usize> = (0..sp.n).collect();
    for t in 0..sp.m {
        let d = if sp.dmax == 16 && r.chance(60) { 16 } else { r.below(sp.dmax + 1) };
        let s = if sp.smax == 0 { 0 } else { r.below(sp.smax + 1) };
        let _ = writeln!(b, "table {} depth {} support {}", t, d, s);
        for g in 0..d {
            let nnz = if sp.long > 0 && r.chance(sp.long) {
                sp.n
            } else if r.chance(70) {
                sp.zmax
            } else {
                r.below(sp.zmax + 1)
            };
            let c = if r.chance(20) { 0.0 } else { coef(r) };
            let _ = write!(b, "gate {} ", g);
            num(r, c, &mut b);
            let _ = write!(b, " {}", nnz);
            for i in 0..nnz {
                let j = i + r.below(sp.n - i);
                perm.swap(i, j);
                let _ = write!(b, " {} ", perm[i]);
                let a = coef(r);
                num(r, a, &mut b);
            }
            b.push('\n');
        }
        for i in 0..s {
            let j = i + r.below(sp.n - i);
            perm.swap(i, j);
        }
        let mut sup: Vec<usize> = perm[..s].to_vec();
        sup.sort_unstable();
        b.push_str("support");
        for v in &sup {
            let _ = write!(b, " {}", v);
        }
        b.push('\n');
        for k in 0..(1usize << d) {
            let _ = write!(b, "row {}", k);
            for _ in 0..sp.k * (1 + s) {
                b.push(' ');
                let v = coef(r);
                num(r, v, &mut b);
            }
            b.push('\n');
        }
    }
    b.push_str("end\n");
    b
}

/// Bit identity with NaN == NaN.
pub fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}
