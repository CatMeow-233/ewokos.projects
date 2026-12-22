//! Vector kernels shared by all instruction sets, written once against the
//! small [`Isa`] trait and instantiated inside `#[target_feature]` entry
//! points (all helpers are `#[inline(always)]`, so they are compiled with
//! the entry point's features).
//!
//! Exactness: every lane performs exactly the scalar operations of fnet.h
//! section 2 for its own gate (single-input path) or its own sample (batch
//! path), in the same order; lanes never mix.  Vectorising across gates,
//! tables or samples therefore changes nothing in the rounding.  The final
//! per-output sum over the tables is done in table order.
//!
//! Where the time goes (x86-64 host with AVX-512, shared with other jobs;
//! `fnet-rs bench`, minima over repeated runs, details in the crate
//! README):
//! * Batch: each gate term is one broadcast coefficient and U FMAs (or
//!   U mul + U add) on contiguous lane loads; the inner loop is bound by
//!   the FMA ports, so a kernel specialised for one model would only drop
//!   the index load and multiply per term (not offered).  The bucket lookup
//!   dominates once K * (1 + S) is large.  A register permute of the 2^D
//!   bucket values (vpermps / vpermi2ps / tbl) beat the hardware gather:
//!   64->3 (D = 6) fused batch, AVX-512, 65-74 ns per sample with the
//!   two-vpermi2ps-and-blend lookup, 125-170 ns with gathers
//!   (`--perm-max 32`).  Gathers are used only above 4 * L entries.
//!   Unroll: 4 vectors per tile was faster than 2 on AVX-512 in all three
//!   bench shapes, mixed on AVX2 (16 registers), hence 4 / 2.
//! * Single input: the gate phase is a few vector steps; the cost is in the
//!   per-table work and in the sequential sum over the tables, which no
//!   vectorisation can shorten without changing the result.  Accumulating
//!   that sum through y in memory (as fnet_eval does) adds a store-to-load
//!   round trip per table; keeping it in registers, fetching the support
//!   values once per segment and making S a compile-time constant brought
//!   the 16->1 single evaluation from about twice the time of the generated
//!   C code to about 1.3 times.
//! * Denormals: results must be bit-identical, so FTZ / DAZ stay off.

// Index loops over the small per-tile arrays ([F; U], [f32; KC]) mirror
// the lane arithmetic and read more clearly than zipped iterators.
#![allow(clippy::needless_range_loop)]

use crate::compiled::{BatchVals, Compiled, GateBlocks, Lut, PTab, Path, Seg, SEG_SUP, SEG_WORDS};
use crate::model::madd;
use crate::Mode;

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;

/// The vector operations the kernels need.  All functions are unsafe:
/// the caller guarantees that the instruction set is available and that
/// pointers are valid for the lanes they touch.
pub(crate) trait Isa: Copy {
    const L: usize;
    type F: Copy;
    type I: Copy;
    /// Table registers of a lookup (up to 4 vectors).
    type T: Copy;

    unsafe fn splat(v: f32) -> Self::F;
    unsafe fn load(p: *const f32) -> Self::F;
    unsafe fn store(p: *mut f32, v: Self::F);
    /// Loads lanes 0..n (n < L), the others are 0.
    unsafe fn load_part(p: *const f32, n: usize) -> Self::F;
    /// Stores lanes 0..n (n < L).
    unsafe fn store_part(p: *mut f32, n: usize, v: Self::F);
    unsafe fn add(a: Self::F, b: Self::F) -> Self::F;
    unsafe fn mul(a: Self::F, b: Self::F) -> Self::F;
    /// a * b + c with one rounding.
    unsafe fn fma(a: Self::F, b: Self::F, c: Self::F) -> Self::F;
    /// Lanes whose bit is set in `m` from `a`, the others from `b`.
    unsafe fn select(m: u32, a: Self::F, b: Self::F) -> Self::F;
    /// Bit l set iff lane l of g is > +0 (ordered: NaN gives 0).
    unsafe fn mask_gt0(g: Self::F) -> u64;
    unsafe fn izero() -> Self::I;
    unsafe fn iload(p: *const i32) -> Self::I;
    /// k | ((g > +0) << bit), per lane.
    unsafe fn set_bit_gt0(k: Self::I, g: Self::F, bit: u32) -> Self::I;
    /// Loads the table registers of a permute lookup of the given kind.
    unsafe fn tab_load(kind: Lut, p: *const f32) -> Self::T;
    /// Table registers made of up to four float vectors.
    unsafe fn tab_from(v: [Self::F; 4]) -> Self::T;
    /// Table registers holding x[0..n) (n <= 4L), the other lanes 0: the x
    /// fetch of the single-input path, without a copy through memory.
    #[inline(always)]
    unsafe fn tab_load_x(x: *const f32, n: usize) -> Self::T {
        let l = Self::L;
        let mut r = [Self::splat(0.0); 4];
        for (q, v) in r.iter_mut().enumerate() {
            let lo = q * l;
            if n >= lo + l {
                *v = Self::load(x.add(lo));
            } else if n > lo {
                *v = Self::load_part(x.add(lo), n - lo);
            }
        }
        Self::tab_from(r)
    }
    /// Lookup t[k] per lane (k below the kind's entry count; for Gather
    /// the values are read from p, for Bcast p[0] is returned).
    unsafe fn lut(kind: Lut, t: &Self::T, p: *const f32, k: Self::I) -> Self::F;

    /// AoS -> SoA: rows `nt` (<= tile) of `n` floats at src, to
    /// dst[i * ds + s].
    #[inline(always)]
    unsafe fn transpose_in(src: *const f32, n: usize, nt: usize, dst: *mut f32, ds: usize) {
        for s in 0..nt {
            for i in 0..n {
                *dst.add(i * ds + s) = *src.add(s * n + i);
            }
        }
    }
    /// SoA -> AoS: src[o * ss + s] to dst[s * k + o].
    #[inline(always)]
    unsafe fn transpose_out(src: *const f32, ss: usize, k: usize, nt: usize, dst: *mut f32) {
        for s in 0..nt {
            for o in 0..k {
                *dst.add(s * k + o) = *src.add(o * ss + s);
            }
        }
    }
}

#[inline(always)]
unsafe fn vmadd<I: Isa, const FUSED: bool>(a: I::F, x: I::F, g: I::F) -> I::F {
    if FUSED {
        I::fma(a, x, g)
    } else {
        I::add(g, I::mul(a, x))
    }
}

/// Lut kinds as const generic parameters (stable const generics take
/// integers only).
pub(crate) const K_BCAST: u8 = 0;
pub(crate) const K_P1: u8 = 1;
pub(crate) const K_P2: u8 = 2;
pub(crate) const K_P4: u8 = 3;
pub(crate) const K_GATHER: u8 = 4;

#[inline(always)]
pub(crate) const fn lut_of(k: u8) -> Lut {
    match k {
        K_BCAST => Lut::Bcast,
        K_P1 => Lut::P1,
        K_P2 => Lut::P2,
        K_P4 => Lut::P4,
        _ => Lut::Gather,
    }
}

/// Floats of the per-chunk table results of the single-input path.
const TV: usize = 2048;

/// Single-input kernel.
///
/// Per segment: (1) all gates as L-lane vectors (each lane one gate, its
/// terms in listed order), the comparison bits collected in a small bit
/// array; (2) for a chunk of tables, every table's K results
/// t = b + sum_j w_j x_j from its bucket row, independent of each other
/// (vectors across the outputs for K >= vec_out_min_k, scalars below);
/// (3) the per-output sum over the tables in table order, kept in
/// registers.  Step (3) is the only sequential part; accumulating through
/// y in memory instead (as fnet_eval does) adds a store-to-load round trip
/// per table to that chain.
///
/// # Safety
/// The ISA must be available; x has n_in readable floats, y n_out
/// writable floats; `gb` belongs to `c` and has lane width I::L.
#[inline(always)]
pub(crate) unsafe fn single_kernel<I: Isa, const FUSED: bool>(
    c: &Compiled,
    gb: &GateBlocks,
    x: *const f32,
    y: *mut f32,
) {
    if c.tabs.is_empty() {
        for o in 0..c.n_out {
            *y.add(o) = 0.0;
        }
        return;
    }
    match gb.xkind {
        Lut::Gather => single_xk::<I, FUSED, K_GATHER>(c, gb, x, y),
        Lut::P4 => single_xk::<I, FUSED, K_P4>(c, gb, x, y),
        Lut::P2 => single_xk::<I, FUSED, K_P2>(c, gb, x, y),
        _ => single_xk::<I, FUSED, K_P1>(c, gb, x, y),
    }
}

#[inline(always)]
unsafe fn single_xk<I: Isa, const FUSED: bool, const XK: u8>(
    c: &Compiled,
    gb: &GateBlocks,
    x: *const f32,
    y: *mut f32,
) {
    let l = I::L;
    let kk = c.n_out;
    let xk = lut_of(XK);
    // x as permute table registers (zero padded) unless gathered
    let xt = if XK == K_GATHER { I::tab_load(Lut::Bcast, x) } else { I::tab_load_x(x, c.n_in) };
    let cp = gb.c.as_ptr();
    let ap = gb.a.as_ptr();
    let ip = gb.idx.as_ptr();
    let full = (1u32 << l) - 1;
    let vec_out = kk >= c.tuning.vec_out_min_k;
    let mut xsb = std::mem::MaybeUninit::<[f32; SEG_SUP + 16]>::uninit();
    let mut xsh: Vec<f32> = Vec::new();
    for seg in &gb.segs {
        // (1) gates
        let mut bits = [0u64; SEG_WORDS + 2];
        for b in seg.b0..seg.b1 {
            let mut g = I::load(cp.add(b * l));
            let (s0, s1) = *gb.steps.get_unchecked(b);
            for st in s0 as usize..s1 as usize {
                let xv = I::lut(xk, &xt, x, I::iload(ip.add(st * l)));
                let gn = vmadd::<I, FUSED>(I::load(ap.add(st * l)), xv, g);
                let m = *gb.active.get_unchecked(st);
                g = if m == full { gn } else { I::select(m, gn, g) };
            }
            let (r0, r1) = *gb.tail_rng.get_unchecked(b);
            if r0 != r1 {
                g = tails::<I, FUSED>(c, gb, r0 as usize, r1 as usize, x, g);
            }
            let lb = (b - seg.b0) * l;
            bits[lb / 64] |= I::mask_gt0(g) << (lb % 64);
        }
        // (2) the support values x[S_t[j]] of the segment, contiguous
        let nxs = seg.xs1 - seg.xs0;
        let xsp: *mut f32 = if nxs <= SEG_SUP {
            xsb.as_mut_ptr() as *mut f32
        } else {
            xsh.resize(nxs + l, 0.0);
            xsh.as_mut_ptr()
        };
        let sip = c.sup_idx.as_ptr().add(seg.xs0);
        let mut i = 0usize;
        while i < nxs {
            // sup_idx is padded, so a whole vector is always readable
            I::store(xsp.add(i), I::lut(xk, &xt, x, I::iload(sip.add(i))));
            i += l;
        }
        // (3) the tables' bucket rows and the sum over the tables
        let first = seg.t0 == 0;
        let o = Out { c, gb, bits: &bits, xs: xsp, y };
        if !vec_out && kk <= 3 {
            match kk {
                1 => o.scalar::<I, FUSED, 1>(seg, first),
                2 => o.scalar::<I, FUSED, 2>(seg, first),
                _ => o.scalar::<I, FUSED, 3>(seg, first),
            }
        } else if vec_out && kk <= l {
            o.vec1::<I, FUSED>(seg, first);
        } else {
            o.buffered::<I, FUSED>(seg, first, vec_out);
        }
    }
}

/// The scalar tails of one block: each listed lane continues its gate
/// with the remaining terms, in listed order, with the same operations as
/// the vector steps.
///
/// # Safety
/// As [`single_kernel`]; `r0..r1` is a tail range of `gb`.
#[inline(always)]
unsafe fn tails<I: Isa, const FUSED: bool>(
    c: &Compiled,
    gb: &GateBlocks,
    r0: usize,
    r1: usize,
    x: *const f32,
    g: I::F,
) -> I::F {
    #[repr(C, align(64))]
    struct Lanes([f32; 16]);
    let mut buf = Lanes([0.0; 16]);
    I::store(buf.0.as_mut_ptr(), g);
    let (ga, gidx) = (c.ga.as_ptr(), c.gidx.as_ptr());
    for tl in gb.tails.get_unchecked(r0..r1) {
        let lane = tl.lane as usize;
        let mut v = *buf.0.get_unchecked(lane);
        for e in tl.e0..tl.e1 {
            v = madd::<FUSED>(*ga.add(e), *x.add(*gidx.add(e) as usize), v);
        }
        *buf.0.get_unchecked_mut(lane) = v;
    }
    I::load(buf.0.as_ptr())
}

/// Output phase of one segment of the single-input path.
struct Out<'a> {
    c: &'a Compiled,
    gb: &'a GateBlocks,
    bits: &'a [u64; SEG_WORDS + 2],
    /// The segment's support values.
    xs: *const f32,
    y: *mut f32,
}

/// Marker of the row functions: support size known only at run time.
const RUNTIME_S: usize = usize::MAX;

/// Calls `$f::<.., S>` with S a constant for S <= 8.
macro_rules! by_s {
    ($s:expr, $f:ident :: <$($g:ty),*> ($($a:expr),*)) => {
        match $s {
            0 => $f::<$($g,)* 0>($($a),*),
            1 => $f::<$($g,)* 1>($($a),*),
            2 => $f::<$($g,)* 2>($($a),*),
            3 => $f::<$($g,)* 3>($($a),*),
            4 => $f::<$($g,)* 4>($($a),*),
            5 => $f::<$($g,)* 5>($($a),*),
            6 => $f::<$($g,)* 6>($($a),*),
            7 => $f::<$($g,)* 7>($($a),*),
            8 => $f::<$($g,)* 8>($($a),*),
            _ => $f::<$($g,)* RUNTIME_S>($($a),*),
        }
    };
}

impl Out<'_> {
    /// Bucket of table t, and its record.
    #[inline(always)]
    unsafe fn bucket(&self, t: usize) -> (usize, PTab) {
        let p = *self.gb.pt.get_unchecked(t);
        let (w, sh) = ((p.lbit / 64) as usize, p.lbit % 64);
        // two-word extraction without a branch (D <= 16 bits): the second
        // shift is split so that sh = 0 never shifts by 64
        let v = (self.bits.get_unchecked(w) >> sh) | ((self.bits.get_unchecked(w + 1) << 1) << (63 - sh));
        ((v as u32 & p.dmask) as usize, p)
    }

    /// K <= 3, scalar, the K sums in registers.
    #[inline(always)]
    unsafe fn scalar<I: Isa, const FUSED: bool, const KC: usize>(&self, seg: &Seg, first: bool) {
        let rows = self.c.rows.as_ptr();
        let mut acc = [0.0f32; KC];
        let mut t0 = seg.t0;
        if first {
            let (k, p) = self.bucket(t0);
            let row = rows.add(p.row as usize + k * p.r as usize);
            acc = by_s!(p.s, row_scalar::<FUSED, KC>(row, self.xs.add(p.xs as usize), p.s as usize));
            t0 += 1;
        } else {
            for (o, a) in acc.iter_mut().enumerate() {
                *a = *self.y.add(o);
            }
        }
        for t in t0..seg.t1 {
            let (k, p) = self.bucket(t);
            let row = rows.add(p.row as usize + k * p.r as usize);
            let v = by_s!(p.s, row_scalar::<FUSED, KC>(row, self.xs.add(p.xs as usize), p.s as usize));
            for o in 0..KC {
                acc[o] += v[o];
            }
        }
        for (o, a) in acc.iter().enumerate() {
            *self.y.add(o) = *a;
        }
    }

    /// K <= L, one vector across the outputs, the sum in a register.
    #[inline(always)]
    unsafe fn vec1<I: Isa, const FUSED: bool>(&self, seg: &Seg, first: bool) {
        let rows = self.c.rows.as_ptr();
        let kk = self.c.n_out;
        let mut acc = if first { I::splat(0.0) } else { ld::<I>(self.y, kk) };
        for t in seg.t0..seg.t1 {
            let (k, p) = self.bucket(t);
            let row = rows.add(p.row as usize + k * p.r as usize);
            let v = by_s!(p.s, row_vec::<I, FUSED>(row, kk, kk, self.xs.add(p.xs as usize), p.s as usize));
            acc = if first && t == seg.t0 { v } else { I::add(acc, v) };
        }
        st::<I>(self.y, kk, acc);
    }

    /// General K: the tables' results of a chunk into a buffer, then the
    /// sums over the tables per output (vectors across the outputs).
    #[inline(always)]
    unsafe fn buffered<I: Isa, const FUSED: bool>(&self, seg: &Seg, first: bool, vec_out: bool) {
        let l = I::L;
        let rows = self.c.rows.as_ptr();
        let kk = self.c.n_out;
        let chunk = (TV / kk).max(1);
        let mut tvb = std::mem::MaybeUninit::<[f32; TV]>::uninit();
        let mut tvh: Vec<f32> = Vec::new();
        let tv: *mut f32 = if chunk * kk <= TV {
            tvb.as_mut_ptr() as *mut f32
        } else {
            tvh.resize(chunk * kk, 0.0);
            tvh.as_mut_ptr()
        };
        let mut ta = seg.t0;
        while ta < seg.t1 {
            let te = (ta + chunk).min(seg.t1);
            for t in ta..te {
                let (k, p) = self.bucket(t);
                let row = rows.add(p.row as usize + k * p.r as usize);
                let xs = self.xs.add(p.xs as usize);
                let dst = tv.add((t - ta) * kk);
                let s = p.s as usize;
                if vec_out {
                    let mut o0 = 0usize;
                    while o0 < kk {
                        let nl = (kk - o0).min(l);
                        let v = row_vec::<I, FUSED, RUNTIME_S>(row.add(o0), kk, nl, xs, s);
                        st::<I>(dst.add(o0), nl, v);
                        o0 += l;
                    }
                } else {
                    for o in 0..kk {
                        let mut v = *row.add(o);
                        for j in 0..s {
                            v = madd::<FUSED>(*row.add((1 + j) * kk + o), *xs.add(j), v);
                        }
                        *dst.add(o) = v;
                    }
                }
            }
            let nt = te - ta;
            let fc = first && ta == seg.t0;
            let mut o0 = 0usize;
            while o0 < kk {
                let nl = (kk - o0).min(l);
                let (mut acc, t1) = if fc { (ld::<I>(tv.add(o0), nl), 1) } else { (ld::<I>(self.y.add(o0), nl), 0) };
                for t in t1..nt {
                    acc = I::add(acc, ld::<I>(tv.add(t * kk + o0), nl));
                }
                st::<I>(self.y.add(o0), nl, acc);
                o0 += l;
            }
            ta = te;
        }
    }
}

/// Loads n <= L lanes (full vector when n = L).
#[inline(always)]
unsafe fn ld<I: Isa>(p: *const f32, n: usize) -> I::F {
    if n >= I::L {
        I::load(p)
    } else {
        I::load_part(p, n)
    }
}

/// Stores n <= L lanes.
#[inline(always)]
unsafe fn st<I: Isa>(p: *mut f32, n: usize, v: I::F) {
    if n >= I::L {
        I::store(p, v)
    } else {
        I::store_part(p, n, v)
    }
}

/// t[o] = b[o] + sum_j w[j][o] * xs[j] for the KC outputs of a bucket row
/// (row layout of compiled.rs: K biases, then K weights per support entry).
#[inline(always)]
unsafe fn row_scalar<const FUSED: bool, const KC: usize, const S: usize>(
    row: *const f32,
    xs: *const f32,
    s_rt: usize,
) -> [f32; KC] {
    let s = if S == RUNTIME_S { s_rt } else { S };
    let mut v = [0.0f32; KC];
    for o in 0..KC {
        v[o] = *row.add(o);
    }
    for j in 0..s {
        let xv = *xs.add(j);
        for o in 0..KC {
            v[o] = madd::<FUSED>(*row.add((1 + j) * KC + o), xv, v[o]);
        }
    }
    v
}

/// The same for n <= L outputs as one vector (K = row stride).
#[inline(always)]
unsafe fn row_vec<I: Isa, const FUSED: bool, const S: usize>(
    row: *const f32,
    kk: usize,
    n: usize,
    xs: *const f32,
    s_rt: usize,
) -> I::F {
    let s = if S == RUNTIME_S { s_rt } else { S };
    let mut v = ld::<I>(row, n);
    for j in 0..s {
        v = vmadd::<I, FUSED>(ld::<I>(row.add((1 + j) * kk), n), I::splat(*xs.add(j)), v);
    }
    v
}

/// Batch kernel on one tile of U * L samples in SoA form: input i of lane
/// s at x[i * xs + s], output o at y[o * ys + s].
///
/// # Safety
/// The ISA must be available; x readable for n_in rows of U * L floats at
/// stride xs, y writable for n_out rows of U * L floats at stride ys.
#[inline(always)]
pub(crate) unsafe fn batch_kernel<I: Isa, const FUSED: bool, const U: usize>(
    c: &Compiled,
    x: *const f32,
    xs: usize,
    y: *mut f32,
    ys: usize,
) {
    let l = I::L;
    let kk = c.n_out;
    if c.tabs.is_empty() {
        let z = I::splat(0.0);
        for o in 0..kk {
            for u in 0..U {
                I::store(y.add(o * ys + u * l), z);
            }
        }
        return;
    }
    let gc = c.gc.as_ptr();
    let gnnz = c.gnnz.as_ptr();
    let gidx = c.gidx.as_ptr();
    let ga = c.ga.as_ptr();
    let perm_max = c.tuning.perm_max;
    let bv = c.bvals();
    for (t, tb) in c.tabs.iter().enumerate() {
        let mut k = [I::izero(); U];
        let mut e = tb.term_off;
        for d in 0..tb.depth {
            let cv = I::splat(*gc.add(tb.gate_off + d));
            let mut g = [cv; U];
            let nnz = *gnnz.add(tb.gate_off + d) as usize;
            for e in e..e + nnz {
                let av = I::splat(*ga.add(e));
                let row = x.add(*gidx.add(e) as usize * xs);
                for u in 0..U {
                    g[u] = vmadd::<I, FUSED>(av, I::load(row.add(u * l)), g[u]);
                }
            }
            e += nnz;
            for u in 0..U {
                k[u] = I::set_bit_gt0(k[u], g[u], d as u32);
            }
        }
        let kind = crate::compiled::lut_kind(1usize << tb.depth, l, perm_max);
        let first = t == 0;
        match kind {
            Lut::Bcast => outputs::<I, FUSED, U, K_BCAST>(c, bv, t, tb, &k, x, xs, y, ys, first),
            Lut::P1 => outputs::<I, FUSED, U, K_P1>(c, bv, t, tb, &k, x, xs, y, ys, first),
            Lut::P2 => outputs::<I, FUSED, U, K_P2>(c, bv, t, tb, &k, x, xs, y, ys, first),
            Lut::P4 => outputs::<I, FUSED, U, K_P4>(c, bv, t, tb, &k, x, xs, y, ys, first),
            Lut::Gather => outputs::<I, FUSED, U, K_GATHER>(c, bv, t, tb, &k, x, xs, y, ys, first),
        }
    }
}

/// Outputs of one table for a tile, with the lookup kind fixed at compile
/// time.  y[o] = t (first table) or y[o] + t.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn outputs<I: Isa, const FUSED: bool, const U: usize, const LK: u8>(
    c: &Compiled,
    bv: &BatchVals,
    t: usize,
    tb: &crate::compiled::CTab,
    k: &[I::I; U],
    x: *const f32,
    xs: usize,
    y: *mut f32,
    ys: usize,
    first: bool,
) {
    let l = I::L;
    let kk = c.n_out;
    let kind = lut_of(LK);
    let p = *bv.pstride.get_unchecked(t);
    let vp = bv.vals.as_ptr().add(*bv.off.get_unchecked(t));
    let s = tb.n_sup;
    let sup = c.sup.as_ptr().add(tb.sup_off);
    for o in 0..kk {
        let bp = vp.add(o * p);
        let bt = I::tab_load(kind, bp);
        let mut v = [I::splat(0.0); U];
        for u in 0..U {
            v[u] = I::lut(kind, &bt, bp, k[u]);
        }
        for j in 0..s {
            let wp = vp.add(((1 + j) * kk + o) * p);
            let wt = I::tab_load(kind, wp);
            let xr = x.add(*sup.add(j) as usize * xs);
            for u in 0..U {
                let w = I::lut(kind, &wt, wp, k[u]);
                v[u] = vmadd::<I, FUSED>(w, I::load(xr.add(u * l)), v[u]);
            }
        }
        let yr = y.add(o * ys);
        for u in 0..U {
            let r = if first { v[u] } else { I::add(I::load(yr.add(u * l)), v[u]) };
            I::store(yr.add(u * l), r);
        }
    }
}

/// Floats of the stack tile buffers; larger tiles use the heap.
const STACK_TILE: usize = 4096;

#[repr(C, align(64))]
struct TileBuf([f32; STACK_TILE]);

/// Zeroed tile buffer of `len` floats: the first `len` floats of the stack
/// buffer when they fit, otherwise a heap vector.
fn tile_buf(len: usize, st: &mut std::mem::MaybeUninit<TileBuf>, heap: &mut Vec<f32>) -> *mut f32 {
    if len <= STACK_TILE {
        let p = st.as_mut_ptr() as *mut f32;
        // SAFETY: p points to STACK_TILE >= len floats of the buffer; after
        // this every float the kernels read (indices < len) is initialised.
        unsafe { std::ptr::write_bytes(p, 0, len) };
        p
    } else {
        *heap = vec![0.0; len];
        heap.as_mut_ptr()
    }
}

/// Row-by-row batch on one ISA: transposes each tile into SoA tile buffers.
#[inline(always)]
pub(crate) unsafe fn batch_aos_kernel<I: Isa, const FUSED: bool, const U: usize>(
    c: &Compiled,
    x: *const f32,
    y: *mut f32,
    count: usize,
) {
    let tile = U * I::L;
    let (n, kk) = (c.n_in, c.n_out);
    let (mut xst, mut yst) = (std::mem::MaybeUninit::uninit(), std::mem::MaybeUninit::uninit());
    let (mut xh, mut yh) = (Vec::new(), Vec::new());
    let xp = tile_buf(n * tile, &mut xst, &mut xh);
    let yp = tile_buf(kk * tile, &mut yst, &mut yh);
    let mut s0 = 0usize;
    while s0 < count {
        let nt = (count - s0).min(tile);
        I::transpose_in(x.add(s0 * n), n, nt, xp, tile);
        batch_kernel::<I, FUSED, U>(c, xp, tile, yp, tile);
        I::transpose_out(yp, tile, kk, nt, y.add(s0 * kk));
        s0 += nt;
    }
}

/// SoA batch on one ISA.  Each tile is copied into contiguous tile buffers and
/// back: running the kernel directly on the caller's rows (stride = count)
/// was measured about 4 times slower than the row-by-row batch on this
/// host (16->9, 4000 and 4096 samples), because every table re-reads the
/// input rows and re-writes the output rows at that stride.
#[inline(always)]
pub(crate) unsafe fn batch_soa_kernel<I: Isa, const FUSED: bool, const U: usize>(
    c: &Compiled,
    x: *const f32,
    y: *mut f32,
    count: usize,
) {
    let tile = U * I::L;
    let (n, kk) = (c.n_in, c.n_out);
    let (mut xst, mut yst) = (std::mem::MaybeUninit::uninit(), std::mem::MaybeUninit::uninit());
    let (mut xh, mut yh) = (Vec::new(), Vec::new());
    let xp = tile_buf(n * tile, &mut xst, &mut xh);
    let yp = tile_buf(kk * tile, &mut yst, &mut yh);
    let mut s0 = 0usize;
    while s0 < count {
        let nt = (count - s0).min(tile);
        for i in 0..n {
            std::ptr::copy_nonoverlapping(x.add(i * count + s0), xp.add(i * tile), nt);
        }
        batch_kernel::<I, FUSED, U>(c, xp, tile, yp, tile);
        for o in 0..kk {
            std::ptr::copy_nonoverlapping(yp.add(o * tile), y.add(o * count + s0), nt);
        }
        s0 += nt;
    }
}

/* ---------------- scalar path ---------------- */

unsafe fn scalar_single(c: &Compiled, x: *const f32, y: *mut f32, mode: Mode) {
    let xs = std::slice::from_raw_parts(x, c.n_in);
    let ys = std::slice::from_raw_parts_mut(y, c.n_out);
    // The fused mode calls f32::mul_add, which is a libm call unless the
    // code is compiled with an FMA instruction: on x86-64 with FMA the
    // same scalar code is run from an FMA-enabled clone (same results).
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "fma")]
        unsafe fn fused_fma(m: &crate::Model, x: &[f32], y: &mut [f32]) {
            crate::model::eval_scalar::<true>(m, x, y)
        }
        if mode == Mode::Fused && fma_available() {
            return fused_fma(&c.model, xs, ys);
        }
    }
    c.model.eval(xs, ys, mode);
}

#[cfg(target_arch = "x86_64")]
fn fma_available() -> bool {
    is_x86_feature_detected!("fma")
}

/* ---------------- dispatch ---------------- */

pub(crate) fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        x86::avx2_available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn avx512_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        x86::avx512_available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn neon_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        neon::available()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// # Safety
/// `p` available; x and y valid for n_in and n_out floats.
pub(crate) unsafe fn single(c: &Compiled, p: Path, x: *const f32, y: *mut f32, mode: Mode) {
    match p {
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => x86::single_avx2(c, x, y, mode),
        #[cfg(all(target_arch = "x86_64", fnet_avx512))]
        Path::Avx512 => x86::single_avx512(c, x, y, mode),
        #[cfg(target_arch = "aarch64")]
        Path::Neon => neon::single(c, x, y, mode),
        _ => scalar_single(c, x, y, mode),
    }
}

/// # Safety
/// `p` available; x valid for count * n_in floats, y for count * n_out.
pub(crate) unsafe fn batch_aos(c: &Compiled, p: Path, x: *const f32, y: *mut f32, count: usize, mode: Mode) {
    match p {
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => x86::batch_avx2(c, x, y, count, mode, false),
        #[cfg(all(target_arch = "x86_64", fnet_avx512))]
        Path::Avx512 => x86::batch_avx512(c, x, y, count, mode, false),
        #[cfg(target_arch = "aarch64")]
        Path::Neon => neon::batch(c, x, y, count, mode, false),
        _ => {
            let (n, kk) = (c.n_in, c.n_out);
            for s in 0..count {
                scalar_single(c, x.add(s * n), y.add(s * kk), mode);
            }
        }
    }
}

/// # Safety
/// As [`batch_aos`], arrays in SoA form.
pub(crate) unsafe fn batch_soa(c: &Compiled, p: Path, x: *const f32, y: *mut f32, count: usize, mode: Mode) {
    match p {
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => x86::batch_avx2(c, x, y, count, mode, true),
        #[cfg(all(target_arch = "x86_64", fnet_avx512))]
        Path::Avx512 => x86::batch_avx512(c, x, y, count, mode, true),
        #[cfg(target_arch = "aarch64")]
        Path::Neon => neon::batch(c, x, y, count, mode, true),
        _ => {
            let (n, kk) = (c.n_in, c.n_out);
            let mut xv = vec![0.0f32; n];
            let mut yv = vec![0.0f32; kk];
            for s in 0..count {
                for (i, v) in xv.iter_mut().enumerate() {
                    *v = *x.add(i * count + s);
                }
                c.model.eval(&xv, &mut yv, mode);
                for (o, v) in yv.iter().enumerate() {
                    *y.add(o * count + s) = *v;
                }
            }
        }
    }
}

/// Generates the `#[target_feature]` entry points of one ISA.
macro_rules! entry_points {
    ($isa:ty, $path:expr, $feat:literal, $single:ident, $batch:ident) => {
        #[target_feature(enable = $feat)]
        unsafe fn single_sep(c: &Compiled, x: *const f32, y: *mut f32) {
            $crate::simd::single_kernel::<$isa, false>(c, c.gblocks(<$isa as $crate::simd::Isa>::L), x, y)
        }
        #[target_feature(enable = $feat)]
        unsafe fn single_fused(c: &Compiled, x: *const f32, y: *mut f32) {
            $crate::simd::single_kernel::<$isa, true>(c, c.gblocks(<$isa as $crate::simd::Isa>::L), x, y)
        }
        /// # Safety
        /// The ISA must be available, x and y valid for n_in / n_out floats.
        pub(crate) unsafe fn $single(c: &Compiled, x: *const f32, y: *mut f32, mode: Mode) {
            match mode {
                Mode::Separate => single_sep(c, x, y),
                Mode::Fused => single_fused(c, x, y),
            }
        }
        #[target_feature(enable = $feat)]
        unsafe fn batch_t<const FUSED: bool, const U: usize>(
            c: &Compiled, x: *const f32, y: *mut f32, count: usize, soa: bool,
        ) {
            if soa {
                $crate::simd::batch_soa_kernel::<$isa, FUSED, U>(c, x, y, count)
            } else {
                $crate::simd::batch_aos_kernel::<$isa, FUSED, U>(c, x, y, count)
            }
        }
        /// # Safety
        /// The ISA must be available, x and y valid for the whole batch.
        pub(crate) unsafe fn $batch(
            c: &Compiled, x: *const f32, y: *mut f32, count: usize, mode: Mode, soa: bool,
        ) {
            match (mode, c.unroll_for($path)) {
                (Mode::Separate, 1) => batch_t::<false, 1>(c, x, y, count, soa),
                (Mode::Separate, 2) => batch_t::<false, 2>(c, x, y, count, soa),
                (Mode::Separate, _) => batch_t::<false, 4>(c, x, y, count, soa),
                (Mode::Fused, 1) => batch_t::<true, 1>(c, x, y, count, soa),
                (Mode::Fused, 2) => batch_t::<true, 2>(c, x, y, count, soa),
                (Mode::Fused, _) => batch_t::<true, 4>(c, x, y, count, soa),
            }
        }
    };
}
pub(crate) use entry_points;
