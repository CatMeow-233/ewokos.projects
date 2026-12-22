//! The compiled model form: flat, 64-byte aligned and padded arrays laid
//! out for the evaluation paths, and the dispatch between the paths.
//!
//! Layouts (K outputs, S = |support|, R = K * (1 + S) values per bucket row,
//! value v = seg * K + o with seg 0 = bias, seg 1 + j = weight of support
//! entry j):
//! * `rows`  (single input): table t, bucket k, value v at
//!   `row_off[t] + k * R + v`.  One bucket row is contiguous, and the K
//!   outputs of one segment are adjacent (vector loads across outputs).
//! * `vals`  (batch, built on first batch use): table t, value v, bucket
//!   k at `off[t] + v * P + k` with P = 2^D, see [`BatchVals`].  A
//!   register permute indexes the 2^D bucket values of one (table, value)
//!   with the per-lane bucket number.
//! * gate terms in listed order (batch), and per lane width (built for
//!   the widths of the paths used) the gate blocks of the single-input
//!   path (all gates of all tables, L gates per vector, term-major), see
//!   [`GateBlocks`].
//!
//! Size: the flat arrays hold the model's data once; the gate blocks of
//! one width hold at most about 4 times the gate terms plus a constant
//! per block (long gates among short ones get scalar tails, see
//! [`vec_steps`]); the batch values hold the bucket data once plus at most
//! 15 floats of alignment per table.

use crate::model::Model;
use crate::Mode;

/// Gates per segment of the single-input path: the gate bits of one
/// segment live in a small stack array.
pub(crate) const SEG_BITS: usize = 1024;
pub(crate) const SEG_WORDS: usize = SEG_BITS / 64;
/// Tables per segment of the single-input path.
pub(crate) const SEG_TABLES: usize = 256;
/// Support entries per segment (their x values are fetched into a stack
/// array); a single larger table gets a segment of its own and a heap
/// array.
pub(crate) const SEG_SUP: usize = 2048;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Blk<T: Copy>([T; 16]);

/// A 64-byte aligned array of 4-byte elements, zero padded to a whole
/// number of 64-byte blocks.
#[derive(Clone)]
pub(crate) struct AVec<T: Copy + Default> {
    v: Vec<Blk<T>>,
}

impl<T: Copy + Default> AVec<T> {
    pub(crate) fn from_vec(src: &[T]) -> Self {
        let nb = (src.len() + 15) / 16;
        let mut v = vec![Blk([T::default(); 16]); nb.max(1)];
        for (i, &x) in src.iter().enumerate() {
            v[i / 16].0[i % 16] = x;
        }
        AVec { v }
    }
    /// Start of the elements: `Blk<T>` is repr(C) around `[T; 16]` with T
    /// of size 4 and alignment 64 = 16 * 4, so the blocks have no padding
    /// and form one contiguous run of 16 * v.len() >= len initialised
    /// elements.
    pub(crate) fn as_ptr(&self) -> *const T {
        self.v.as_ptr() as *const T
    }
    /// Elements held, padding included.
    pub(crate) fn len(&self) -> usize {
        16 * self.v.len()
    }
}

/// Bucket lookup of the batch path for a table of depth D on a lane width
/// L (also used to fetch x in the single-input path).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Lut {
    /// D = 0: a single value.
    Bcast,
    /// Up to L entries: one register permute.
    P1,
    /// Up to 2L entries: two-register permute.
    P2,
    /// Up to 4L entries: two two-register permutes and a blend.
    P4,
    /// Hardware gather (or lane loads).
    Gather,
}

pub(crate) fn lut_kind(entries: usize, l: usize, perm_max: usize) -> Lut {
    if entries <= 1 {
        Lut::Bcast
    } else if entries <= l && entries <= perm_max.max(l) {
        Lut::P1
    } else if entries <= 2 * l && entries <= perm_max {
        Lut::P2
    } else if entries <= 4 * l && entries <= perm_max {
        Lut::P4
    } else {
        Lut::Gather
    }
}

/// Per-table data of the compiled form.
#[derive(Clone, Debug)]
pub(crate) struct CTab {
    pub depth: usize,
    pub n_sup: usize,
    pub sup_off: usize,
    pub gate_off: usize,
    pub term_off: usize,
    pub row_off: usize,
}

/// Gate blocks of the single-input path for one lane width L: the gates of
/// all tables (in table order, D_t consecutive lanes per table) are cut
/// into segments of at most SEG_BITS gates, SEG_TABLES tables and SEG_SUP
/// support entries, each segment starting a new block.  Block b has steps
/// `steps[b]`; step s holds L coefficients `a[s * L ..]`, L input indices
/// `idx[s * L ..]` and the lane mask `active[s]` (lanes whose gate has more
/// than that many terms; padded lanes have a = 0, index 0 and are not
/// active).  A block has at most E steps, E chosen by [`vec_steps`] so
/// that the padded steps stay within a small factor of the block's real
/// terms; the terms of a gate beyond E are its tail, `tails[tail_rng[b]]`,
/// evaluated with scalar operations after the vector steps.  Within one
/// lane the steps and then the tail are the gate's terms in listed order,
/// so the per-gate summation order is kept exactly; lanes are independent.
#[derive(Clone)]
pub(crate) struct GateBlocks {
    pub segs: Vec<Seg>,
    /// `[block][L]` gate constants (padded lanes 0).
    pub c: AVec<f32>,
    pub a: AVec<f32>,
    pub idx: AVec<i32>,
    pub active: Vec<u32>,
    /// `[block]` (first step, end step).
    pub steps: Vec<(u32, u32)>,
    /// `[block]` range of `tails`.
    pub tail_rng: Vec<(u32, u32)>,
    pub tails: Vec<Tail>,
    /// `[table]` packed record of the output phase.
    pub pt: Vec<PTab>,
    /// How x is fetched for the gate terms and the support values.
    pub xkind: Lut,
}

/// Per-table record of the single-input output phase.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PTab {
    /// Bit offset of the table's first gate inside its segment.
    pub lbit: u32,
    /// 2^D - 1.
    pub dmask: u32,
    /// Offset of bucket row 0 in `rows`.
    pub row: u32,
    /// Floats per bucket row, K * (1 + S).
    pub r: u32,
    /// Offset of the table's support values in the segment's x array.
    pub xs: u32,
    /// |S|.
    pub s: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Seg {
    pub t0: usize,
    pub t1: usize,
    pub b0: usize,
    pub b1: usize,
    /// Support entries [xs0, xs1) of the global support list.
    pub xs0: usize,
    pub xs1: usize,
}

/// Scalar tail of one gate of a block: lane `lane` continues with the gate
/// terms [e0, e1) of the listed term arrays (`Compiled::ga`, `gidx`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tail {
    pub lane: u32,
    pub e0: usize,
    pub e1: usize,
}

/// Vector steps of a block whose gates have `nnz` terms each, on L lanes:
/// the largest E (0 or one of the term counts) whose padded storage E * L
/// is at most 4 times the terms it covers, sum min(nnz, E), plus 8 * L.
/// Blocks of gates with similar term counts get E = max(nnz) (no tail);
/// one long gate among short ones gets a scalar tail instead of padding
/// every other lane to its length.  This bounds the gate blocks to about
/// 4 times the model's terms plus a constant per block.
pub(crate) fn vec_steps(nnz: &[usize], l: usize) -> usize {
    let covered = |e: usize| nnz.iter().map(|&n| n.min(e)).sum::<usize>();
    let fits = |e: usize| e * l <= 4 * covered(e) + 8 * l;
    let e_max = nnz.iter().copied().max().unwrap_or(0);
    if fits(e_max) {
        return e_max;
    }
    // fits(e) holds for every e <= 8; take the largest candidate that fits
    nnz.iter().copied().filter(|&e| e < e_max && fits(e)).max().unwrap_or(0).max(8.min(e_max))
}

/// Bucket values of the batch path: table t, value v, bucket k at
/// `off[t] + v * pstride[t] + k`, with pstride = 2^D (1 for D = 0), packed
/// without padding between the values.  A permute lookup loads whole
/// vectors from the start of a value's 2^D entries: for 2^D below the
/// vector width the load also reads the following values, which the
/// bucket numbers (all below 2^D) never select; 64 zeros at the end keep
/// every such load inside the array.  Tables start on a min(2^D, 16)
/// float boundary, so tables of 16 or more buckets keep 64-byte aligned
/// vectors.  Padding each value to a whole vector instead cost up to 8
/// times the bucket data of the model for D = 1.
#[derive(Clone)]
pub(crate) struct BatchVals {
    pub vals: AVec<f32>,
    pub off: Vec<usize>,
    pub pstride: Vec<usize>,
}

/// Floats past the last value that a vector load may read (4 vectors of
/// the widest path).
const VALS_TAIL: usize = 64;

fn build_vals(m: &Model) -> BatchVals {
    let kk = m.n_out;
    let (mut vals, mut off, mut pstride) = (Vec::new(), Vec::with_capacity(m.tables.len()), Vec::new());
    for tb in &m.tables {
        let s = tb.support.len();
        let p = 1usize << tb.depth;
        let r = kk * (1 + s);
        while vals.len() % p.min(16) != 0 {
            vals.push(0.0);
        }
        off.push(vals.len());
        pstride.push(p);
        for v in 0..r {
            let (seg, o) = (v / kk, v % kk);
            for k in 0..p {
                vals.push(if seg == 0 { tb.bias[k * kk + o] } else { tb.weight[(k * kk + o) * s + (seg - 1)] });
            }
        }
    }
    vals.extend_from_slice(&[0.0; VALS_TAIL]);
    BatchVals { vals: AVec::from_vec(&vals), off, pstride }
}

/// Lazily built data: gate blocks per lane width (16, 8 and 4) and the
/// batch values.
#[derive(Clone, Default)]
struct PerWidth {
    gb: [std::sync::OnceLock<GateBlocks>; 3],
    bv: std::sync::OnceLock<BatchVals>,
}

fn width_slot(l: usize) -> usize {
    match l {
        16 => 0,
        8 => 1,
        _ => 2,
    }
}

/// Evaluation path.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Path {
    /// Plain Rust, always available: the reference of this crate.
    Scalar,
    /// x86-64 AVX2 + FMA, 8 lanes.
    Avx2,
    /// x86-64 AVX-512F, 16 lanes.
    Avx512,
    /// AArch64 Advanced SIMD (NEON), 4 lanes.
    Neon,
}

impl Path {
    pub const ALL: [Path; 4] = [Path::Scalar, Path::Avx2, Path::Avx512, Path::Neon];

    /// Name used by the tool and by the FNET_RS_PATH variable.
    pub fn name(self) -> &'static str {
        match self {
            Path::Scalar => "scalar",
            Path::Avx2 => "avx2",
            Path::Avx512 => "avx512",
            Path::Neon => "neon",
        }
    }

    pub fn from_name(s: &str) -> Option<Path> {
        Path::ALL.iter().copied().find(|p| p.name() == s)
    }

    /// Whether this path is compiled in and the running CPU supports it.
    pub fn is_available(self) -> bool {
        use std::sync::atomic::{AtomicU8, Ordering};
        // bit 7: detection done; bits 0..3: Path::ALL order
        static CACHE: AtomicU8 = AtomicU8::new(0);
        let mut v = CACHE.load(Ordering::Relaxed);
        if v & 0x80 == 0 {
            v = 0x81
                | (crate::simd::avx2_available() as u8) << 1
                | (crate::simd::avx512_available() as u8) << 2
                | (crate::simd::neon_available() as u8) << 3;
            CACHE.store(v, Ordering::Relaxed);
        }
        let bit = match self {
            Path::Scalar => 0,
            Path::Avx2 => 1,
            Path::Avx512 => 2,
            Path::Neon => 3,
        };
        v >> bit & 1 != 0
    }

    /// Vectors per batch tile when Tuning::unroll is 0 (automatic).
    pub(crate) fn default_unroll(self) -> usize {
        match self {
            Path::Scalar => 1,
            // 16 vector registers: two tiles' gate chains already use most
            Path::Avx2 => 2,
            Path::Avx512 | Path::Neon => 4,
        }
    }

    /// Lanes of one vector.
    pub fn lanes(self) -> usize {
        match self {
            Path::Scalar => 1,
            Path::Avx2 => 8,
            Path::Avx512 => 16,
            Path::Neon => 4,
        }
    }

    /// The widest available vector path (AVX-512, AVX2, NEON in that
    /// order), else the scalar path.  Chosen from the instruction set
    /// only; the gate blocks bound the padded vector steps to a small
    /// factor of the real gate terms (see `vec_steps`), so a model shape
    /// cannot multiply the vector work the way unbounded padding did.
    pub fn best() -> Path {
        [Path::Avx512, Path::Avx2, Path::Neon]
            .into_iter()
            .find(|p| p.is_available())
            .unwrap_or(Path::Scalar)
    }

    /// Paths available on this machine (Scalar first).
    pub fn available() -> Vec<Path> {
        Path::ALL.iter().copied().filter(|p| p.is_available()).collect()
    }
}

/// The path is not available on this machine (or not compiled in).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unavailable(pub Path);

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "這台機器不能用 {} 路徑", self.0.name())
    }
}

impl std::error::Error for Unavailable {}

/// Tuning knobs (exposed for measurements; the defaults were chosen by
/// the measurements recorded in the crate documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// Largest bucket count served by a register permute in the batch path
    /// (larger tables use a gather).
    pub perm_max: usize,
    /// Vectors per batch tile (1, 2 or 4; 0 = automatic: 4 for AVX-512
    /// and NEON, 2 for AVX2).
    pub unroll: usize,
    /// Smallest K for which the single-input path evaluates the outputs of
    /// one bucket row with vectors across the outputs (below it: scalar).
    pub vec_out_min_k: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning { perm_max: 64, unroll: 0, vec_out_min_k: 4 }
    }
}

/// A model in the compiled form, ready for evaluation by any path.  The
/// results of every path are bit-identical to `fnet_eval` (NaN results are
/// NaN, possibly with another sign or payload).
#[derive(Clone)]
pub struct Compiled {
    pub(crate) n_in: usize,
    pub(crate) n_out: usize,
    pub(crate) tabs: Vec<CTab>,
    pub(crate) sup: Vec<u32>,
    pub(crate) gc: Vec<f32>,
    pub(crate) gnnz: Vec<u32>,
    pub(crate) gidx: Vec<u32>,
    pub(crate) ga: Vec<f32>,
    pub(crate) rows: AVec<f32>,
    /// Gate blocks and batch values, built for a lane width when a path of
    /// that width is first used (the default path's width in `new`).
    wide: PerWidth,
    pub(crate) sup_idx: AVec<i32>,
    pub(crate) tuning: Tuning,
    path: Path,
    /// Kept for the scalar path.
    pub(crate) model: Model,
}

impl std::fmt::Debug for Compiled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Compiled")
            .field("n_in", &self.n_in)
            .field("n_out", &self.n_out)
            .field("n_tables", &self.tabs.len())
            .field("path", &self.path)
            .finish()
    }
}

fn build_blocks(m: &Model, l: usize, tabs: &[CTab]) -> GateBlocks {
    struct Acc<'a> {
        c: Vec<f32>,
        a: Vec<f32>,
        idx: Vec<i32>,
        active: Vec<u32>,
        steps: Vec<(u32, u32)>,
        tail_rng: Vec<(u32, u32)>,
        tails: Vec<Tail>,
        segs: Vec<Seg>,
        // (constant, coefficient list, index list, offset of the first
        // term in the listed term arrays) of the segment's gates
        cur: Vec<(f32, &'a [f32], &'a [u32], usize)>,
    }
    fn flush(q: &mut Acc<'_>, l: usize, t0: usize, t1: usize, xs0: usize, xs1: usize) {
        let b0 = q.steps.len();
        let mut nnz = Vec::with_capacity(l);
        for blk in q.cur.chunks(l) {
            nnz.clear();
            nnz.extend(blk.iter().map(|g| g.1.len()));
            let e = vec_steps(&nnz, l);
            let s0 = q.active.len() as u32;
            for lane in 0..l {
                q.c.push(blk.get(lane).map_or(0.0, |g| g.0));
            }
            for st in 0..e {
                let mut mask = 0u32;
                for lane in 0..l {
                    match blk.get(lane) {
                        Some(g) if st < g.1.len() => {
                            q.a.push(g.1[st]);
                            q.idx.push(g.2[st] as i32);
                            mask |= 1 << lane;
                        }
                        _ => {
                            q.a.push(0.0);
                            q.idx.push(0);
                        }
                    }
                }
                q.active.push(mask);
            }
            q.steps.push((s0, q.active.len() as u32));
            let r0 = q.tails.len() as u32;
            for (lane, g) in blk.iter().enumerate() {
                if g.1.len() > e {
                    q.tails.push(Tail { lane: lane as u32, e0: g.3 + e, e1: g.3 + g.1.len() });
                }
            }
            q.tail_rng.push((r0, q.tails.len() as u32));
        }
        let b1 = q.steps.len();
        q.segs.push(Seg { t0, t1, b0, b1, xs0, xs1 });
        q.cur.clear();
    }
    let mut q = Acc {
        c: Vec::new(),
        a: Vec::new(),
        idx: Vec::new(),
        active: Vec::new(),
        steps: Vec::new(),
        tail_rng: Vec::new(),
        tails: Vec::new(),
        segs: Vec::new(),
        cur: Vec::new(),
    };
    let mut pt = vec![PTab::default(); m.tables.len()];
    let (mut t0, mut xs0) = (0usize, 0usize);
    for (t, tb) in m.tables.iter().enumerate() {
        let s = tb.support.len();
        let xs = tabs[t].sup_off;
        let nt = t - t0;
        if nt > 0 && (q.cur.len() + tb.depth > SEG_BITS || nt >= SEG_TABLES || xs + s - xs0 > SEG_SUP) {
            flush(&mut q, l, t0, t, xs0, xs);
            t0 = t;
            xs0 = xs;
        }
        pt[t] = PTab {
            lbit: q.cur.len() as u32,
            dmask: ((1u64 << tb.depth) - 1) as u32,
            row: tabs[t].row_off as u32,
            r: (m.n_out * (1 + s)) as u32,
            xs: (xs - xs0) as u32,
            s: s as u32,
        };
        let mut e0 = 0usize;
        for d in 0..tb.depth {
            let nnz = tb.gate_nnz[d] as usize;
            q.cur.push((tb.gate_c[d], &tb.gate_a[e0..e0 + nnz], &tb.gate_idx[e0..e0 + nnz], tabs[t].term_off + e0));
            e0 += nnz;
        }
    }
    let xs_end = tabs.last().map_or(0, |tb| tb.sup_off + tb.n_sup);
    flush(&mut q, l, t0, m.tables.len(), xs0, xs_end);
    GateBlocks {
        segs: q.segs,
        c: AVec::from_vec(&q.c),
        a: AVec::from_vec(&q.a),
        idx: AVec::from_vec(&q.idx),
        active: q.active,
        steps: q.steps,
        tail_rng: q.tail_rng,
        tails: q.tails,
        pt,
        xkind: lut_kind(m.n_in.max(2), l, 4 * l),
    }
}

impl Compiled {
    /// Compiles a copy of a model (see [`Compiled::from_model`]).
    pub fn new(m: &Model) -> Compiled {
        Compiled::from_model(m.clone())
    }

    /// Compiles a model, keeping it (no copy) for the scalar path and
    /// [`Compiled::model`].  The default path is the widest vector path
    /// available, unless the environment variable FNET_RS_PATH names
    /// another available path (scalar, avx2, avx512, neon).
    pub fn from_model(model: Model) -> Compiled {
        let m = &model;
        let kk = m.n_out;
        let mut tabs = Vec::with_capacity(m.tables.len());
        let (mut sup, mut gc, mut gnnz, mut gidx, mut ga) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut rows = Vec::new();
        for tb in &m.tables {
            let s = tb.support.len();
            let nb = 1usize << tb.depth;
            tabs.push(CTab {
                depth: tb.depth,
                n_sup: s,
                sup_off: sup.len(),
                gate_off: gc.len(),
                term_off: gidx.len(),
                row_off: rows.len(),
            });
            sup.extend_from_slice(&tb.support);
            gc.extend_from_slice(&tb.gate_c);
            gnnz.extend_from_slice(&tb.gate_nnz);
            gidx.extend_from_slice(&tb.gate_idx);
            ga.extend_from_slice(&tb.gate_a);
            for k in 0..nb {
                rows.extend_from_slice(&tb.bias[k * kk..(k + 1) * kk]);
                for j in 0..s {
                    for o in 0..kk {
                        rows.push(tb.weight[(k * kk + o) * s + j]);
                    }
                }
            }
        }
        // support indices as i32, padded by 16 so that whole-vector loads
        // past the last entry stay inside the array
        let mut sup_idx: Vec<i32> = sup.iter().map(|&v| v as i32).collect();
        sup_idx.extend_from_slice(&[0; 16]);
        let path = std::env::var("FNET_RS_PATH")
            .ok()
            .and_then(|s| Path::from_name(s.trim()))
            .filter(|p| p.is_available())
            .unwrap_or_else(Path::best);
        let c = Compiled {
            n_in: m.n_in,
            n_out: kk,
            tabs,
            sup,
            gc,
            gnnz,
            gidx,
            ga,
            rows: AVec::from_vec(&rows),
            wide: PerWidth::default(),
            sup_idx: AVec::from_vec(&sup_idx),
            tuning: Tuning::default(),
            path,
            model,
        };
        c.prepare(path);
        c
    }

    /// Builds the per-width data a path uses, so that its first evaluation
    /// does not pay for it.  Batch values are built on first batch use.
    fn prepare(&self, p: Path) {
        if p != Path::Scalar {
            self.gblocks(p.lanes());
        }
    }

    /// Gate blocks of lane width l (16, 8 or 4), built on first use.
    pub(crate) fn gblocks(&self, l: usize) -> &GateBlocks {
        self.wide.gb[width_slot(l)].get_or_init(|| build_blocks(&self.model, l, &self.tabs))
    }

    /// Batch bucket values, built on first use.
    pub(crate) fn bvals(&self) -> &BatchVals {
        self.wide.bv.get_or_init(|| build_vals(&self.model))
    }

    /// Bytes of the evaluation data held besides the kept copy of the
    /// source model: the flat arrays plus the per-width data built so far
    /// (gate blocks of the paths used, batch values after a batch).
    pub fn compiled_bytes(&self) -> usize {
        fn gb_bytes(g: &GateBlocks) -> usize {
            4 * (g.c.len() + g.a.len() + g.idx.len() + g.active.len())
                + 8 * (g.steps.len() + g.tail_rng.len())
                + std::mem::size_of::<Tail>() * g.tails.len()
                + std::mem::size_of::<PTab>() * g.pt.len()
                + std::mem::size_of::<Seg>() * g.segs.len()
        }
        let mut b = 4 * (self.sup.len() + self.gc.len() + self.gnnz.len() + self.gidx.len() + self.ga.len())
            + 4 * (self.rows.len() + self.sup_idx.len())
            + std::mem::size_of::<CTab>() * self.tabs.len();
        for g in self.wide.gb.iter().filter_map(|g| g.get()) {
            b += gb_bytes(g);
        }
        if let Some(v) = self.wide.bv.get() {
            b += 4 * v.vals.len() + 16 * v.off.len();
        }
        b
    }

    pub fn n_in(&self) -> usize {
        self.n_in
    }
    pub fn n_out(&self) -> usize {
        self.n_out
    }
    pub fn n_tables(&self) -> usize {
        self.tabs.len()
    }
    /// The source model.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The path used by [`Compiled::eval`] and the batch functions.
    pub fn path(&self) -> Path {
        self.path
    }

    /// Selects the default path; fails if it is not available here.
    pub fn set_path(&mut self, p: Path) -> Result<(), Unavailable> {
        if !p.is_available() {
            return Err(Unavailable(p));
        }
        self.prepare(p);
        self.path = p;
        Ok(())
    }

    pub fn tuning(&self) -> Tuning {
        self.tuning
    }

    /// Changes the tuning knobs (results do not depend on them).
    pub fn set_tuning(&mut self, t: Tuning) {
        let unroll = match t.unroll {
            0 => 0,
            1 => 1,
            2 | 3 => 2,
            _ => 4,
        };
        self.tuning = Tuning { unroll, ..t };
    }

    /// Batch tile size of a path (samples per tile).
    pub fn tile(&self, p: Path) -> usize {
        p.lanes() * self.unroll_for(p)
    }

    /// Effective vectors per batch tile on path p.
    pub(crate) fn unroll_for(&self, p: Path) -> usize {
        match (p, self.tuning.unroll) {
            (Path::Scalar, _) => 1,
            (_, 0) => p.default_unroll(),
            (_, u) => u,
        }
    }

    fn check_single(&self, x: &[f32], y: &[f32]) {
        assert!(x.len() >= self.n_in, "x 的長度小於 inputs");
        assert!(y.len() >= self.n_out, "y 的長度小於 outputs");
    }

    /// One evaluation on the default path.
    ///
    /// # Panics
    /// If `x` is shorter than `n_in` or `y` shorter than `n_out`.
    pub fn eval(&self, x: &[f32], y: &mut [f32], mode: Mode) {
        self.check_single(x, y);
        // SAFETY: lengths checked above; the default path is available
        // (checked when it was chosen).
        unsafe { crate::simd::single(self, self.path, x.as_ptr(), y.as_mut_ptr(), mode) }
    }

    /// One evaluation on a given path.
    pub fn eval_with(&self, p: Path, x: &[f32], y: &mut [f32], mode: Mode) -> Result<(), Unavailable> {
        if !p.is_available() {
            return Err(Unavailable(p));
        }
        self.check_single(x, y);
        // SAFETY: lengths and availability checked above.
        unsafe { crate::simd::single(self, p, x.as_ptr(), y.as_mut_ptr(), mode) }
        Ok(())
    }

    fn check_batch(&self, x: &[f32], y: &[f32], count: usize) {
        let nx = count.checked_mul(self.n_in).expect("批次太大");
        let ny = count.checked_mul(self.n_out).expect("批次太大");
        assert!(x.len() >= nx, "x 的長度小於 count * inputs");
        assert!(y.len() >= ny, "y 的長度小於 count * outputs");
    }

    /// Evaluates `count` samples stored row by row (sample s at
    /// `x[s * n_in ..]`, its outputs at `y[s * n_out ..]`) on the default
    /// path.
    pub fn eval_batch(&self, x: &[f32], y: &mut [f32], count: usize, mode: Mode) {
        self.check_batch(x, y, count);
        // SAFETY: lengths checked above, path available.
        unsafe { crate::simd::batch_aos(self, self.path, x.as_ptr(), y.as_mut_ptr(), count, mode) }
    }

    /// [`Compiled::eval_batch`] on a given path.
    pub fn eval_batch_with(
        &self,
        p: Path,
        x: &[f32],
        y: &mut [f32],
        count: usize,
        mode: Mode,
    ) -> Result<(), Unavailable> {
        if !p.is_available() {
            return Err(Unavailable(p));
        }
        self.check_batch(x, y, count);
        // SAFETY: lengths and availability checked above.
        unsafe { crate::simd::batch_aos(self, p, x.as_ptr(), y.as_mut_ptr(), count, mode) }
        Ok(())
    }

    /// Batch in structure-of-arrays form: input i of sample s at
    /// `x[i * count + s]`, output o at `y[o * count + s]`.
    pub fn eval_batch_soa_with(
        &self,
        p: Path,
        x: &[f32],
        y: &mut [f32],
        count: usize,
        mode: Mode,
    ) -> Result<(), Unavailable> {
        if !p.is_available() {
            return Err(Unavailable(p));
        }
        self.check_batch(x, y, count);
        // SAFETY: lengths and availability checked above.
        unsafe { crate::simd::batch_soa(self, p, x.as_ptr(), y.as_mut_ptr(), count, mode) }
        Ok(())
    }

    /// [`Compiled::eval_batch_soa_with`] on the default path.
    pub fn eval_batch_soa(&self, x: &[f32], y: &mut [f32], count: usize, mode: Mode) {
        self.check_batch(x, y, count);
        // SAFETY: lengths checked above, path available.
        unsafe { crate::simd::batch_soa(self, self.path, x.as_ptr(), y.as_mut_ptr(), count, mode) }
    }

    /// Row-by-row batch split over `threads` scoped threads (0: the number
    /// of available CPUs).  The split depends only on `count`, `threads`
    /// and the tile size, and every sample is computed by exactly the same
    /// operations whatever the split, so the results are identical to
    /// [`Compiled::eval_batch`].  A part whose thread the system refuses
    /// to create runs on the calling thread, so fewer threads may be used
    /// than asked for; this function never fails for want of threads.
    pub fn eval_batch_par(&self, x: &[f32], y: &mut [f32], count: usize, mode: Mode, threads: usize) {
        self.check_batch(x, y, count);
        let threads = if threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            threads
        };
        let parts = par_split(count, threads, self.tile(self.path));
        if parts.len() <= 1 {
            self.eval_batch(x, y, count, mode);
            return;
        }
        if self.path != Path::Scalar {
            // build the batch values once, before the threads need them
            self.bvals();
        }
        let (n, kk) = (self.n_in, self.n_out);
        std::thread::scope(|sc| {
            let mut yr = &mut y[..count * kk];
            let mut s0 = 0usize;
            for &len in &parts {
                let (yc, rest) = yr.split_at_mut(len * kk);
                yr = rest;
                let xc = &x[s0 * n..(s0 + len) * n];
                // A part whose thread cannot be created (the OS refuses
                // threads or memory for their stacks) is evaluated on the
                // calling thread: the split does not change any sample's
                // operations, so the results stay the same.  `spawn`
                // would panic here, and with panic = "abort" that ends
                // the host process.
                if let Err((xc, yc)) = spawn_part(sc, move |(xc, yc): (&[f32], &mut [f32])| {
                    self.eval_batch(xc, yc, len, mode)
                }, (xc, yc))
                {
                    self.eval_batch(xc, yc, len, mode);
                }
                s0 += len;
            }
        });
    }
}

/// Starts `f(arg)` on a new scoped thread; if the thread cannot be
/// created, hands `arg` back.
fn spawn_part<'s, 'e, A: Send + 'e, F>(
    sc: &'s std::thread::Scope<'s, 'e>,
    f: F,
    arg: A,
) -> Result<(), A>
where
    F: FnOnce(A) + Send + 'e,
{
    // The argument travels through a slot that the caller can take back
    // when the thread was not started (the closure is then dropped
    // without running).
    let slot = std::sync::Arc::new(std::sync::Mutex::new(Some(arg)));
    let theirs = std::sync::Arc::clone(&slot);
    let started = std::thread::Builder::new().spawn_scoped(sc, move || {
        let a = theirs.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(a) = a {
            f(a)
        }
    });
    match started {
        Ok(_) => Ok(()),
        Err(_) => {
            let a = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            a.map_or(Ok(()), Err)
        }
    }
}

/// Minimum samples per thread of the parallel batch: below it the thread
/// start-up costs more than it saves.
pub(crate) const PAR_MIN: usize = 2048;

/// Deterministic split of `count` samples into at most `threads` parts:
/// equal parts rounded up to a whole number of tiles, the last one shorter.
pub(crate) fn par_split(count: usize, threads: usize, tile: usize) -> Vec<usize> {
    let tile = tile.max(1);
    let by_size = (count / PAR_MIN).max(1);
    let parts = threads.max(1).min(by_size);
    let per = (count + parts - 1) / parts;
    let per = ((per + tile - 1) / tile) * tile;
    let mut out = Vec::new();
    let mut left = count;
    while left > 0 {
        let len = per.min(left);
        out.push(len);
        left -= len;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    /// Bytes of the model's own data: 8 per gate term, 8 per gate, 4 per
    /// support entry and 4 per bucket value.
    fn model_bytes(m: &Model) -> usize {
        m.tables
            .iter()
            .map(|t| 8 * t.gate_a.len() + 8 * t.depth + 4 * t.support.len() + 4 * (t.bias.len() + t.weight.len()))
            .sum()
    }

    /// n inputs, K = 1, `per * heavy` tables of depth `d` without support;
    /// the last gate of every `per`-th table lists all n inputs, the other
    /// gates have `short` terms.
    fn skewed(n: usize, heavy: usize, per: usize, d: usize, short: usize) -> Model {
        let mut b = String::new();
        let _ = writeln!(b, "fnet 1\ninputs {}\noutputs 1\ntables {}", n, heavy * per);
        for t in 0..heavy * per {
            let _ = writeln!(b, "table {} depth {} support 0", t, d);
            for g in 0..d {
                let nnz = if t % per == per - 1 && g == d - 1 { n } else { short };
                let _ = write!(b, "gate {} 0.25 {}", g, nnz);
                for i in 0..nnz {
                    let _ = write!(b, " {} {}", (i * 7 + t) % n, 1.0 + (i % 5) as f32 * 0.5);
                }
                b.push('\n');
            }
            b.push_str("support\n");
            for k in 0..1usize << d {
                let _ = writeln!(b, "row {} {}", k, k as f32 - 1.5);
            }
        }
        b.push_str("end\n");
        Model::load(b.as_bytes()).unwrap()
    }

    #[test]
    fn vec_steps_bounds_padding() {
        // similar term counts: no tail
        assert_eq!(vec_steps(&[4; 16], 16), 4);
        assert_eq!(vec_steps(&[3, 4, 5, 4], 4), 5);
        // one long gate among empty ones: at most 8 padded steps
        let mut v = vec![0usize; 16];
        v[3] = 4096;
        assert_eq!(vec_steps(&v, 16), 8);
        // storage bound for every block shape tried
        for l in [4usize, 8, 16] {
            for long in [0usize, 1, 9, 40, 100, 1000] {
                for nlong in 0..=l {
                    for short in [0usize, 1, 4, 30] {
                        let v: Vec<usize> = (0..l).map(|i| if i < nlong { long } else { short }).collect();
                        let e = vec_steps(&v, l);
                        let covered: usize = v.iter().map(|&n| n.min(e)).sum();
                        assert!(e * l <= 4 * covered + 8 * l, "{:?} L {} E {}", v, l, e);
                        assert!(e <= *v.iter().max().unwrap());
                    }
                }
            }
        }
    }

    #[test]
    fn compiled_size_stays_near_the_model() {
        // one gate with 2048 terms per 16 tables, the others empty: padding
        // every block to the long gate cost about 16 times the terms
        for (d, short) in [(1usize, 0usize), (2, 1), (3, 4)] {
            let m = skewed(2048, 8, 16, d, short);
            let c = Compiled::new(&m);
            for l in [16usize, 8, 4] {
                c.gblocks(l);
            }
            c.bvals();
            let (got, base) = (c.compiled_bytes(), model_bytes(&m));
            // flat copy (1x) + three gate block widths (each at most about
            // 4x the terms) + batch values (1x) + per-block constants;
            // measured about 5.7 times (most of it the 4-lane blocks, which
            // may pad up to 4 times); padding every block to its longest
            // gate gave about 30 times
            assert!(got <= 8 * base + 65536, "D {}：{} 位元組，模型 {} 位元組", d, got, base);
            let tails: usize = [16usize, 8, 4].iter().map(|&l| c.gblocks(l).tails.len()).sum();
            assert!(tails > 0, "D {}：沒有尾段", d);
        }
    }

    #[test]
    fn small_depth_batch_values_are_not_padded() {
        // D = 1, K = 256: padding every 2-bucket value to a vector of 16
        // cost 8 times the bucket data
        let m = Model::random(
            &crate::Shape { n_in: 4, n_out: 256, n_tables: 64, depth: 1, support: 1, gate_nnz: 2 },
            5,
        )
        .unwrap();
        let c = Compiled::new(&m);
        let bv = c.bvals();
        let data: usize = m.tables.iter().map(|t| t.bias.len() + t.weight.len()).sum();
        assert!(bv.vals.len() <= data + 16 * m.tables.len() + VALS_TAIL + 16, "{} 對 {}", bv.vals.len(), data);
    }

    #[test]
    fn only_the_default_width_is_built() {
        let m = skewed(64, 2, 4, 2, 3);
        let mut c = Compiled::new(&m);
        let built = |c: &Compiled| c.wide.gb.iter().filter(|g| g.get().is_some()).count();
        let want = usize::from(c.path() != Path::Scalar);
        assert_eq!(built(&c), want);
        assert!(c.wide.bv.get().is_none());
        c.set_path(Path::Scalar).unwrap();
        assert_eq!(built(&c), want);
    }
}
