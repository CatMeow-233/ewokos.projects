//! The source form of a model (the fields of `fnet_model`), the
//! deterministic random generator of `fnet_model_random`, the scalar
//! evaluator with the normative operation order of fnet.h section 2 (the
//! reference for every other path of this crate) and the double reference
//! `fnet_eval_ref`.

use crate::{Error, Mode, MAX_COEFS, MAX_DEPTH, MAX_INPUTS, MAX_OUTPUTS, MAX_TABLES};

/// One sub-table, as in `fnet_table`.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    /// D: 0 ..= 16.
    pub depth: usize,
    /// Strictly increasing input indices.
    pub support: Vec<u32>,
    /// `[depth]` gate constants.
    pub gate_c: Vec<f32>,
    /// `[depth]` number of (index, coefficient) pairs of each gate.
    pub gate_nnz: Vec<u32>,
    /// Concatenation of the gates' index lists (listed order).
    pub gate_idx: Vec<u32>,
    /// Concatenation of the gates' coefficient lists.
    pub gate_a: Vec<f32>,
    /// `[2^depth][n_out]`.
    pub bias: Vec<f32>,
    /// `[2^depth][n_out][n_support]`.
    pub weight: Vec<f32>,
}

/// A loaded model (the fields of `fnet_model`).  Built only by the loader
/// and the random generator, so every instance satisfies fnet.h section 3.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub(crate) n_in: usize,
    pub(crate) n_out: usize,
    pub(crate) tables: Vec<Table>,
    pub(crate) n_coefs: i64,
}

/// Number of stored floats of one table: D + 2^D * K * (1 + s); the gate
/// coefficients are counted separately.
pub(crate) fn table_coefs(depth: usize, n_out: usize, n_support: usize) -> i64 {
    depth as i64 + (1i64 << depth) * n_out as i64 * (1 + n_support as i64)
}

/// Shape of a random model (`fnet_shape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub n_in: usize,
    pub n_out: usize,
    pub n_tables: usize,
    /// D of every table.
    pub depth: usize,
    /// |S| of every table.
    pub support: usize,
    /// Pairs per gate.
    pub gate_nnz: usize,
}

fn sm64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Uniform in [-1, 1) on a 2^-23 grid (exact in float).
fn rnd_unit(s: &mut u64) -> f32 {
    let u = (sm64(s) >> 40) as i64 - 8_388_608;
    u as f32 * (1.0 / 8_388_608.0)
}

fn rnd_below(s: &mut u64, n: usize) -> usize {
    (((sm64(s) >> 32) * n as u64) >> 32) as usize
}

fn pick(s: &mut u64, perm: &mut [u32], k: usize, out: &mut Vec<u32>) {
    let n = perm.len();
    for i in 0..k {
        let r = i + rnd_below(s, n - i);
        perm.swap(i, r);
        out.push(perm[i]);
    }
}

impl Model {
    /// Loads a model text (see [`crate::parse::load_mem`]).
    pub fn load(buf: &[u8]) -> Result<Model, Error> {
        crate::parse::load_mem(buf)
    }

    /// Loads a model file (see [`crate::parse::load_file`]).
    pub fn load_file(path: &str) -> Result<Model, Error> {
        crate::parse::load_file(path)
    }

    /// The model text in the writer's form (hexadecimal floats).
    pub fn to_text(&self) -> String {
        crate::parse::write_mem(self)
    }

    pub fn n_in(&self) -> usize {
        self.n_in
    }
    pub fn n_out(&self) -> usize {
        self.n_out
    }
    pub fn n_coefs(&self) -> i64 {
        self.n_coefs
    }
    pub fn tables(&self) -> &[Table] {
        &self.tables
    }

    /// The deterministic random model of `fnet_model_random` (the same
    /// model as `fnetc gen` for the same shape and seed).
    pub fn random(sh: &Shape, seed: u64) -> Result<Model, Error> {
        if sh.n_in < 1
            || sh.n_in > MAX_INPUTS
            || sh.n_tables > MAX_TABLES
            || sh.depth > MAX_DEPTH
            || sh.support > sh.n_in
            || sh.gate_nnz > sh.n_in
        {
            return Err(Error {
                line: 0,
                msg: format!(
                    "隨機模型的形狀超出範圍（inputs {}、tables {}、depth {}、support {}、閘項數 {}）",
                    sh.n_in, sh.n_tables, sh.depth, sh.support, sh.gate_nnz
                ),
            });
        }
        if sh.n_out < 1 || sh.n_out > MAX_OUTPUTS {
            return Err(Error {
                line: 0,
                msg: format!("outputs = {} 超出範圍（1 到 {}）", sh.n_out, MAX_OUTPUTS),
            });
        }
        let mut coefs = 0i64;
        for t in 0..sh.n_tables {
            coefs += table_coefs(sh.depth, sh.n_out, sh.support);
            if coefs > MAX_COEFS {
                return Err(Error {
                    line: 0,
                    msg: format!("係數總數超過上限 {}（到第 {} 個子表為止）", MAX_COEFS, t),
                });
            }
        }
        coefs += (sh.n_tables * sh.depth * sh.gate_nnz) as i64;
        if coefs > MAX_COEFS {
            return Err(Error { line: 0, msg: format!("係數總數超過上限 {}", MAX_COEFS) });
        }
        let mut st = seed;
        let mut perm: Vec<u32> = (0..sh.n_in as u32).collect();
        let mut mark = vec![false; sh.n_in];
        let rows = 1usize << sh.depth;
        let mut tables = Vec::with_capacity(sh.n_tables);
        for _ in 0..sh.n_tables {
            let mut tb = Table {
                depth: sh.depth,
                support: Vec::with_capacity(sh.support),
                gate_c: Vec::new(),
                gate_nnz: vec![sh.gate_nnz as u32; sh.depth],
                gate_idx: Vec::new(),
                gate_a: Vec::new(),
                bias: Vec::with_capacity(rows * sh.n_out),
                weight: Vec::with_capacity(rows * sh.n_out * sh.support),
            };
            for _ in 0..sh.depth {
                tb.gate_c.push(0.5 * rnd_unit(&mut st));
                pick(&mut st, &mut perm, sh.gate_nnz, &mut tb.gate_idx);
                for _ in 0..sh.gate_nnz {
                    tb.gate_a.push(rnd_unit(&mut st));
                }
            }
            let mut sup = Vec::with_capacity(sh.support);
            pick(&mut st, &mut perm, sh.support, &mut sup);
            mark.iter_mut().for_each(|m| *m = false);
            for &i in &sup {
                mark[i as usize] = true;
            }
            tb.support.extend((0..sh.n_in as u32).filter(|&i| mark[i as usize]));
            for _ in 0..rows * sh.n_out {
                tb.bias.push(rnd_unit(&mut st));
            }
            for _ in 0..rows * sh.n_out * sh.support {
                tb.weight.push(rnd_unit(&mut st));
            }
            tables.push(tb);
        }
        Ok(Model { n_in: sh.n_in, n_out: sh.n_out, tables, n_coefs: coefs })
    }

    /// Bucket index of table `t` under the float arithmetic (`fnet_bucket`).
    pub fn bucket(&self, t: usize, x: &[f32], mode: Mode) -> usize {
        assert!(x.len() >= self.n_in, "x 的長度小於 inputs");
        let tb = &self.tables[t];
        match mode {
            Mode::Separate => bucket::<false>(tb, x),
            Mode::Fused => bucket::<true>(tb, x),
        }
    }

    /// The scalar evaluator (fnet.h section 2), the reference of this crate.
    ///
    /// # Panics
    /// If `x` is shorter than `n_in` or `y` shorter than `n_out`.
    pub fn eval(&self, x: &[f32], y: &mut [f32], mode: Mode) {
        assert!(x.len() >= self.n_in, "x 的長度小於 inputs");
        assert!(y.len() >= self.n_out, "y 的長度小於 outputs");
        match mode {
            Mode::Separate => eval_scalar::<false>(self, x, y),
            Mode::Fused => eval_scalar::<true>(self, x, y),
        }
    }

    /// The double reference (`fnet_eval_ref`): the mathematical definition
    /// evaluated in double, with the same summation order.
    pub fn eval_ref(&self, x: &[f64], y: &mut [f64]) {
        assert!(x.len() >= self.n_in, "x 的長度小於 inputs");
        assert!(y.len() >= self.n_out, "y 的長度小於 outputs");
        let kk = self.n_out;
        y[..kk].iter_mut().for_each(|v| *v = 0.0);
        for tb in &self.tables {
            let s = tb.support.len();
            let mut k = 0usize;
            let mut e0 = 0usize;
            for d in 0..tb.depth {
                let nnz = tb.gate_nnz[d] as usize;
                let mut g = tb.gate_c[d] as f64;
                for e in e0..e0 + nnz {
                    g += tb.gate_a[e] as f64 * x[tb.gate_idx[e] as usize];
                }
                k |= ((g > 0.0) as usize) << d;
                e0 += nnz;
            }
            let b = &tb.bias[k * kk..];
            let w = &tb.weight[k * kk * s..];
            for o in 0..kk {
                let mut t = b[o] as f64;
                for j in 0..s {
                    t += w[o * s + j] as f64 * x[tb.support[j] as usize];
                }
                y[o] += t;
            }
        }
    }
}

/// mul_add of fnet.h section 2: separate (two roundings) or fused.
#[inline(always)]
pub(crate) fn madd<const FUSED: bool>(a: f32, x: f32, s: f32) -> f32 {
    if FUSED {
        a.mul_add(x, s)
    } else {
        let p = a * x;
        s + p
    }
}

#[inline(always)]
fn bucket<const FUSED: bool>(tb: &Table, x: &[f32]) -> usize {
    let mut k = 0usize;
    let (mut ga, mut gi) = (&tb.gate_a[..], &tb.gate_idx[..]);
    for (d, (&c, &nnz)) in tb.gate_c.iter().zip(&tb.gate_nnz).enumerate() {
        let (a, ra) = ga.split_at(nnz as usize);
        let (i, ri) = gi.split_at(nnz as usize);
        let mut g = c;
        // terms in listed order
        for (&a, &i) in a.iter().zip(i) {
            g = madd::<FUSED>(a, x[i as usize], g);
        }
        // bit 1 only for g > +0: +0, -0 and NaN give 0
        k |= ((g > 0.0) as usize) << d;
        ga = ra;
        gi = ri;
    }
    k
}

#[inline(always)]
pub(crate) fn eval_scalar<const FUSED: bool>(m: &Model, x: &[f32], y: &mut [f32]) {
    let kk = m.n_out;
    if m.tables.is_empty() {
        y[..kk].iter_mut().for_each(|v| *v = 0.0);
        return;
    }
    for (t, tb) in m.tables.iter().enumerate() {
        let s = tb.support.len();
        let k = bucket::<FUSED>(tb, x);
        let b = &tb.bias[k * kk..(k + 1) * kk];
        let w = &tb.weight[k * kk * s..(k + 1) * kk * s];
        let y = &mut y[..kk];
        for o in 0..kk {
            let mut v = b[o];
            // support order (ascending input index)
            for (&wj, &ij) in w[o * s..(o + 1) * s].iter().zip(&tb.support) {
                v = madd::<FUSED>(wj, x[ij as usize], v);
            }
            y[o] = if t == 0 { v } else { y[o] + v };
        }
    }
}
