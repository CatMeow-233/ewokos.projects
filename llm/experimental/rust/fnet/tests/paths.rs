//! Every evaluation path (each forced on in turn, the scalar path being the
//! reference) and every tuning give bit-identical results on random
//! models of irregular shapes with special inputs, single and batch, for
//! batch sizes of every remainder of the tile sizes.

mod common;
use common::*;
use fnet::{Compiled, Mode, Model, Path, Tuning};

fn tunings() -> Vec<Tuning> {
    let d = Tuning::default();
    vec![
        d,
        Tuning { unroll: 1, ..d },
        Tuning { unroll: 2, ..d },
        Tuning { unroll: 4, ..d },
        // gathers for every table above one register
        Tuning { perm_max: 1, ..d },
        // vectors across outputs always / never in the single path
        Tuning { vec_out_min_k: 0, ..d },
        Tuning { vec_out_min_k: usize::MAX, ..d },
    ]
}

fn check_model(c0: &Compiled, m: &Model, xs: &[f32], count: usize, what: &str) {
    let (n, k) = (m.n_in(), m.n_out());
    for mode in [Mode::Separate, Mode::Fused] {
        let mut want = vec![0.0f32; count * k];
        for s in 0..count {
            m.eval(&xs[s * n..(s + 1) * n], &mut want[s * k..(s + 1) * k], mode);
        }
        // SoA copy of the inputs
        let mut xsoa = vec![0.0f32; count * n];
        for s in 0..count {
            for i in 0..n {
                xsoa[i * count + s] = xs[s * n + i];
            }
        }
        for p in Path::available() {
            for t in tunings() {
                let mut c = c0.clone();
                c.set_tuning(t);
                let mut y = vec![0.0f32; k];
                for s in 0..count {
                    c.eval_with(p, &xs[s * n..(s + 1) * n], &mut y, mode).unwrap();
                    for o in 0..k {
                        assert!(
                            same(y[o], want[s * k + o]),
                            "{} {:?} {:?} {:?} 單筆 樣本 {} 輸出 {}：{:e} 應為 {:e}",
                            what, p, mode, t, s, o, y[o], want[s * k + o]
                        );
                    }
                }
                let mut yb = vec![f32::from_bits(0x7fc0_1234); count * k];
                c.eval_batch_with(p, xs, &mut yb, count, mode).unwrap();
                for i in 0..count * k {
                    assert!(same(yb[i], want[i]), "{} {:?} {:?} {:?} 批次 位置 {}", what, p, mode, t, i);
                }
                let mut ys = vec![0.0f32; count * k];
                c.eval_batch_soa_with(p, &xsoa, &mut ys, count, mode).unwrap();
                for s in 0..count {
                    for o in 0..k {
                        assert!(
                            same(ys[o * count + s], want[s * k + o]),
                            "{} {:?} {:?} {:?} SoA 批次 樣本 {} 輸出 {}",
                            what, p, mode, t, s, o
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn all_paths_match_scalar() {
    let mut r = Rng(0x5eed_0001);
    let n_models = std::env::var("FNET_TEST_MODELS").ok().and_then(|s| s.parse().ok()).unwrap_or(320);
    for mi in 0..n_models {
        let sp = spec(&mut r);
        let txt = model_text(&mut r, &sp);
        let m = Model::load(txt.as_bytes()).unwrap_or_else(|e| panic!("模型 {} 載入失敗：{}", mi, e));
        let c = Compiled::new(&m);
        // 1 ..= 67 samples: every remainder of the tiles 4 .. 64
        let count = mi % 67 + 1;
        let xs: Vec<f32> = (0..count * m.n_in()).map(|_| input(&mut r)).collect();
        check_model(&c, &m, &xs, count, &format!("模型 {}", mi));
    }
}

#[test]
fn long_gates_among_short_ones() {
    // A few gates list every input, the others few: the single-input path
    // evaluates the long gates' extra terms as scalar tails.
    let mut r = Rng(0x5eed_0002);
    for mi in 0..24 {
        let n = r.pick(&[40, 100, 200, 300]);
        let sp = Spec {
            n,
            k: r.pick(&[1, 2, 3, 5, 9, 16, 17]),
            m: r.pick(&[1, 3, 8, 20, 70]),
            dmax: r.pick(&[1, 2, 3, 6]),
            smax: r.pick(&[0, 1, 4]),
            zmax: r.pick(&[0, 1, 3, 6]),
            long: r.pick(&[3, 10, 30]),
        };
        let txt = model_text(&mut r, &sp);
        let m = Model::load(txt.as_bytes()).unwrap_or_else(|e| panic!("長閘模型 {} 載入失敗：{}", mi, e));
        let c = Compiled::new(&m);
        let count = mi % 19 + 1;
        let xs: Vec<f32> = (0..count * n).map(|_| input(&mut r)).collect();
        check_model(&c, &m, &xs, count, &format!("長閘模型 {}", mi));
    }
}

#[test]
fn gates_exactly_zero() {
    // g = c + a * x with exact cancellation: the bit must be 0 for +0 and -0
    let txt = "fnet 1\ninputs 2\noutputs 1\ntables 1\ntable 0 depth 2 support 1\n\
               gate 0 -1 1 0 1\ngate 1 0 2 0 0x1p0 1 -1\nsupport 1\n\
               row 0 1 1\nrow 1 2 1\nrow 2 3 1\nrow 3 4 1\nend\n";
    let m = Model::load(txt.as_bytes()).unwrap();
    let c = Compiled::new(&m);
    let xs = [1.0f32, 1.0, -0.0, -0.0, 1.0, 0.5, 2.0, 1.0, f32::NAN, 0.0];
    check_model(&c, &m, &xs, 5, "閘剛好為 0");
    let mut y = [0.0f32];
    m.eval(&[1.0, 1.0], &mut y, Mode::Separate);
    assert_eq!(y[0], 1.0 + 1.0); // bucket 0 (both gates exactly 0)
}

#[test]
fn large_parallel_batch() {
    let m = Model::random(
        &fnet::Shape { n_in: 16, n_out: 3, n_tables: 8, depth: 4, support: 4, gate_nnz: 4 },
        3,
    )
    .unwrap();
    let c = Compiled::new(&m);
    let mut r = Rng(7);
    let count = 9001;
    let xs: Vec<f32> = (0..count * 16).map(|_| input(&mut r)).collect();
    let mut a = vec![0.0f32; count * 3];
    let mut b = vec![0.0f32; count * 3];
    c.eval_batch(&xs, &mut a, count, Mode::Fused);
    for th in [2, 3, 4] {
        c.eval_batch_par(&xs, &mut b, count, Mode::Fused, th);
        assert!(a.iter().zip(&b).all(|(p, q)| same(*p, *q)), "平行批次與單執行緒不同（{} 個執行緒）", th);
    }
}
