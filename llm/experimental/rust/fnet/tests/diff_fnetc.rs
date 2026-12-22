//! Differential test against the C tool fnetc (llm/experimental/formula).
//! Runs only when FNETC names a built fnetc (tests/run.sh sets it);
//! otherwise it prints a skip notice and passes.
//!
//! Environment: FNETC (path), FNET_DIFF_OUT (directory for temporary files, default
//! the system temporary directory), FNET_DIFF_MODELS (default 300),
//! FNET_DIFF_MUTANTS (default 20000), FNET_DIFF_JOBS (default 2).

mod common;
use common::*;
use fnet::cfmt::fmt_g;
use fnet::parse::format_hex;
use fnet::{Compiled, Mode, Model, Path, Shape};
use std::path::PathBuf;
use std::process::Command;

struct Env {
    fnetc: String,
    out: PathBuf,
    jobs: usize,
}

fn env() -> Option<Env> {
    let fnetc = std::env::var("FNETC").ok().filter(|s| !s.is_empty())?;
    let out = std::env::var("FNET_DIFF_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("fnet_diff"));
    std::fs::create_dir_all(&out).expect("無法建立 FNET_DIFF_OUT 目錄");
    let jobs = std::env::var("FNET_DIFF_JOBS").ok().and_then(|s| s.parse().ok()).unwrap_or(2usize).max(1);
    Some(Env { fnetc, out, jobs })
}

fn num_env(name: &str, def: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(def)
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

fn run(cmd: &str, args: &[String], envs: &[(&str, &str)]) -> Run {
    let mut c = Command::new(cmd);
    c.args(args);
    for (k, v) in envs {
        c.env(k, v);
    }
    let o = c.output().unwrap_or_else(|e| panic!("無法執行 {}：{}", cmd, e));
    Run {
        code: o.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&o.stdout).into_owned(),
        err: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

/// Splits 0..n over `jobs` threads (worker w takes i % jobs == w).
fn par(jobs: usize, n: usize, f: impl Fn(usize, usize) + Sync) {
    std::thread::scope(|s| {
        for w in 0..jobs {
            let f = &f;
            s.spawn(move || {
                for i in (w..n).step_by(jobs) {
                    f(w, i);
                }
            });
        }
    });
}

/// The text `fnetc eval` prints for outputs y and reference yd.
fn eval_text(mode: Mode, y: &[f32], yd: &[f64]) -> String {
    let mut s = format!(
        "# 模式：{}；每行：輸出編號、float 求值器（十進位與十六進位）、double 參考\n",
        if mode == Mode::Fused { "融合乘加" } else { "分開乘加" }
    );
    for o in 0..y.len() {
        s += &format!("y[{}] = {} ({})  ref = {}\n", o, fmt_g(y[o] as f64, 9), format_hex(y[o]), fmt_g(yd[o], 17));
    }
    s
}

/// The hexadecimal column of an eval text (bits of y, NaN as "nan").
fn hex_col(s: &str) -> Vec<String> {
    s.lines()
        .filter(|l| l.starts_with("y["))
        .map(|l| l.split('(').nth(1).and_then(|t| t.split(')').next()).unwrap_or("").to_string())
        .collect()
}

/// The text with the sign of NaN dropped.  Which NaN an operation returns
/// depends on the operand order the C compiler picked (gcc and clang differ);
/// the evaluators only promise a NaN.
fn no_nan_sign(s: &str) -> String {
    s.replace("-nan", "nan")
}

#[test]
fn eval_matches_fnetc() {
    let e = match env() {
        Some(e) => e,
        None => {
            eprintln!("略過：沒有設定 FNETC（由 tests/run.sh 設定）");
            return;
        }
    };
    let n_models = num_env("FNET_DIFF_MODELS", 300);
    let tool = env!("CARGO_BIN_EXE_fnet-rs");
    let fails = std::sync::atomic::AtomicUsize::new(0);
    let nan_sign_only = std::sync::atomic::AtomicUsize::new(0);
    let checked = std::sync::atomic::AtomicUsize::new(0);
    par(e.jobs, n_models, |w, mi| {
        let mut r = Rng(0xd1ff_0000 + mi as u64);
        let sp = spec(&mut r);
        // keep fnetc's per-call load cheap: no 2^16-bucket models here
        let sp = if sp.dmax == 16 { Spec { dmax: 12, ..sp } } else { sp };
        let txt = model_text(&mut r, &sp);
        let path = e.out.join(format!("eval_{}.fnet", w));
        std::fs::write(&path, &txt).unwrap();
        let ps = path.to_string_lossy().into_owned();
        let m = Model::load(txt.as_bytes()).unwrap();
        let c = Compiled::new(&m);
        let (n, k) = (m.n_in(), m.n_out());
        let count = mi % 9 + 1;
        let xs: Vec<f32> = (0..count * n).map(|_| input(&mut r)).collect();
        for mode in [Mode::Separate, Mode::Fused] {
            let mut batch = std::collections::HashMap::new();
            for p in Path::available() {
                let mut y = vec![0.0f32; count * k];
                c.eval_batch_with(p, &xs, &mut y, count, mode).unwrap();
                batch.insert(p, y);
            }
            for s in 0..count {
                let x = &xs[s * n..(s + 1) * n];
                let mut args = vec!["eval".to_string(), ps.clone()];
                if mode == Mode::Fused {
                    args.push("--fma".into());
                }
                args.extend(x.iter().map(|&v| format_hex(v)));
                let cr = run(&e.fnetc, &args, &[]);
                assert_eq!(cr.code, 0, "fnetc eval 失敗：{}", cr.err);
                let want_hex = hex_col(&cr.out);
                let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
                let mut yd = vec![0.0f64; k];
                m.eval_ref(&xd, &mut yd);
                for p in Path::available() {
                    let mut y = vec![0.0f32; k];
                    c.eval_with(p, x, &mut y, mode).unwrap();
                    let txt = eval_text(mode, &y, &yd);
                    let bt = eval_text(mode, &batch[&p][s * k..(s + 1) * k], &yd);
                    checked.fetch_add(2, std::sync::atomic::Ordering::Relaxed);
                    if hex_col(&txt) != want_hex || hex_col(&bt) != want_hex {
                        fails.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("不一致：模型 {} 樣本 {} {:?} {:?}\nfnetc：\n{}fnet：\n{}", mi, s, p, mode, cr.out, txt);
                    } else if no_nan_sign(&txt) != no_nan_sign(&cr.out) {
                        fails.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("十進位欄不一致：模型 {} 樣本 {} {:?}\n{}{}", mi, s, p, cr.out, txt);
                    } else if txt != cr.out && p == Path::Scalar {
                        nan_sign_only.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("只有十進位欄不同（NaN 的正負號）：模型 {} 樣本 {}\n{}{}", mi, s, cr.out, txt);
                    }
                }
                // the tool, on every fourth model, on every path
                if mi % 4 == 0 {
                    for p in Path::available() {
                        let tr = run(tool, &args, &[("FNET_RS_PATH", p.name())]);
                        assert_eq!(tr.code, 0);
                        if no_nan_sign(&tr.out) != no_nan_sign(&cr.out) {
                            fails.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            eprintln!("工具不一致：模型 {} {:?}\n{}{}", mi, p, cr.out, tr.out);
                        }
                    }
                }
            }
        }
    });
    let f = fails.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "eval 差分：{} 個模型、{} 次路徑比較、{} 次不一致、{} 次只有 NaN 正負號不同",
        n_models,
        checked.load(std::sync::atomic::Ordering::Relaxed),
        f,
        nan_sign_only.load(std::sync::atomic::Ordering::Relaxed)
    );
    assert_eq!(f, 0);
}

const TOKENS: &[&str] = &[
    "0", "1", "2", "-0", "+0", "007", "4294967296", "2147483647", "2147483648", "9999999999",
    "99999999999", "0x1p128", "0x1p127", "0x1.fffffep127", "0x1.ffffffp127", "0x1p-149",
    "0x1p-150", "0x0.000002p-126", "0x3p-150", "1e39", "3.4028235e38", "3.4028236e38", "1e-50",
    "1.4e-45", "7e-46", ".5", "1.", ".", "0x.8p1", "0x1.p0", "0x.p0", "0x", "0xp1", "nan", "inf",
    "-inf", "+1", "--1", "+-1", "1e", "1e+", "0x1p+", "0x1p", "0x1.000001p0", "0x1.0000010p0",
    "0x0000000000000000001p0", "0x100000000000000000p-68", "0x10000000000000p-52",
    "0x1000000000000001p0", "0X1P0", "1E2", "1,5", "1.5.5", "0x1.8p1.0", "１", "a", "#", "end",
    "row", "gate", "table", "support", "depth", "fnet", "inputs", "outputs", "tables",
    "1.0000000000000000000000000000000000000000000000000000000000000000",
    "1.000000000000000000000000000000000000000000000000000000000000000",
    "+1.000000000000000000000000000000000000000000000000000000000000000",
    "65536", "65537", "1024", "1025", "16", "17", "0x1p+99999999999", "0x0p+99999999999",
    "0e999999999", "1e-999999999",
];

fn mutate(r: &mut Rng, base: &[u8]) -> Vec<u8> {
    let mut v = base.to_vec();
    for _ in 0..1 + r.below(3) {
        let len = v.len();
        match r.below(14) {
            0 if len > 0 => {
                v.remove(r.below(len));
            }
            1 => {
                let b = r.pick(b" \t\n\r#0123456789.xXpPeE+-af\x00\x80\x7f\x0b");
                v.insert(r.below(len + 1), b);
            }
            2 if len > 0 => {
                let i = r.below(len);
                v[i] = r.pick(b" \t\n\r#0123456789.xpe+-z\x00");
            }
            3..=6 => {
                // replace a token
                let toks: Vec<(usize, usize)> = token_spans(&v);
                if !toks.is_empty() {
                    let (a, b) = toks[r.below(toks.len())];
                    let t = r.pick(TOKENS).as_bytes().to_vec();
                    v.splice(a..b, t);
                }
            }
            7 => {
                // integer +- 1
                let toks: Vec<(usize, usize)> = token_spans(&v)
                    .into_iter()
                    .filter(|&(a, b)| v[a..b].iter().all(u8::is_ascii_digit) && b - a < 9)
                    .collect();
                if !toks.is_empty() {
                    let (a, b) = toks[r.below(toks.len())];
                    let x: i64 = std::str::from_utf8(&v[a..b]).unwrap().parse().unwrap();
                    let y = if r.chance(50) { x + 1 } else { (x - 1).max(0) };
                    v.splice(a..b, y.to_string().into_bytes());
                }
            }
            8 | 9 => {
                let mut lines: Vec<Vec<u8>> = v.split(|&c| c == b'\n').map(|l| l.to_vec()).collect();
                let n = lines.len();
                match r.below(4) {
                    0 => {
                        lines.remove(r.below(n));
                    }
                    1 => {
                        let l = lines[r.below(n)].clone();
                        lines.insert(r.below(n + 1), l);
                    }
                    2 => {
                        let (a, b) = (r.below(n), r.below(n));
                        lines.swap(a, b);
                    }
                    _ => {
                        let extra: &[u8] = r.pick(&[&b"# comment"[..], b"", b"  \t ", b"\r", b"#", b"x", b"end"]);
                        lines.insert(r.below(n + 1), extra.to_vec());
                    }
                }
                v = lines.join(&b'\n');
            }
            10 if len > 0 => v.truncate(r.below(len)),
            11 => {
                let t: &[u8] = r.pick(&[&b"x\n"[..], b"# ok\n", b"end\n", b"\n\n", b"\0"]);
                v.extend_from_slice(t);
            }
            12 => {
                // CRLF line ends
                let mut o = Vec::new();
                for &c in &v {
                    if c == b'\n' {
                        o.push(b'\r');
                    }
                    o.push(c);
                }
                v = o;
            }
            _ => {
                // separator change: spaces to tabs or doubled
                for c in v.iter_mut() {
                    if *c == b' ' && r.chance(30) {
                        *c = b'\t';
                    }
                }
            }
        }
    }
    v
}

fn token_spans(v: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < v.len() {
        if matches!(v[i], b' ' | b'\t' | b'\n') {
            i += 1;
            continue;
        }
        let a = i;
        while i < v.len() && !matches!(v[i], b' ' | b'\t' | b'\n') {
            i += 1;
        }
        out.push((a, i));
    }
    out
}

fn check_text(m: &Model) -> String {
    let (mut dmin, mut dmax, mut smax) = (fnet::MAX_DEPTH, 0, 0);
    for t in m.tables() {
        dmin = dmin.min(t.depth);
        dmax = dmax.max(t.depth);
        smax = smax.max(t.support.len());
    }
    if m.tables().is_empty() {
        dmin = 0;
    }
    format!(
        "格式正確：inputs {}、outputs {}、tables {}、係數 {} 個、depth {} 到 {}、support 最多 {} 個\n",
        m.n_in(),
        m.n_out(),
        m.tables().len(),
        m.n_coefs(),
        dmin,
        dmax,
        smax
    )
}

#[test]
fn loader_matches_fnetc() {
    let e = match env() {
        Some(e) => e,
        None => {
            eprintln!("略過：沒有設定 FNETC（由 tests/run.sh 設定）");
            return;
        }
    };
    let n_mut = num_env("FNET_DIFF_MUTANTS", 20000);
    let tool = env!("CARGO_BIN_EXE_fnet-rs");
    // base texts: small random models of several shapes, both number forms
    let mut r = Rng(0xbadf_11e5);
    let mut bases: Vec<Vec<u8>> = Vec::new();
    for _ in 0..40 {
        let sp = Spec { n: 1 + r.below(6), k: 1 + r.below(3), m: r.below(4), dmax: 2, smax: 2, zmax: 3, long: 0 };
        let sp = Spec { smax: sp.smax.min(sp.n), zmax: sp.zmax.min(sp.n), ..sp };
        bases.push(model_text(&mut r, &sp).into_bytes());
    }
    bases.push(b"fnet 1\ninputs 1\noutputs 1\ntables 0\nend\n".to_vec());
    bases.push(b"# c\n\nfnet 1\ninputs 2\noutputs 1\ntables 1\ntable 0 depth 0 support 0\nsupport\nrow 0 1\nend\n# t\n".to_vec());
    let accepted = std::sync::atomic::AtomicUsize::new(0);
    let fails = std::sync::atomic::AtomicUsize::new(0);
    par(e.jobs, n_mut, |w, i| {
        let mut r = Rng(0x0c0f_fee0_0000 + i as u64);
        let base = &bases[r.below(bases.len())];
        let text = if i < bases.len() { base.clone() } else { mutate(&mut r, base) };
        let path = e.out.join(format!("mut_{}.fnet", w));
        std::fs::write(&path, &text).unwrap();
        let ps = path.to_string_lossy().into_owned();
        let cr = run(&e.fnetc, &["check".into(), ps.clone()], &[]);
        let (code, out, err) = match Model::load(&text) {
            Ok(m) => {
                accepted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (0, check_text(&m), String::new())
            }
            Err(er) => (1, String::new(), format!("fnetc：{}：{}\n", ps, er.msg)),
        };
        let ok = cr.code == code && cr.out == out && cr.err == err;
        // the tool itself on every 16th file
        let tool_ok = i % 16 != 0 || {
            let tr = run(tool, &["check".into(), ps.clone()], &[]);
            tr.code == cr.code && tr.out == cr.out && tr.err.replacen("fnet-rs：", "fnetc：", 1) == cr.err
        };
        if (!ok || !tool_ok) && fails.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 {
            let keep = e.out.join(format!("fail_{}.fnet", i));
            let _ = std::fs::write(&keep, &text);
            eprintln!(
                "不一致（{}）：fnetc {} {:?} {:?}；fnet {} {:?} {:?}；工具一致：{}",
                keep.display(), cr.code, cr.out, cr.err, code, out, err, tool_ok
            );
        }
    });
    let f = fails.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "載入差分：{} 個檔案（{} 個被接受）、{} 個不一致",
        n_mut,
        accepted.load(std::sync::atomic::Ordering::Relaxed),
        f
    );
    assert_eq!(f, 0);
}

#[test]
fn gen_matches_fnetc() {
    let e = match env() {
        Some(e) => e,
        None => {
            eprintln!("略過：沒有設定 FNETC（由 tests/run.sh 設定）");
            return;
        }
    };
    let tool = env!("CARGO_BIN_EXE_fnet-rs");
    for (sh, seed) in [
        (Shape { n_in: 16, n_out: 1, n_tables: 8, depth: 4, support: 4, gate_nnz: 4 }, 1u64),
        (Shape { n_in: 64, n_out: 3, n_tables: 16, depth: 6, support: 8, gate_nnz: 4 }, 1),
        (Shape { n_in: 5, n_out: 2, n_tables: 3, depth: 0, support: 0, gate_nnz: 0 }, 0xdead_beef),
        (Shape { n_in: 1, n_out: 7, n_tables: 2, depth: 3, support: 1, gate_nnz: 1 }, 99),
    ] {
        let args: Vec<String> = [
            "gen", "--inputs", &sh.n_in.to_string(), "--outputs", &sh.n_out.to_string(), "--tables",
            &sh.n_tables.to_string(), "--gates", &sh.depth.to_string(), "--support",
            &sh.support.to_string(), "--gate-nnz", &sh.gate_nnz.to_string(), "--seed", &seed.to_string(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cr = run(&e.fnetc, &args, &[]);
        let tr = run(tool, &args, &[]);
        let lib = Model::random(&sh, seed).unwrap().to_text();
        assert_eq!(cr.code, 0);
        assert_eq!(cr.out, lib, "gen 的模型與 fnetc 不同：{:?}", sh);
        assert_eq!(tr.out, cr.out);
    }
}
