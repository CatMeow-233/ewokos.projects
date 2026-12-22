//! fnet-rs: command-line tool of the Rust runtime.
//!
//!   fnet-rs check <model.fnet>              same output as `fnetc check`
//!   fnet-rs eval  <model.fnet> [--fma] x... same output as `fnetc eval`
//!   fnet-rs gen   ...                       same output as `fnetc gen`
//!   fnet-rs bench <model.fnet> [options]    ns per evaluation, per path
//!
//! Exit status: 0 success, 1 failure, 2 usage error (as fnetc).  Messages
//! go to standard error with the prefix "fnet-rs：" where fnetc writes
//! "fnetc："; standard output is byte-identical to fnetc's.

use fnet::{cfmt::fmt_g, parse, Compiled, Mode, Model, Path, Shape, Tuning};
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

const USAGE: &str = "用法：
  fnet-rs check <模型.fnet>                      檢查模型並印出摘要（輸出與 fnetc check 相同）
  fnet-rs eval <模型.fnet> [--fma] <x0> <x1> ...  印出 float 求值器與 double 參考的輸出（與 fnetc eval 相同）
  fnet-rs gen --inputs N --outputs K --tables M --gates D --support S
              [--gate-nnz Z] [--seed U] [-o <模型.fnet>]
                                                 寫出與 fnetc gen 相同的決定性隨機模型
  fnet-rs bench <模型.fnet> [--fma] [--iters N] [--batch B] [--repeat R]
                [--path 路徑] [--threads T] [--unroll U] [--perm-max P] [--vec-out-k K] [--soa] [--only single|batch] [--scale E] [--raw]
                                                 量每次求值的時間（每個可用的路徑；只代表這台主機）
  fnet-rs paths                                  列出這台機器可用的路徑
  fnet-rs --help
環境變數 FNET_RS_PATH（scalar、avx2、avx512、neon）選 eval 用的路徑；預設用可用的向量路徑中最寬的一個。
結束碼：0 成功、1 失敗、2 用法錯誤。
";

fn usage(why: Option<&str>) -> i32 {
    if let Some(w) = why {
        eprintln!("fnet-rs：{}", w);
    }
    eprint!("{}", USAGE);
    2
}

fn all_digits(s: &str, digits: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| digits.contains(c))
}

fn get_int_arg(s: &str, lo: i64, hi: i64) -> Option<i64> {
    if !all_digits(s, "0123456789") {
        return None;
    }
    let v: i64 = s.parse().ok()?;
    (lo..=hi).contains(&v).then_some(v)
}

fn load(path: &str) -> Option<Model> {
    match Model::load_file(path) {
        Ok(m) => Some(m),
        Err(e) => {
            eprintln!("fnet-rs：{}：{}", path, e.msg);
            None
        }
    }
}

fn cmd_check(args: &[String], out: &mut Vec<u8>) -> i32 {
    if args.len() != 1 {
        return usage(Some("check 需要剛好一個模型檔"));
    }
    let m = match load(&args[0]) {
        Some(m) => m,
        None => return 1,
    };
    let mut dmin = fnet::MAX_DEPTH;
    let (mut dmax, mut smax) = (0usize, 0usize);
    for t in m.tables() {
        dmin = dmin.min(t.depth);
        dmax = dmax.max(t.depth);
        smax = smax.max(t.support.len());
    }
    if m.tables().is_empty() {
        dmin = 0;
    }
    let _ = writeln!(
        out,
        "格式正確：inputs {}、outputs {}、tables {}、係數 {} 個、depth {} 到 {}、support 最多 {} 個",
        m.n_in(),
        m.n_out(),
        m.tables().len(),
        m.n_coefs(),
        dmin,
        dmax,
        smax
    );
    0
}

fn parse_x(s: &str) -> Option<f32> {
    match s {
        "nan" => Some(f32::NAN),
        "inf" | "+inf" => Some(f32::INFINITY),
        "-inf" => Some(f32::NEG_INFINITY),
        _ => parse::parse_float(s),
    }
}

fn cmd_eval(args: &[String], out: &mut Vec<u8>) -> i32 {
    if args.is_empty() {
        return usage(Some("eval 需要模型檔與輸入值"));
    }
    let mut mode = Mode::Separate;
    let mut x = Vec::new();
    for a in &args[1..] {
        if a == "--fma" {
            mode = Mode::Fused;
        } else if let Some(v) = parse_x(a) {
            x.push(v);
        } else {
            eprintln!("fnet-rs：輸入值「{}」不是數字", a);
            return 2;
        }
    }
    let m = match load(&args[0]) {
        Some(m) => m,
        None => return 1,
    };
    if x.len() != m.n_in() {
        eprintln!("fnet-rs：模型有 {} 個輸入，卻給了 {} 個值", m.n_in(), x.len());
        return 2;
    }
    let c = Compiled::from_model(m);
    let m = c.model();
    let mut y = vec![0.0f32; m.n_out()];
    let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let mut yd = vec![0.0f64; m.n_out()];
    c.eval(&x, &mut y, mode);
    m.eval_ref(&xd, &mut yd);
    let _ = writeln!(
        out,
        "# 模式：{}；每行：輸出編號、float 求值器（十進位與十六進位）、double 參考",
        if mode == Mode::Fused { "融合乘加" } else { "分開乘加" }
    );
    for o in 0..m.n_out() {
        let _ = writeln!(
            out,
            "y[{}] = {} ({})  ref = {}",
            o,
            fmt_g(y[o] as f64, 9),
            parse::format_hex(y[o]),
            fmt_g(yd[o], 17)
        );
    }
    0
}

fn cmd_gen(args: &[String], out: &mut Vec<u8>) -> i32 {
    let mut v = [0usize; 5];
    let mut have = 0u32;
    let mut nnz: Option<usize> = None;
    let mut seed: u64 = 1;
    let mut outp: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if i + 1 >= args.len() {
            return usage(Some("gen 的參數少了值"));
        }
        let (slot, lo, hi, bit) = match a {
            "--inputs" => (0, 1, fnet::MAX_INPUTS as i64, 1),
            "--outputs" => (1, 1, fnet::MAX_OUTPUTS as i64, 2),
            "--tables" => (2, 0, fnet::MAX_TABLES as i64, 4),
            "--gates" => (3, 0, fnet::MAX_DEPTH as i64, 8),
            "--support" => (4, 0, fnet::MAX_INPUTS as i64, 16),
            "--gate-nnz" => (5, 0, fnet::MAX_INPUTS as i64, 0),
            "-o" => {
                outp = Some(args[i + 1].as_str());
                i += 2;
                continue;
            }
            "--seed" => {
                let s = args[i + 1].as_str();
                let (body, base) = if s.starts_with("0x") || s.starts_with("0X") {
                    (&s[2..], 16)
                } else {
                    (s, 10)
                };
                let digits = if base == 16 { "0123456789abcdefABCDEF" } else { "0123456789" };
                match (all_digits(body, digits), u64::from_str_radix(body, base)) {
                    (true, Ok(u)) => seed = u,
                    _ => return usage(Some("--seed 要是非負整數（十進位，或 0x 開頭的十六進位）")),
                }
                i += 2;
                continue;
            }
            _ => return usage(Some("gen 不認得這個參數")),
        };
        match get_int_arg(&args[i + 1], lo, hi.min(i32::MAX as i64)) {
            Some(x) if slot == 5 => nnz = Some(x as usize),
            Some(x) => v[slot] = x as usize,
            None => return usage(Some("gen 的數值超出範圍")),
        }
        have |= bit;
        i += 2;
    }
    if have != 31 {
        return usage(Some("gen 需要 --inputs --outputs --tables --gates --support"));
    }
    let sh = Shape {
        n_in: v[0],
        n_out: v[1],
        n_tables: v[2],
        depth: v[3],
        support: v[4],
        gate_nnz: nnz.unwrap_or(v[0].min(4)),
    };
    if sh.support > sh.n_in || sh.gate_nnz > sh.n_in {
        return usage(Some("--support 與 --gate-nnz 不能大於 --inputs"));
    }
    let m = match Model::random(&sh, seed) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("fnet-rs：{}", e.msg);
            return 1;
        }
    };
    let txt = m.to_text();
    match outp {
        Some(p) => {
            if std::fs::write(p, txt.as_bytes()).is_err() {
                eprintln!("fnet-rs：無法寫入檔案 {}", p);
                return 1;
            }
        }
        None => out.extend_from_slice(txt.as_bytes()),
    }
    0
}

/// The input vectors of `fnetc bench` (same generator and values).
fn bench_inputs(count: usize, n: usize) -> Vec<f32> {
    let mut st: u64 = 12345;
    (0..count * n)
        .map(|_| {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 40) as i64 - 8_388_608) as f32 * (1.0 / 8_388_608.0)
        })
        .collect()
}

struct Stat {
    min: f64,
    max: f64,
}

fn repeat(r: usize, mut f: impl FnMut() -> f64) -> Stat {
    let mut s = Stat { min: f64::INFINITY, max: 0.0 };
    for _ in 0..r {
        let v = f();
        s.min = s.min.min(v);
        s.max = s.max.max(v);
    }
    s
}

fn time_single(c: &Compiled, p: Path, xs: &[f32], iters: usize, mode: Mode) -> f64 {
    let (n, k) = (c.n_in(), c.n_out());
    let nv = xs.len() / n;
    let mut y = vec![0.0f32; k];
    let mut sink = 0.0f64;
    for it in 0..iters.min(1000) {
        let _ = c.eval_with(p, &xs[(it % nv) * n..], &mut y, mode);
    }
    let t0 = Instant::now();
    for it in 0..iters {
        let _ = c.eval_with(p, black_box(&xs[(it % nv) * n..]), &mut y, mode);
        for v in &y {
            sink += *v as f64;
        }
    }
    let dt = t0.elapsed().as_nanos() as f64;
    black_box(sink);
    dt / iters as f64
}

fn time_batch(c: &Compiled, p: Path, xs: &[f32], iters: usize, mode: Mode, threads: usize, soa: bool) -> f64 {
    let (n, k) = (c.n_in(), c.n_out());
    let count = xs.len() / n;
    let mut y = vec![0.0f32; count * k];
    let reps = (iters / count).max(1);
    let mut cc = c.clone();
    let _ = cc.set_path(p);
    let run = |y: &mut [f32]| {
        if soa {
            cc.eval_batch_soa(xs, y, count, mode);
        } else if threads > 1 {
            cc.eval_batch_par(xs, y, count, mode, threads);
        } else {
            cc.eval_batch(xs, y, count, mode);
        }
    };
    run(&mut y);
    let t0 = Instant::now();
    for _ in 0..reps {
        run(black_box(&mut y));
    }
    let dt = t0.elapsed().as_nanos() as f64;
    black_box(&y);
    dt / (reps * count) as f64
}

fn cmd_bench(args: &[String], out: &mut Vec<u8>) -> i32 {
    let mut mode = Mode::Separate;
    let (mut iters, mut batch, mut rep, mut threads) = (1_000_000usize, 4096usize, 5usize, 1usize);
    let mut paths: Option<Vec<Path>> = None;
    let mut tun = Tuning::default();
    let mut model: Option<&str> = None;
    let mut raw = false;
    let mut soa = false;
    let (mut do_single, mut do_batch) = (true, true);
    let mut scale_e: i32 = 0;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let val = |lo: i64, hi: i64| args.get(i + 1).and_then(|s| get_int_arg(s, lo, hi)).map(|v| v as usize);
        match a {
            "--fma" => {
                mode = Mode::Fused;
                i += 1;
                continue;
            }
            "--raw" => {
                raw = true;
                i += 1;
                continue;
            }
            "--soa" => {
                soa = true;
                i += 1;
                continue;
            }
            "--scale" => match args.get(i + 1).and_then(|s| s.parse::<i32>().ok()) {
                Some(e) if (-149..=0).contains(&e) => scale_e = e,
                _ => return usage(Some("--scale 要是 -149 到 0 的整數（輸入乘上 2 的這個次方）")),
            },
            "--only" => match args.get(i + 1).map(|s| s.as_str()) {
                Some("single") => do_batch = false,
                Some("batch") => do_single = false,
                _ => return usage(Some("--only 要是 single 或 batch")),
            },
            "--path" => {
                let p = args.get(i + 1).and_then(|s| Path::from_name(s));
                match p {
                    Some(p) if p.is_available() => paths = Some(vec![p]),
                    _ => return usage(Some("--path 要是這台機器可用的路徑（見 fnet-rs paths）")),
                }
            }
            "--iters" => match val(1, i32::MAX as i64) {
                Some(v) => iters = v,
                None => return usage(Some("--iters 要是正整數")),
            },
            "--batch" => match val(1, 1 << 24) {
                Some(v) => batch = v,
                None => return usage(Some("--batch 要是 1 到 16777216 的整數")),
            },
            "--repeat" => match val(1, 1000) {
                Some(v) => rep = v,
                None => return usage(Some("--repeat 要是 1 到 1000 的整數")),
            },
            "--threads" => match val(1, 256) {
                Some(v) => threads = v,
                None => return usage(Some("--threads 要是 1 到 256 的整數")),
            },
            "--unroll" => match val(1, 4) {
                Some(v) => tun.unroll = v,
                None => return usage(Some("--unroll 要是 1、2 或 4")),
            },
            "--perm-max" => match val(1, 1 << 16) {
                Some(v) => tun.perm_max = v,
                None => return usage(Some("--perm-max 要是正整數")),
            },
            "--vec-out-k" => match val(0, 1 << 20) {
                Some(v) => tun.vec_out_min_k = v,
                None => return usage(Some("--vec-out-k 要是非負整數")),
            },
            _ if a.starts_with('-') || model.is_some() => return usage(Some("bench 的參數不對")),
            _ => {
                model = Some(a);
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let model = match model {
        Some(m) => m,
        None => return usage(Some("bench 需要模型檔")),
    };
    let m = match load(model) {
        Some(m) => m,
        None => return 1,
    };
    let mut c = Compiled::from_model(m);
    c.set_tuning(tun);
    let m = c.model().clone();
    let paths = paths.unwrap_or_else(Path::available);
    // --scale E: inputs times 2^E (E = -130 makes them subnormal)
    let sc = (scale_e as f64).exp2() as f32;
    let x256: Vec<f32> = bench_inputs(256, m.n_in()).iter().map(|v| v * sc).collect();
    let xb: Vec<f32> = bench_inputs(batch, m.n_in()).iter().map(|v| v * sc).collect();
    let _ = writeln!(
        out,
        "fnet-rs 基準（{}）：inputs {}、outputs {}、tables {}；單筆 {} 次、批次 {} 筆；每格重複 {} 次，印最小值與最大值（ns/次）",
        if mode == Mode::Fused { "融合乘加" } else { "分開乘加" },
        m.n_in(),
        m.n_out(),
        m.tables().len(),
        iters,
        batch,
        rep
    );
    let t = c.tuning();
    let _ = writeln!(
        out,
        "調整值：unroll {}、perm-max {}、vec-out-k {}、threads {}、批次格式 {}、輸入乘上 2^{}",
        if t.unroll == 0 { "自動".to_string() } else { t.unroll.to_string() },
        t.perm_max,
        t.vec_out_min_k,
        threads,
        if soa { "SoA（每個輸入一列）" } else { "逐筆（每筆一列）" },
        scale_e
    );
    let _ = writeln!(out, "{:<8} {:>22} {:>22}", "路徑", "單筆 最小–最大", "批次 最小–最大");
    for p in paths {
        let none = Stat { min: f64::NAN, max: f64::NAN };
        let s = if do_single { repeat(rep, || time_single(&c, p, &x256, iters, mode)) } else { none };
        let none = Stat { min: f64::NAN, max: f64::NAN };
        let b = if do_batch { repeat(rep, || time_batch(&c, p, &xb, iters, mode, threads, soa)) } else { none };
        if raw {
            let _ = writeln!(out, "raw {} {:.2} {:.2} {:.2} {:.2}", p.name(), s.min, s.max, b.min, b.max);
        } else {
            let cell = |st: &Stat| {
                if st.min.is_nan() {
                    format!("{:>23}", "略過")
                } else {
                    format!("{:>10.2} – {:<10.2}", st.min, st.max)
                }
            };
            let _ = writeln!(out, "{:<8} {} {}", p.name(), cell(&s), cell(&b));
        }
    }
    let _ = writeln!(out, "注意：只代表這台主機上這一次執行；主機忙碌時數字會變大。");
    0
}

fn run(args: &[String], out: &mut Vec<u8>) -> i32 {
    if args.len() < 2 {
        return usage(None);
    }
    match args[1].as_str() {
        "--help" | "-h" => {
            out.extend_from_slice(USAGE.as_bytes());
            0
        }
        "check" => cmd_check(&args[2..], out),
        "eval" => cmd_eval(&args[2..], out),
        "gen" => cmd_gen(&args[2..], out),
        "bench" => cmd_bench(&args[2..], out),
        "paths" => {
            for p in Path::available() {
                let _ = writeln!(out, "{}（{} 個通道）", p.name(), p.lanes());
            }
            0
        }
        _ => usage(Some("不認得的子命令")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    let mut out = Vec::new();
    let mut rc = run(&args, &mut out);
    let so = std::io::stdout();
    let mut so = so.lock();
    if so.write_all(&out).and_then(|_| so.flush()).is_err() {
        eprintln!("fnet-rs：寫入標準輸出失敗");
        if rc == 0 {
            rc = 1;
        }
    }
    std::process::exit(rc);
}
