//! The parallel batch keeps working when the system refuses new threads:
//! a child copy of this test binary lowers its address-space limit so that
//! no thread stack can be mapped, then runs `eval_batch_par` (and the C
//! entry point) with several threads.  Before, `std::thread::Scope::spawn`
//! panicked there, which with panic = "abort" ended the host process.

#![cfg(target_os = "linux")]

mod common;
use common::*;
use fnet::{Compiled, Mode, Model, Shape};

const CHILD_VAR: &str = "FNET_RS_TEST_THREAD_CHILD";

#[repr(C)]
struct Rlimit {
    cur: u64,
    max: u64,
}

extern "C" {
    fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
    fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
}

/// RLIMIT_AS on Linux (x86-64 and AArch64).
const RLIMIT_AS: i32 = 9;

/// Current virtual size in bytes, from /proc/self/statm (in pages; the
/// page size is taken as 4 KiB at least, which only makes the limit
/// looser).
fn vm_bytes() -> u64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap();
    let pages: u64 = s.split_whitespace().next().unwrap().parse().unwrap();
    pages * 4096
}

fn child() {
    let m = Model::random(&Shape { n_in: 16, n_out: 3, n_tables: 8, depth: 4, support: 4, gate_nnz: 4 }, 11).unwrap();
    let c = Compiled::new(&m);
    let mut r = Rng(13);
    let count = 4 * 4096;
    let xs: Vec<f32> = (0..count * 16).map(|_| input(&mut r)).collect();
    let mut want = vec![0.0f32; count * 3];
    let mut got = vec![0.0f32; count * 3];
    let mut got_c = vec![0.0f32; count * 3];
    c.eval_batch(&xs, &mut want, count, Mode::Fused);
    let txt = fnet::parse::write_mem(&m);
    // SAFETY: valid text buffer of the given length.
    let cm = unsafe { fnet::ffi::fnetrs_load_mem(txt.as_ptr().cast(), txt.len()) };
    assert!(!cm.is_null());

    let mut old = Rlimit { cur: 0, max: 0 };
    // SAFETY: plain libc calls with valid pointers.
    unsafe {
        assert_eq!(getrlimit(RLIMIT_AS, &mut old), 0);
        // 1 MiB above the current size: smaller than one thread stack
        let lim = Rlimit { cur: vm_bytes() + (1 << 20), max: old.max };
        assert_eq!(setrlimit(RLIMIT_AS, &lim), 0);
    }
    // a thread cannot be created now
    let refused = std::thread::Builder::new().spawn(|| ()).is_err();
    c.eval_batch_par(&xs, &mut got, count, Mode::Fused, 4);
    // SAFETY: valid model and arrays of count * n_in and count * n_out
    // floats, not overlapping.
    let rc = unsafe { fnet::ffi::fnetrs_eval_batch(cm, xs.as_ptr(), got_c.as_mut_ptr(), count, 1, 4) };
    // SAFETY: restores the limit read above.
    unsafe {
        assert_eq!(setrlimit(RLIMIT_AS, &old), 0);
    }
    assert!(refused, "限制位址空間之後仍然能建立執行緒，這個測試沒有意義");
    assert_eq!(rc, 0, "fnetrs_eval_batch 失敗");
    assert!(want.iter().zip(&got).all(|(a, b)| same(*a, *b)), "平行批次與單執行緒不同");
    assert!(want.iter().zip(&got_c).all(|(a, b)| same(*a, *b)), "C 介面的平行批次與單執行緒不同");
    // SAFETY: model from fnetrs_load_mem, freed once.
    unsafe { fnet::ffi::fnetrs_free(cm) };
    println!("子行程通過");
}

#[test]
fn parallel_batch_without_threads() {
    if std::env::var_os(CHILD_VAR).is_some() {
        child();
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(exe)
        .args(["--exact", "parallel_batch_without_threads", "--nocapture", "--test-threads", "1"])
        .env(CHILD_VAR, "1")
        .output()
        .unwrap();
    let so = String::from_utf8_lossy(&out.stdout);
    let se = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && so.contains("子行程通過"), "子行程失敗：{:?}\n{}\n{}", out.status, so, se);
}
