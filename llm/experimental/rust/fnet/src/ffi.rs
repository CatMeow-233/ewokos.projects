//! C ABI (header include/fnetrs.h).  Every function accepts NULL where a
//! pointer is expected and then fails cleanly; no panic crosses the
//! boundary (each body runs under catch_unwind; with panic = "abort" a
//! panic aborts the process instead of unwinding into C).

use crate::{Compiled, Mode, Model, Path};
use std::cell::RefCell;
use std::ffi::{c_char, c_int, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Opaque handle of a compiled model.
pub struct FnetrsModel {
    c: Compiled,
}

thread_local! {
    static LAST: RefCell<(c_int, CString)> = RefCell::new((0, CString::default()));
}

fn set_err(line: i32, msg: &str) {
    let s = CString::new(msg.replace('\0', "?")).unwrap_or_default();
    LAST.with(|l| *l.borrow_mut() = (line, s));
}

fn guard<T>(fail: T, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            set_err(0, "內部錯誤（panic）");
            fail
        }
    }
}

/// Message of the last failed call on this thread (zh-TW, UTF-8,
/// NUL-terminated; empty if none).  Valid until the next fnetrs_ call on
/// this thread.
#[no_mangle]
pub extern "C" fn fnetrs_last_error() -> *const c_char {
    LAST.with(|l| l.borrow().1.as_ptr())
}

/// Line of the last load error (0 when not about a line).
#[no_mangle]
pub extern "C" fn fnetrs_last_error_line() -> c_int {
    LAST.with(|l| l.borrow().0)
}

/// Loads and compiles a model from `len` bytes at `buf`; NULL on error
/// (see fnetrs_last_error).
///
/// # Safety
/// `buf` must be NULL or point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn fnetrs_load_mem(buf: *const c_char, len: usize) -> *mut FnetrsModel {
    guard(std::ptr::null_mut(), || {
        if buf.is_null() && len != 0 {
            set_err(0, "輸入是空指標");
            return std::ptr::null_mut();
        }
        let bytes: &[u8] = if len == 0 {
            &[]
        } else {
            // SAFETY: the caller guarantees len readable bytes at buf
            // (non-NULL here).
            unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), len) }
        };
        match Model::load(bytes) {
            Ok(m) => {
                set_err(0, "");
                Box::into_raw(Box::new(FnetrsModel { c: Compiled::from_model(m) }))
            }
            Err(e) => {
                set_err(e.line, &e.msg);
                std::ptr::null_mut()
            }
        }
    })
}

/// Frees a model (NULL is allowed).
///
/// # Safety
/// `m` must be NULL or a pointer returned by fnetrs_load_mem that was not
/// freed yet.
#[no_mangle]
pub unsafe extern "C" fn fnetrs_free(m: *mut FnetrsModel) {
    guard((), || {
        if !m.is_null() {
            // SAFETY: m came from Box::into_raw in fnetrs_load_mem and is
            // freed only once (caller contract).
            drop(unsafe { Box::from_raw(m) });
        }
    })
}

/// Number of inputs (0 for NULL).
///
/// # Safety
/// `m` must be NULL or a live model.
#[no_mangle]
pub unsafe extern "C" fn fnetrs_n_in(m: *const FnetrsModel) -> usize {
    // SAFETY: NULL or a live model (caller contract).
    unsafe { m.as_ref() }.map_or(0, |m| m.c.n_in())
}

/// Number of outputs (0 for NULL).
///
/// # Safety
/// `m` must be NULL or a live model.
#[no_mangle]
pub unsafe extern "C" fn fnetrs_n_out(m: *const FnetrsModel) -> usize {
    // SAFETY: NULL or a live model (caller contract).
    unsafe { m.as_ref() }.map_or(0, |m| m.c.n_out())
}

/// Name of the path in use ("scalar", "avx2", "avx512", "neon"); "" for
/// NULL.  Static storage.
///
/// # Safety
/// `m` must be NULL or a live model.
#[no_mangle]
pub unsafe extern "C" fn fnetrs_path(m: *const FnetrsModel) -> *const c_char {
    // SAFETY: NULL or a live model (caller contract).
    let p = unsafe { m.as_ref() }.map(|m| m.c.path());
    let s: &'static [u8] = match p {
        None => b"\0",
        Some(Path::Scalar) => b"scalar\0",
        Some(Path::Avx2) => b"avx2\0",
        Some(Path::Avx512) => b"avx512\0",
        Some(Path::Neon) => b"neon\0",
    };
    s.as_ptr() as *const c_char
}

/// Selects a path by name; 0 ok, -1 unknown name, not available or NULL.
///
/// # Safety
/// `m` must be NULL or a live model not used by another thread during the
/// call; `name` NULL or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn fnetrs_set_path(m: *mut FnetrsModel, name: *const c_char) -> c_int {
    guard(-1, || {
        // SAFETY: NULL or a live model, exclusively used (caller contract).
        let m = match unsafe { m.as_mut() } {
            Some(m) => m,
            None => {
                set_err(0, "模型是空指標");
                return -1;
            }
        };
        if name.is_null() {
            set_err(0, "路徑名稱是空指標");
            return -1;
        }
        // SAFETY: name is a NUL-terminated string (caller contract).
        let s = unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy();
        match Path::from_name(&s).map(|p| m.c.set_path(p)) {
            Some(Ok(())) => 0,
            _ => {
                set_err(0, &format!("不能用的路徑「{}」", s));
                -1
            }
        }
    })
}

fn overlaps(a: *const f32, na: usize, b: *const f32, nb: usize) -> bool {
    let (a0, b0) = (a as usize, b as usize);
    let (a1, b1) = (a0 + na * 4, b0 + nb * 4);
    na != 0 && nb != 0 && a0 < b1 && b0 < a1
}

/// One evaluation (mode 1 = FNET_MODE_FMA, anything else separate).
/// 0 ok, -1 on a NULL argument.  x and y may overlap (x is copied then).
///
/// # Safety
/// x: n_in readable floats, y: n_out writable floats, m a live model.
#[no_mangle]
pub unsafe extern "C" fn fnetrs_eval(m: *const FnetrsModel, x: *const f32, y: *mut f32, mode: c_int) -> c_int {
    guard(-1, || {
        // SAFETY: NULL or a live model (caller contract).
        let m = match unsafe { m.as_ref() } {
            Some(m) if !x.is_null() && !y.is_null() => m,
            _ => {
                set_err(0, "模型、x 或 y 是空指標");
                return -1;
            }
        };
        let (n, k) = (m.c.n_in(), m.c.n_out());
        let tmp;
        let xs: &[f32] = if overlaps(x, n, y, k) {
            // SAFETY: n readable floats at x (caller contract).
            tmp = unsafe { std::slice::from_raw_parts(x, n) }.to_vec();
            &tmp
        } else {
            // SAFETY: as above, and x does not overlap y.
            unsafe { std::slice::from_raw_parts(x, n) }
        };
        // SAFETY: k writable floats at y (caller contract), not aliased by
        // xs (copied when overlapping).
        let ys = unsafe { std::slice::from_raw_parts_mut(y, k) };
        m.c.eval(xs, ys, Mode::from_c(mode));
        0
    })
}

/// `count` evaluations, sample s at x[s * n_in], outputs at y[s * n_out].
/// threads: 1 = this thread only, 0 = all CPUs, n = at most n threads
/// (results do not depend on it; parts whose thread the system refuses
/// run on the calling thread).  0 ok, -1 on NULL, overflow, overlapping
/// arrays or threads < 0.
///
/// # Safety
/// x: count * n_in readable floats, y: count * n_out writable floats.
#[no_mangle]
pub unsafe extern "C" fn fnetrs_eval_batch(
    m: *const FnetrsModel,
    x: *const f32,
    y: *mut f32,
    count: usize,
    mode: c_int,
    threads: c_int,
) -> c_int {
    guard(-1, || {
        // SAFETY: NULL or a live model (caller contract).
        let m = match unsafe { m.as_ref() } {
            Some(m) => m,
            None => {
                set_err(0, "模型是空指標");
                return -1;
            }
        };
        if threads < 0 {
            set_err(0, "執行緒數不能是負數");
            return -1;
        }
        if count == 0 {
            return 0;
        }
        if x.is_null() || y.is_null() {
            set_err(0, "x 或 y 是空指標");
            return -1;
        }
        let (nx, ny) = match (count.checked_mul(m.c.n_in()), count.checked_mul(m.c.n_out())) {
            (Some(a), Some(b)) if a.checked_mul(4).is_some() && b.checked_mul(4).is_some() => (a, b),
            _ => {
                set_err(0, "批次太大");
                return -1;
            }
        };
        if overlaps(x, nx, y, ny) {
            set_err(0, "x 與 y 重疊");
            return -1;
        }
        // SAFETY: nx readable and ny writable floats (caller contract),
        // the two ranges do not overlap (checked).
        let (xs, ys) = unsafe { (std::slice::from_raw_parts(x, nx), std::slice::from_raw_parts_mut(y, ny)) };
        let mode = Mode::from_c(mode);
        if threads == 1 {
            m.c.eval_batch(xs, ys, count, mode);
        } else {
            m.c.eval_batch_par(xs, ys, count, mode, threads as usize);
        }
        0
    })
}
