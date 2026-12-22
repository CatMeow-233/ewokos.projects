//! fnet: a runtime for the oblivious piecewise sparse formula networks of
//! the "formula" module (llm/experimental/formula, include/fnet.h).
//!
//! * [`Model`]: the loader with the full syntax, limits and messages of
//!   fnet.h section 3, the writer, the deterministic random generator and
//!   the scalar evaluator with the normative operation order of section 2.
//! * [`Compiled`]: the evaluation form, with a single-input SIMD path (all
//!   gates of all tables as vectors) and a batch SIMD path over
//!   structure-of-arrays lanes (8 lanes AVX2, 16 lanes AVX-512, 4 lanes
//!   NEON), chosen at run time by CPU feature detection, plus a parallel
//!   batch over scoped threads.
//! * A C ABI (prefix `fnetrs_`, header include/fnetrs.h).
//!
//! Every path gives results bit-identical to the C `fnet_eval` in both
//! arithmetic modes (a NaN result is NaN, possibly with another sign or
//! payload: NaN propagation between two NaN operands is not specified by
//! fnet.h).

#![allow(clippy::missing_safety_doc)]

pub mod cfmt;
mod compiled;
pub mod ffi;
mod model;
pub mod parse;
mod simd;

pub use compiled::{Compiled, Path, Tuning, Unavailable};
pub use model::{Model, Shape, Table};

pub const MAX_INPUTS: usize = 65536;
pub const MAX_OUTPUTS: usize = 1024;
pub const MAX_TABLES: usize = 65536;
pub const MAX_DEPTH: usize = 16;
/// Stored floats (gate constants + gate coefficients + biases + weights).
pub const MAX_COEFS: i64 = 16_777_216;
pub const MAX_FILE_BYTES: usize = 1 << 30;

/// Arithmetic mode of fnet.h section 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// p = a * x (rounded); s = s + p (rounded).
    Separate,
    /// s = fma(a, x, s) (one rounding).
    Fused,
}

impl Mode {
    /// The C value: FNET_MODE_FMA (1) is fused, anything else separate.
    pub fn from_c(v: i32) -> Mode {
        if v == 1 {
            Mode::Fused
        } else {
            Mode::Separate
        }
    }
}

/// Load error: `line` is the 1-based line of the first error (0 when not
/// about a line), `msg` the zh-TW message (the same text as fnet_error).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub line: i32,
    pub msg: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for Error {}
