//! The ".fnet" text format, version 1 (fnet.h section 3): number syntax,
//! loader, writer and the exact hexadecimal float form.
//!
//! The loader is a line-by-line port of fnet_io.c.  It performs the checks
//! in the same order as the C loader and produces the same messages, so a
//! text is accepted by one exactly when it is accepted by the other, and a
//! rejected text gets the same line number and message.  It never reads
//! outside the given byte slice.

use crate::model::{table_coefs, Model, Table};
use crate::{Error, MAX_COEFS, MAX_DEPTH, MAX_FILE_BYTES, MAX_INPUTS, MAX_OUTPUTS, MAX_TABLES};

const INT_MAX: i64 = i32::MAX as i64;

/* ---------------- numbers ---------------- */

fn hexval(c: u8) -> i32 {
    match c {
        b'0'..=b'9' => (c - b'0') as i32,
        b'a'..=b'f' => (c - b'a' + 10) as i32,
        b'A'..=b'F' => (c - b'A' + 10) as i32,
        _ => -1,
    }
}

/// Exact hexadecimal float (the part after "0x"); None on bad syntax or a
/// value that is not exactly a finite float.
fn parse_hex(p: &[u8], neg: bool) -> Option<f32> {
    let n = p.len();
    let mut mant: u64 = 0;
    let mut ex: i64 = 0;
    let mut pe: i64 = 0;
    let mut i = 0usize;
    let (mut digits, mut frac, mut esign, mut edig) = (0u32, false, 1i64, 0u32);

    while i < n {
        if p[i] == b'.' && !frac {
            frac = true;
            i += 1;
            continue;
        }
        let v = hexval(p[i]);
        if v < 0 {
            break;
        }
        digits += 1;
        if mant < (1u64 << 56) {
            mant = mant * 16 + v as u64;
            if frac {
                ex -= 4;
            }
        } else {
            if v != 0 {
                return None; // more than 56 significant bits
            }
            if !frac {
                ex += 4;
            }
        }
        i += 1;
    }
    if digits == 0 || i >= n || (p[i] != b'p' && p[i] != b'P') {
        return None;
    }
    i += 1;
    if i < n && (p[i] == b'+' || p[i] == b'-') {
        esign = if p[i] == b'-' { -1 } else { 1 };
        i += 1;
    }
    while i < n {
        if !p[i].is_ascii_digit() {
            return None;
        }
        edig += 1;
        if pe < 100_000_000 {
            pe = pe * 10 + (p[i] - b'0') as i64;
        }
        i += 1;
    }
    if edig == 0 {
        return None;
    }
    if mant == 0 {
        return Some(if neg { -0.0 } else { 0.0 });
    }
    ex += esign * pe;
    while mant & 1 == 0 {
        mant >>= 1;
        ex += 1;
    }
    let bits = 64 - mant.leading_zeros() as i64;
    if bits > 24 || ex < -149 || ex + bits - 1 > 127 {
        return None;
    }
    let mut d = mant as f64; // exact: < 2^24
    while ex > 0 {
        d *= 2.0;
        ex -= 1;
    }
    while ex < 0 {
        d *= 0.5; // exact down to 2^-149
        ex += 1;
    }
    Some((if neg { -d } else { d }) as f32)
}

/// Why a number token was refused (fnet_io.c parse_num: -1 and -2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NumErr {
    Bad,
    TooLong,
}

/// Decimal float (after the sign), rounded to nearest by the standard
/// library's correctly rounding parser, as strtof does in the C locale.
fn parse_dec(p: &[u8], neg: bool) -> Result<f32, NumErr> {
    let n = p.len();
    if n > 64 {
        return Err(NumErr::TooLong);
    }
    let mut buf = String::with_capacity(n + 2);
    let mut i = 0usize;
    let mut md = 0u32;
    if neg {
        buf.push('-');
    }
    while i < n && p[i].is_ascii_digit() {
        buf.push(p[i] as char);
        i += 1;
        md += 1;
    }
    if i < n && p[i] == b'.' {
        i += 1;
        buf.push('.');
        while i < n && p[i].is_ascii_digit() {
            buf.push(p[i] as char);
            i += 1;
            md += 1;
        }
    }
    if md == 0 {
        return Err(NumErr::Bad);
    }
    if i < n && (p[i] == b'e' || p[i] == b'E') {
        let mut ed = 0u32;
        buf.push('e');
        i += 1;
        if i < n && (p[i] == b'+' || p[i] == b'-') {
            buf.push(p[i] as char);
            i += 1;
        }
        while i < n && p[i].is_ascii_digit() {
            buf.push(p[i] as char);
            i += 1;
            ed += 1;
        }
        if ed == 0 {
            return Err(NumErr::Bad);
        }
    }
    if i != n {
        return Err(NumErr::Bad);
    }
    match buf.parse::<f32>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(NumErr::Bad),
    }
}

fn parse_num(s: &[u8]) -> Result<f32, NumErr> {
    let (neg, p) = match s.first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    if p.len() >= 2 && p[0] == b'0' && (p[1] == b'x' || p[1] == b'X') {
        return parse_hex(&p[2..], neg).ok_or(NumErr::Bad);
    }
    parse_dec(p, neg)
}

/// Number syntax of fnet.h section 3 (the whole string): a finite float in
/// hexadecimal or decimal form.  Same acceptance as `fnet_parse_float`.
pub fn parse_float(s: &str) -> Option<f32> {
    parse_num(s.as_bytes()).ok()
}

/// Exact hexadecimal form of `v`, e.g. "-0x1.8p+1", "0x0p+0" (the output
/// of `fnet_format_hex`, including "nan", "inf" and "-inf").
pub fn format_hex(v: f32) -> String {
    let bits = v.to_bits();
    let sign = bits >> 31 != 0;
    let mut e = ((bits >> 23) & 0xff) as i32;
    let mut frac = bits & 0x7f_ffff;
    if e == 0xff {
        return if frac != 0 {
            "nan".into()
        } else if sign {
            "-inf".into()
        } else {
            "inf".into()
        };
    }
    if e == 0 && frac == 0 {
        return if sign { "-0x0p+0".into() } else { "0x0p+0".into() };
    }
    if e == 0 {
        e = -126;
        while frac & 0x80_0000 == 0 {
            frac <<= 1;
            e -= 1;
        }
        frac &= 0x7f_ffff;
    } else {
        e -= 127;
    }
    frac <<= 1; // 24 bits = 6 hex digits
    let mut digs = format!("{:06x}", frac);
    while digs.ends_with('0') {
        digs.pop();
    }
    format!(
        "{}0x1{}{}p{}{}",
        if sign { "-" } else { "" },
        if digs.is_empty() { "" } else { "." },
        digs,
        if e < 0 { '-' } else { '+' },
        e.unsigned_abs()
    )
}

/* ---------------- loader ---------------- */

struct Psr<'a> {
    buf: &'a [u8],
    pos: usize,  // start of the next line
    line: i32,   // number of the current line
    ls: usize,   // start of the current line
    ll: usize,   // its length (without LF / CR)
    lc: usize,   // cursor inside it
    err: Option<Error>,
}

/// Printable excerpt of a token for messages (fnet_io.c excerpt, cap 40).
fn excerpt(s: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    while i < s.len() && out.len() + 4 < 40 {
        let c = s[i];
        out.push(if (0x20..0x7f).contains(&c) { c as char } else { '?' });
        i += 1;
    }
    if i < s.len() {
        out.push_str("...");
    }
    out
}

/// Truncates like vsnprintf into a buffer of `cap` bytes (cap - 1 bytes
/// kept).  Kept on a character boundary; the messages built here stay far
/// below the limits, so this never cuts in practice.
fn clip(mut s: String, cap: usize) -> String {
    if s.len() >= cap {
        let mut n = cap - 1;
        while !s.is_char_boundary(n) {
            n -= 1;
        }
        s.truncate(n);
    }
    s
}

type R<T> = Result<T, ()>;

impl<'a> Psr<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Psr { buf, pos: 0, line: 0, ls: 0, ll: 0, lc: 0, err: None }
    }

    fn failed(&self) -> bool {
        self.err.is_some()
    }

    fn perr(&mut self, tmp: String) {
        if self.err.is_some() {
            return;
        }
        let tmp = clip(tmp, 256);
        self.err = Some(if self.line > 0 {
            Error { line: self.line, msg: clip(format!("第 {} 行：{}", self.line, tmp), 320) }
        } else {
            Error { line: 0, msg: clip(tmp, 320) }
        });
    }

    fn cur(&self) -> &'a [u8] {
        &self.buf[self.ls..self.ls + self.ll]
    }

    /// Advances to the next non-comment line; false at the end of the text
    /// (or on an error, see `failed`).
    fn next_line(&mut self) -> bool {
        let len = self.buf.len();
        while self.pos < len {
            let s = self.pos;
            let rem = &self.buf[s..];
            let nl = rem.iter().position(|&c| c == b'\n');
            let mut n = nl.unwrap_or(rem.len());
            self.pos += if nl.is_some() { n + 1 } else { n };
            self.line += 1;
            if rem[..n].contains(&0) {
                self.perr("含有 NUL 字元".into());
                return false;
            }
            if n > 0 && rem[n - 1] == b'\r' {
                n -= 1;
            }
            let mut i = 0;
            while i < n && (rem[i] == b' ' || rem[i] == b'\t') {
                i += 1;
            }
            if i == n || rem[i] == b'#' {
                continue;
            }
            self.ls = s;
            self.ll = n;
            self.lc = 0;
            return true;
        }
        false
    }

    fn tok(&mut self) -> Option<&'a [u8]> {
        let l = self.cur();
        let mut i = self.lc;
        while i < l.len() && (l[i] == b' ' || l[i] == b'\t') {
            i += 1;
        }
        if i >= l.len() {
            self.lc = i;
            return None;
        }
        let st = i;
        while i < l.len() && l[i] != b' ' && l[i] != b'\t' {
            i += 1;
        }
        self.lc = i;
        Some(&l[st..i])
    }

    /// Starts the next line, which must begin with the keyword `w`.
    fn want_line(&mut self, w: &str) -> R<()> {
        if self.failed() {
            return Err(());
        }
        if !self.next_line() {
            if !self.failed() {
                self.perr(format!("檔案提前結束：應該還有以「{}」開頭的一行", w));
            }
            return Err(());
        }
        match self.tok() {
            Some(s) if s == w.as_bytes() => Ok(()),
            t => {
                let ex = excerpt(t.unwrap_or(b""));
                self.perr(format!("應該是以「{}」開頭的一行，卻是「{}」", w, ex));
                Err(())
            }
        }
    }

    fn want_word(&mut self, w: &str) -> R<()> {
        if self.failed() {
            return Err(());
        }
        match self.tok() {
            None => {
                self.perr(format!("這一行少了「{}」", w));
                Err(())
            }
            Some(s) if s == w.as_bytes() => Ok(()),
            Some(s) => {
                let ex = excerpt(s);
                self.perr(format!("應該是「{}」，卻是「{}」", w, ex));
                Err(())
            }
        }
    }

    fn get_int(&mut self, lo: i64, hi: i64, what: &str) -> R<i64> {
        if self.failed() {
            return Err(());
        }
        let s = match self.tok() {
            None => {
                self.perr(format!("這一行少了{}", what));
                return Err(());
            }
            Some(s) => s,
        };
        let mut x: i64 = 0;
        for (i, &c) in s.iter().enumerate() {
            if !c.is_ascii_digit() || i >= 10 {
                let ex = excerpt(s);
                self.perr(format!("{}「{}」不是 0 到 {} 的十進位整數", what, ex, INT_MAX));
                return Err(());
            }
            x = x * 10 + (c - b'0') as i64;
        }
        if x < lo || x > hi {
            self.perr(format!("{} {} 超出範圍（{} 到 {}）", what, x, lo, hi));
            return Err(());
        }
        Ok(x)
    }

    fn get_float(&mut self, what: &str) -> R<f32> {
        if self.failed() {
            return Err(());
        }
        let s = match self.tok() {
            None => {
                self.perr(format!("這一行少了{}", what));
                return Err(());
            }
            Some(s) => s,
        };
        match parse_num(s) {
            Ok(v) => Ok(v),
            Err(NumErr::TooLong) => {
                let ex = excerpt(s);
                self.perr(format!("{}「{}」太長：十進位數字（正負號之後）最多 64 個字元", what, ex));
                Err(())
            }
            Err(NumErr::Bad) => {
                let ex = excerpt(s);
                self.perr(format!(
                    "{}「{}」不是有限的 float（十六進位浮點數必須剛好是一個 float；十進位用「.」）",
                    what, ex
                ));
                Err(())
            }
        }
    }

    fn end_line(&mut self) -> R<()> {
        if self.failed() {
            return Err(());
        }
        if let Some(s) = self.tok() {
            let ex = excerpt(s);
            self.perr(format!("這一行有多餘的內容「{}」", ex));
            return Err(());
        }
        Ok(())
    }

    fn coef_limit(&mut self, coefs: i64) -> R<()> {
        if coefs > MAX_COEFS {
            self.perr(format!("係數總數超過上限 {}", MAX_COEFS));
            return Err(());
        }
        Ok(())
    }

    /// The single pass: validates in the order of fnet_io.c parse() and
    /// fills the model on the way.
    fn parse(&mut self) -> R<Model> {
        if !self.next_line() {
            if !self.failed() {
                self.perr("檔案是空的（第一行應該是「fnet 1」）".into());
            }
            return Err(());
        }
        self.want_word("fnet")?;
        let ver = self.get_int(0, INT_MAX, "版本")?;
        self.end_line()?;
        if ver != 1 {
            self.perr(format!("不支援的格式版本 {}（只支援 1）", ver));
            return Err(());
        }
        self.want_line("inputs")?;
        let n = self.get_int(1, MAX_INPUTS as i64, "inputs")?;
        self.end_line()?;
        self.want_line("outputs")?;
        let kk = self.get_int(1, MAX_OUTPUTS as i64, "outputs")?;
        self.end_line()?;
        self.want_line("tables")?;
        let mm = self.get_int(0, MAX_TABLES as i64, "tables")?;
        self.end_line()?;
        let (n, kk, mm) = (n as usize, kk as usize, mm as usize);

        let mut coefs: i64 = 0;
        let mut mark = vec![0u32; n];
        let mut stamp = 0u32;
        let mut tables = Vec::with_capacity(mm.min(4096));
        for t in 0..mm {
            self.want_line("table")?;
            let k = self.get_int(0, INT_MAX, "子表編號")?;
            if k != t as i64 {
                self.perr(format!("子表編號應該是 {}，卻是 {}", t, k));
                return Err(());
            }
            self.want_word("depth")?;
            let d_ = self.get_int(0, MAX_DEPTH as i64, "depth")? as usize;
            self.want_word("support")?;
            let s = self.get_int(0, n as i64, "support 大小")? as usize;
            self.end_line()?;
            coefs += table_coefs(d_, kk, s);
            self.coef_limit(coefs)?;

            let mut tb = Table {
                depth: d_,
                support: Vec::with_capacity(s),
                gate_c: Vec::with_capacity(d_),
                gate_nnz: Vec::with_capacity(d_),
                gate_idx: Vec::new(),
                gate_a: Vec::new(),
                bias: Vec::new(),
                weight: Vec::new(),
            };
            for d in 0..d_ {
                self.want_line("gate")?;
                let k = self.get_int(0, INT_MAX, "閘編號")?;
                if k != d as i64 {
                    self.perr(format!("閘編號應該是 {}，卻是 {}", d, k));
                    return Err(());
                }
                let c = self.get_float("閘常數")?;
                let nnz = self.get_int(0, n as i64, "閘的項數")? as usize;
                coefs += nnz as i64;
                self.coef_limit(coefs)?;
                stamp += 1;
                tb.gate_c.push(c);
                tb.gate_nnz.push(nnz as u32);
                for _ in 0..nnz {
                    let idx = self.get_int(0, n as i64 - 1, "閘的輸入索引")? as usize;
                    let a = self.get_float("閘係數")?;
                    if mark[idx] == stamp {
                        self.perr(format!("閘 {} 的輸入索引 {} 重複", d, idx));
                        return Err(());
                    }
                    mark[idx] = stamp;
                    tb.gate_idx.push(idx as u32);
                    tb.gate_a.push(a);
                }
                self.end_line()?;
            }
            self.want_line("support")?;
            let mut prev: i64 = -1;
            for _ in 0..s {
                let idx = self.get_int(0, n as i64 - 1, "support 的索引")?;
                if idx <= prev {
                    self.perr(format!("support 的索引必須嚴格遞增（{} 之後是 {}）", prev, idx));
                    return Err(());
                }
                prev = idx;
                tb.support.push(idx as u32);
            }
            if self.tok().is_some() {
                self.perr(format!("support 的索引多於宣告的 {} 個", s));
                return Err(());
            }
            let rows = 1usize << d_;
            tb.bias.reserve(rows * kk);
            tb.weight.reserve(rows * kk * s);
            for k in 0..rows {
                self.want_line("row")?;
                let r = self.get_int(0, INT_MAX, "列編號")?;
                if r != k as i64 {
                    self.perr(format!("列編號應該是 {}，卻是 {}", k, r));
                    return Err(());
                }
                for o in 0..kk * (1 + s) {
                    let v = self.get_float(if o < kk { "偏差項" } else { "權重" })?;
                    if o < kk {
                        tb.bias.push(v);
                    } else {
                        tb.weight.push(v);
                    }
                }
                self.end_line()?;
            }
            tables.push(tb);
        }
        self.want_line("end")?;
        self.end_line()?;
        if self.next_line() {
            self.perr("「end」之後還有內容".into());
            return Err(());
        }
        if self.failed() {
            return Err(());
        }
        Ok(Model { n_in: n, n_out: kk, tables, n_coefs: coefs })
    }
}

/// Loads a model from memory (`fnet_load_mem`): every rule of fnet.h
/// section 3 is checked; the error carries the same line number and
/// message as the C loader.
pub fn load_mem(buf: &[u8]) -> Result<Model, Error> {
    if buf.len() > MAX_FILE_BYTES {
        return Err(Error { line: 0, msg: format!("檔案超過 {} 位元組的上限", MAX_FILE_BYTES) });
    }
    let mut p = Psr::new(buf);
    match p.parse() {
        Ok(m) => Ok(m),
        Err(()) => Err(p.err.unwrap_or(Error { line: 0, msg: "內部錯誤".into() })),
    }
}

/// Loads a model file (`fnet_load_file`, same messages).
pub fn load_file(path: &str) -> Result<Model, Error> {
    use std::io::Read;
    let f = std::fs::File::open(path)
        .map_err(|_| Error { line: 0, msg: format!("無法開啟檔案 {}", path) })?;
    // fnet_load_file reads in doubling chunks and gives up once a full
    // buffer of more than FNET_MAX_FILE_BYTES is reached (2^31 bytes).
    let cap = (MAX_FILE_BYTES as u64) * 2;
    let mut buf = Vec::new();
    f.take(cap)
        .read_to_end(&mut buf)
        .map_err(|_| Error { line: 0, msg: format!("讀取 {} 失敗", path) })?;
    if buf.len() as u64 >= cap {
        return Err(Error {
            line: 0,
            msg: format!("檔案 {} 超過 {} 位元組的上限", path, MAX_FILE_BYTES),
        });
    }
    load_mem(&buf)
}

/* ---------------- writer ---------------- */

/// Text of a model (`fnet_write_mem`): hexadecimal floats, so loading it
/// gives a bit-identical model.
pub fn write_mem(m: &Model) -> String {
    use std::fmt::Write;
    let mut b = String::new();
    let kk = m.n_out;
    let _ = write!(b, "fnet 1\ninputs {}\noutputs {}\ntables {}\n", m.n_in, m.n_out, m.tables.len());
    for (t, tb) in m.tables.iter().enumerate() {
        let s = tb.support.len();
        let _ = writeln!(b, "table {} depth {} support {}", t, tb.depth, s);
        let mut e0 = 0usize;
        for d in 0..tb.depth {
            let nnz = tb.gate_nnz[d] as usize;
            let _ = write!(b, "gate {} {} {}", d, format_hex(tb.gate_c[d]), nnz);
            for e in e0..e0 + nnz {
                let _ = write!(b, " {} {}", tb.gate_idx[e], format_hex(tb.gate_a[e]));
            }
            b.push('\n');
            e0 += nnz;
        }
        b.push_str("support");
        for &j in &tb.support {
            let _ = write!(b, " {}", j);
        }
        b.push('\n');
        for k in 0..(1usize << tb.depth) {
            let _ = write!(b, "row {}", k);
            for o in 0..kk {
                let _ = write!(b, " {}", format_hex(tb.bias[k * kk + o]));
            }
            for w in &tb.weight[k * kk * s..(k + 1) * kk * s] {
                let _ = write!(b, " {}", format_hex(*w));
            }
            b.push('\n');
        }
    }
    b.push_str("end\n");
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        let ok: &[(&str, u32)] = &[
            ("0x1p0", 0x3f80_0000),
            ("-0x0p+0", 0x8000_0000),
            ("0x.8p1", 0x3f80_0000),
            ("0x1.p0", 0x3f80_0000),
            ("0x1p-149", 1),
            ("0X1P+127", 0x7f00_0000),
            ("1.", 0x3f80_0000),
            (".5", 0x3f00_0000),
            ("-0", 0x8000_0000),
            ("1e-50", 0),
            ("+2.5E1", 0x41c8_0000),
        ];
        for &(s, b) in ok {
            assert_eq!(parse_float(s).map(f32::to_bits), Some(b), "{}", s);
        }
        for s in ["", "+", "0x", "0x1", "0xp0", "0x1p", "0x1.8p128", "0x1p-150", "0x1.000001p0",
            "1e39", "nan", "inf", "1e", ".", "1..0", "--1", "0x1p+-1", "1,5"] {
            assert_eq!(parse_float(s), None, "{}", s);
        }
        let long = format!("1.{}", "0".repeat(63));
        assert_eq!(parse_num(long.as_bytes()), Err(NumErr::TooLong));
        assert_eq!(format_hex(-3.0), "-0x1.8p+1");
        assert_eq!(format_hex(0.0), "0x0p+0");
        assert_eq!(format_hex(f32::from_bits(1)), "0x1p-149");
        assert_eq!(format_hex(f32::NAN), "nan");
        assert_eq!(format_hex(f32::NEG_INFINITY), "-inf");
    }

    #[test]
    fn loader_messages() {
        let e = load_mem(b"").unwrap_err();
        assert_eq!((e.line, e.msg.as_str()), (0, "檔案是空的（第一行應該是「fnet 1」）"));
        let e = load_mem(b"# c\nfnet 2\n").unwrap_err();
        assert_eq!(e.msg, "第 2 行：不支援的格式版本 2（只支援 1）");
        let e = load_mem(b"fnet 1\ninputs 0\n").unwrap_err();
        assert_eq!(e.msg, "第 2 行：inputs 0 超出範圍（1 到 65536）");
        let e = load_mem(b"fnet 1\0\n").unwrap_err();
        assert_eq!(e.msg, "第 1 行：含有 NUL 字元");
        let m = load_mem(b"fnet 1\r\ninputs 2\noutputs 1\ntables 0\nend\n# x\n").unwrap();
        assert_eq!((m.n_in, m.n_out, m.tables.len(), m.n_coefs), (2, 1, 0, 0));
    }
}
