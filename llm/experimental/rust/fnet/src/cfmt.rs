//! C printf "%.<p>g" for doubles as glibc prints it (used by the tool so
//! that its output is byte-identical to fnetc's).  The standard library's
//! precision formatting is exact and rounds ties to even, as glibc does in
//! the default rounding mode.

/// `printf("%.<p>g", v)` with 1 <= p <= 40.
pub fn fmt_g(v: f64, p: usize) -> String {
    let p = p.max(1);
    if v.is_nan() {
        return if v.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf".into() } else { "inf".into() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    // %e with p - 1 fraction digits gives the decimal exponent X after
    // rounding: "d.ddde<X>".
    let e = format!("{:.*e}", p - 1, v);
    let epos = e.rfind('e').unwrap_or(e.len());
    let x: i32 = e[epos + 1..].parse().unwrap_or(0);
    if x < -4 || x >= p as i32 {
        let mant = strip_zeros(&e[..epos]);
        let (sg, ax) = if x < 0 { ('-', -x) } else { ('+', x) };
        format!("{}e{}{:02}", mant, sg, ax)
    } else {
        let f = format!("{:.*}", (p as i32 - 1 - x) as usize, v);
        strip_zeros(&f).to_string()
    }
}

/// Removes trailing fraction zeros and a trailing '.', as %g does.
fn strip_zeros(s: &str) -> &str {
    if !s.contains('.') {
        return s;
    }
    let s = s.trim_end_matches('0');
    s.strip_suffix('.').unwrap_or(s)
}

#[cfg(test)]
mod tests {
    use super::fmt_g;

    #[test]
    fn like_printf() {
        let cases: &[(f64, usize, &str)] = &[
            (0.0, 9, "0"),
            (-0.0, 9, "-0"),
            (1.0, 9, "1"),
            (0.1f32 as f64, 9, "0.100000001"),
            (1234567.125, 9, "1234567.12"),
            (123456789.0, 9, "123456789"),
            (1234567890.0, 9, "1.23456789e+09"),
            (0.0001, 9, "0.0001"),
            (0.00001, 9, "1e-05"),
            (1e300, 17, "1.0000000000000001e+300"),
            (f64::NAN, 9, "nan"),
            (-f64::NAN, 9, "-nan"),
            (f64::NEG_INFINITY, 17, "-inf"),
            (2.5, 1, "2"),
            (9.9999999999, 9, "10"),
        ];
        for &(v, p, want) in cases {
            assert_eq!(fmt_g(v, p), want, "{} {}", v, p);
        }
        assert_eq!(fmt_g(1e-5, 9), "1e-05");
    }
}
