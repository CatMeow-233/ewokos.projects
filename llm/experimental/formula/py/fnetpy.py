#!/usr/bin/env python3
"""fnetpy - Python bridge of the "formula" module (include/fnet.h).

Writes, reads, checks and evaluates ".fnet" models (oblivious piecewise
sparse formula networks) from Python, so that a training program that holds
the arrays of a model can produce a file that "fnetc" accepts and can
cross-check values against it.  One self-contained file: Python 3.8 or
later, standard library only.  numpy is optional: it is accepted as input
wherever sequences are accepted, and it is required only by eval_f32 /
bucket in the separate mode, by load_npz / save_npz and by the "from-npz"
command.  No global state, no network, deterministic output; nothing is
written next to this file (run it with "python3 -B", or set
PYTHONDONTWRITEBYTECODE=1 when importing it, to keep the source tree free of
bytecode caches).

-----------------------------------------------------------------------------
1. The model description (plain data)

    model = {
        "n_in":   n,                      # 1 .. 65536
        "n_out":  K,                      # 1 .. 1024
        "tables": [table_0, ...],         # M = len(tables), 0 .. 65536
    }
    table = {
        "gates":   [(c, [(i, a), ...]), ...],   # D = len(gates), 0 .. 16
        "support": [i_0, i_1, ...],             # strictly increasing
        "bias":    B,                           # B[2^D][K]
        "weight":  W,                           # W[2^D][K][len(support)]
    }

The function (fnet.h sections 1 and 2) is

    y_o = sum_m ( bias[k_m][o] + sum_j weight[k_m][o][j] * x[support[j]] )
    k_m = sum_d 2^d * [ c_d + sum_(i, a) a * x_i > 0 ]

Conventions an exporter must follow:
  * A gate is "c + sum a_i x_i > 0", strictly: a gate value of exactly 0
    (+0 or -0) or NaN gives bit 0.
  * Bit d of the bucket index is gate d: gate 0 is the LEAST significant bit.
  * bias is indexed [bucket][output]; weight is indexed
    [bucket][output][position in the support] (not by input index).
  * The terms of a gate are summed in the listed order; the order is part
    of the model.  Terms with coefficient 0 are kept and evaluated.
  * Every value is IEEE binary32.  Values are rounded to binary32 (round to
    nearest, ties to even) on the way in; a value that is not finite or
    that overflows binary32 is an error.
  * Limits: total stored floats (gate constants + gate coefficients +
    biases + weights) at most 2^24; written text at most 2^30 bytes.

Keys other than the ones above are rejected (a misspelt key is an error,
not ignored).  Indices must be integers (Python int or numpy integer; bool
and float are refused); values may be int, float, numpy scalars,
fractions.Fraction or decimal.Decimal (every one rounded to binary32 once,
exactly from its value).  The
canonical form (normalize, loads, read, from_dense, load_npz) uses Python
ints, Python floats that are exactly binary32 values, lists for the
sequences and tuples for (c, terms) and (i, a).

-----------------------------------------------------------------------------
2. API

  FnetError                        ValueError subclass; .line is the
                                   1-based line of a text error, else 0.
  normalize(model) -> model        validates every rule of fnet.h section 3
                                   (including the limits) and returns the
                                   canonical copy; errors name the table,
                                   gate, row (bucket) and output.
  validate(model) -> None          normalize() without the result.
  dumps(model) -> str              the exact text fnet_write_mem writes for
                                   the same model (floats in the exact
                                   hexadecimal form, so the C loader reads
                                   the same bits, -0 included).
  write(model, path)               dumps() into a file.
  loads(text) -> model             parses str or bytes (see section 3).
  read(path) -> model              loads() of a file.
  from_dense(n_in, n_out, tables) -> model
        tables: a list of dicts with keys "gate_c" (c[D]), "gate_a"
        (A[D][n]; may be omitted or empty when D = 0), "bias" (B[2^D][K]),
        "weight" (W[2^D][K][n], dense over all inputs) and optionally
        "support".  Gate terms: the inputs with a non-zero coefficient
        after rounding to binary32, in ascending index order.  Support when
        not given: the inputs with a non-zero weight (after rounding) in
        any bucket and output; when given, a non-zero weight outside it is
        an error.
  eval_ref(model, x) -> [float]    the mathematical definition in binary64
                                   (the order of fnet_eval_ref: gate and
                                   output sums in the listed order, the
                                   table sums added to y = 0.0).  x is used
                                   as given (binary64).
  eval_f32(model, x, fma=False) -> [float]
        the normative binary32 operation order of fnet.h section 2; x is
        first rounded to binary32 (overflow gives +-Inf; NaN and Inf are
        allowed).  fma=False (separate multiply and add) uses
        numpy.float32 and needs numpy.  fma=True (fused multiply-add) needs
        no numpy: every fused step is computed exactly with rational
        arithmetic and rounded once to binary32 (ties to even, overflow to
        Inf, the IEEE sign rules for an exact zero); the final table sums
        are plain binary32 additions.  The returned floats are binary32
        values.
  bucket(model, t, x, mode="separate") -> int
        bucket index of table t; mode "separate" (numpy), "fma" or "ref"
        (binary64, as eval_ref).
  load_npz(path) -> model          reads the npz layout of section 4.
  save_npz(model, path)            writes a model in that layout (sparse
                                   gate form, compact weights).
  round_f32(v) -> float            binary32 rounding of one value (error
                                   when not finite or on overflow).
  format_hex(v) -> str             exact hexadecimal text of a binary32
                                   value, as fnet_format_hex.
  parse_float(s) -> float          a number of fnet.h section 3 (both forms;
                                   decimal rounded once, exactly, to
                                   binary32 as strtof does).
  count_coefs(model) -> int        stored floats of a (valid) model.
  main(argv) -> int                the command line (section 5).

-----------------------------------------------------------------------------
3. What loads() accepts

The whole syntax of fnet.h section 3 and nothing else: LF line ends (one
CR right before the LF is dropped), tokens separated by spaces and tabs
only, blank lines and lines whose first non-blank character is '#'
anywhere, integers of 1 to 10 ASCII digits without sign (leading zeros
allowed), numbers in the hexadecimal form (must be exactly a finite
binary32 value) or the decimal form (at most 64 characters after the sign,
rounded once to binary32; a value beyond the binary32 range is refused),
nothing but comments after "end", at most 2^30 bytes, no NUL byte.  Not
accepted (each is an error with the line number): any other whitespace
(form feed, vertical tab, a CR inside a line), "nan"/"inf", signs on
integers, '#' after other tokens on a line, a missing "support" line, rows
or gates out of order, values beyond the limits.

-----------------------------------------------------------------------------
4. The npz interchange layout (this module's own convention)

This is the documented target a training script can save to with
numpy.savez; it is the convention of this module only, not the layout of
any existing model file.  Array names (m = 0 .. n_tables-1 in decimal
without leading zeros; any other name is an error; loaded with
allow_pickle=False, so object arrays are refused):

  n_in, n_out, n_tables      integer scalars (shape () or (1,))
  t<m>_gate_c                float [D]: the gate constants (D may be 0)
  dense gate form:
    t<m>_gate_a              float [D][n_in]: zero coefficients dropped,
                             the others summed in ascending input order
  or sparse gate form (all three):
    t<m>_gate_nnz            integer [D]: terms per gate
    t<m>_gate_idx            integer [sum nnz]: input indices, gate by gate
    t<m>_gate_coef           float [sum nnz]: coefficients (kept as listed,
                             zeros included; the listed order is the
                             summation order)
  t<m>_support               integer [s], optional: strictly increasing
  t<m>_bias                  float [2^D][n_out]
  t<m>_weight                float [2^D][n_out][n_in] (dense; with no
                             t<m>_support the support is the inputs with a
                             non-zero weight) or, when t<m>_support is
                             present, [2^D][n_out][s] (compact) or the dense
                             shape with zeros outside the support

Exactly one gate form is needed when D > 0 (none when D = 0).  "Float"
arrays may have any real floating or integer dtype; integer arrays any
integer dtype; bool, complex, string and object arrays are refused.

-----------------------------------------------------------------------------
5. Command line (messages in Traditional Chinese; exit 0 success,
   1 failure, 2 usage error)

  python3 -B fnetpy.py check <model.fnet>
  python3 -B fnetpy.py eval <model.fnet> [--fma] <x0> <x1> ...
  python3 -B fnetpy.py from-npz <in.npz> -o <out.fnet>
  python3 -B fnetpy.py selftest [--fnetc <path>] [--work <dir>]

"check" prints the same summary line as "fnetc check".  "eval" prints the
same lines as "fnetc eval" ("y[o] = <%.9g> (<hex>)  ref = <%.17g>"); in the
separate mode without numpy only the reference is printed.  "selftest"
needs no files; with --fnetc it cross-checks the C tool; its last line is
"fnetpy: N passed, M failed" (lines starting with "略過 " name the parts
that could not run, e.g. without numpy).  The selftest removes its work
directory also when it is stopped with SIGINT or SIGTERM (not SIGKILL);
the exit status is then 143 for SIGTERM, and SIGINT ends it as Python
does on SIGINT.  FNETPY_TEST_KILL is a test hook (see _test_kill).
A failed write to standard output (closed, full disk) is reported as
"fnetpy：寫入標準輸出失敗（...）" with exit status 1.
"""

import decimal
import errno
import math
import numbers
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction

MAX_INPUTS = 65536
MAX_OUTPUTS = 1024
MAX_TABLES = 65536
MAX_DEPTH = 16
MAX_COEFS = 16777216          # 2^24 stored floats
MAX_FILE_BYTES = 1073741824   # 2^30 bytes
_INT_MAX = 2147483647
_FLT_MAX = 3.4028234663852886e38

_MODEL_KEYS = ("n_in", "n_out", "tables")
_TABLE_KEYS = ("gates", "support", "bias", "weight")


class FnetError(ValueError):
    """An invalid model, text, file or argument (message in zh-TW)."""

    def __init__(self, msg, line=0):
        ValueError.__init__(self, msg)
        self.line = line


def _numpy():
    """The numpy module, or None when it cannot be imported."""
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _need_numpy(what):
    np = _numpy()
    if np is None:
        raise FnetError("%s需要 numpy，但這個 Python 找不到 numpy" % what)
    return np


# ---------------------------------------------------------------- binary32

def _bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _from_bits(b):
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _round_frac(q):
    """Fraction -> binary32 value (ties to even); +-inf on overflow.  An
    exact zero gives +0.0 (the caller handles signed zeros)."""
    if q == 0:
        return 0.0
    neg = q < 0
    if neg:
        q = -q
    n, d = q.numerator, q.denominator
    e = n.bit_length() - d.bit_length()
    if e >= 0:
        if n < (d << e):
            e -= 1
    elif (n << -e) < d:
        e -= 1
    qe = max(e - 23, -149)
    if qe >= 0:
        num, den = n, d << qe
    else:
        num, den = n << -qe, d
    m, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and (m & 1)):
        m += 1
    if m == 0:
        v = 0.0
    elif m.bit_length() + qe > 128:
        v = math.inf
    else:
        v = math.ldexp(m, qe)
    return -v if neg else v


def _rnd32(x):
    """binary64 -> binary32 (ties to even); overflow gives +-inf, NaN and
    Inf pass through."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _is_boolish(v):
    return isinstance(v, bool) or type(v).__name__ in ("bool_", "bool")


def _to_number(v, what):
    """A real number as float (binary64) or Fraction (exact, for ints,
    fractions.Fraction and other numbers.Rational, finite decimal.Decimal
    and wider numpy floats), so every value is rounded to binary32 once.
    Raises FnetError for anything else."""
    if isinstance(v, float):
        return v if type(v) is float else float(v)
    if _is_boolish(v) or isinstance(v, (str, bytes, bytearray)):
        raise FnetError("%s不是數字（%r）" % (what, v))
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, numbers.Rational):
        return Fraction(int(v.numerator), int(v.denominator))
    if isinstance(v, decimal.Decimal):
        if v.is_snan():
            raise FnetError("%s不是數字（%r）" % (what, v))
        if not v.is_finite() or v.is_zero():
            return float(v)     # +-inf, NaN, and the sign of a zero
        return Fraction(v)
    try:
        if hasattr(v, "dtype") and getattr(v.dtype, "kind", "") in "iu":
            return Fraction(int(v))
        if hasattr(v, "dtype") and getattr(v.dtype, "kind", "") == "f" and v.dtype.itemsize > 8:
            f = float(v)
            if not math.isfinite(f):
                return f
            return Fraction(*v.as_integer_ratio())
        if hasattr(v, "dtype") and getattr(v.dtype, "kind", "") not in "f":
            raise TypeError("dtype")
        return float(v)
    except FnetError:
        raise
    except Exception:
        raise FnetError("%s不是數字（%r）" % (what, v))


def round_f32(v, what="值"):
    """Rounds one value to binary32 (ties to even) and returns it as a
    Python float.  FnetError if it is not finite or overflows binary32."""
    x = _to_number(v, what)
    if isinstance(x, Fraction):
        r = _round_frac(x)
        if math.isinf(r):
            raise FnetError("%s %s 超出 binary32 的範圍" % (what, v))
        return r
    if not math.isfinite(x):
        raise FnetError("%s不是有限值（%r）" % (what, x))
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        raise FnetError("%s %r 超出 binary32 的範圍" % (what, x))


def _x32(v, what):
    """An input value rounded to binary32: NaN/Inf allowed, overflow -> Inf."""
    x = _to_number(v, what)
    if isinstance(x, Fraction):
        return _round_frac(x)
    return _rnd32(x)


def _int(v, what):
    if _is_boolish(v) or isinstance(v, float):
        raise FnetError("%s要是整數（%r）" % (what, v))
    try:
        import operator
        return operator.index(v)
    except TypeError:
        raise FnetError("%s要是整數（%r）" % (what, v))


def format_hex(v):
    """Exact hexadecimal text of the binary32 value v, as fnet_format_hex
    ("-0x1.8p+1", "0x0p+0", "nan", "inf")."""
    b = _bits(float(v))
    sign = b >> 31
    e = (b >> 23) & 0xFF
    frac = b & 0x7FFFFF
    if e == 0xFF:
        return "nan" if frac else ("-inf" if sign else "inf")
    if e == 0 and frac == 0:
        return "-0x0p+0" if sign else "0x0p+0"
    if e == 0:
        e = -126
        while not (frac & 0x800000):
            frac <<= 1
            e -= 1
        frac &= 0x7FFFFF
    else:
        e -= 127
    digs = ("%06x" % (frac << 1)).rstrip("0")
    return "%s0x1%s%sp%s%d" % ("-" if sign else "", "." if digs else "", digs,
                               "-" if e < 0 else "+", -e if e < 0 else e)


# ---------------------------------------------------------------- numbers

_HEXD = b"0123456789abcdefABCDEF"
_DIG = b"0123456789"


def _parse_hex(p, neg):
    i, n = 0, len(p)
    digs = bytearray()
    nfrac = 0
    frac = False
    while i < n:
        ch = p[i:i + 1]
        if ch == b"." and not frac:
            frac = True
            i += 1
            continue
        if not ch or ch not in _HEXD:
            break
        digs += ch
        if frac:
            nfrac += 1
        i += 1
    if not digs or i >= n or p[i:i + 1] not in (b"p", b"P"):
        return None
    i += 1
    esign = 1
    if i < n and p[i:i + 1] in (b"+", b"-"):
        esign = -1 if p[i:i + 1] == b"-" else 1
        i += 1
    ed = p[i:]
    if not ed or any(c not in _DIG for c in ed):
        return None
    mant = int(digs.decode("ascii"), 16)
    if mant == 0:
        return -0.0 if neg else 0.0
    ed = ed.lstrip(b"0") or b"0"
    pe = int(ed.decode("ascii")) if len(ed) <= 9 else 10 ** 9
    ex = esign * pe - 4 * nfrac
    # strip the trailing zero bits in one shift (a bit-by-bit loop copies
    # the integer per bit: quadratic in the length of the token)
    tz = (mant & -mant).bit_length() - 1
    mant >>= tz
    ex += tz
    bits = mant.bit_length()
    if bits > 24 or ex < -149 or ex + bits - 1 > 127:
        return None
    v = math.ldexp(mant, ex)
    return -v if neg else v


def _parse_dec(p, neg):
    """None: bad syntax or out of range; "long": more than 64 characters."""
    if len(p) > 64:
        return "long"
    m = re.match(rb"([0-9]*)(?:\.([0-9]*))?(?:[eE]([+-]?)([0-9]+))?\Z", p)
    if not m:
        return None
    ip, fp = m.group(1), m.group(2) or b""
    if not ip and not fp:
        return None
    mant = int((ip + fp).decode("ascii") or "0")
    if mant == 0:
        return -0.0 if neg else 0.0
    ex = 0
    if m.group(4) is not None:
        ed = m.group(4).lstrip(b"0") or b"0"
        ex = int(ed.decode("ascii")) if len(ed) <= 9 else 10 ** 9
        if m.group(3) == b"-":
            ex = -ex
    ex -= len(fp)
    mag = len(str(mant)) - 1 + ex          # 10^mag <= value < 10^(mag+1)
    if mag > 39:
        return None
    if mag < -47:
        return -0.0 if neg else 0.0
    q = Fraction(mant) * (Fraction(10) ** ex)
    v = _round_frac(q)
    if math.isinf(v):
        return None
    if v == 0.0:
        return -0.0 if neg else 0.0
    return -v if neg else v


def _parse_num(tok):
    neg = False
    p = tok
    if p[:1] in (b"-", b"+"):
        neg = p[:1] == b"-"
        p = p[1:]
    if len(p) >= 2 and p[:1] == b"0" and p[1:2] in (b"x", b"X"):
        return _parse_hex(p[2:], neg)
    return _parse_dec(p, neg)


def parse_float(s):
    """Parses one number in the syntax of fnet.h section 3 and returns the
    binary32 value as a Python float.  FnetError when it is not a finite
    binary32 value in that syntax."""
    tok = s.encode("ascii", "replace") if isinstance(s, str) else bytes(s)
    v = _parse_num(tok)
    if v is None or v == "long":
        raise FnetError("「%s」不是有限的 float（十六進位浮點數必須剛好是一個 float；十進位用「.」，正負號之後最多 64 個字元）" % s)
    return v


# ---------------------------------------------------------------- validation

def _seq(v, what):
    if isinstance(v, (str, bytes, bytearray, dict)) or not hasattr(v, "__len__") \
            or not hasattr(v, "__getitem__"):
        raise FnetError("%s要是序列（list、tuple 或 numpy 陣列）" % what)
    if hasattr(v, "ndim") and v.ndim == 0:
        raise FnetError("%s要是序列，卻是純量" % what)
    return v


def _f32_vec(v, n, what):
    """A sequence of n values rounded to binary32 (list of floats)."""
    _seq(v, what)
    if len(v) != n:
        raise FnetError("%s應該有 %d 個值，卻有 %d 個" % (what, n, len(v)))
    dt = getattr(v, "dtype", None)
    if dt is not None and getattr(v, "ndim", 1) == 1 and dt.kind == "f" and dt.itemsize <= 8:
        np = _numpy()
        a = np.asarray(v, dtype=np.float64)
        ok = np.isfinite(a)
        if not ok.all():
            j = int(np.nonzero(~ok)[0][0])
            raise FnetError("%s第 %d 個值不是有限值（%r）" % (what, j, float(a[j])))
        with np.errstate(over="ignore"):
            a32 = a.astype(np.float32)
        ok = np.isfinite(a32)
        if not ok.all():
            j = int(np.nonzero(~ok)[0][0])
            raise FnetError("%s第 %d 個值 %r 超出 binary32 的範圍" % (what, j, float(a[j])))
        return [float(u) for u in a32.tolist()]
    return [round_f32(v[j], "%s第 %d 個值" % (what, j)) for j in range(n)]


def _check_keys(d, keys, what):
    if not isinstance(d, dict):
        raise FnetError("%s要是 dict" % what)
    for k in d:
        if k not in keys:
            raise FnetError("%s有不認得的鍵 %r（只接受 %s）" % (what, k, "、".join(keys)))
    for k in keys:
        if k not in d:
            raise FnetError("%s少了鍵 %r" % (what, k))


def _table_coefs(D, K, s):
    return D + (1 << D) * K * (1 + s)


def _check_support(sup, n, what):
    _seq(sup, what)
    if len(sup) > n:
        raise FnetError("%s大小 %d 超出範圍（0 到 inputs = %d）" % (what, len(sup), n))
    out = []
    for j in range(len(sup)):
        i = _int(sup[j], "%s第 %d 個索引" % (what, j))
        if i < 0 or i >= n:
            raise FnetError("%s的索引 %d 超出範圍（inputs = %d）" % (what, i, n))
        if out and i <= out[-1]:
            raise FnetError("%s必須嚴格遞增（%d 之後是 %d）" % (what, out[-1], i))
        out.append(i)
    return out


def normalize(model):
    """Validates every rule of fnet.h section 3 (with the limits) and returns
    the canonical copy of the model (see the module docstring)."""
    _check_keys(model, _MODEL_KEYS, "模型")
    n = _int(model["n_in"], "n_in")
    K = _int(model["n_out"], "n_out")
    if n < 1 or n > MAX_INPUTS:
        raise FnetError("n_in = %d 超出範圍（1 到 %d）" % (n, MAX_INPUTS))
    if K < 1 or K > MAX_OUTPUTS:
        raise FnetError("n_out = %d 超出範圍（1 到 %d）" % (K, MAX_OUTPUTS))
    tables = _seq(model["tables"], "tables")
    if len(tables) > MAX_TABLES:
        raise FnetError("子表個數 %d 超出範圍（0 到 %d）" % (len(tables), MAX_TABLES))
    coefs = 0
    out = []
    for t in range(len(tables)):
        tb = tables[t]
        tw = "第 %d 個子表" % t
        _check_keys(tb, _TABLE_KEYS, tw)
        gates = _seq(tb["gates"], tw + "的 gates")
        D = len(gates)
        if D > MAX_DEPTH:
            raise FnetError("%s的 depth（閘數）%d 超出範圍（0 到 %d）" % (tw, D, MAX_DEPTH))
        sup = _check_support(tb["support"], n, tw + "：support ")
        s = len(sup)
        coefs += _table_coefs(D, K, s)
        if coefs > MAX_COEFS:
            raise FnetError("係數總數超過上限 %d（到%s為止）" % (MAX_COEFS, tw))
        gout = []
        for d in range(D):
            gw = "%s第 %d 個閘" % (tw, d)
            g = gates[d]
            _seq(g, gw)
            if len(g) != 2:
                raise FnetError("%s要是 (常數, [(索引, 係數), ...])" % gw)
            c = round_f32(g[0], gw + "的常數")
            terms = _seq(g[1], gw + "的項")
            if len(terms) > n:
                raise FnetError("%s：項數 %d 超出範圍（0 到 inputs = %d）" % (gw, len(terms), n))
            coefs += len(terms)
            if coefs > MAX_COEFS:
                raise FnetError("係數總數超過上限 %d（到%s為止）" % (MAX_COEFS, gw))
            seen = set()
            tl = []
            for e in range(len(terms)):
                term = terms[e]
                ew = "%s第 %d 項" % (gw, e)
                _seq(term, ew)
                if len(term) != 2:
                    raise FnetError("%s要是 (索引, 係數)" % ew)
                i = _int(term[0], ew + "的輸入索引")
                if i < 0 or i >= n:
                    raise FnetError("%s：輸入索引 %d 超出範圍（inputs = %d）" % (gw, i, n))
                if i in seen:
                    raise FnetError("%s：輸入索引 %d 重複" % (gw, i))
                seen.add(i)
                tl.append((i, round_f32(term[1], ew + "的係數")))
            gout.append((c, tl))
        rows = 1 << D
        bias = _seq(tb["bias"], tw + "的 bias")
        if len(bias) != rows:
            raise FnetError("%s的 bias 應該有 2^%d = %d 列（桶），卻有 %d 列" % (tw, D, rows, len(bias)))
        bout = [_f32_vec(bias[k], K, "%s bias 第 %d 列（桶）" % (tw, k)) for k in range(rows)]
        weight = _seq(tb["weight"], tw + "的 weight")
        if len(weight) != rows:
            raise FnetError("%s的 weight 應該有 2^%d = %d 列（桶），卻有 %d 列" % (tw, D, rows, len(weight)))
        wout = []
        for k in range(rows):
            wk = _seq(weight[k], "%s weight 第 %d 列（桶）" % (tw, k))
            if len(wk) != K:
                raise FnetError("%s weight 第 %d 列（桶）應該有 %d 個輸出，卻有 %d 個" % (tw, k, K, len(wk)))
            wout.append([_f32_vec(wk[o], s, "%s weight 第 %d 列（桶）第 %d 個輸出（support 大小 %d）"
                                  % (tw, k, o, s)) for o in range(K)])
        out.append({"gates": gout, "support": sup, "bias": bout, "weight": wout})
    return {"n_in": n, "n_out": K, "tables": out}


def validate(model):
    """Raises FnetError when the model breaks a rule of fnet.h section 3."""
    normalize(model)


def count_coefs(model):
    """Number of stored floats (gate constants + coefficients + biases +
    weights) of a valid model."""
    m = normalize(model)
    return sum(_table_coefs(len(tb["gates"]), m["n_out"], len(tb["support"]))
               + sum(len(g[1]) for g in tb["gates"]) for tb in m["tables"])


# ---------------------------------------------------------------- writer

def _dumps_canon(m):
    K = m["n_out"]
    parts = ["fnet 1\ninputs %d\noutputs %d\ntables %d\n" % (m["n_in"], K, len(m["tables"]))]
    for t, tb in enumerate(m["tables"]):
        sup = tb["support"]
        parts.append("table %d depth %d support %d\n" % (t, len(tb["gates"]), len(sup)))
        for d, (c, terms) in enumerate(tb["gates"]):
            line = ["gate %d %s %d" % (d, format_hex(c), len(terms))]
            for i, a in terms:
                line.append(" %d %s" % (i, format_hex(a)))
            parts.append("".join(line) + "\n")
        parts.append("support" + "".join(" %d" % i for i in sup) + "\n")
        for k in range(1 << len(tb["gates"])):
            vals = [format_hex(b) for b in tb["bias"][k]]
            for o in range(K):
                vals.extend(format_hex(w) for w in tb["weight"][k][o])
            parts.append("row %d %s\n" % (k, " ".join(vals)))
    parts.append("end\n")
    return "".join(parts)


def dumps(model):
    """The ".fnet" text of the model, byte for byte what fnet_write_mem
    writes for the same model."""
    txt = _dumps_canon(normalize(model))
    if len(txt) > MAX_FILE_BYTES:
        raise FnetError("寫出的文字有 %d 位元組，超過載入器的上限 %d" % (len(txt), MAX_FILE_BYTES))
    return txt


def write(model, path):
    """Writes dumps(model) to path (ASCII, LF line ends)."""
    data = dumps(model).encode("ascii")
    with open(path, "wb") as f:
        f.write(data)


# ---------------------------------------------------------------- reader

def _excerpt(tok):
    s = "".join(chr(c) if 0x20 <= c < 0x7F else "?" for c in tok[:36])
    return s + ("..." if len(tok) > 36 else "")


class _Parser(object):
    def __init__(self, buf):
        segs = buf.split(b"\n")
        if segs and segs[-1] == b"":
            segs.pop()
        self.segs = segs
        self.next = 0
        self.line = 0
        self.toks = []
        self.tp = 0

    def err(self, msg):
        # line 0: no line was read (an empty text); the message names none
        if self.line > 0:
            raise FnetError("第 %d 行：%s" % (self.line, msg), self.line)
        raise FnetError(msg, 0)

    def next_line(self):
        while self.next < len(self.segs):
            seg = self.segs[self.next]
            self.next += 1
            self.line += 1
            if b"\0" in seg:
                self.err("含有 NUL 字元")
            if seg.endswith(b"\r"):
                seg = seg[:-1]
            st = seg.lstrip(b" \t")
            if not st or st[:1] == b"#":
                continue
            self.toks = [x for x in re.split(rb"[ \t]+", seg) if x]
            self.tp = 0
            return True
        return False

    def tok(self):
        if self.tp >= len(self.toks):
            return None
        t = self.toks[self.tp]
        self.tp += 1
        return t

    def want_line(self, w):
        if not self.next_line():
            self.err("檔案提前結束：應該還有以「%s」開頭的一行" % w)
        t = self.tok()
        if t != w.encode("ascii"):
            self.err("應該是以「%s」開頭的一行，卻是「%s」" % (w, _excerpt(t or b"")))

    def want_word(self, w):
        t = self.tok()
        if t is None:
            self.err("這一行少了「%s」" % w)
        if t != w.encode("ascii"):
            self.err("應該是「%s」，卻是「%s」" % (w, _excerpt(t)))

    def get_int(self, lo, hi, what):
        t = self.tok()
        if t is None:
            self.err("這一行少了%s" % what)
        if len(t) > 10 or any(c not in _DIG for c in t):
            self.err("%s「%s」不是 0 到 %d 的十進位整數" % (what, _excerpt(t), _INT_MAX))
        v = int(t.decode("ascii"))
        if v < lo or v > hi:
            self.err("%s %d 超出範圍（%d 到 %d）" % (what, v, lo, hi))
        return v

    def get_float(self, what):
        t = self.tok()
        if t is None:
            self.err("這一行少了%s" % what)
        v = _parse_num(t)
        if v == "long":
            self.err("%s「%s」太長：十進位數字（正負號之後）最多 64 個字元" % (what, _excerpt(t)))
        if v is None:
            self.err("%s「%s」不是有限的 float（十六進位浮點數必須剛好是一個 float；十進位用「.」）"
                     % (what, _excerpt(t)))
        return v

    def end_line(self):
        t = self.tok()
        if t is not None:
            self.err("這一行有多餘的內容「%s」" % _excerpt(t))


def loads(text):
    """Parses a ".fnet" text (str or bytes) and returns the canonical
    model.  FnetError (with .line) on the first error."""
    if isinstance(text, str):
        buf = text.encode("utf-8")
    elif isinstance(text, (bytes, bytearray, memoryview)):
        buf = bytes(text)
    else:
        raise FnetError("loads 需要 str 或 bytes")
    if len(buf) > MAX_FILE_BYTES:
        raise FnetError("檔案超過 %d 位元組的上限" % MAX_FILE_BYTES)
    P = _Parser(buf)
    if not P.next_line():
        P.err("檔案是空的（第一行應該是「fnet 1」）")
    P.want_word("fnet")
    ver = P.get_int(0, _INT_MAX, "版本")
    P.end_line()
    if ver != 1:
        P.err("不支援的格式版本 %d（只支援 1）" % ver)
    P.want_line("inputs")
    n = P.get_int(1, MAX_INPUTS, "inputs")
    P.end_line()
    P.want_line("outputs")
    K = P.get_int(1, MAX_OUTPUTS, "outputs")
    P.end_line()
    P.want_line("tables")
    M = P.get_int(0, MAX_TABLES, "tables")
    P.end_line()
    coefs = 0
    tables = []
    for t in range(M):
        P.want_line("table")
        k = P.get_int(0, _INT_MAX, "子表編號")
        if k != t:
            P.err("子表編號應該是 %d，卻是 %d" % (t, k))
        P.want_word("depth")
        D = P.get_int(0, MAX_DEPTH, "depth")
        P.want_word("support")
        s = P.get_int(0, n, "support 大小")
        P.end_line()
        coefs += _table_coefs(D, K, s)
        if coefs > MAX_COEFS:
            P.err("係數總數超過上限 %d" % MAX_COEFS)
        gates = []
        for d in range(D):
            P.want_line("gate")
            k = P.get_int(0, _INT_MAX, "閘編號")
            if k != d:
                P.err("閘編號應該是 %d，卻是 %d" % (d, k))
            c = P.get_float("閘常數")
            nnz = P.get_int(0, n, "閘的項數")
            coefs += nnz
            if coefs > MAX_COEFS:
                P.err("係數總數超過上限 %d" % MAX_COEFS)
            seen = set()
            terms = []
            for _e in range(nnz):
                i = P.get_int(0, n - 1, "閘的輸入索引")
                a = P.get_float("閘係數")
                if i in seen:
                    P.err("閘 %d 的輸入索引 %d 重複" % (d, i))
                seen.add(i)
                terms.append((i, a))
            P.end_line()
            gates.append((c, terms))
        P.want_line("support")
        sup = []
        for _j in range(s):
            i = P.get_int(0, n - 1, "support 的索引")
            if sup and i <= sup[-1]:
                P.err("support 的索引必須嚴格遞增（%d 之後是 %d）" % (sup[-1], i))
            sup.append(i)
        if P.tok() is not None:
            P.err("support 的索引多於宣告的 %d 個" % s)
        bias, weight = [], []
        for k in range(1 << D):
            P.want_line("row")
            r = P.get_int(0, _INT_MAX, "列編號")
            if r != k:
                P.err("列編號應該是 %d，卻是 %d" % (k, r))
            b = [P.get_float("偏差項") for _o in range(K)]
            w = [[P.get_float("權重") for _j in range(s)] for _o in range(K)]
            P.end_line()
            bias.append(b)
            weight.append(w)
        tables.append({"gates": gates, "support": sup, "bias": bias, "weight": weight})
    P.want_line("end")
    P.end_line()
    if P.next_line():
        P.err("「end」之後還有內容")
    return {"n_in": n, "n_out": K, "tables": tables}


def read(path):
    """loads() of the file at path."""
    with open(path, "rb") as f:
        data = f.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise FnetError("檔案 %s 超過 %d 位元組的上限" % (path, MAX_FILE_BYTES))
    return loads(data)


# ---------------------------------------------------------------- dense input

def _build_table(n, K, t, gate_c, gate_terms, bias, weight, support, compact):
    """gate_terms: list of (c-less) term lists, already rounded.  weight is
    dense [2^D][K][n] unless compact ([2^D][K][s] over support)."""
    tw = "第 %d 個子表" % t
    D = len(gate_c)
    if D > MAX_DEPTH:
        raise FnetError("%s的閘數 %d 超出範圍（0 到 %d）" % (tw, D, MAX_DEPTH))
    rows = 1 << D
    _seq(weight, tw + "的 weight")
    if len(weight) != rows:
        raise FnetError("%s的 weight 應該有 2^%d = %d 列（桶），卻有 %d 列" % (tw, D, rows, len(weight)))
    if compact:
        wout = weight
        sup = support
    else:
        wd = []
        for k in range(rows):
            wk = _seq(weight[k], "%s weight 第 %d 列（桶）" % (tw, k))
            if len(wk) != K:
                raise FnetError("%s weight 第 %d 列（桶）應該有 %d 個輸出，卻有 %d 個" % (tw, k, K, len(wk)))
            wd.append([_f32_vec(wk[o], n, "%s weight 第 %d 列（桶）第 %d 個輸出（稠密，n_in = %d）"
                                % (tw, k, o, n)) for o in range(K)])
        used = [j for j in range(n) if any(wd[k][o][j] != 0.0 for k in range(rows) for o in range(K))]
        if support is None:
            sup = used
        else:
            sup = _check_support(support, n, tw + "：support ")
            inside = set(sup)
            for j in used:
                if j not in inside:
                    raise FnetError("%s：輸入 %d 有不是零的權重，卻不在指定的 support 裡" % (tw, j))
        wout = [[[wd[k][o][j] for j in sup] for o in range(K)] for k in range(rows)]
    gates = [(gate_c[d], gate_terms[d]) for d in range(D)]
    return {"gates": gates, "support": sup, "bias": bias, "weight": wout}


def _dense_gates(A, c, n, tw):
    D = len(c)
    if A is None or (len(_seq(A, tw + "的 gate_a")) == 0 and D == 0):
        if D:
            raise FnetError("%s有 %d 個閘，卻沒有 gate_a" % (tw, D))
        return []
    if len(A) != D:
        raise FnetError("%s的 gate_a 應該有 %d 列（閘），卻有 %d 列" % (tw, D, len(A)))
    out = []
    for d in range(D):
        row = _f32_vec(A[d], n, "%s gate_a 第 %d 列（閘）" % (tw, d))
        out.append([(i, a) for i, a in enumerate(row) if a != 0.0])
    return out


def from_dense(n_in, n_out, tables):
    """Builds the canonical model from dense per-table arrays (see the module
    docstring): each table a dict with "gate_c" c[D], "gate_a" A[D][n]
    (optional when D = 0), "bias" B[2^D][K], "weight" W[2^D][K][n] and
    optionally "support"."""
    n = _int(n_in, "n_in")
    K = _int(n_out, "n_out")
    if n < 1 or n > MAX_INPUTS:
        raise FnetError("n_in = %d 超出範圍（1 到 %d）" % (n, MAX_INPUTS))
    if K < 1 or K > MAX_OUTPUTS:
        raise FnetError("n_out = %d 超出範圍（1 到 %d）" % (K, MAX_OUTPUTS))
    _seq(tables, "tables")
    if len(tables) > MAX_TABLES:
        raise FnetError("子表個數 %d 超出範圍（0 到 %d）" % (len(tables), MAX_TABLES))
    out = []
    for t in range(len(tables)):
        tb = tables[t]
        tw = "第 %d 個子表" % t
        if not isinstance(tb, dict):
            raise FnetError("%s要是 dict" % tw)
        for k in tb:
            if k not in ("gate_c", "gate_a", "bias", "weight", "support"):
                raise FnetError("%s有不認得的鍵 %r（只接受 gate_c、gate_a、bias、weight、support）" % (tw, k))
        for k in ("gate_c", "bias", "weight"):
            if k not in tb:
                raise FnetError("%s少了鍵 %r" % (tw, k))
        cs = _seq(tb["gate_c"], tw + "的 gate_c")
        if len(cs) > MAX_DEPTH:
            raise FnetError("%s的閘數 %d 超出範圍（0 到 %d）" % (tw, len(cs), MAX_DEPTH))
        c = _f32_vec(cs, len(cs), tw + "的 gate_c ")
        terms = _dense_gates(tb.get("gate_a"), c, n, tw)
        out.append(_build_table(n, K, t, c, terms, tb["bias"], tb["weight"], tb.get("support"), False))
    return normalize({"n_in": n, "n_out": K, "tables": out})


# ---------------------------------------------------------------- npz

_NPZ_TABLE = ("gate_c", "gate_a", "gate_nnz", "gate_idx", "gate_coef", "support", "bias", "weight")


def _npz_scalar(z, name, path):
    if name not in z:
        raise FnetError("%s：少了陣列 %s" % (path, name))
    a = z[name]
    if a.dtype.kind not in "iu" or a.size != 1 or a.ndim > 1:
        raise FnetError("%s：%s 要是整數純量（形狀 () 或 (1,)），卻是 %s %s" % (path, name, a.dtype, a.shape))
    return int(a.reshape(-1)[0])


def _npz_arr(z, name, ndim, kinds, path):
    a = z[name]
    if a.dtype.kind not in kinds:
        raise FnetError("%s：%s 的型別 %s 不能用（要是%s）" % (path, name, a.dtype,
                        "整數" if kinds == "iu" else "實數或整數"))
    if a.ndim != ndim:
        raise FnetError("%s：%s 應該是 %d 維，卻是形狀 %s" % (path, name, ndim, a.shape))
    return a


def load_npz(path):
    """Reads the npz layout of the module docstring (section 4) and returns
    the canonical model.  Needs numpy; allow_pickle is off."""
    np = _need_numpy("讀 npz ")
    try:
        with np.load(path, allow_pickle=False) as zf:
            if not hasattr(zf, "files"):
                raise FnetError("%s：不是 npz 檔" % path)
            # two members with one name ("a.npy" twice, or "a" and "a.npy"):
            # numpy would silently take one of them
            seen = set()
            dup = set()
            for k in zf.files:
                if k in seen:
                    dup.add(k)
                seen.add(k)
            dup = sorted(dup)
            if dup:
                raise FnetError("%s：成員名稱重複：%s" % (path, "、".join(dup)))
            z = {k: zf[k] for k in zf.files}
    except FnetError:
        raise
    except Exception as e:
        raise FnetError("%s：無法讀取 npz（%s）" % (path, e))
    for k in z:
        # numpy returns the raw bytes of a member that is not a .npy array
        if not isinstance(z[k], np.ndarray):
            raise FnetError("%s：成員 %s 不是 .npy 陣列" % (path, k))
    n = _npz_scalar(z, "n_in", path)
    K = _npz_scalar(z, "n_out", path)
    M = _npz_scalar(z, "n_tables", path)
    if n < 1 or n > MAX_INPUTS or K < 1 or K > MAX_OUTPUTS or M < 0 or M > MAX_TABLES:
        raise FnetError("%s：n_in = %d、n_out = %d、n_tables = %d 超出範圍" % (path, n, K, M))
    for name in z:
        if name in ("n_in", "n_out", "n_tables"):
            continue
        mt = re.match(r"t(0|[1-9][0-9]*)_([a-z_]+)\Z", name)
        if not mt or mt.group(2) not in _NPZ_TABLE or int(mt.group(1)) >= M:
            raise FnetError("%s：不認得的陣列 %s（見 fnetpy.py 說明第 4 節）" % (path, name))
    tables = []
    for t in range(M):
        p = "t%d_" % t
        tw = "%s：第 %d 個子表" % (path, t)
        for k in ("gate_c", "bias", "weight"):
            if p + k not in z:
                raise FnetError("%s：少了陣列 %s" % (path, p + k))
        c_arr = _npz_arr(z, p + "gate_c", 1, "fiu", path)
        D = c_arr.shape[0]
        if D > MAX_DEPTH:
            raise FnetError("%s的閘數 %d 超出範圍（0 到 %d）" % (tw, D, MAX_DEPTH))
        c = _f32_vec(c_arr, D, tw + "的 gate_c ")
        dense = p + "gate_a" in z
        sparse = [p + k in z for k in ("gate_nnz", "gate_idx", "gate_coef")]
        if dense and any(sparse):
            raise FnetError("%s：%sgate_a 與 %sgate_nnz/idx/coef 只能有一種" % (path, p, p))
        if any(sparse) and not all(sparse):
            raise FnetError("%s：%sgate_nnz、%sgate_idx、%sgate_coef 要一起出現" % (path, p, p, p))
        if dense:
            A = _npz_arr(z, p + "gate_a", 2, "fiu", path)
            if A.shape != (D, n):
                raise FnetError("%s：%sgate_a 的形狀應該是 (%d, %d)，卻是 %s" % (path, p, D, n, A.shape))
            terms = _dense_gates(A, c, n, tw)
        elif all(sparse):
            nnz = _npz_arr(z, p + "gate_nnz", 1, "iu", path)
            gi = _npz_arr(z, p + "gate_idx", 1, "iu", path)
            ga = _npz_arr(z, p + "gate_coef", 1, "fiu", path)
            if nnz.shape[0] != D:
                raise FnetError("%s：%sgate_nnz 應該有 %d 個值，卻有 %d 個" % (path, p, D, nnz.shape[0]))
            nl = [int(v) for v in nnz.tolist()]
            if any(v < 0 or v > n for v in nl):
                raise FnetError("%s：%sgate_nnz 的值要在 0 到 %d 之間" % (path, p, n))
            tot = sum(nl)
            if gi.shape[0] != tot or ga.shape[0] != tot:
                raise FnetError("%s：%sgate_idx 與 %sgate_coef 應該各有 %d 個值（gate_nnz 的總和）"
                                % (path, p, p, tot))
            idx = [int(v) for v in gi.tolist()]
            coef = _f32_vec(ga, tot, tw + "的 gate_coef ")
            terms, pos = [], 0
            for d in range(D):
                terms.append(list(zip(idx[pos:pos + nl[d]], coef[pos:pos + nl[d]])))
                pos += nl[d]
        else:
            if D:
                raise FnetError("%s有 %d 個閘，卻沒有 %sgate_a 或 %sgate_nnz/idx/coef" % (tw, D, p, p))
            terms = []
        B = _npz_arr(z, p + "bias", 2, "fiu", path)
        if B.shape != (1 << D, K):
            raise FnetError("%s：%sbias 的形狀應該是 (%d, %d)，卻是 %s" % (path, p, 1 << D, K, B.shape))
        W = _npz_arr(z, p + "weight", 3, "fiu", path)
        sup = None
        if p + "support" in z:
            sa = _npz_arr(z, p + "support", 1, "iu", path)
            sup = _check_support([int(v) for v in sa.tolist()], n, tw + "：support ")
        compact = sup is not None and W.shape == (1 << D, K, len(sup)) and len(sup) != n
        if not compact and W.shape != (1 << D, K, n):
            want = "(%d, %d, %d)" % (1 << D, K, n)
            if sup is not None:
                want += " 或 (%d, %d, %d)" % (1 << D, K, len(sup))
            raise FnetError("%s：%sweight 的形狀應該是 %s，卻是 %s" % (path, p, want, W.shape))
        tables.append(_build_table(n, K, t, c, terms, B, W, sup, compact))
    return normalize({"n_in": n, "n_out": K, "tables": tables})


def save_npz(model, path):
    """Writes the model in the npz layout (sparse gate form, support and
    compact weights; float32 and int64 arrays).  Needs numpy."""
    np = _need_numpy("寫 npz ")
    m = normalize(model)
    arr = {"n_in": np.array(m["n_in"], dtype=np.int64),
           "n_out": np.array(m["n_out"], dtype=np.int64),
           "n_tables": np.array(len(m["tables"]), dtype=np.int64)}
    K = m["n_out"]
    for t, tb in enumerate(m["tables"]):
        p = "t%d_" % t
        D = len(tb["gates"])
        s = len(tb["support"])
        arr[p + "gate_c"] = np.array([g[0] for g in tb["gates"]], dtype=np.float32)
        arr[p + "gate_nnz"] = np.array([len(g[1]) for g in tb["gates"]], dtype=np.int64)
        arr[p + "gate_idx"] = np.array([i for g in tb["gates"] for i, _a in g[1]], dtype=np.int64)
        arr[p + "gate_coef"] = np.array([a for g in tb["gates"] for _i, a in g[1]], dtype=np.float32)
        arr[p + "support"] = np.array(tb["support"], dtype=np.int64)
        arr[p + "bias"] = np.array(tb["bias"], dtype=np.float32).reshape(1 << D, K)
        arr[p + "weight"] = np.array(tb["weight"], dtype=np.float32).reshape(1 << D, K, s)
    with open(path, "wb") as f:
        np.savez(f, **arr)


# ---------------------------------------------------------------- evaluation

def _fma32(a, x, s):
    """fmaf(a, x, s) for binary32 values a, x, s: exact a*x + s rounded
    once to binary32 (ties to even)."""
    if not (math.isfinite(a) and math.isfinite(x) and math.isfinite(s)):
        return _rnd32(a * x + s)      # Inf/NaN: no rounding is involved
    p = Fraction(a) * Fraction(x)
    q = p + Fraction(s)
    if q == 0:
        if p == 0 and s == 0:
            pneg = (math.copysign(1.0, a) < 0) != (math.copysign(1.0, x) < 0)
            sneg = math.copysign(1.0, s) < 0
            return -0.0 if (pneg and sneg) else 0.0
        return 0.0
    return _round_frac(q)


def _xvec(model_n, x, conv, what="x"):
    _seq(x, what)
    if len(x) != model_n:
        raise FnetError("模型有 %d 個輸入，卻給了 %d 個值" % (model_n, len(x)))
    return [conv(x[i], "%s[%d]" % (what, i)) for i in range(model_n)]


def _xf64(v, what):
    r = _to_number(v, what)
    if isinstance(r, Fraction):
        try:
            return float(r)
        except OverflowError:
            return math.inf if r > 0 else -math.inf
    return r


def _bucket_canon(tb, xs, mode, np):
    k = 0
    if mode == "ref":
        for d, (c, terms) in enumerate(tb["gates"]):
            g = c
            for i, a in terms:
                g += a * xs[i]
            if g > 0.0:
                k |= 1 << d
    elif mode == "fma":
        for d, (c, terms) in enumerate(tb["gates"]):
            g = c
            for i, a in terms:
                g = _fma32(a, xs[i], g)
            if g > 0.0:
                k |= 1 << d
    else:
        f = np.float32
        zero = f(0.0)
        for d, (c, terms) in enumerate(tb["gates"]):
            g = f(c)
            for i, a in terms:
                p = f(a) * xs[i]
                g = g + p
            if g > zero:
                k |= 1 << d
    return k


def bucket(model, t, x, mode="separate"):
    """Bucket index of table t (0 .. 2^D-1).  mode: "separate" (binary32,
    separate multiply and add; needs numpy), "fma" (binary32, fused) or
    "ref" (binary64, as eval_ref)."""
    m = normalize(model)
    t = _int(t, "t")
    if t < 0 or t >= len(m["tables"]):
        raise FnetError("子表編號 %d 超出範圍（模型有 %d 個子表）" % (t, len(m["tables"])))
    tb = m["tables"][t]
    if mode == "ref":
        return _bucket_canon(tb, _xvec(m["n_in"], x, _xf64), "ref", None)
    if mode == "fma":
        return _bucket_canon(tb, _xvec(m["n_in"], x, _x32), "fma", None)
    if mode != "separate":
        raise FnetError("mode 要是 separate、fma 或 ref，卻是 %r" % (mode,))
    np = _need_numpy("bucket（分開乘加）")
    xs = [np.float32(v) for v in _xvec(m["n_in"], x, _x32)]
    with np.errstate(all="ignore"):
        return _bucket_canon(tb, xs, "separate", np)


def eval_ref(model, x):
    """The mathematical definition in binary64, in fnet_eval_ref's order."""
    m = normalize(model)
    xs = _xvec(m["n_in"], x, _xf64)
    K = m["n_out"]
    y = [0.0] * K
    for tb in m["tables"]:
        k = _bucket_canon(tb, xs, "ref", None)
        b, w, sup = tb["bias"][k], tb["weight"][k], tb["support"]
        for o in range(K):
            s = b[o]
            wo = w[o]
            for j, i in enumerate(sup):
                s += wo[j] * xs[i]
            y[o] += s
    return y


def eval_f32(model, x, fma=False):
    """The normative binary32 evaluation of fnet.h section 2.  fma=False:
    separate multiply and add (numpy.float32; needs numpy).  fma=True:
    fused multiply-add, exact rational arithmetic (no numpy needed)."""
    m = normalize(model)
    xs = _xvec(m["n_in"], x, _x32)
    K = m["n_out"]
    if not m["tables"]:
        return [0.0] * K
    if fma:
        y = [0.0] * K
        for t, tb in enumerate(m["tables"]):
            k = _bucket_canon(tb, xs, "fma", None)
            b, w, sup = tb["bias"][k], tb["weight"][k], tb["support"]
            for o in range(K):
                s = b[o]
                for j, i in enumerate(sup):
                    s = _fma32(w[o][j], xs[i], s)
                y[o] = s if t == 0 else _rnd32(y[o] + s)
        return y
    np = _need_numpy("eval_f32（分開乘加）")
    f = np.float32
    xv = [f(v) for v in xs]
    y = [f(0.0)] * K
    with np.errstate(all="ignore"):
        for t, tb in enumerate(m["tables"]):
            k = _bucket_canon(tb, xv, "separate", np)
            b, w, sup = tb["bias"][k], tb["weight"][k], tb["support"]
            for o in range(K):
                s = f(b[o])
                wo = w[o]
                for j, i in enumerate(sup):
                    p = f(wo[j]) * xv[i]
                    s = s + p
                y[o] = s if t == 0 else y[o] + s
    return [float(v) for v in y]


# ---------------------------------------------------------------- self-test

class _Tally(object):
    def __init__(self, out):
        self.out = out
        self.passed = 0
        self.failed = 0
        self.skips = []

    def group(self, name, checks):
        """checks: list of (ok, detail).  One line per group."""
        bad = [d for ok, d in checks if not ok]
        self.passed += len(checks) - len(bad)
        self.failed += len(bad)
        if bad or not checks:
            if not checks:
                self.failed += 1
                bad = ["這一組沒有任何檢查"]
            self.out("FAIL %s：%d 項中 %d 項失敗" % (name, len(checks), len(bad)))
            for d in bad[:8]:
                self.out("       %s" % d)
        else:
            self.out("ok   %s：%d 項" % (name, len(checks)))

    def skip(self, msg):
        self.skips.append(msg)
        self.out("略過 %s" % msg)


def _rand_f(rng, r=1.0):
    return rng.uniform(-r, r)


def _rand_model(rng, n, K, M, D, S, Z, zeros=0.0):
    """A random model given directly (canonical layout, binary64 values that
    are not binary32: rounding is part of what is tested)."""
    tables = []
    for _t in range(M):
        gates = []
        for _d in range(D):
            idx = rng.sample(range(n), Z)
            gates.append((_rand_f(rng, 0.5), [(i, 0.0 if rng.random() < zeros else _rand_f(rng))
                                               for i in idx]))
        sup = sorted(rng.sample(range(n), S))
        bias = [[_rand_f(rng) for _o in range(K)] for _k in range(1 << D)]
        weight = [[[(-0.0 if rng.random() < 0.5 else 0.0) if rng.random() < zeros else _rand_f(rng)
                    for _j in range(S)] for _o in range(K)] for _k in range(1 << D)]
        tables.append({"gates": gates, "support": sup, "bias": bias, "weight": weight})
    return {"n_in": n, "n_out": K, "tables": tables}


def _rand_dense(rng, n, K, M, D, pz):
    """Dense per-table arrays (lists) with some zero coefficients and some
    all-zero weight columns."""
    out = []
    for _t in range(M):
        dead = set(j for j in range(n) if rng.random() < pz)
        A = [[0.0 if rng.random() < pz else _rand_f(rng) for _i in range(n)] for _d in range(D)]
        c = [_rand_f(rng, 0.5) for _d in range(D)]
        B = [[_rand_f(rng) for _o in range(K)] for _k in range(1 << D)]
        W = [[[(0.0 if j in dead or rng.random() < pz / 2 else _rand_f(rng)) for j in range(n)]
              for _o in range(K)] for _k in range(1 << D)]
        if dead and rng.random() < 0.5:
            j = min(dead)
            W[0][0][j] = -0.0
        out.append({"gate_c": c, "gate_a": A, "bias": B, "weight": W})
    return out


def _dense_ref(n, K, tables, x):
    """eval_ref of the dense definition (every input, ascending order), with
    every array value first rounded to binary32."""
    y = [0.0] * K
    for tb in tables:
        D = len(tb["gate_c"])
        k = 0
        for d in range(D):
            g = round_f32(tb["gate_c"][d])
            for i in range(n):
                g += round_f32(tb["gate_a"][d][i]) * x[i]
            if g > 0.0:
                k |= 1 << d
        for o in range(K):
            s = round_f32(tb["bias"][k][o])
            for i in range(n):
                s += round_f32(tb["weight"][k][o][i]) * x[i]
            y[o] += s
    return y


def _next32(v, up):
    """The next binary32 value above (up) or below v (finite v)."""
    if v == 0.0:
        return _from_bits(1) if up else -_from_bits(1)
    b = _bits(v)
    if (v > 0) == up:
        b += 1
    else:
        b -= 1
    return _from_bits(b)


def _inputs(rng, m, count):
    """Inputs for a canonical model m: signed zeros, random values, values
    on both sides of gate boundaries."""
    n = m["n_in"]
    xs = [[-0.0 if i % 2 else 0.0 for i in range(n)]]
    while len(xs) < count:
        x = [_rnd32(_rand_f(rng, 2.0)) for _i in range(n)]
        if rng.random() < 0.3:
            x[rng.randrange(n)] = -0.0
        cand = [(t, d) for t, tb in enumerate(m["tables"]) for d, g in enumerate(tb["gates"])
                if any(a != 0.0 for _i, a in g[1])]
        if cand and len(xs) % 2 == 1:
            t, d = cand[rng.randrange(len(cand))]
            c, terms = m["tables"][t]["gates"][d]
            i0, a0 = [(i, a) for i, a in terms if a != 0.0][0]
            rest = c + sum(a * x[i] for i, a in terms if i != i0)
            v = _rnd32(-rest / a0)
            if math.isfinite(v):
                for xv in (v, _next32(v, True), _next32(v, False)):
                    x2 = list(x)
                    x2[i0] = xv
                    xs.append(x2)
                continue
        xs.append(x)
    return xs[:max(count, 1)]


_SHAPES = [  # n, K, M, D, S, Z
    (1, 1, 1, 0, 1, 0), (1, 1, 1, 1, 1, 1), (1, 3, 2, 2, 0, 1), (3, 1, 0, 0, 0, 0),
    (4, 2, 2, 0, 3, 0), (5, 3, 2, 2, 0, 2), (6, 2, 3, 3, 4, 3), (8, 4, 2, 4, 5, 4),
    (2, 5, 1, 2, 2, 2), (7, 1, 4, 2, 3, 1), (10, 3, 2, 5, 6, 3), (12, 2, 3, 3, 12, 12),
]


def _boundary_model():
    """Gates that are exactly 0 for chosen inputs: x0 = 0.5 makes gate 0
    exactly 0 (bit 0), x1 = 0.25 makes gate 1 exactly 0; gate 2 has no term
    and constant -0 (always bit 0).  All buckets differ."""
    return {"n_in": 2, "n_out": 2, "tables": [
        {"gates": [(-0.5, [(0, 1.0)]), (0.25, [(1, -1.0)]), (-0.0, [])],
         "support": [0, 1],
         "bias": [[float(k), -float(k) / 3.0] for k in range(8)],
         "weight": [[[0.5 + k, -1.25 * k], [0.125 * k, 3.0 - k]] for k in range(8)]},
        {"gates": [(0.0, [(1, 0.0)])], "support": [1],
         "bias": [[1.0, 2.0], [-7.0, 9.5]], "weight": [[[1.5], [-2.5]], [[0.75], [4.0]]]}]}


def _fused_model():
    """Output 0 at x = (2^-24 - 2^-47, 0): the fused step is exactly
    1 + 2^-23 + 2^-24 - 2^-70, which rounds to 1 + 2^-23 once but to
    1 + 2^-22 through binary64.  Outputs 1 and 2: signed zeros."""
    u = 2.0 ** -23
    return {"n_in": 2, "n_out": 3, "tables": [
        {"gates": [], "support": [0, 1], "bias": [[1.0 + u, -0.0, -6.0]],
         "weight": [[[1.0 + u, 1.0], [-1.0, 1.0], [2.0, 3.0]]]}]}


def _fused_inputs():
    t = 2.0 ** -24 - 2.0 ** -47
    return [[t, 0.0], [t, -0.0], [0.0, -0.0], [-0.0, 0.0], [-0.0, -0.0], [3.0, 0.0], [3.0, -0.0]]


def _boundary_inputs():
    xs = []
    for x0 in (0.5, _next32(0.5, True), _next32(0.5, False)):
        for x1 in (0.25, _next32(0.25, True), _next32(0.25, False), -0.0):
            xs.append([x0, x1])
    return xs


def _syntax_cases():
    """(text, accepted) pairs over the number and line syntax."""
    head = "fnet 1\ninputs 1\noutputs 1\ntables 1\ntable 0 depth 0 support 1\nsupport 0\n"
    ok = [
        "1", "-1", "+1", ".5", "1.", "1.5e3", "1E-3", "-0", "0x1p0", "0X1P0", "0x.8p1", "0x1.p0",
        "-0x0p+0", "0x0p99999999999", "0x1p-149", "0x1.fffffep127", "3.4028235677e38",
        "7.1e-46", "1e-46", "1.00000005960464477539062500001", "1e0000000000000000000005",
        "0x00000000000000000000001p0", "0x1000000000000000000000000p-96",
        "0" * 63 + "1", "0." + "0" * 61 + "1",
    ]
    bad = [
        "nan", "inf", "-inf", "1e", "e5", "1.5.2", "0x", "0x1", "0xp0", "0x.p0", "0x1.000001p0",
        "0x1p-150", "0x1p128", "3.4028236e38", "1,5", "--1", "1e+", "0x1p", "+-1",
        "0" * 64 + "1", ".", "1e40", "0x1.8p0x",
    ]
    cases = []
    for v in ok:
        cases.append((head + "row 0 %s %s\nend\n" % (v, v), True, v))
    for v in bad:
        cases.append((head + "row 0 %s 0\nend\n" % v, False, v))
    lines = [
        ("fnet 1\r\ninputs 1\r\noutputs 1\r\ntables 0\r\nend\r\n", True, "CRLF"),
        ("# c\n\n  \t# c2\nfnet\t1\n inputs  007\noutputs 1\ntables 0\nend\n# after\n\n", True, "comments"),
        ("fnet 1\ninputs 1\noutputs 1\ntables 0\nend", True, "no final LF"),
        ("fnet 1\ninputs 1\noutputs 1\ntables 0\nend\nx\n", False, "after end"),
        ("fnet 2\ninputs 1\noutputs 1\ntables 0\nend\n", False, "version 2"),
        ("fnet 1\ninputs +1\noutputs 1\ntables 0\nend\n", False, "signed int"),
        ("fnet 1\ninputs 00000000001\noutputs 1\ntables 0\nend\n", False, "11 digits"),
        ("fnet 1\ninputs 1\noutputs 1\ntables 0 # c\nend\n", False, "comment after token"),
        ("fnet 1\ninputs 1\noutputs 1\ntables 0\r\r\nend\n", False, "two CR"),
        ("fnet 1\ninputs 1\noutputs 1\ntables\v0\nend\n", False, "vertical tab"),
        ("fnet 1\ninputs 1\noutputs 1\ntables 0\n# \0\nend\n", False, "NUL in comment"),
        ("", False, "empty"),
        (head.replace("support 0\n", "") + "row 0 1 1\nend\n", False, "no support line"),
        (head.replace("support 0\n", "support 0 0\n") + "row 0 1 1\nend\n", False, "support too long"),
        ("fnet 1\ninputs 2\noutputs 1\ntables 1\ntable 0 depth 1 support 0\ngate 0 0 2 1 1 1 1\n"
         "support\nrow 0 1\nrow 1 1\nend\n", False, "duplicate gate index"),
        ("fnet 1\ninputs 2\noutputs 1\ntables 1\ntable 0 depth 1 support 0\ngate 0 0 2 1 1 0 1\n"
         "support\nrow 0 1\nrow 1 1\nend\n", True, "gate any order"),
        ("fnet 1\ninputs 2\noutputs 1\ntables 1\ntable 0 depth 1 support 0\ngate 0 0 0\n"
         "support\nrow 1 1\nrow 0 1\nend\n", False, "rows out of order"),
        ("fnet 1\ninputs 2\noutputs 1\ntables 1\ntable 0 depth 0 support 2\nsupport 1 0\n"
         "row 0 1 1 1\nend\n", False, "support not increasing"),
        ("fnet 1\ninputs 1\noutputs 1\ntables 1\ntable 0 depth 17 support 0\nend\n", False, "depth 17"),
        ("fnet 1\ninputs 1\noutputs 1025\ntables 0\nend\n", False, "outputs 1025"),
        ("fnet 1\ninputs 1\noutputs 1024\ntables 1\ntable 0 depth 14 support 0\nend\n", False, "coef limit"),
        ("fnet 1\ninputs 1\noutputs 1\ntables 1\ntable 1 depth 0 support 0\nsupport\nrow 0 1\nend\n",
         False, "table number"),
    ]
    return cases + lines


def _invalid_models():
    """(description, model, expected text in the message)."""
    def base():
        return {"n_in": 3, "n_out": 2, "tables": [
            {"gates": [(0.5, [(0, 1.0), (2, -1.0)]), (-0.25, [(1, 2.0)])], "support": [0, 2],
             "bias": [[0.0, 1.0]] * 4, "weight": [[[1.0, 2.0], [3.0, 4.0]]] * 4}]}

    cases = []

    def mod(desc, f, want):
        m = base()
        f(m)
        cases.append((desc, m, want))

    mod("n_in 0", lambda m: m.update(n_in=0), "n_in = 0")
    mod("n_in 65537", lambda m: m.update(n_in=65537), "n_in = 65537")
    mod("n_out 0", lambda m: m.update(n_out=0), "n_out = 0")
    mod("n_out 1025", lambda m: m.update(n_out=1025), "n_out = 1025")
    mod("n_in bool", lambda m: m.update(n_in=True), "整數")
    mod("tables 65537", lambda m: m.update(tables=[{}] * 65537), "子表個數 65537")
    mod("unknown key", lambda m: m.update(extra=1), "不認得的鍵")
    mod("table key typo", lambda m: m["tables"][0].update(weights=1), "不認得的鍵")
    mod("missing key", lambda m: m["tables"][0].pop("support"), "少了鍵")
    mod("depth 17", lambda m: m["tables"][0].update(gates=[(0.0, [])] * 17), "depth（閘數）17")
    mod("support order", lambda m: m["tables"][0].update(support=[2, 0]), "嚴格遞增")
    mod("support dup", lambda m: m["tables"][0].update(support=[0, 0]), "嚴格遞增")
    mod("support range", lambda m: m["tables"][0].update(support=[0, 3]), "超出範圍")
    mod("support size", lambda m: m["tables"][0].update(support=[0, 1, 2, 3]), "大小 4 超出範圍")
    mod("support float", lambda m: m["tables"][0].update(support=[0, 2.0]), "整數")
    mod("gate nnz", lambda m: m["tables"][0]["gates"].__setitem__(
        0, (0.0, [(0, 1.0), (1, 1.0), (2, 1.0), (0, 1.0)])), "項數 4 超出範圍")
    mod("gate index range", lambda m: m["tables"][0]["gates"].__setitem__(0, (0.0, [(3, 1.0)])),
        "第 0 個子表第 0 個閘：輸入索引 3 超出範圍")
    mod("gate index dup", lambda m: m["tables"][0]["gates"].__setitem__(1, (0.0, [(1, 1.0), (1, 2.0)])),
        "第 0 個子表第 1 個閘：輸入索引 1 重複")
    mod("gate index bool", lambda m: m["tables"][0]["gates"].__setitem__(1, (0.0, [(True, 1.0)])), "整數")
    mod("gate const nan", lambda m: m["tables"][0]["gates"].__setitem__(1, (math.nan, [])),
        "第 0 個子表第 1 個閘的常數不是有限值")
    mod("gate coef inf", lambda m: m["tables"][0]["gates"].__setitem__(1, (0.0, [(1, math.inf)])),
        "第 1 個閘第 0 項的係數不是有限值")
    mod("gate coef overflow", lambda m: m["tables"][0]["gates"].__setitem__(1, (0.0, [(1, 1e39)])),
        "超出 binary32 的範圍")
    mod("gate coef int overflow", lambda m: m["tables"][0]["gates"].__setitem__(1, (0.0, [(1, 2 ** 128)])),
        "超出 binary32 的範圍")
    mod("gate pair", lambda m: m["tables"][0]["gates"].__setitem__(1, (0.0,)), "要是 (常數")
    mod("value string", lambda m: m["tables"][0]["gates"].__setitem__(1, ("1", [])), "不是數字")
    mod("bias rows", lambda m: m["tables"][0].update(bias=[[0.0, 1.0]] * 3), "bias 應該有 2^2 = 4 列")
    mod("bias row length", lambda m: m["tables"][0]["bias"].__setitem__(2, [0.0]),
        "bias 第 2 列（桶）應該有 2 個值")
    mod("bias nan", lambda m: m["tables"][0]["bias"].__setitem__(3, [0.0, math.nan]),
        "bias 第 3 列（桶）第 1 個值不是有限值")
    mod("bias overflow", lambda m: m["tables"][0]["bias"].__setitem__(3, [0.0, -3.5e38]),
        "超出 binary32 的範圍")
    mod("weight rows", lambda m: m["tables"][0].update(weight=[[[1.0, 2.0], [3.0, 4.0]]] * 5),
        "weight 應該有 2^2 = 4 列")
    mod("weight outputs", lambda m: m["tables"][0]["weight"].__setitem__(1, [[1.0, 2.0]]),
        "weight 第 1 列（桶）應該有 2 個輸出")
    mod("weight support", lambda m: m["tables"][0]["weight"].__setitem__(1, [[1.0, 2.0], [3.0]]),
        "weight 第 1 列（桶）第 1 個輸出（support 大小 2）應該有 2 個值")
    mod("weight inf", lambda m: m["tables"][0]["weight"].__setitem__(0, [[1.0, -math.inf], [3.0, 4.0]]),
        "weight 第 0 列（桶）第 0 個輸出")
    cases.append(("coef limit", {"n_in": 1, "n_out": 1024, "tables": [
        {"gates": [(0.0, [])] * 14, "support": [0], "bias": [], "weight": []}]}, "係數總數超過上限"))
    cases.append(("not a dict", [1, 2], "模型要是 dict"))
    return cases


def _run(cmd, timeout=60):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def _parse_eval(out):
    """{o: (dec, hex, ref)} from the lines of "fnetc eval"."""
    res = {}
    for ln in out.splitlines():
        mt = re.match(r"y\[(\d+)\] = (\S+) \((\S+)\)  ref = (\S+)\Z", ln)
        if mt:
            res[int(mt.group(1))] = (mt.group(2), mt.group(3), mt.group(4))
    return res


def _check_line(m):
    tabs = m["tables"]
    dmin = min([len(tb["gates"]) for tb in tabs] or [0])
    dmax = max([len(tb["gates"]) for tb in tabs] or [0])
    smax = max([len(tb["support"]) for tb in tabs] or [0])
    return "格式正確：inputs %d、outputs %d、tables %d、係數 %d 個、depth %d 到 %d、support 最多 %d 個" % (
        m["n_in"], m["n_out"], len(tabs), count_coefs(m), dmin, dmax, smax)


def _selftest(fnetc, work, out):
    import random
    rng = random.Random(20261211)
    T = _Tally(out)
    np = _numpy()
    if np is None:
        T.skip("numpy 部分（eval_f32 分開乘加、bucket 分開乘加、npz、from-npz）：這個 Python 找不到 numpy")

    # 1. binary32 rounding and the number syntax
    ck = []
    specials = [0.0, -0.0, 1.0, -1.5, _from_bits(1), _from_bits(0x7F7FFFFF), _from_bits(0x007FFFFF),
                _from_bits(0x00800000), 0.1, 1.0 / 3.0]
    for _i in range(3000):
        b = rng.getrandbits(32)
        if (b >> 23) & 0xFF != 0xFF:
            specials.append(_from_bits(b))
    for v in specials:
        v32 = _rnd32(v)
        h = format_hex(v32)
        back = parse_float(h)
        ck.append((_bits(back) == _bits(v32), "format_hex/parse_float %r -> %s -> %r" % (v32, h, back)))
        dec = parse_float("%.9g" % v32)
        ck.append((_bits(dec) == _bits(v32), "%%.9g %r -> %r" % (v32, dec)))
    ck.append((format_hex(-0.0) == "-0x0p+0" and format_hex(3.0) == "0x1.8p+1"
               and format_hex(_from_bits(1)) == "0x1p-149", "format_hex 固定例子"))
    ck.append((_bits(parse_float("1.00000005960464477539062500001")) == 0x3F800001,
               "十進位只捨入一次（不經過 binary64）"))
    ck.append((_bits(parse_float("1.0000000596046447753906250")) == 0x3F800000, "剛好一半時捨入到偶數"))
    ck.append((_bits(parse_float("-1e-50")) == 0x80000000, "太小的負數變成 -0"))
    u = 2.0 ** -23
    ck.append((_bits(_fma32(1.0 + u, 2.0 ** -24 - 2.0 ** -47, 1.0 + u)) == 0x3F800001,
               "融合乘加只捨入一次（不經過 binary64）"))
    ck.append((_bits(_fma32(-1.0, 0.0, -0.0)) == 0x80000000 and _bits(_fma32(1.0, 0.0, -0.0)) == 0
               and _bits(_fma32(2.0, 3.0, -6.0)) == 0 and _bits(_fma32(-1.0, -0.0, -0.0)) == 0,
               "融合乘加的零的正負號"))
    ck.append((_fma32(3.0e38, 2.0, 0.0) == math.inf and _bits(_fma32(2.0 ** -100, 2.0 ** -100, -0.0)) == 0
               and _bits(_fma32(-(2.0 ** -100), 2.0 ** -100, 0.0)) == 0x80000000,
               "融合乘加的溢位與下溢"))
    for v in ("1e39", "0x1p128", "nan", "1" * 65):
        try:
            parse_float(v)
            ck.append((False, "parse_float(%r) 應該失敗" % v))
        except FnetError:
            ck.append((True, ""))
    ck.append((round_f32(16777217) == 16777216.0 and round_f32(2 ** 60 + 2 ** 36 + 1) == float(2 ** 60 + 2 ** 37)
               and round_f32(0.1) == _from_bits(0x3DCCCCCD), "round_f32（整數精確捨入、0.1）"))
    import decimal as _dec
    dtx = "16777217.0000000000000000001"
    ck.append((round_f32(Fraction(2 ** 24 + 1) + Fraction(1, 2 ** 60)) == 16777218.0
               and round_f32(_dec.Decimal(dtx)) == 16777218.0 == parse_float(dtx)
               and _bits(round_f32(_dec.Decimal("-0.0"))) == 0x80000000
               and _bits(round_f32(_dec.Decimal("-1e-60"))) == 0x80000000,
               "round_f32 對 Fraction 與 Decimal 只捨入一次（不經過 binary64），保留零的正負號"))
    ok = True
    for v in (_dec.Decimal("NaN"), _dec.Decimal("Infinity"), _dec.Decimal("sNaN"), Fraction(10 ** 40)):
        try:
            round_f32(v)
            ok = False
        except FnetError:
            pass
    ck.append((ok, "round_f32 拒絕 Decimal 的 NaN、無限大與超出範圍的 Fraction"))
    # a long hexadecimal token costs linear time (it was quadratic).  The
    # bound is on the CPU time of this process (time.process_time), not on
    # the wall clock, which a busy or low-priority host stretches by any
    # factor without the code being slower
    t0 = time.process_time()
    nz = 400000
    hv = parse_float("0x1" + "0" * nz + "p-%d" % (4 * nz))
    dt = time.process_time() - t0
    ck.append((hv == 1.0 and dt < 5.0, "%d 個 0 的十六進位數字在 5 秒 CPU 時間內讀完（%.2f 秒）" % (nz, dt)))
    try:
        loads("")
        ck.append((False, "空的文字應該被拒絕"))
    except FnetError as e:
        ck.append((e.line == 0 and str(e).startswith("檔案是空的"),
                   "空的文字：line 0，訊息不提行號（%s）" % e))
    T.group("binary32 捨入與數字格式", ck)
    _test_kill("run")

    # 2. models: direct and from_dense; dumps -> loads is the identity
    models = []
    for si, (n, K, M, D, S, Z) in enumerate(_SHAPES):
        models.append(("直接 %d" % si, _rand_model(rng, n, K, M, D, S, Z, zeros=0.2 if si % 3 == 0 else 0.0),
                       None))
    dense_specs = [(1, 1, 1, 0, 0.0), (1, 2, 1, 2, 0.3), (3, 1, 0, 0, 0.0), (4, 3, 2, 0, 0.5),
                   (5, 2, 2, 3, 0.4), (6, 1, 3, 2, 0.3), (8, 4, 2, 4, 0.5), (2, 2, 1, 1, 0.9),
                   (9, 2, 2, 3, 0.2), (7, 3, 1, 5, 0.6)]
    for si, (n, K, M, D, pz) in enumerate(dense_specs):
        dt = _rand_dense(rng, n, K, M, D, pz)
        if si == 7:
            for tb in dt:   # all weights zero: empty support
                tb["weight"] = [[[0.0] * n for _o in range(K)] for _k in range(1 << D)]
        models.append(("稠密 %d" % si, from_dense(n, K, dt), (n, K, dt)))
    models.append(("邊界", _boundary_model(), None))
    models.append(("融合捨入", _fused_model(), None))

    ck = []
    for name, m, _d in models:
        txt = dumps(m)
        back = loads(txt)
        ck.append((back == normalize(m), "%s：loads(dumps(m)) != normalize(m)" % name))
        ck.append((dumps(back) == txt, "%s：dumps(loads(t)) != t" % name))
        ck.append((loads(txt.encode("ascii")) == back, "%s：bytes 輸入" % name))
    T.group("dumps -> loads 是恆等（%d 個模型）" % len(models), ck)

    # 3. from_dense: structure and the dense definition
    ck = []
    for name, m, dd in models:
        if dd is None:
            continue
        n, K, dt = dd
        cm = normalize(m)
        for t, tb in enumerate(dt):
            D = len(tb["gate_c"])
            want_sup = [j for j in range(n) if any(round_f32(tb["weight"][k][o][j]) != 0.0
                                                   for k in range(1 << D) for o in range(K))]
            ck.append((cm["tables"][t]["support"] == want_sup, "%s 子表 %d：support %r，應為 %r"
                       % (name, t, cm["tables"][t]["support"], want_sup)))
            for d in range(D):
                want = [(i, round_f32(a)) for i, a in enumerate(tb["gate_a"][d]) if round_f32(a) != 0.0]
                ck.append((cm["tables"][t]["gates"][d][1] == want, "%s 子表 %d 閘 %d 的項" % (name, t, d)))
        for x in _inputs(rng, cm, 12):
            ck.append((eval_ref(m, x) == _dense_ref(n, K, dt, x), "%s：eval_ref 與稠密定義不同，x=%r" % (name, x)))
    try:
        m1 = from_dense(3, 1, [{"gate_c": [], "bias": [[1.0]], "weight": [[[0.0, 2.0, 0.0]]],
                               "support": [0, 1]}])
        ck.append((m1["tables"][0]["support"] == [0, 1] and m1["tables"][0]["weight"] == [[[0.0, 2.0]]],
                   "from_dense 指定的 support"))
    except FnetError as e:
        ck.append((False, "from_dense 指定的 support：%s" % e))
    try:
        from_dense(3, 1, [{"gate_c": [], "bias": [[1.0]], "weight": [[[0.0, 2.0, 0.0]]], "support": [0]}])
        ck.append((False, "from_dense：support 外有非零權重應該失敗"))
    except FnetError:
        ck.append((True, ""))
    T.group("from_dense（項、support、與稠密定義相同）", ck)

    # 4. rejected descriptions and texts
    ck = []
    for desc, m, want in _invalid_models():
        try:
            normalize(m)
            ck.append((False, "%s：應該被拒絕" % desc))
        except FnetError as e:
            ck.append((want in str(e), "%s：訊息「%s」裡沒有「%s」" % (desc, e, want)))
    syn = _syntax_cases()
    for txt, good, desc in syn:
        try:
            loads(txt)
            ok = good
            msg = "被接受"
        except FnetError as e:
            # a message names its line ("第 N 行：") exactly when line > 0
            ok = not good and e.line >= 0 and str(e).startswith("第 ") == (e.line > 0)
            msg = str(e)
        ck.append((ok, "語法 %s：%s" % (desc, msg)))
    T.group("拒絕不合規則的描述與文字（%d 種模型、%d 段文字）" % (len(_invalid_models()), len(syn)), ck)

    # 5. evaluation: eval_f32 against eval_ref, buckets
    tol = 1e-5
    ck = []
    excluded = 0
    modes = [True, False] if np is not None else [True]
    for name, m, _d in models:
        cm = normalize(m)
        for x in _inputs(rng, cm, 10):
            near = False
            for tb in cm["tables"]:
                for c, terms in tb["gates"]:
                    g = c + sum(a * x[i] for i, a in terms)
                    mag = abs(c) + sum(abs(a * x[i]) for i, a in terms)
                    near = near or abs(g) <= tol * mag
            if near:
                excluded += 1
                continue
            yr = eval_ref(cm, x)
            for fm in modes:
                yf = eval_f32(cm, x, fma=fm)
                for o in range(cm["n_out"]):
                    scale = 0.0
                    for t, tb in enumerate(cm["tables"]):
                        k = bucket(cm, t, x, "ref")
                        scale += abs(tb["bias"][k][o]) + sum(abs(w * x[i]) for w, i in
                                                              zip(tb["weight"][k][o], tb["support"]))
                    ck.append((abs(yf[o] - yr[o]) <= tol * scale, "%s：y[%d] f32=%r ref=%r（fma=%s）"
                               % (name, o, yf[o], yr[o], fm)))
            for t in range(len(cm["tables"])):
                kr = bucket(cm, t, x, "ref")
                ok = bucket(cm, t, x, "fma") == kr
                if np is not None:
                    ok = ok and bucket(cm, t, x) == kr
                ck.append((ok, "%s：子表 %d 的桶不同" % (name, t)))
    for name, m, _d in models[:6]:
        cm = normalize(m)
        for x in _inputs(rng, cm, 3):
            xd = [v * (1.0 + 2.0 ** -26) for v in x]     # rounds back to x in binary32
            for fm in modes:
                ck.append((eval_f32(cm, xd, fma=fm) == eval_f32(cm, x, fma=fm),
                           "%s：eval_f32 沒有先把 x 捨入成 binary32（fma=%s）" % (name, fm)))
    bm = _boundary_model()
    for x in _boundary_inputs():
        for t in range(2):
            want = (int(x[0] > 0.5) | (int(x[1] < 0.25) << 1)) if t == 0 else 0
            ok = bucket(bm, t, x, "ref") == want and bucket(bm, t, x, "fma") == want
            if np is not None:
                ok = ok and bucket(bm, t, x) == want
            ck.append((ok, "邊界模型 子表 %d x=%r" % (t, x)))
    T.group("eval_f32（%s）與 eval_ref（誤差 <= %g 乘以各項絕對值的和；離閘邊界太近的 %d 個輸入不比）"
            % ("分開乘加與融合乘加" if np is not None else "只有融合乘加：沒有 numpy", tol, excluded), ck)

    # 6. npz round trip through the from-npz command
    if np is not None:
        ck = []
        for idx, (name, m, dd) in enumerate(models):
            cm = normalize(m)
            p1 = os.path.join(work, "m%d_sparse.npz" % idx)
            save_npz(cm, p1)
            o1 = os.path.join(work, "m%d_sparse.fnet" % idx)
            rc = main(["from-npz", p1, "-o", o1], quiet=True)
            ck.append((rc == 0 and read(o1) == cm, "%s：save_npz -> from-npz" % name))
            if dd is not None:
                n, K, dt = dd
                arr = {"n_in": np.array(n), "n_out": np.array([K]), "n_tables": np.array(len(dt))}
                for t, tb in enumerate(dt):
                    D = len(tb["gate_c"])
                    arr["t%d_gate_c" % t] = np.array(tb["gate_c"], dtype=np.float64)
                    if D:
                        arr["t%d_gate_a" % t] = np.array(tb["gate_a"], dtype=np.float64)
                    arr["t%d_bias" % t] = np.array(tb["bias"], dtype=np.float64)
                    arr["t%d_weight" % t] = np.array(tb["weight"], dtype=np.float64).reshape(1 << D, K, n)
                p2 = os.path.join(work, "m%d_dense.npz" % idx)
                with open(p2, "wb") as f:
                    np.savez(f, **arr)
                o2 = os.path.join(work, "m%d_dense.fnet" % idx)
                rc = main(["from-npz", p2, "-o", o2], quiet=True)
                ck.append((rc == 0 and read(o2) == cm, "%s：稠密 npz -> from-npz" % name))
                for pth in (p2, o2):
                    os.remove(pth)
            for pth in (p1, o1):
                os.remove(pth)
        bad_npz = [
            ("unknown", {"n_in": np.array(1), "n_out": np.array(1), "n_tables": np.array(0),
                         "t0_bias": np.zeros((1, 1))}, "不認得的陣列"),
            ("bool", {"n_in": np.array(True), "n_out": np.array(1), "n_tables": np.array(0)}, "整數純量"),
            ("shape", {"n_in": np.array(2), "n_out": np.array(1), "n_tables": np.array(1),
                       "t0_gate_c": np.zeros(1), "t0_gate_a": np.zeros((1, 3)),
                       "t0_bias": np.zeros((2, 1)), "t0_weight": np.zeros((2, 1, 2))}, "形狀應該是 (1, 2)"),
            ("object", {"n_in": np.array(1), "n_out": np.array(1), "n_tables": np.array(0),
                        "x": np.array([{}], dtype=object)}, "無法讀取 npz"),
            ("missing", {"n_in": np.array(1), "n_out": np.array(1), "n_tables": np.array(1),
                         "t0_gate_c": np.zeros(0), "t0_bias": np.zeros((1, 1))}, "少了陣列 t0_weight"),
        ]
        for desc, arr, want in bad_npz:
            pth = os.path.join(work, "bad.npz")
            with open(pth, "wb") as f:
                np.savez(f, **arr)
            try:
                load_npz(pth)
                ck.append((False, "npz %s 應該被拒絕" % desc))
            except FnetError as e:
                ck.append((want in str(e), "npz %s：訊息「%s」" % (desc, e)))
            os.remove(pth)
        # a member that is not a .npy array (numpy hands back its bytes)
        import zipfile
        pth = os.path.join(work, "bad.npz")
        with zipfile.ZipFile(pth, "w") as zw:
            for nm, a in (("n_in", 2), ("n_out", 1), ("n_tables", 1)):
                with zw.open(nm + ".npy", "w") as f:
                    np.save(f, np.int64(a))
            zw.writestr("t0_gate_c.npy", b"not an npy file")
        try:
            load_npz(pth)
            ck.append((False, "npz 含非 .npy 成員應該被拒絕"))
        except FnetError as e:
            ck.append(("不是 .npy 陣列" in str(e), "npz 含非 .npy 成員：訊息「%s」" % e))
        os.remove(pth)
        # duplicate member names: "n_in.npy" twice, and "n_in" next to "n_in.npy"
        import warnings
        for second in ("n_in.npy", "n_in"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # zipfile warns about the duplicate
                with zipfile.ZipFile(pth, "w") as zw:
                    for nm, a in (("n_in.npy", 2), ("n_out.npy", 1), ("n_tables.npy", 0), (second, 99)):
                        with zw.open(nm, "w") as f:
                            np.save(f, np.int64(a))
            try:
                load_npz(pth)
                ck.append((False, "npz 的成員 %s 重複出現應該被拒絕" % second))
            except FnetError as e:
                ck.append(("成員名稱重複：n_in" in str(e), "npz 的成員 %s 重複出現：訊息「%s」" % (second, e)))
            os.remove(pth)
        T.group("npz 往返（save_npz 與稠密 npz，經過 from-npz）", ck)

    # 7. the C tool
    if not fnetc:
        T.skip("與 fnetc 的比對：沒有指定 --fnetc")
    else:
        fnetc = os.path.abspath(fnetc)
        ck = []
        pairs = 0
        for idx, (name, m, _d) in enumerate(models):
            cm = normalize(m)
            path = os.path.join(work, "c%d.fnet" % idx)
            write(m, path)
            rc, so, se = _run([fnetc, "check", path])
            ck.append((rc == 0 and so.strip() == _check_line(cm), "%s：fnetc check：%d %s %s" % (name, rc, so, se)))
            xs = {"邊界": _boundary_inputs(), "融合捨入": _fused_inputs()}.get(name) or _inputs(rng, cm, 9)
            for x in xs:
                x32 = [_rnd32(v) for v in x]
                args = [format_hex(v) for v in x32]
                yr = eval_ref(m, x32)
                for fm in (False, True):
                    rc, so, se = _run([fnetc, "eval", path] + (["--fma"] if fm else []) + args)
                    got = _parse_eval(so)
                    ok = rc == 0 and len(got) == cm["n_out"]
                    yf = eval_f32(m, x32, fma=fm) if (fm or np is not None) else None
                    for o in range(cm["n_out"]):
                        if o not in got:
                            ok = False
                            break
                        dec, hx, rs = got[o]
                        ok = ok and rs == "%.17g" % yr[o]
                        if yf is not None:
                            ok = ok and hx == format_hex(yf[o]) and dec == "%.9g" % yf[o]
                    ck.append((ok, "%s：fnetc eval%s %s：%s%s" % (name, " --fma" if fm else "",
                                                               " ".join(args), so.strip(), se.strip())))
                pairs += 1
            os.remove(path)
        T.group("fnetc check／eval 與 Python 相同（%d 組模型與輸入，各跑分開乘加與融合乘加；float 結果%s、double 參考）"
                % (pairs, "兩種都比" if np is not None else "只比融合乘加（分開乘加需要 numpy）"), ck)
        ck = []
        gens = [("--inputs 16 --outputs 9 --tables 6 --gates 4 --support 5 --gate-nnz 3 --seed 31337"),
                ("--inputs 1 --outputs 1 --tables 0 --gates 0 --support 0"),
                ("--inputs 3 --outputs 2 --tables 2 --gates 0 --support 0"),
                ("--inputs 5 --outputs 3 --tables 3 --gates 3 --support 5 --gate-nnz 5 --seed 7"),
                ("--inputs 2 --outputs 1 --tables 1 --gates 1 --support 1 --gate-nnz 0 --seed 9")]
        for gi, g in enumerate(gens):
            path = os.path.join(work, "g%d.fnet" % gi)
            rc, so, se = _run([fnetc, "gen"] + g.split() + ["-o", path])
            data = b""
            if rc == 0:
                with open(path, "rb") as f:
                    data = f.read()
                os.remove(path)
            ok = rc == 0 and data and dumps(loads(data)).encode("ascii") == data
            ck.append((ok, "fnetc gen %s：%s" % (g, se.strip())))
        for ti, (txt, good, desc) in enumerate(syn):
            path = os.path.join(work, "s%d.fnet" % ti)
            with open(path, "wb") as f:
                f.write(txt.encode("utf-8"))
            rc, so, se = _run([fnetc, "check", path])
            os.remove(path)
            try:
                loads(txt)
                py = True
            except FnetError:
                py = False
            ck.append(((rc == 0) == py and py == good, "語法 %s：fnetc 結束碼 %d、Python %s、應為 %s：%s"
                       % (desc, rc, py, good, se.strip())))
        T.group("fnetc gen 的檔案重新寫出逐位元組相同；%d 段文字的接受與否和 fnetc check 相同" % len(syn), ck)

    out("fnetpy: %d passed, %d failed" % (T.passed, T.failed))
    return 1 if T.failed else 0


# ---------------------------------------------------------------- command line

_USAGE = """用法：
  python3 -B fnetpy.py check <模型.fnet>                 檢查模型並印出摘要（同 fnetc check）
  python3 -B fnetpy.py eval <模型.fnet> [--fma] <x0> ...  印出 binary32 求值（需要 numpy；--fma 不需要）
                                                         與 double 參考（格式同 fnetc eval）
  python3 -B fnetpy.py from-npz <輸入.npz> -o <輸出.fnet>  把 npz（本模組自己的約定）轉成 .fnet（需要 numpy）
  python3 -B fnetpy.py selftest [--fnetc <路徑>] [--work <目錄>]
                                                         自我測試；--fnetc 時和 C 工具逐位元比對
  python3 -B fnetpy.py --help
數字可以寫成十進位或十六進位浮點數（eval 另外接受 nan、inf、-inf）。
結束碼：0 成功、1 失敗、2 用法錯誤。
"""


def _parse_x(s):
    if s == "nan":
        return math.nan
    if s in ("inf", "+inf"):
        return math.inf
    if s == "-inf":
        return -math.inf
    return parse_float(s)


def _read_cli(path, err):
    try:
        return read(path)
    except OSError as e:
        err("%s：無法讀取（%s）" % (path, e.strerror or e))
    except FnetError as e:
        err("%s：%s" % (path, e))
    return None


class _Stop(object):
    """SIGTERM / SIGINT during "selftest": the run ends (SystemExit(143) for
    SIGTERM, KeyboardInterrupt for SIGINT) and the work directory is still
    removed.  Python runs a handler in the main thread at the next bytecode
    boundary, wherever that is, so: the handler is one-shot (it raises at
    most once; later signals are ignored, so they cannot cut the cleanup
    short); while "hold" is set (the directory is being created and its name
    recorded) the signal is only recorded and release() raises it; and the
    cleanup runs twice (see _rmtrees).  Blocking the signals with
    pthread_sigmask would not do: numpy starts threads of its own, the
    kernel can deliver a process-directed signal to one of them, and the
    handler then still runs in the main thread."""

    def __init__(self):
        self.sig = None
        self.hold = False
        self.old = []

    def install(self):
        if threading.current_thread() is not threading.main_thread():
            return
        for s, dfl in ((signal.SIGTERM, signal.SIG_DFL), (signal.SIGINT, signal.default_int_handler)):
            if signal.getsignal(s) is dfl:
                self.old.append((s, signal.signal(s, self._handler)))

    def _handler(self, signum, frame):
        if self.sig is not None:
            return
        self.sig = signum
        if not self.hold:
            self._raise()

    def _raise(self):
        if self.sig == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + self.sig)

    def release(self):
        self.hold = False
        if self.sig is not None:
            self._raise()

    def restore(self):
        for s, h in self.old:
            signal.signal(s, h)
        self.old = []


def _test_kill(point):
    """Test hook (tests/test_formula.c): FNETPY_TEST_KILL lists points
    ("made", "run", "clean", comma separated) where the selftest sends
    itself FNETPY_TEST_SIGNAL ("TERM", the default, or "INT"), so that the
    cleanup is tested at fixed points instead of after a delay."""
    if point in os.environ.get("FNETPY_TEST_KILL", "").split(","):
        name = os.environ.get("FNETPY_TEST_SIGNAL", "TERM")
        os.kill(os.getpid(), signal.SIGINT if name == "INT" else signal.SIGTERM)


def _rmtrees(dirs):
    """One removal pass over dirs.  The selftest makes two passes, the
    second in a finally of the first: a signal can interrupt the first pass
    anywhere (also inside shutil.rmtree, whose ignore_errors does not catch
    SystemExit), and the one-shot handler of _Stop cannot interrupt the
    second one."""
    _test_kill("clean")
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)


def _stdout():
    """sys.stdout, or OSError(EBADF) when the process was started with its
    standard output closed (then Python sets sys.stdout to None)."""
    if sys.stdout is None:
        raise OSError(errno.EBADF, "標準輸出已關閉")
    return sys.stdout


def main(argv=None, quiet=False):
    """The command line; returns the exit status."""
    if argv is None:
        argv = sys.argv[1:]

    def out(s):
        if not quiet:
            _stdout().write(s + "\n")

    def err(s):
        if sys.stderr is not None:
            sys.stderr.write("fnetpy：%s\n" % s)

    def usage(why):
        if why:
            err(why)
        if sys.stderr is not None:   # None when started with stderr closed
            sys.stderr.write(_USAGE)
        return 2

    if not argv:
        return usage(None)
    cmd, args = argv[0], argv[1:]
    if cmd in ("--help", "-h"):
        _stdout().write(_USAGE)
        return 0
    try:
        if cmd == "check":
            if len(args) != 1:
                return usage("check 需要剛好一個模型檔")
            m = _read_cli(args[0], err)
            if m is None:
                return 1
            out(_check_line(m))
            return 0
        if cmd == "eval":
            if not args:
                return usage("eval 需要模型檔與輸入值")
            fm = False
            xs = []
            for a in args[1:]:
                if a == "--fma":
                    fm = True
                    continue
                try:
                    xs.append(_parse_x(a))
                except FnetError:
                    err("輸入值「%s」不是數字" % a)
                    return 2
            m = _read_cli(args[0], err)
            if m is None:
                return 1
            if len(xs) != m["n_in"]:
                err("模型有 %d 個輸入，卻給了 %d 個值" % (m["n_in"], len(xs)))
                return 2
            yr = eval_ref(m, xs)
            yf = None
            if fm or _numpy() is not None:
                yf = eval_f32(m, xs, fma=fm)
            out("# 模式：%s；每行：輸出編號、float 求值器（十進位與十六進位）、double 參考%s"
                % ("融合乘加" if fm else "分開乘加", "" if yf is not None else "（沒有 numpy：只印 double 參考）"))
            for o in range(m["n_out"]):
                if yf is not None:
                    out("y[%d] = %.9g (%s)  ref = %.17g" % (o, yf[o], format_hex(yf[o]), yr[o]))
                else:
                    out("y[%d] = -  ref = %.17g" % (o, yr[o]))
            return 0
        if cmd == "from-npz":
            src = dst = None
            i = 0
            while i < len(args):
                if args[i] == "-o" and i + 1 < len(args):
                    dst = args[i + 1]
                    i += 2
                    continue
                if args[i].startswith("-") or src is not None:
                    return usage("from-npz 的參數不對")
                src = args[i]
                i += 1
            if src is None or dst is None:
                return usage("from-npz 需要輸入檔與 -o <輸出.fnet>")
            try:
                m = load_npz(src)
            except OSError as e:
                err("%s：無法讀取（%s）" % (src, e.strerror or e))
                return 1
            try:
                write(m, dst)
            except OSError as e:
                err("無法寫入 %s（%s）" % (dst, e.strerror or e))
                return 1
            out("已寫出 %s：inputs %d、outputs %d、tables %d、係數 %d 個"
                % (dst, m["n_in"], m["n_out"], len(m["tables"]), count_coefs(m)))
            return 0
        if cmd == "selftest":
            fnetc = work = None
            i = 0
            while i < len(args):
                if args[i] in ("--fnetc", "--work") and i + 1 < len(args):
                    if args[i] == "--fnetc":
                        fnetc = args[i + 1]
                    else:
                        work = args[i + 1]
                    i += 2
                    continue
                return usage("selftest 的參數不對")
            if fnetc is not None and not os.path.isfile(fnetc):
                err("找不到 fnetc：%s" % fnetc)
                return 1
            # SIGTERM ends the process without unwinding by default: _Stop
            # turns it (and SIGINT) into an exception that cannot land
            # between creating the work directory and recording it, nor cut
            # its removal short (SIGKILL cannot be handled)
            stop = _Stop()
            stop.install()
            made = []
            try:
                stop.hold = True
                if work is None:
                    d = tempfile.mkdtemp(prefix="fnetpy_")
                    _test_kill("made")
                    made.append(d)
                elif not os.path.isdir(work):
                    os.makedirs(work)
                    _test_kill("made")
                    made.append(work)
                stop.release()
                return _selftest(fnetc, made[0] if work is None else work, out)
            finally:
                try:
                    _rmtrees(made)
                finally:
                    try:
                        _rmtrees(made)
                    finally:
                        stop.restore()
        return usage("不認得的子命令 %s" % cmd)
    except FnetError as e:
        err(str(e))
        return 1


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8")
    try:
        _rc = main()
        if sys.stdout is not None:
            sys.stdout.flush()
    except BrokenPipeError:
        _rc = 1
    except OSError as _e:
        if sys.stderr is not None:
            sys.stderr.write("fnetpy：寫入標準輸出失敗（%s）\n" % _e)
        _rc = 1
    sys.exit(_rc)
