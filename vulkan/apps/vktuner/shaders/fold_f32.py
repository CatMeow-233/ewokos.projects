#!/usr/bin/env python3
"""Rewrite glslang's double-folded float constants to their GLSL-ES float32 folds.

GLSL ES 3.00 section 4.7.3 ("Constant Expressions") requires that a constant
expression be evaluated at the *operand precision*: every intermediate result is
rounded to the type of the expression.  For a `float` expression that means
float32 after every operation.

glslang does not do that.  Its constant folder (glslang/Constant.cpp) keeps
float constants in C `double` and applies the whole expression in double,
rounding once at the end.  For most literals both models agree, but not for all:
`.44*1.5` is an exact tie in float32 (round-half-to-even -> 0x3F28F5C2) while
the double product rounds up to 0x3F28F5C3.

The OpenGL tuner's CPU route (the GLES tree-walking interpreter) evaluates
everything at run time in float32, so it gets the conformant value.  To make the
two renderers bit-identical the SPIR-V module has to carry the conformant value
too, which is what this pass does: it re-evaluates every maximal literal-only
constant expression of the source in BOTH models, collects the pairs that differ,
and rewrites the module's float OpConstants whose bits equal the double-folded
value.

Note the pass deliberately only looks at *arithmetic* on literals.  The one
folded libm call in res/image.glsl is `const float PI = acos(-1.);`, and
openlibm's acosf(-1.0f) == (float)acos(-1.0) == 0x40490FDB, so PI needs no
remap; every other libm call in the shader is a run-time call that both
interpreters route to the same libm on the target.

Usage: fold_f32.py SRC.glsl IN.spv [OUT.spv]      (OUT omitted -> rewrite IN.spv)
       fold_f32.py --dry SRC.glsl IN.spv          (report only)
"""
import math
import re
import struct
import sys

SPIRV_MAGIC = 0x07230203
OP_TYPE_FLOAT = 22
OP_CONSTANT = 43


def f32(x):
    """Round a Python float to the nearest float32 (ties to even)."""
    return struct.unpack('<f', struct.pack('<f', x))[0]


def bits(x):
    return struct.unpack('<I', struct.pack('<f', f32(x)))[0]


def unbits(w):
    return struct.unpack('<f', struct.pack('<I', w))[0]


# ---- source scan -----------------------------------------------------------

TOKEN = re.compile(r'''
      (?P<float>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)
    | (?P<int>\d+)
    | (?P<ident>[A-Za-z_][A-Za-z_0-9]*)
    | (?P<op>[-+*/(),;=\[\]{}?:<>!&|^%~])
''', re.X)

def strip_comments(text):
    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
    return re.sub(r'//[^\n]*', ' ', text)


# Tokens that can END an operand.  A `+`/`-` directly after one of these is a
# BINARY operator, so the operand that follows starts a `term`, not an `expr`;
# a `*`/`/` after one means the following operand is only a `factor`.  Getting
# this wrong is what makes a naive scanner invent spans like `+.44/2.-.44*1.5`
# out of `lofi(pt.x,.44)+.44/2.,-.44*1.5`.
OPERAND_END_OPS = (')', ']')


def is_operand_end(t):
    if t is None:
        return False
    kind, val = t
    if kind in ('float', 'int', 'ident'):
        return True
    return kind == 'op' and val in OPERAND_END_OPS


def entry_levels(toks, i):
    """Which parse entry points are grammatically available at token i."""
    prev = toks[i - 1] if i > 0 else None
    if prev is None:
        return ('expr', 'term', 'factor')
    kind, val = prev
    if kind == 'op' and val in ('*', '/'):
        return ('factor',)
    if kind == 'op' and val in ('+', '-'):
        if is_operand_end(toks[i - 2] if i > 1 else None):
            return ('term', 'factor')      # prev is a binary +/-
        return ('expr', 'term', 'factor')  # prev is a unary +/- or a delimiter
    if is_operand_end(prev):
        return ()                          # two operands in a row: not a start
    return ('expr', 'term', 'factor')


def tokenize(text):
    toks, pos = [], 0
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            pos += 1
            continue
        # the float alternative also matches a bare `\d+`; demote those
        kind = m.lastgroup
        if kind == 'float' and '.' not in m.group() and 'e' not in m.group().lower():
            kind = 'int'
        toks.append((kind, m.group()))
        pos = m.end()
    return toks


class Fail(Exception):
    pass


class Parser(object):
    """Precedence-climbing over the arithmetic subset.

    A continuation that cannot be parsed as a constant is NOT an error: the
    constant sub-expression simply ends there, because the next operand is a
    run-time value.  So `term()`/`expr()` restore their position and return the
    partial value, and only an operand that cannot start at all raises Fail.
    """

    def __init__(self, toks, i, env, rnd, level):
        self.t, self.i, self.env, self.rnd = toks, i, env, rnd
        self.level = level
        self.flo = False          # did a float operand take part?

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def parse(self):
        if self.level == 'expr':
            return self.expr()
        if self.level == 'term':
            return self.term()
        return self.factor()

    def expr(self):
        v = self.term()
        while True:
            t = self.peek()
            if not (t and t[0] == 'op' and t[1] in '+-'):
                return v
            save = (self.i, self.flo)
            self.i += 1
            try:
                r = self.term()
            except Fail:
                self.i, self.flo = save
                return v
            v = self.rnd(v + r if t[1] == '+' else v - r)

    def term(self):
        v = self.factor()
        while True:
            t = self.peek()
            if not (t and t[0] == 'op' and t[1] in '*/'):
                return v
            save = (self.i, self.flo)
            self.i += 1
            try:
                r = self.factor()
                v = self.rnd(v * r if t[1] == '*' else v / r)
            except (Fail, ZeroDivisionError):
                self.i, self.flo = save
                return v

    def factor(self):
        t = self.peek()
        if t and t[0] == 'op' and t[1] in '+-':
            self.i += 1
            v = self.factor()
            return self.rnd(v if t[1] == '+' else -v)
        return self.primary()

    def primary(self):
        t = self.peek()
        if t is None:
            raise Fail('eof')
        if t[0] == 'float':
            self.i += 1
            self.flo = True
            return self.rnd(float(t[1]))
        if t[0] == 'int':
            self.i += 1
            return self.rnd(float(int(t[1])))
        if t[0] == 'ident' and t[1] in self.env:
            self.i += 1
            self.flo = True
            return self.env[t[1]]
        if t[0] == 'op' and t[1] == '(':
            save = (self.i, self.flo)
            self.i += 1
            try:
                v = self.expr()
                t2 = self.peek()
                if not (t2 and t2[0] == 'op' and t2[1] == ')'):
                    raise Fail('unbalanced')
            except Fail:
                self.i, self.flo = save
                raise
            self.i += 1
            return v
        raise Fail('not a constant expression')


def scan(text):
    """Yield (source text, double value, float32 value) for every constant
    sub-expression of the source that glslang would fold as one unit and that
    involves at least one float operand."""
    toks = tokenize(strip_comments(text))
    pi_d = math.acos(-1.0)
    env_d = {'PI': pi_d, 'TAU': pi_d * 2.0}
    env_f = {'PI': f32(pi_d), 'TAU': f32(f32(pi_d) * 2.0)}

    i = 0
    while i < len(toks):
        found = None
        for level in entry_levels(toks, i):
            try:
                pd = Parser(toks, i, env_d, lambda x: x, level)
                vd = pd.parse()
            except Fail:
                continue
            if not pd.flo:
                continue
            pf = Parser(toks, i, env_f, f32, level)
            vf = pf.parse()
            assert pf.i == pd.i, 'the two models disagreed on the parse extent'
            found = (pd.i, vd, vf)
            break
        if found is None:
            i += 1
            continue
        end, vd, vf = found
        yield ' '.join(t[1] for t in toks[i:end]), vd, vf
        i = end


def remap_table(text):
    """bits(double fold) -> bits(float32 fold), for the pairs that differ."""
    table, notes = {}, []
    for src, vd, vf in scan(text):
        b_d, b_f = bits(vd), bits(vf)
        if b_d == b_f:
            continue
        notes.append((src, b_d, b_f))
        prev = table.get(b_d)
        assert prev in (None, b_f), \
            'ambiguous remap for %s: %08x -> %08x and %08x' % (src, b_d, prev, b_f)
        table[b_d] = b_f
    return table, notes


# ---- SPIR-V rewrite --------------------------------------------------------

def rewrite(words, table):
    """Rewrite float OpConstant literals in place; returns the hit count."""
    floats, i = set(), 5
    while i < len(words):
        op, cnt = words[i] & 0xffff, words[i] >> 16
        if op == OP_TYPE_FLOAT and words[i + 2] == 32:
            floats.add(words[i + 1])
        i += cnt
    assert floats, 'no 32-bit OpTypeFloat in the module'

    present = set()
    i = 5
    while i < len(words):
        op, cnt = words[i] & 0xffff, words[i] >> 16
        if op == OP_CONSTANT and words[i + 1] in floats:
            present.add(words[i + 3])
        i += cnt

    hits = 0
    i = 5
    while i < len(words):
        op, cnt = words[i] & 0xffff, words[i] >> 16
        if op == OP_CONSTANT and words[i + 1] in floats and words[i + 3] in table:
            words[i + 3] = table[words[i + 3]]
            hits += 1
        i += cnt
    return hits, present


def main():
    args = [a for a in sys.argv[1:] if a != '--dry']
    dry = '--dry' in sys.argv[1:]
    if len(args) not in (2, 3):
        sys.exit(__doc__)
    src, spv_in = args[0], args[1]
    spv_out = args[2] if len(args) == 3 else spv_in

    text = open(src).read()
    table, notes = remap_table(text)

    data = open(spv_in, 'rb').read()
    assert len(data) % 4 == 0, 'not a whole number of SPIR-V words'
    words = list(struct.unpack('<%dI' % (len(data) // 4), data))
    assert words[0] == SPIRV_MAGIC, 'bad SPIR-V magic'

    hits, present = rewrite(words, table)

    for src_expr, b_d, b_f in notes:
        mark = 'rewritten' if b_d in present else 'ABSENT from module'
        print('  %-24s double %08x (%.9g) -> float32 %08x (%.9g)  [%s]'
              % (src_expr, b_d, unbits(b_d), b_f, unbits(b_f), mark))
    print('fold_f32: %d candidate expression(s), %d OpConstant(s) rewritten in %s'
          % (len(notes), hits, spv_in))

    if not dry:
        open(spv_out, 'wb').write(struct.pack('<%dI' % len(words), *words))
    return 0


if __name__ == '__main__':
    sys.exit(main())
