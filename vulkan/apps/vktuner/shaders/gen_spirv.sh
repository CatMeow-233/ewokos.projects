#!/bin/sh
# Regenerate vktuner_spirv.h from shaders/*.vert|frag + res/image.glsl.
# Requires glslangValidator (brew install glslang) and python3 on the host.
#
# res/image.glsl is the VERBATIM Shadertoy Image tab (SHA-256 pinned below, the
# same digest the OpenGL tuner's tools/shader.py asserts).  The OpenGL app
# patches the raymarch loop-bound literals at runtime (apply_march_budget) with
# defaults steps=32 / shsteps=30; SPIR-V is compiled ahead of time, so the same
# patch is applied here to a generated copy of the body:
#
#   STEPS / SHSTEPS   budget of the DEFAULT module kTunerFs   (default 32 / 30)
#   kTunerFsRef       always the unpatched 100 / 30 reference budget
#
# The OpenGL app rewrites the two loop-bound literals at runtime
# (apply_march_budget), so vktuner honours its argv "stepsN"/"shstepsN" by
# patching the corresponding OpConstant literal in a private copy of the module.
# The second python pass below locates those constants through the three
# March-returning OpFunctionCall sites and records their ids and compiled values
# in the header, so the app never has to guess an id or a literal.
#
# shaders/fold_f32.py then rewrites glslang's double-folded float constants to
# the GLSL-ES-conformant float32 folds, because the OpenGL tuner's CPU route
# (the GLES interpreter) evaluates `.44*1.5` at run time in float32 and would
# otherwise disagree with the SPIR-V by one ulp.
#
# Usage: ./shaders/gen_spirv.sh            (defaults, matches opengl tuner)
#        STEPS=64 SHSTEPS=20 ./shaders/gen_spirv.sh
set -e
cd "$(dirname "$0")/.."
STEPS="${STEPS:-32}"
SHSTEPS="${SHSTEPS:-30}"
mkdir -p .gen
python3 - "$STEPS" "$SHSTEPS" <<'EOF'
import hashlib, pathlib, sys

steps, shsteps = int(sys.argv[1]), int(sys.argv[2])
SOURCE_SHA256 = '7edb89ad32264834fdb6a955942902d71f9b33d08c9b4b908af8edc5fe4725e4'

src = pathlib.Path('res/image.glsl').read_text()
assert hashlib.sha256(src.encode()).hexdigest() == SOURCE_SHA256, 'Reference source changed'

def budget(text, steps, shsteps):
    for old, new in (('domarch(ro,rd,100', 'domarch(ro,rd,%d' % steps),
                     ('domarch(march.rp,l,30', 'domarch(march.rp,l,%d' % shsteps)):
        assert old in text, 'march bound literal not found: ' + old
        text = text.replace(old, new)
    return text

gen = pathlib.Path('.gen')
(gen / 'image_budget.glsl').write_text(budget(src, steps, shsteps))
(gen / 'image_ref.glsl').write_text(budget(src, 100, 30))

frag = pathlib.Path('shaders/vktuner.frag').read_text()
inc = '#include "../res/image.glsl"'
assert frag.count(inc) == 1
(gen / 'vktuner.frag').write_text(frag.replace(inc, '#include "image_budget.glsl"'))
(gen / 'vktuner_ref.frag').write_text(frag.replace(inc, '#include "image_ref.glsl"'))
EOF
glslangValidator -V shaders/vktuner.vert -o .gen/vktuner_vs.spv
glslangValidator -V .gen/vktuner.frag -o .gen/vktuner_fs.spv
glslangValidator -V .gen/vktuner_ref.frag -o .gen/vktuner_fs_ref.spv
python3 shaders/fold_f32.py res/image.glsl .gen/vktuner_fs.spv
python3 shaders/fold_f32.py res/image.glsl .gen/vktuner_fs_ref.spv
python3 - "$STEPS" "$SHSTEPS" <<'EOF'
import struct, sys

steps, shsteps = int(sys.argv[1]), int(sys.argv[2])

def words(path):
    data = open(path, 'rb').read()
    assert len(data) % 4 == 0
    return list(struct.unpack('<%dI' % (len(data) // 4), data))

vs = words('.gen/vktuner_vs.spv')
fs = words('.gen/vktuner_fs.spv')
fs_ref = words('.gen/vktuner_fs_ref.spv')

# ---- locate the raymarch budget constants ----------------------------------
# domarch() is the only function returning the March struct, and res/image.glsl
# calls it exactly three times: once as the primary march (domarch(ro,rd,N)) and
# twice as a shadow march (domarch(march.rp,l,M)).  The first call site is the
# primary budget, the other two the shadow budget.
#
# glslang does not pass the literal straight to the call: it emits a
# Function-storage OpVariable per site and an OpStore of the shared OpConstant
# into it, so resolve arg2 -> OpVariable -> OpStore object -> OpConstant.
OP_NAME, OP_CONSTANT, OP_VARIABLE = 5, 43, 59
OP_STORE, OP_COPY_OBJECT = 62, 83
OP_FUNCTION_CALL = 57

def march_budget_ids(w, expect_steps, expect_shsteps):
    names, consts, variables, stores, copies, calls = {}, {}, set(), {}, {}, []
    i = 5
    while i < len(w):
        op, cnt = w[i] & 0xffff, w[i] >> 16
        if op == OP_NAME:
            raw = b''.join(struct.pack('<I', x) for x in w[i + 2:i + cnt])
            names[w[i + 1]] = raw.split(b'\0')[0].decode('utf-8', 'replace')
        elif op == OP_CONSTANT:
            consts[w[i + 2]] = w[i + 3]
        elif op == OP_VARIABLE:
            variables.add(w[i + 2])
        elif op == OP_STORE:
            stores.setdefault(w[i + 1], []).append(w[i + 2])
        elif op == OP_COPY_OBJECT:
            copies[w[i + 2]] = w[i + 3]
        elif op == OP_FUNCTION_CALL:
            calls.append((w[i + 1], list(w[i + 4:i + cnt])))
        i += cnt

    def resolve(x):
        for _ in range(8):
            if x in consts:
                return x
            if x in copies:
                x = copies[x]
            elif x in variables:
                got = stores.get(x, [])
                assert len(got) == 1, \
                    'variable %d has %d stores, expected 1' % (x, len(got))
                x = got[0]
            else:
                break
        raise AssertionError('march bound %d does not resolve to an OpConstant' % x)

    t_march = [k for k, v in names.items() if v == 'March']
    assert len(t_march) == 1, 'expected exactly one March struct type'
    sites = [a[2] for rt, a in calls if rt == t_march[0] and len(a) >= 3]
    assert len(sites) == 3, 'expected 3 domarch() call sites, got %d' % len(sites)
    ids = [resolve(s) for s in sites]
    vals = [consts[x] for x in ids]
    assert vals[0] == expect_steps, 'primary budget %r != %d' % (vals[0], expect_steps)
    assert vals[1] == vals[2] == expect_shsteps, \
        'shadow budget %r != %d' % (vals[1:], expect_shsteps)
    return ids[0], vals[0], ids[1], vals[1]

steps_id, steps_val, shsteps_id, shsteps_val = march_budget_ids(fs, steps, shsteps)
rsteps_id, rsteps_val, rshsteps_id, rshsteps_val = march_budget_ids(fs_ref, 100, 30)
assert steps_val == steps and shsteps_val == shsteps

def emit(name, w):
    lines = ['static const uint32_t %s[%d] = {' % (name, len(w))]
    for i in range(0, len(w), 6):
        lines.append('    ' + ', '.join('0x%08x' % x for x in w[i:i+6]) + ',')
    lines.append('};')
    return '\n'.join(lines)

hdr = '''/*
 * vktuner_spirv.h -- embedded SPIR-V for the vktuner graphics pipeline.
 * GENERATED by shaders/gen_spirv.sh (glslangValidator); do not edit by hand.
 *
 *   VS: layout(location=0) in vec2 aPos;
 *       void main(){ gl_Position=vec4(aPos,0,1); }   // fullscreen cell grid
 *   FS: the VERBATIM Shadertoy cs2GWD Image tab (res/image.glsl) wrapped by
 *       shaders/vktuner.frag: std140 Params UBO (binding 0) supplies
 *       iResolution/iTime, iChannel0 is binding 1, and main() flips gl_FragCoord
 *       to Shadertoy's bottom-left origin before calling mainImage().
 *
 *   kTunerFs     raymarch budget steps=%d / shsteps=%d  (the OpenGL tuner's
 *                apply_march_budget defaults)
 *   kTunerFsRef  unpatched reference budget steps=100 / shsteps=30
 *
 * The four VKTUNER_BUDGET_* defines carry the OpConstant ids and compiled
 * values of the two raymarch loop bounds, resolved by gen_spirv.sh through the
 * three March-returning domarch() call sites.  vktuner.cpp patches those
 * literals in a private copy of the module to honour argv "stepsN"/"shstepsN",
 * and refuses to run if a literal no longer matches the recorded value.
 */
#ifndef VKTUNER_SPIRV_H
#define VKTUNER_SPIRV_H

#include <stdint.h>

#define VKTUNER_BUDGET_STEPS_ID     %du
#define VKTUNER_BUDGET_STEPS_VAL    %d
#define VKTUNER_BUDGET_SHSTEPS_ID   %du
#define VKTUNER_BUDGET_SHSTEPS_VAL  %d

#define VKTUNER_REF_STEPS_ID        %du
#define VKTUNER_REF_STEPS_VAL       %d
#define VKTUNER_REF_SHSTEPS_ID      %du
#define VKTUNER_REF_SHSTEPS_VAL     %d

''' % (steps, shsteps,
       steps_id, steps_val, shsteps_id, shsteps_val,
       rsteps_id, rsteps_val, rshsteps_id, rshsteps_val)
hdr += emit('kTunerVs', vs) + '\n\n' + emit('kTunerFs', fs) + '\n\n' + emit('kTunerFsRef', fs_ref) + '\n\n#endif\n'
open('vktuner_spirv.h', 'w').write(hdr)
print('vktuner_spirv.h: VS %d words, FS %d words, FSRef %d words' % (len(vs), len(fs), len(fs_ref)))
print('  budget constants: steps id=%d val=%d, shsteps id=%d val=%d'
      % (steps_id, steps_val, shsteps_id, shsteps_val))
print('  ref    constants: steps id=%d val=%d, shsteps id=%d val=%d'
      % (rsteps_id, rsteps_val, rshsteps_id, rshsteps_val))
EOF
