#!/bin/sh
# Regenerate vktuner_spirv.h from shaders/*.vert|frag + res/image.glsl.
# Requires glslangValidator (brew install glslang) and python3 on the host.
#
# res/image.glsl is the VERBATIM Shadertoy Image tab (SHA-256 pinned below, the
# same digest the OpenGL tuner's tools/shader.py asserts).
#
# The OpenGL tuner does NOT hand that text to the GPU: its tools/shader.py
# optimize() rewrites it first (zoffset cached per grid cell, a looped nmap, a
# dedicated shadowmarch() that reuses the primary cell, back-facing lights
# skipped) and only the CPU interpreter runs the reference.  A head-to-head
# measurement has to run the SAME shader, so the default module here is built
# from that very optimize() -- imported from the OpenGL app, not copied:
#
#   kTunerFs      optimize(res/image.glsl)  == the OpenGL tuner_gpu_fs_glsl body
#   kTunerFsRef   res/image.glsl unmodified == the OpenGL tuner_reference_* body
#
# The OpenGL app patches the raymarch loop-bound literals at runtime
# (apply_march_budget) with defaults steps=32 / shsteps=30; SPIR-V is compiled
# ahead of time, so the same patch is applied here to a generated copy:
#
#   STEPS / SHSTEPS   budget of the DEFAULT module kTunerFs   (default 32 / 30)
#   kTunerFsRef       always the unpatched 100 / 30 reference budget
#
# vktuner honours its argv "stepsN"/"shstepsN" by patching the corresponding
# OpConstant literal in a private copy of the module.  The second python pass
# below locates those constants through the domarch()/shadowmarch() call sites
# and records their ids and compiled values in the header, so the app never has
# to guess an id or a literal.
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
import hashlib, importlib.util, pathlib, sys

steps, shsteps = int(sys.argv[1]), int(sys.argv[2])
SOURCE_SHA256 = '7edb89ad32264834fdb6a955942902d71f9b33d08c9b4b908af8edc5fe4725e4'

src = pathlib.Path('res/image.glsl').read_text()
assert hashlib.sha256(src.encode()).hexdigest() == SOURCE_SHA256, 'Reference source changed'

# the OpenGL tuner's own optimize(), so both apps run one and the same rewrite
tool = pathlib.Path('../../opengl/tuner/tools/shader.py')
assert tool.is_file(), 'OpenGL tuner tools/shader.py not found: %s' % tool
spec = importlib.util.spec_from_file_location('tuner_shader', tool)
tuner_shader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuner_shader)
assert tuner_shader.SOURCE_SHA256 == SOURCE_SHA256, 'OpenGL tuner pins a different source'
opt = tuner_shader.optimize(src)
assert opt != src and 'shadowmarch(' in opt, 'optimize() did not rewrite the source'

def budget(text, pairs):
    for old, new in pairs:
        assert old in text, 'march bound literal not found: ' + old
        text = text.replace(old, new)
    return text

gen = pathlib.Path('.gen')
(gen / 'image_budget.glsl').write_text(budget(opt, (
    ('domarch(ro,rd,100', 'domarch(ro,rd,%d' % steps),
    ('shadowmarch(march.rp,l,30', 'shadowmarch(march.rp,l,%d' % shsteps))))
(gen / 'image_ref.glsl').write_text(src)

frag = pathlib.Path('shaders/vktuner.frag').read_text()
inc = '#include "../res/image.glsl"'
assert frag.count(inc) == 1
(gen / 'vktuner.frag').write_text(frag.replace(inc, '#include "image_budget.glsl"'))
(gen / 'vktuner_ref.frag').write_text(frag.replace(inc, '#include "image_ref.glsl"'))
EOF
glslangValidator -V shaders/vktuner.vert -o .gen/vktuner_vs.spv
glslangValidator -V .gen/vktuner.frag -o .gen/vktuner_fs.spv
glslangValidator -V .gen/vktuner_ref.frag -o .gen/vktuner_fs_ref.spv
python3 shaders/fold_f32.py .gen/image_budget.glsl .gen/vktuner_fs.spv
python3 shaders/fold_f32.py .gen/image_ref.glsl .gen/vktuner_fs_ref.spv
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
# Call sites are identified by the callee's glslang name, and the loop bound is
# always the third argument:
#   reference   domarch(ro,rd,N) once (primary), domarch(march.rp,l,M) twice
#   optimized   domarch(ro,rd,N,true) once, shadowmarch(march.rp,l,M,grid) twice
#
# glslang does not pass the literal straight to the call: it emits a
# Function-storage OpVariable per site and an OpStore of the shared OpConstant
# into it, so resolve arg2 -> OpVariable -> OpStore object -> OpConstant.
#
# SPIR-V shares one OpConstant per (type, value), so a budget constant is only
# safe to patch when nothing but those stores uses it; that is asserted too.
OP_NAME, OP_CONSTANT, OP_VARIABLE = 5, 43, 59
OP_STORE, OP_COPY_OBJECT = 62, 83
OP_FUNCTION_CALL = 57

def march_budget_ids(w, expect_steps, expect_shsteps):
    names, consts, variables, stores, copies, calls = {}, {}, set(), {}, {}, []
    uses = {}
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
            uses[w[i + 2]] = uses.get(w[i + 2], 0) + 1
        elif op == OP_COPY_OBJECT:
            copies[w[i + 2]] = w[i + 3]
        elif op == OP_FUNCTION_CALL:
            calls.append((w[i + 3], list(w[i + 4:i + cnt])))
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

    def sites(callee):
        return [a[2] for f, a in calls
                if names.get(f, '').startswith(callee + '(') and len(a) >= 3]

    primary, shadow = sites('domarch'), sites('shadowmarch')
    if not shadow:                      # reference form: all three are domarch()
        primary, shadow = primary[:1], primary[1:]
    assert len(primary) == 1 and len(shadow) == 2, \
        'expected 1 primary + 2 shadow march sites, got %d + %d' % (len(primary), len(shadow))
    ids = [resolve(s) for s in primary + shadow]
    vals = [consts[x] for x in ids]
    assert vals[0] == expect_steps, 'primary budget %r != %d' % (vals[0], expect_steps)
    assert ids[1] == ids[2] and vals[1] == expect_shsteps, \
        'shadow budget %r != %d' % (vals[1:], expect_shsteps)
    assert ids[0] != ids[1], 'primary and shadow budgets share one OpConstant'

    # every operand occurrence of the two ids must be one of the stores above
    total = {ids[0]: 0, ids[1]: 0}
    i = 5
    while i < len(w):
        op, cnt = w[i] & 0xffff, w[i] >> 16
        first = 3 if op == OP_CONSTANT else 1
        for x in w[i + first:i + cnt]:
            if x in total:
                total[x] += 1
        i += cnt
    assert total[ids[0]] == uses.get(ids[0], 0) == 1, \
        'primary budget constant %d is shared with other code' % ids[0]
    assert total[ids[1]] == uses.get(ids[1], 0) == 2, \
        'shadow budget constant %d is shared with other code' % ids[1]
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
 *   FS: the Shadertoy cs2GWD Image tab (res/image.glsl) wrapped by
 *       shaders/vktuner.frag: std140 Params UBO (binding 0) supplies
 *       iResolution/iTime, iChannel0 is binding 1, and main() flips gl_FragCoord
 *       to Shadertoy's bottom-left origin before calling mainImage().
 *
 *   kTunerFs     the OpenGL tuner's tools/shader.py optimize() applied to
 *                res/image.glsl -- the body of its tuner_gpu_fs_glsl -- at
 *                raymarch budget steps=%d / shsteps=%d (its
 *                apply_march_budget defaults)
 *   kTunerFsRef  res/image.glsl VERBATIM, reference budget steps=100 / shsteps=30
 *
 * The four VKTUNER_BUDGET_* defines carry the OpConstant ids and compiled
 * values of the two raymarch loop bounds, resolved by gen_spirv.sh through the
 * domarch()/shadowmarch() call sites.  vktuner.cpp patches those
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
