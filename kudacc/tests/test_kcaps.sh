#!/bin/sh
# test_kcaps.sh - contract checks for the backend capability declaration.
# The declaration is the single source the frontend, codegen and the
# consistency tests consume, so its ABI fields must agree with the sidecar
# constants and its status dimensions must stay internally consistent.
#
# Usage: tests/test_kcaps.sh   (from projects/kudacc, after `make all`)
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
"$here/bin/kudacc" --caps > /tmp/kcaps.$$.json 2>/dev/null
trap 'rm -f /tmp/kcaps.$$.json' EXIT

python3 - "$here" /tmp/kcaps.$$.json <<'PY'
import json, re, subprocess, sys
here, path = sys.argv[1], sys.argv[2]
lines = [l for l in open(path) if l.strip()]
objs = [json.loads(l) for l in lines]
fail = 0
def ck(cond, label):
    global fail
    if cond: print("  ok:   " + label)
    else:    print("  FAIL: " + label); fail += 1

ck(len(objs) == 2, "both targets declare (one JSON object per line)")
by = {o['target']: o for o in objs}
ck(set(by) == {'orin.nano', 'qcom8gen3'}, "target identities present")

hdr = open(here + '/src/kmeta.h').read()
def const(name):
    m = re.search(r'#define\s+' + name + r'\s+(0x[0-9a-fA-F]+|\d+)u?', hdr)
    return int(m.group(1), 0)
max_ssbo, param_base, max_params = const('KMETA_MAX_SSBO'), const('KMETA_PARAM_BASE'), const('KMETA_MAX_PARAMS')

for t, o in by.items():
    ck(o['kcaps_version'] == 1, t + ": declaration version")
    ck(o['layout']['max_ssbo'] == max_ssbo, t + ": max_ssbo matches kmeta ABI")
    ck(o['layout']['param_base'] == param_base, t + ": param_base matches kmeta ABI")
    ck(o['layout']['max_params'] == max_params, t + ": max_params matches kmeta ABI")
    ck(o['layout']['pointer_bytes'] == 8, t + ": pointer width declared")
    # CUDA logical warp32 must never be conflated with the physical wave
    ck(o['resources']['warp_lanes'] == 32, t + ": CUDA logical warp stays 32")
    ck('subgroup_lanes' in o['resources'], t + ": physical subgroup declared separately")
    feats = o['features']
    ck(len(feats) >= 18, t + ": feature ledger covers the vocabulary")
    for name, s in feats.items():
        if s['compiler'] and not s['hw']:
            ck(False, t + ": " + name + " claims compiler without hardware")
        if s['tested'] and not (s['compiler'] and s['runtime']):
            ck(False, t + ": " + name + " claims tested without compiler+runtime")
    ck(all(set(s) == {'hw','compiler','runtime','tested'} for s in feats.values()),
       t + ": every feature carries all four status dimensions")

nv = by['orin.nano']
ck(nv['arch'] == 'sm_87' and nv['container'] == 'cubin', "orin.nano: sm_87 cubin")
ck(nv['resources']['shared_bytes'] == 48 * 1024, "orin.nano: 48KB shared gate declared")
ck(nv['resources']['subgroup_lanes'] == 32, "orin.nano: physical warp 32")
ck(nv.get('hardware_profile') == {'name': 'ga10b', 'version': 1},
   "orin.nano: GA10B hardware profile selected independently of GLSL")
qc = by['qcom8gen3']
ck('hardware_profile' not in qc, "qcom8gen3: no NVIDIA hardware profile leakage")
hp = json.loads(subprocess.check_output([here + '/bin/kudacc', '--target', 'orin.nano',
                                        '--hardware-profile'], text=True))
raw = json.loads(subprocess.check_output([here + '/bin/kudacc-nv', '--hardware-profile'], text=True))
ck(hp == raw, "hardware profile: driver forwards the backend model unchanged")
ck(hp['name'] == 'ga10b' and hp['version'] == 1 and hp['arch'] == 'sm_87',
   "hardware profile: identity matches the selected target")
ck(hp['resources']['static_shared_bytes'] == nv['resources']['shared_bytes'] and
   hp['resources']['warp_lanes'] == nv['resources']['warp_lanes'],
   "hardware profile: resources match capability declarations")
ck(hp['resources']['registers_per_sm'] == 65536 and
   hp['resources']['registers_per_warp_unit'] == 256 and
   hp['resources']['sm_subpartitions'] == 4, "hardware profile: SM8x register allocation")
ck(hp['timing']['lsu_address_slots'] == 8 and hp['timing']['predicate_guard_slots'] == 4 and
   hp['timing']['wide_high_cycles'] == 13, "hardware profile: safety guards retained")
ck(hp['policy']['load_shadow_slots'] == 64 and hp['policy']['shared_load_shadow_slots'] == 64,
   "hardware profile: default scheduling windows retained")
for args in [[], ['--target', 'qcom8gen3'], ['--target', 'strix.halo'],
             ['--target', 'orin.nano', '--caps']]:
    proc = subprocess.run([here + '/bin/kudacc', *args, '--hardware-profile'],
                          capture_output=True, text=True)
    ck(proc.returncode != 0 and not proc.stdout,
       "hardware profile: rejects unsupported or ambiguous selection " + ' '.join(args))
ck(qc['arch'] == 'a690' and qc['container'] == 'q8b', "qcom8gen3: a690 q8b")
# a hardware bit alone must never read as supported
ck(not any(s['compiler'] for n, s in nv['features'].items()
           if n in ('int64', 'fp16', 'wmma')),
   "orin.nano: int64/fp16/WMMA hardware bits do not claim implementation")
# fp64 arithmetic landed and is board bit-exact; double division is not lowered
f64 = nv['features']['fp64']
ck(f64['compiler'] and f64['runtime'] and f64['tested'],
   "orin.nano: fp64 arithmetic declared implemented, run and tested")
# Integer atomics landed: the claim must be backed all the way to a board
# bit-exact result, not just a hardware bit.  Float atomics stay declined.
at = nv['features']['atomics']
ck(at['compiler'] and at['runtime'] and at['tested'],
   "orin.nano: integer atomics declared implemented, run and tested")
ck(qc['features']['atomics']['compiler'] and
   not qc['features']['atomics']['tested'],
   "qcom8gen3: atomics emit but stay untested without a board")
# Inline PTX is a whitelisted subset (three mma.sync forms lowered to IMMA),
# not general PTX; the subset is what the quantized GEMV path runs and is
# board-verified.  WMMA's C++ API stays unimplemented (mma.h is a stub).
ip = nv['features']['inline_ptx']
ck(ip['compiler'] and ip['runtime'] and ip['tested'],
   "orin.nano: whitelisted mma.sync PTX declared implemented, run and tested")
tf = nv['features']['threadfence']
ck(tf['compiler'] and tf['runtime'] and tf['tested'],
   "orin.nano: __threadfence declared tested (fence_probe bit-exact on board)")
ck(qc['features']['threadfence']['compiler'] and
   not qc['features']['threadfence']['tested'],
   "qcom8gen3: __threadfence emits but stays untested without a board")
ck(not nv['features']['wmma']['compiler'],
   "orin.nano: WMMA C++ API still unimplemented (mma.h stub)")
# The declared profile must be the one codegen actually emits, and it must be
# an ES profile: the vendored mesa never defines HAVE_OPENGL, so desktop GLSL
# is structurally unavailable (_mesa_is_desktop_gl_* compile to false).
for t, o in by.items():
    prof = o.get('language', {}).get('glsl_profile', '')
    ck(prof == '320 es', t + ": declares the highest supported ES profile")
print("== kcaps contract: %s ==" % ("FAILED" if fail else "ALL PASSED"))
sys.exit(1 if fail else 0)
PY

# Cross-check the declaration against what codegen emits per target.
work=$(mktemp -d)
trap 'rm -rf "$work" /tmp/kcaps.$$.json' EXIT
cat > "$work/probe.cu" <<'CU'
extern "C" __global__ void probe(const float *a, float *c, int n)
{
    int i = threadIdx.x;
    if (i < n) c[i] = a[i] * 2.0f;
}
CU
for t in orin.nano qcom8gen3; do
    (cd "$work" && "$here/bin/kudacc" --target "$t" -keep -o probe.out \
        "$work/probe.cu" >log 2>&1)
    want=$("$here/bin/kudacc" --caps --target "$t" 2>/dev/null |
        python3 -c 'import sys,json; print(json.loads(sys.stdin.read())["language"]["glsl_profile"])')
    got=$(head -1 "$work/probe.glsl" | sed 's/^#version //')
    if [ "$got" = "$want" ]; then
        echo "  ok:   $t: emitted #version matches the declared profile ($got)"
    else
        echo "  FAIL: $t: emitted '$got' but declared '$want'"
        exit 1
    fi
done
echo "== kcaps/codegen profile agreement: ALL PASSED =="