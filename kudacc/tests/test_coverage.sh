#!/bin/sh
# test_coverage.sh - positive and negative cases for the fail-closed coverage
# gate.  A gate that only ever passes proves nothing, so each negative case
# tamper with the ledger in one specific way and requires a non-zero exit and
# no container.
#
# Usage: tests/test_coverage.sh   (from projects/kudacc, after `make all`)
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
kudacc="$here/bin/kudacc"
src="$here/../kuda/scripts/ops_all.cu"
ledger="$here/../kuda/scripts/ops_all.kernels"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

pass=0; fail=0
ok()   { echo "  ok:   $1"; pass=$((pass+1)); }
bad()  { echo "  FAIL: $1"; fail=$((fail+1)); }

# run <expect-ledger> <want-success> <label> [needle]
run() {
    el=$1; want=$2; label=$3; needle=${4:-}
    out="$work/out.kfatbin"
    rm -f "$out"
    if "$kudacc" --target gpu --expect "$el" -o "$out" "$src" \
        >"$work/log" 2>&1; then
        got=0
    else
        got=1
    fi
    if [ "$got" != "$want" ]; then
        bad "$label (exit $got, wanted $want)"; tail -3 "$work/log"; return
    fi
    if [ "$want" = 0 ] && [ ! -f "$out" ]; then
        bad "$label (no container expected)"; return
    fi
    if [ "$want" = 1 ] && [ -f "$out" ]; then
        bad "$label (container published despite failure)"; return
    fi
    if [ -n "$needle" ] && ! grep -q "$needle" "$work/log"; then
        bad "$label (diagnostic missing '$needle')"; tail -3 "$work/log"; return
    fi
    ok "$label"
}

echo "== coverage gate: positive =="
run "$ledger" 0 "registered ledger compiles both targets" "coverage orin.nano"

echo "== coverage gate: negative =="
# tamper <kernel> <nv-status> <qc-status> <out> -- rewrite one ledger entry by
# name and fail loudly if the kernel is absent, so a test can never silently
# become a no-op when the ledger changes.
tamper() {
    python3 - "$ledger" "$1" "$2" "$3" "$4" <<'PY'
import sys
led, k, nv, qc, out = sys.argv[1:6]
lines = open(led).read().split('\n')
hit = 0
for i, l in enumerate(lines):
    f = l.split()
    if len(f) == 3 and f[0] == k:
        lines[i] = f'{k:32} {nv:26} {qc}'; hit += 1
if hit != 1:
    sys.exit(f"tamper: expected exactly one entry for {k}, found {hit}")
open(out, 'w').write('\n'.join(lines))
PY
}

# a registered decline promoted to emit must fail: the kernel is not emitted
tamper q4k_gemv3r_rope_an emit emit "$work/promote.kernels"
run "$work/promote.kernels" 1 "decline promoted to emit fails" "q4k_gemv3r_rope_an"

# an emitted kernel demoted to a decline must fail: ledger is stale
tamper vec_add decline:warp_sync emit "$work/demote.kernels"
run "$work/demote.kernels" 1 "emitted kernel marked decline fails" "ledger stale"

# a wrong decline reason must fail
tamper q4q6k_gemv3r decline:ssbo_abi decline:ssbo_abi "$work/reason.kernels"
run "$work/reason.kernels" 1 "wrong decline feature fails" "ledger says"

# a diverge entry still requires the kernel to be emitted
tamper q4k_gemv3r_rope_an diverge:fp64 diverge:fp64 "$work/diverge.kernels"
run "$work/diverge.kernels" 1 "diverge on a non-emitted kernel fails" "declined by codegen"

tamper q4k_gemv3x2 decline:preprocess decline:preprocess "$work/both-gated.kernels"
run "$work/both-gated.kernels" 1 "kernel gated out on both targets fails" "gated out of both"
tamper vec_add emit decline:preprocess "$work/false-gate.kernels"
run "$work/false-gate.kernels" 1 "present QC kernel marked gated fails" "registered decline:preprocess"
tamper q4k_gemv3x2 emit emit "$work/qc-only.kernels"
run "$work/qc-only.kernels" 1 "QC-only kernel required on NV fails" "macro-gated out"

# an unregistered kernel must fail
grep -v '^softmax ' "$ledger" > "$work/unreg.kernels"
run "$work/unreg.kernels" 1 "unregistered kernel fails" "not registered"

# a ledger entry for a kernel that does not exist must fail
cp "$ledger" "$work/ghost.kernels"
echo "no_such_kernel                   emit                       emit" \
    >> "$work/ghost.kernels"
run "$work/ghost.kernels" 1 "ghost ledger entry fails" "not a __global__"

# no ledger at all: strict default must fail on this TU (13 kernels are lost
# before the backend and one more in the NV backend)
if "$kudacc" --target gpu -o "$work/strict.kfatbin" "$src" \
    >"$work/strictlog" 2>&1; then
    bad "strict default without ledger should fail"
else
    if grep -qE "declined by codegen|lost in the frontend|lost before the backend" "$work/strictlog" &&
       [ ! -f "$work/strict.kfatbin" ]; then
        ok "strict default fails closed and names the lost kernel"
    else
        bad "strict default failed for the wrong reason"; tail -3 "$work/strictlog"
    fi
fi

echo "== declared width narrowing =="
# A kernel using size_t must still compile (the narrowing is value-safe for the
# in-subset ops) but the driver must declare it: silent 64->32 is not allowed.
cat > "$work/narrow.cu" <<'CU'
extern "C" __global__ void rows(const float *x, float *y, int cols, int row)
{
    const float *xr = x + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    int i = threadIdx.x;
    yr[i] = xr[i] * 2.0f;
}
CU
if "$kudacc" --target gpu -o "$work/narrow.kfatbin" "$work/narrow.cu" \
    >"$work/nlog" 2>&1 && grep -q "narrowed int64" "$work/nlog"; then
    ok "size_t kernel compiles and declares the narrowing"
else
    bad "size_t kernel must compile and declare narrowing"; tail -3 "$work/nlog"
fi
# double narrowing must be declared too
cat > "$work/fp64.cu" <<'CU'
extern "C" __global__ void acc(const float *x, float *y, int n)
{
    double s = 0.0;
    int i = threadIdx.x;
    for (int j = 0; j < n; j++) s += (double)x[j];
    y[i] = (float)s;
}
CU
# orin.nano has native fp64 (DADD/DMUL/DFMA) and carries double end to end;
# the Adreno path has none, so it must still declare the narrowing.
if "$kudacc" --target orin.nano -o "$work/fp64nv.kfatbin" "$work/fp64.cu" \
    >"$work/flognv" 2>&1 && ! grep -q "narrowed.*fp64" "$work/flognv"; then
    ok "orin.nano carries double end to end by default"
else
    bad "orin.nano must carry double by default"; tail -3 "$work/flognv"
fi
# KUDACC_FP64=0 is the documented opt-out back to the declared narrowing
if KUDACC_FP64=0 "$kudacc" --target orin.nano -o "$work/fp64def.kfatbin" "$work/fp64.cu" \
    >"$work/flogdef" 2>&1 && grep -q "narrowed.*fp64" "$work/flogdef"; then
    ok "KUDACC_FP64=0 restores the declared fp64 narrowing"
else
    bad "KUDACC_FP64=0 must narrow fp64"; tail -3 "$work/flogdef"
fi
if "$kudacc" --target qcom8gen3 -o "$work/fp64qc.kfatbin" "$work/fp64.cu" \
    >"$work/flogqc" 2>&1 && grep -q "narrowed.*fp64" "$work/flogqc"; then
    ok "qcom8gen3 still declares the fp64 narrowing"
else
    bad "qcom8gen3 must compile and declare narrowing"; tail -3 "$work/flogqc"
fi
# double division is lowered too (RCP64 + cubic/linear DFMA refinement)
cat > "$work/fp64div.cu" <<'CU'
extern "C" __global__ void accdiv(const float *x, float *y, int n)
{
    double s = 0.0;
    int i = threadIdx.x;
    for (int j = 0; j < n; j++) s += (double)x[j];
    y[i] = (float)(s / (double)n);
}
CU
if "$kudacc" --target orin.nano -o "$work/fp64d.kfatbin" "$work/fp64div.cu" \
    >"$work/flogd" 2>&1 && ! grep -q "narrowed.*fp64" "$work/flogd"; then
    ok "double division is carried, not narrowed"
else
    bad "double division must be carried"; tail -3 "$work/flogd"
fi
# a kernel with no 64-bit types must not claim any narrowing
cat > "$work/clean.cu" <<'CU'
extern "C" __global__ void plain(const float *x, float *y, int n)
{
    int i = threadIdx.x;
    if (i < n) y[i] = x[i] + 1.0f;
}
CU
if "$kudacc" --target gpu -o "$work/clean.kfatbin" "$work/clean.cu" \
    >"$work/clog" 2>&1 && ! grep -q "narrowed" "$work/clog"; then
    ok "no spurious narrowing declared for 32-bit-only kernel"
else
    bad "32-bit-only kernel must not declare narrowing"; tail -3 "$work/clog"
fi

echo "== per-target ownership =="
# Each requested target must get its own sidecar and report; a single-target
# build must not produce the other target's files.
mkdir -p "$work/own"
(cd "$work/own" && "$kudacc" --target gpu -keep --expect "$ledger" \
    -o ops.kfatbin "$src" >log 2>&1)
if [ -f "$work/own/ops_all.nv.kmeta" ] && [ -f "$work/own/ops_all.qc.kmeta" ] &&
   [ -f "$work/own/ops_all.nvreport" ] && [ -f "$work/own/ops_all.qcreport" ]; then
    ok "both targets get their own sidecar and report"
else
    bad "per-target sidecar/report missing"; ls "$work/own"
fi
mkdir -p "$work/own1"
(cd "$work/own1" && "$kudacc" --target orin.nano -keep --expect "$ledger" \
    -o ops.kfatbin "$src" >log 2>&1)
if [ -f "$work/own1/ops_all.nv.kmeta" ] && [ ! -f "$work/own1/ops_all.qc.kmeta" ]; then
    ok "single-target build produces only its own sidecar"
else
    bad "single-target build leaked the other target's sidecar"; ls "$work/own1"
fi

echo "== warp shuffle mask/width semantics =="
# shfl <label> <want-success> <body> [needle]
shfl() {
    label=$1; want=$2; body=$3; needle=${4:-}
    cat > "$work/s.cu" <<CU
extern "C" __global__ void k(const float *a, float *c, int n)
{
    int i = threadIdx.x;
    float v = a[i];
    $body
    c[i] = v;
}
CU
    if "$kudacc" --target orin.nano -o "$work/s.cubin" "$work/s.cu" \
        >"$work/slog" 2>&1; then got=0; else got=1; fi
    if [ "$got" != "$want" ]; then
        bad "$label (exit $got, wanted $want)"; tail -2 "$work/slog"; return
    fi
    if [ -n "$needle" ] && ! grep -q "$needle" "$work/slog"; then
        bad "$label (missing '$needle')"; tail -2 "$work/slog"; return
    fi
    ok "$label"
}
shfl "full mask, default width accepted" 0 'v += __shfl_down_sync(0xffffffffu, v, 1);'
shfl "partial mask XOR staying inside mask accepted" 0 \
    'v += __shfl_xor_sync(0x11111111u, v, 4);'
shfl "explicit width 32 accepted" 0 'v += __shfl_down_sync(0xffffffffu, v, 1, 32);'
shfl "width != 32 declined" 1 'v += __shfl_down_sync(0xffffffffu, v, 1, 16);' 'width != 32'
shfl "runtime mask kept but declared" 0 'v += __shfl_down_sync((unsigned)n, v, 1);' 'shuffle mask not provable'
shfl "partial mask with non-XOR declined" 1 'v += __shfl_down_sync(0x11111111u, v, 1);' 'partial shuffle mask'
shfl "XOR partner leaving mask declined" 1 'v += __shfl_xor_sync(0x00000005u, v, 1);' 'partial shuffle mask'
shfl "syncwarp default mask accepted" 0 '__syncwarp();'
shfl "syncwarp full mask accepted" 0 '__syncwarp(0xffffffffu);'
shfl "syncwarp partial mask declined" 1 '__syncwarp(0x0000ffffu);' 'partial syncwarp mask'

echo "== divergent-flow shuffle is declared, not an invisible switch =="
cat > "$work/div.cu" <<'CU'
extern "C" __global__ void k(const float *a, float *c, int n)
{
    int i = threadIdx.x;
    float v = a[i];
    if (i < n) { v += __shfl_down_sync(0xffffffffu, v, 1); }
    c[i] = v;
}
CU
if "$kudacc" --target orin.nano -o "$work/div0.cubin" "$work/div.cu" \
    >"$work/dlog0" 2>&1; then
    bad "divergent shuffle must decline without KUDACC_DIV_SHFL"
else
    if grep -q "shuffle in divergent flow" "$work/dlog0"; then
        ok "divergent shuffle declines by default"
    else
        bad "divergent shuffle declined for the wrong reason"; tail -2 "$work/dlog0"
    fi
fi
if KUDACC_DIV_SHFL=1 "$kudacc" --target orin.nano -o "$work/div1.cubin" \
    "$work/div.cu" >"$work/dlog1" 2>&1 &&
   grep -q "lane-divergent flow" "$work/dlog1"; then
    ok "enabled divergent shuffle compiles and declares the lowering"
else
    bad "enabled divergent shuffle must compile and declare"; tail -3 "$work/dlog1"
fi
# the capability declaration must track the same configuration
d0=$("$kudacc" --caps --target orin.nano 2>/dev/null |
    python3 -c 'import sys,json;print(json.loads(sys.stdin.read())["features"]["divergent_shuffle"]["compiler"])')
d1=$(KUDACC_DIV_SHFL=1 "$kudacc" --caps --target orin.nano 2>/dev/null |
    python3 -c 'import sys,json;print(json.loads(sys.stdin.read())["features"]["divergent_shuffle"]["compiler"])')
if [ "$d0" = "0" ] && [ "$d1" = "1" ]; then
    ok "kcaps declaration tracks KUDACC_DIV_SHFL"
else
    bad "kcaps declaration does not track the config (d0=$d0 d1=$d1)"
fi

echo "== out-of-scope features hard-diagnose with attribution =="
# unsup <label> <file-content> <needle>
unsup() {
    label=$1
    printf '%s\n' "$2" > "$work/u.cu"
    if "$kudacc" --target orin.nano -o "$work/u.cubin" "$work/u.cu" \
        >"$work/ulog" 2>&1; then
        bad "$label: must fail"; return
    fi
    if [ -f "$work/u.cubin" ]; then bad "$label: published a container"; return; fi
    if grep -q "$3" "$work/ulog"; then ok "$label"; else
        bad "$label (missing '$3')"; tail -2 "$work/ulog"; fi
}
unsup "device printf attributed" \
'extern "C" __global__ void k(float *c, int n) { printf("%d\n", n); c[0]=1.0f; }' \
'device printf not implemented (printf)'
unsup "device malloc attributed" \
'extern "C" __global__ void k(float *c, int n) { float *p=(float*)malloc(n*4); c[0]=p[0]; free(p); }' \
'device-side allocation not implemented (device_malloc)'
unsup "dynamic parallelism attributed" \
'__global__ void in(float *c, int n) { c[0]=1.0f; }
extern "C" __global__ void k(float *c, int n) { in<<<1,32>>>(c,n); }' \
'dynamic parallelism not implemented (dynamic_parallelism)'
if "$kudacc" -rdc=true --target orin.nano -o "$work/u.cubin" "$work/u.cu" \
    >"$work/ulog" 2>&1; then bad "rdc must be declined"; else
    grep -q "rdc=true is not supported" "$work/ulog" && ok "-rdc=true declined" ||
        { bad "-rdc=true wrong diagnostic"; tail -2 "$work/ulog"; }; fi

echo "== device memory fence =="
cat > "$work/tf.cu" <<'CU'
extern "C" __global__ void fence_probe(int *p, int *q)
{
    int t = threadIdx.x;
    p[t] = t;
    __threadfence();
    q[t] = p[t ^ 1];
}
CU
if "$kudacc" --target gpu -o "$work/tf.kfatbin" "$work/tf.cu" >"$work/tflog" 2>&1; then
    ok "__threadfence emits for both targets (MEMBAR scope 2 bit-exact; fence_probe board-verified)"
else
    bad "__threadfence must emit: MEMBAR encoding is validated"
    tail -2 "$work/tflog"
fi

echo "== integer SSBO atomics =="
cat > "$work/at.cu" <<'CU'
extern "C" __global__ void hist(const int *x, int *h, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&h[x[i]], 1);
}
CU
if "$kudacc" --target gpu -o "$work/at.kfatbin" "$work/at.cu" >"$work/atlog" 2>&1; then
    ok "integer atomicAdd emits for both targets (ATOMG encoding validated bit-exact on GA10B)"
else
    bad "integer atomicAdd must emit now the ATOMG encoding is validated"
    tail -2 "$work/atlog"
fi
cat > "$work/atf.cu" <<'CU'
extern "C" __global__ void acc(const float *x, float *s, int n)
{
    int i = threadIdx.x;
    if (i < n) atomicAdd(&s[0], x[i]);
}
CU
if "$kudacc" --target orin.nano -o "$work/atf.cubin" "$work/atf.cu" \
    >"$work/atflog" 2>&1; then
    bad "float atomic must decline (no encoder)"
else
    grep -q "only 32-bit integer atomics" "$work/atflog" &&
        ok "float atomic declined with attribution" ||
        { bad "float atomic wrong diagnostic"; tail -2 "$work/atflog"; }
fi

echo "== coverage gate: $pass passed, $fail failed =="
[ "$fail" = 0 ]