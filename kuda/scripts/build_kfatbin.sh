#!/bin/sh
# build_kfatbin.sh - regenerate projects/kuda/cubin/ops.kfatbin from the ops
# aggregation TU with the in-house kudacc compiler (no NVIDIA toolchain).
#
# ops.kfatbin holds both the sm_87 (Orin Nano / GA10B) cubin and the Adreno 690
# q8b image; libkuda selects the entry matching the active backend at load time.
#
# Usage: projects/kuda/scripts/build_kfatbin.sh [extra kudacc flags...]
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
kudacc="$here/../../kudacc/bin/kudacc"
src="$here/ops_all.cu"
out="$here/../cubin/ops.kfatbin"
# The ledger is per macro configuration: KUDACC_TENSOR and KUDACC_DIV_SHFL each
# change which kernels the TU emits, so a single ledger would reject a valid
# build (or, worse, accept a drifted one).
tensor=${KUDACC_TENSOR:-0}
divsh=${KUDACC_DIV_SHFL:-0}
if [ "$tensor" = 1 ] && [ "$divsh" = 1 ]; then
    expect="$here/ops_all.tensor.kernels"
elif [ "$tensor" != 1 ] && [ "$divsh" = 1 ]; then
    expect="$here/ops_all.divshfl.kernels"
elif [ "$tensor" != 1 ] && [ "$divsh" != 1 ]; then
    expect="$here/ops_all.kernels"
else
    echo "build_kfatbin: no ledger for KUDACC_TENSOR=1 without KUDACC_DIV_SHFL=1;" >&2
    echo "               generate one with kudacc/tests/gen_ledger.py first" >&2
    exit 1
fi

if [ ! -x "$kudacc" ]; then
    echo "build_kfatbin: $kudacc not built; run: make -C projects/kudacc" >&2
    exit 1
fi

mkdir -p "$(dirname -- "$out")"
# --expect: the expected-kernel ledger.  Without it the driver is strict and
# fails on any kernel this TU cannot compile; the ledger registers the known
# limitations so no kernel is ever dropped silently.
exec "$kudacc" --target all --expect "$expect" -o "$out" "$@" "$src"