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
expect="$here/ops_all.kernels"

if [ ! -x "$kudacc" ]; then
    echo "build_kfatbin: $kudacc not built; run: make -C projects/kudacc" >&2
    exit 1
fi

mkdir -p "$(dirname -- "$out")"
# --expect: the expected-kernel ledger.  Without it the driver is strict and
# fails on any kernel this TU cannot compile; the ledger registers the known
# limitations so no kernel is ever dropped silently.
exec "$kudacc" --target all --expect "$expect" -o "$out" "$@" "$src"