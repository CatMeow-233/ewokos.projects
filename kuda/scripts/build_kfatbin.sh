#!/bin/sh
# build_kfatbin.sh - regenerate projects/kuda/cubin/ops.kfatbin from the ops
# aggregation TU with the in-house kudacc compiler (no NVIDIA toolchain).
#
# ops.kfatbin holds both the sm_87 (Orin Nano / GA10B) cubin and the Adreno 690
# image; libkuda selects the entry matching the active backend at load time.
#
# Usage: projects/kuda/scripts/build_kfatbin.sh [extra kudacc flags...]
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
kudacc="$here/../../kudacc/bin/kudacc"
src="$here/ops_all.cu"
out="$here/../cubin/ops.kfatbin"

if [ ! -x "$kudacc" ]; then
    echo "build_kfatbin: $kudacc not built; run: make -C projects/kudacc" >&2
    exit 1
fi

mkdir -p "$(dirname -- "$out")"
exec "$kudacc" --target all -o "$out" "$@" "$src"