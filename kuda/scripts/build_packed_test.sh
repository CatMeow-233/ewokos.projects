#!/usr/bin/env bash
# Compile the production KUDA core, SIM registration and C twins for testing.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
out=$(realpath -m "${1:?usage: build_packed_test.sh OUTPUT [EWOKOS_SDK]}")
sdk=${2:-}
mkdir -p "$(dirname "$out")"
kuda="$root/libs/kuda"
core=()
for file in "$kuda"/src/*.c; do
    case "${file##*/}" in
        backend_ga10b.c|backend_orin.c|ga10b.c) ;;
        *) core+=("$file") ;;
    esac
done
sources=("$root/tests/packed_ops.c" "${core[@]}" "$kuda"/ops/*.cu
         "$kuda"/ops/sim_kernels.c "$kuda"/ops/sim_perf.c)
flags=(-x c -std=c99 -O2 -DKUDA_SIM -I"$kuda/include" -I"$kuda/src" -I"$kuda/ops")
if [[ -z "$sdk" ]]; then
    if [[ -n "${EWOKOS_ROOT:-}" ]]; then
        bsp="$EWOKOS_ROOT/hardwares/nvidia/orin.nano/system/libs/kuda"
        flags+=(-I"$bsp/include")
        sources+=("$bsp/src/image.c" "$bsp/src/ga10b_model.c")
    fi
    "${CC:-cc}" "${flags[@]}" -D_GNU_SOURCE "${sources[@]}" -lm -lpthread -o "$out"
else
    cc=${CC:-aarch64-none-elf-gcc}
    ld=${LD:-aarch64-none-elf-ld}
    build=$(mktemp -d)
    trap 'rm -f -- "$build"/*.o; rmdir -- "$build"' EXIT
    objects=()
    for file in "${sources[@]}"; do
        object="$build/${#objects[@]}.o"
        "$cc" "${flags[@]}" -fPIC -mno-outline-atomics -D__ewokos__=1 \
            -I"$sdk/include" -c "$file" -o "$object"
        objects+=("$object")
    done
    "$ld" -Ttext=100 "${objects[@]}" -L"$sdk/lib" \
        --start-group -lewoksys -lc -lgloss -lopenlibm --end-group -o "$out"
fi
