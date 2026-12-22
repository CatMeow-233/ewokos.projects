#!/bin/sh
# Build the CLI and its host CPU simulation backend outside the source tree.
set -eu
llm=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
projects=$(dirname "$llm")
ewokos=${EWOKOS_ROOT:-$(dirname "$projects")}
sys="$ewokos/system/basic"
bsp="$ewokos/hardwares/nvidia/orin.nano/system/libs/kuda"
kuda="$projects/kuda/libs/kuda"
out=${1:?usage: build_host_llm.sh OUTPUT}
mkdir -p "$(dirname "$out")"
set --
for source in "$kuda"/src/*.c; do
    case "${source##*/}" in
        backend_ga10b.c|backend_orin.c|ga10b.c) ;;
        *) set -- "$@" "$source" ;;
    esac
done
if [ ! -f "$bsp/src/image.c" ] || [ ! -f "$sys/libs/tinyjson/src/tinyjson.c" ]; then
    echo "Set EWOKOS_ROOT to the EwokOS checkout with the hardwares submodule initialized." >&2
    exit 2
fi
# -ffp-contract=off: the bit-exact twin checks (iq*_row_dot_sim vs host
# dequant + sequential F32 dot) require every multiply and add to round
# separately; arm64 -O2 defaults to fast contraction and fuses the dot
# into FMAs, which rounds differently and fails the twins (verified:
# IQ2_XXS 1592/2000 mismatches with contraction, 0 with it off).
"${CC:-cc}" -x c -std=c99 -Wall -Wextra -O2 -ffp-contract=off -DKUDA_SIM -DLLM_HOST \
   -D_GNU_SOURCE -D_DARWIN_C_SOURCE \
   -I"$llm/tests/host/shim" -I"$llm/include" -I"$kuda/include" \
   -I"$kuda/src" -I"$kuda/ops" -I"$bsp/include" \
   -I"$sys/libs/tinyjson/include" -I"$sys/libc/libewoksys/ewoksys/include" \
   "$llm/bin/llm/llm.c" "$llm/bin/llm_server/llm_server.c" \
   "$llm/libs/engine/src/llm.c" "$llm/libs/tok/src/tok.c" \
   "$llm"/libs/gguf/src/*.c "$@" "$kuda"/ops/*.cu \
   "$kuda/ops/sim_kernels.c" "$kuda/ops/sim_perf.c" \
   "$bsp/src/image.c" "$bsp/src/ga10b_model.c" \
   "$sys/libs/tinyjson/src/tinyjson.c" "$sys/libc/libewoksys/ewoksys/src/mstr.c" \
   "$llm/tests/host/vfs_shim.c" -lm -lpthread -o "$out"
