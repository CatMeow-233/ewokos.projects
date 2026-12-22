#!/bin/sh
# Host selftest for the torch subset C core through the libkuda CPU sim
# backend (same single-source -DKUDA_SIM idiom as projects/llm).
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PROJS=$(dirname "$ROOT")
KUDA="$PROJS/kuda"
CC=${CC:-cc}

$CC -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
   -Iinclude -Ilibs/torch/src \
   -I"$KUDA/libs/kuda/include" -I"$KUDA/libs/kuda/src" -I"$KUDA/libs/kuda/ops" \
   libs/torch/src/tensor.c libs/torch/src/cpu_ops.c \
   libs/torch/src/kuda_dev.c libs/torch/src/dispatch.c \
   libs/torch/src/quant.c \
   "$KUDA"/libs/kuda/src/*.c \
   "$KUDA"/libs/kuda/ops/*.cu \
   "$KUDA"/libs/kuda/ops/sim_kernels.c "$KUDA"/libs/kuda/ops/sim_perf.c \
   tests/test_torch.c \
   -lm -o tests/torch_selftest.bin

tests/torch_selftest.bin