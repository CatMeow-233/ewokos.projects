#!/bin/sh
# Host selftest for the generic libllm engine through the libkuda CPU sim
# backend and the real nvcc sm_87 cubin (KPARAM packing).  Synthetic tiny
# GGUF per architecture family, F32 + Q4_K/Q6_K mixes, logits vs double
# reference + incremental KV vs batch recompute.
set -e
cd "$(dirname "$0")/.."
LLM_ROOT=$(pwd)
PROJS=$(dirname "$LLM_ROOT")
SYS=$(dirname "$PROJS")/system
KUDA="$PROJS/kuda"
if [ ! -f "$KUDA/cubin/ops.cubin" ]; then
    echo "llm selftest: $KUDA/cubin/ops.cubin absent; run kuda/scripts/build_cubins.sh first" >&2
    exit 1
fi
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM -DLLM_HOST \
   -Itests/host/shim \
   -Iinclude -I"$KUDA/include" -I"$KUDA/libs/kuda/src" -I"$KUDA/libs/kuda/ops" \
   -I"$SYS/basic/libs/tinyjson/include" \
   -I"$SYS/basic/libc/libewoksys/ewoksys/include" \
   bin/llm/llm.c bin/llm_server/llm_server.c \
   libs/engine/src/llm.c libs/tok/src/tok.c \
   libs/gguf/src/gguf.c libs/gguf/src/dequant.c \
   "$KUDA"/libs/kuda/src/*.c "$KUDA"/libs/kuda/ops/*.cu \
   "$KUDA"/libs/kuda/ops/sim_kernels.c "$KUDA"/libs/kuda/ops/sim_perf.c \
   "$SYS/basic/libs/tinyjson/src/tinyjson.c" \
   "$SYS/basic/libc/libewoksys/ewoksys/src/mstr.c" \
   tests/host/vfs_shim.c \
   -lm -lpthread -o tests/llm_selftest.bin
tests/llm_selftest.bin --selftest "$KUDA/cubin"
if [ -f "$KUDA/cubin/ops.fatbin" ]; then
    tests/llm_selftest.bin --selftest "$KUDA/cubin/ops.fatbin"
fi