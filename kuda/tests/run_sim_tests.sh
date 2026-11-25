#!/bin/sh
# Build and run the full libkuda simulation test with the host compiler:
# core API + cubin/QMD machinery + CPU sim backend + single-source operator
# twins + the mini_model / mini_llm apps (per-operator and end-to-end
# double-reference checks) + the driver-API regression test (api_test) and
# the orin backend skeleton test (orin_test).  mini_model loads the real nvcc sm_87 cubin (cubin/ops.cubin, built
# by scripts/build_cubins.sh) and the sim backend binds each kernel to its C
# twin, packing params with the cubin's nvcc-generated KPARAM layout.
# No EwokOS toolchain or GPU needed.
set -e
cd "$(dirname "$0")/.."
if [ ! -f cubin/ops.cubin ]; then
    echo "sim test: cubin/ops.cubin absent; run scripts/build_cubins.sh first" >&2
    exit 1
fi
OUT=tests/sim_model_test.bin
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
   -Iinclude -Ilibs/kuda/src -Ilibs/kuda/ops \
   bin/mini_model/mini_model.c \
   libs/kuda/src/*.c libs/kuda/ops/*.cu libs/kuda/ops/sim_kernels.c \
   libs/kuda/ops/sim_perf.c \
   -lm -o "$OUT"
"$OUT" cubin
# Same pipeline through a fatbin container (nvcc default output format)
if [ -f cubin/ops.fatbin ]; then
    "$OUT" cubin/ops.fatbin
fi
# Driver-API regression test: lifetime, memory ranges, launch limits,
# occupancy, image rejection.  Run a second time under ASan/UBSan when the
# host compiler has them: stale handles must be rejected without touching
# freed memory.
SIM_SRCS="libs/kuda/src/*.c libs/kuda/ops/*.cu libs/kuda/ops/sim_kernels.c libs/kuda/ops/sim_perf.c"
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
   -Iinclude -Ilibs/kuda/src -Ilibs/kuda/ops \
   tests/api_test.c $SIM_SRCS -lm -o tests/api_test.bin
tests/api_test.bin cubin/ops.cubin
if cc -x c -std=c99 -Wall -Wextra -O1 -g -DKUDA_SIM \
      -fsanitize=address,undefined -fno-sanitize-recover=undefined \
      -Iinclude -Ilibs/kuda/src -Ilibs/kuda/ops \
      tests/api_test.c $SIM_SRCS -lm -o tests/api_test_asan.bin 2>/dev/null; then
    tests/api_test_asan.bin cubin/ops.cubin
    rm -rf tests/api_test_asan.bin tests/api_test_asan.bin.dSYM
else
    echo "api_test: sanitizer run SKIPPED (host cc lacks -fsanitize)"
fi
# orin backend skeleton (forced; the build host has no /dev/nvgpu)
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
   -Iinclude -Ilibs/kuda/src -Ilibs/kuda/ops \
   tests/orin_test.c $SIM_SRCS -lm -o tests/orin_test.bin
tests/orin_test.bin
# vectorAdd smoke test through the same cubin path (vadd twin)
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
   -Iinclude -Ilibs/kuda/src -Ilibs/kuda/ops \
   bin/vectorAdd/vectorAdd.c \
   libs/kuda/src/*.c libs/kuda/ops/*.cu libs/kuda/ops/sim_kernels.c \
   libs/kuda/ops/sim_perf.c \
   -lm -o tests/vector_add_test.bin
tests/vector_add_test.bin cubin/vectorAdd.sm_87.cubin
if [ -f cubin/vectorAdd.fatbin ]; then
    tests/vector_add_test.bin cubin/vectorAdd.fatbin
fi
# kudabench benchmark demo, quick mode: every row is verified against its
# CPU baseline (timings are not asserted)
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
   -Iinclude -Ilibs/kuda/src -Ilibs/kuda/ops \
   bin/kudabench/kudabench.c $SIM_SRCS -lm -o tests/kudabench_test.bin
tests/kudabench_test.bin -q cubin
if [ -f cubin/ops.fatbin ]; then
    tests/kudabench_test.bin -q cubin/ops.fatbin
fi
# mini_llm transformer decode runtime (weight file generated on first run,
# removed afterwards so the round-trip check runs every time)
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
   -Iinclude -Ilibs/kuda/src -Ilibs/kuda/ops \
   bin/mini_llm/mini_llm.c \
   libs/kuda/src/*.c libs/kuda/ops/*.cu libs/kuda/ops/sim_kernels.c \
   libs/kuda/ops/sim_perf.c \
   -lm -o tests/mini_llm_test.bin
rm -f tests/mini_llm_weights.bin
tests/mini_llm_test.bin tests/mini_llm_weights.bin cubin
if [ -f cubin/ops.fatbin ]; then
    tests/mini_llm_test.bin tests/mini_llm_weights.bin cubin/ops.fatbin
fi
rm -f tests/mini_llm_weights.bin
# Qwen3 operator set (quantized GEMV/row, NeoX rope, GQA decode) vs double
# references, cross-checked against projects/qwen's block dequantizers
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
   -Ilibs/kuda/ops -I../qwen/include \
   tests/qwen_ops_test.c libs/kuda/ops/*.cu \
   ../qwen/libs/gguf/src/gguf.c ../qwen/libs/gguf/src/dequant.c \
   -lm -o tests/qwen_ops_test.bin
tests/qwen_ops_test.bin
# qwen_llm Qwen3 dense runtime: synthetic tiny models (quantized mix + F32),
# logits vs double ref + incremental KV vs batch recompute through the real
# nvcc cubin / sim KPARAM packing
cc -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM \
   -Iinclude -Ilibs/kuda/src -Ilibs/kuda/ops -I../qwen/include \
   bin/qwen_llm/qwen_llm.c \
   libs/kuda/src/*.c libs/kuda/ops/*.cu libs/kuda/ops/sim_kernels.c \
   libs/kuda/ops/sim_perf.c \
   ../qwen/libs/gguf/src/gguf.c ../qwen/libs/gguf/src/dequant.c \
   ../qwen/libs/bpe/src/bpe.c \
   -lm -o tests/qwen_llm_test.bin
tests/qwen_llm_test.bin --selftest cubin
if [ -f cubin/ops.fatbin ]; then
    tests/qwen_llm_test.bin --selftest cubin/ops.fatbin
fi