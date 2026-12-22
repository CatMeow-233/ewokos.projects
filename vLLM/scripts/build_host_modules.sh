#!/bin/sh
# Sourcable host module build for projects/vLLM (shared by
# run_host_selftest.sh and test_openai.sh).  Builds _torch (torch subset +
# KUDA CPU sim) and _vllm (llm gguf/tok) as shared modules for the host
# python3 and exports PYTHONPATH.  Source it with the cwd at projects/vLLM
# (both callers cd there first).  No EwokOS toolchain needed.
#
# PYTHON overrides the interpreter (needs >= 3.10; torchmodule.c uses
# _PyCFunction_CAST, added in 3.12).
ROOT=$(pwd)
PROJS=$(dirname "$ROOT")
KUDA="$PROJS/kuda"
PT="$PROJS/PyTorch"
LLM="$PROJS/llm"
CC=${CC:-cc}
PY=${PYTHON:-$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3)}

PYINC=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['include'])")
BUILD="$ROOT/tests/host_build"
mkdir -p "$BUILD"

case "$(uname)" in
Darwin) SHARED="-shared -undefined dynamic_lookup" ;;
*)      SHARED="-shared" ;;
esac

# _torch: torch C core + kuda sources compiled as C with the CPU sim
# backend (single-source -DKUDA_SIM, same as the PyTorch C selftest).
$CC -x c -std=c99 -Wall -O2 -DKUDA_SIM -fPIC $SHARED \
   -I"$PT/include" -I"$PT/libs/torch/src" \
   -I"$KUDA/libs/kuda/include" -I"$KUDA/libs/kuda/src" -I"$KUDA/libs/kuda/ops" \
   -I"$PYINC" \
   "$PT/module/torchmodule.c" \
   "$PT"/libs/torch/src/tensor.c "$PT"/libs/torch/src/cpu_ops.c \
   "$PT"/libs/torch/src/kuda_dev.c "$PT"/libs/torch/src/dispatch.c \
   "$PT"/libs/torch/src/quant.c \
   "$KUDA"/libs/kuda/src/*.c \
   "$KUDA"/libs/kuda/ops/*.cu \
   "$KUDA"/libs/kuda/ops/sim_kernels.c "$KUDA"/libs/kuda/ops/sim_perf.c \
   -lm -o "$BUILD/_torch.so" || return 1

# _vllm: the GGUF/tokenizer bridge over projects/llm's library sources.
$CC -x c -std=c99 -Wall -O2 -fPIC $SHARED \
   -I"$LLM/include" -I"$PYINC" \
   module/vllmmodule.c \
   "$LLM"/libs/gguf/src/*.c "$LLM"/libs/tok/src/*.c \
   -lm -o "$BUILD/_vllm.so" || return 1

export PYTHONPATH="$BUILD:$PT:$ROOT${PYTHONPATH:+:$PYTHONPATH}"