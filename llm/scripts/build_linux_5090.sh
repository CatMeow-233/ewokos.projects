#!/bin/sh
# build_linux_5090.sh - 在裝了 NVIDIA 官方驅動的 Linux 主機上建置 llm 與 llm_server，
#                       直接用真的顯卡（例如 RTX 5090）跑，不經 KUDA 的 CPU 模擬。
#
# 和 build_host_server.sh／run_sim_selftest.sh 的差別：
#   - 不編 libkuda 的核心與 CPU 模擬後端，改編
#     projects/kuda/backends/cuda_driver_b1/ 的轉接層（ku* 轉呼叫官方 CUDA Driver API）；
#   - 巨集用 -DLLM_HOST -DLLM_REAL_CUDA（POSIX 主機環境，但裝置記憶體不是主機記憶體）；
#   - 補上原本主機腳本漏掉的 libs/gguf/src/quant.c（llm.c 會用到 ggml_quantize_q4_K）；
#   - 用 -std=gnu99（glibc 在嚴格的 c99 模式下看不到 fseeko、clock_gettime）；
#   - 連結官方的 libcuda。
#
# 可以用環境變數調整：
#   CC           C 編譯器（預設 cc）
#   CUDA_HOME    CUDA Toolkit 的位置（預設 /usr/local/cuda）
#   CUDA_INC     cuda.h 所在的目錄（預設 $CUDA_HOME/include）
#   CUDA_LINK    連結 libcuda 的參數（預設見下方）
#   OUT_DIR      輸出目錄（預設 projects/llm/build/linux_5090）
#   CFLAGS_EXTRA 額外的編譯參數
#   EXTRA_SRCS   額外一起編譯的原始檔（本機自檢用來換成假驅動）
#
# 產出：$OUT_DIR/llm 與 $OUT_DIR/llm_server
#
# 需要完整的 ewokos 檢出：會編譯主倉庫 system/ 底下的 tinyjson 與 mstr。
# 執行前要先有 sm_120 的核心檔：projects/kuda/scripts/build_cubins_sm120.sh

set -e
cd "$(dirname "$0")/.."
LLM_ROOT=$(pwd)
PROJS=$(dirname "$LLM_ROOT")
SYS=$(dirname "$PROJS")/system
KUDA="$PROJS/kuda"
B1="$KUDA/backends/cuda_driver_b1"

CC=${CC:-cc}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
CUDA_INC=${CUDA_INC:-$CUDA_HOME/include}
# libcuda.so 是驅動附的（通常在系統函式庫目錄）；Toolkit 另外在 lib64/stubs 放了一份
# 只供連結用的空殼，執行時載入器會找到驅動的那一份。兩個位置都列進搜尋路徑。
# 用「-」而不是「:-」：允許把 CUDA_LINK 設成空字串（本機自檢連結假驅動時用）。
CUDA_LINK=${CUDA_LINK--L$CUDA_HOME/lib64/stubs -L$CUDA_HOME/lib64 -lcuda}
OUT_DIR=${OUT_DIR:-$LLM_ROOT/build/linux_5090}
CFLAGS_EXTRA=${CFLAGS_EXTRA:-}
EXTRA_SRCS=${EXTRA_SRCS:-}

if [ ! -f "$CUDA_INC/cuda.h" ]; then
    echo "找不到 $CUDA_INC/cuda.h。" >&2
    echo "請安裝 CUDA Toolkit，或用 CUDA_HOME／CUDA_INC 指定位置。" >&2
    exit 1
fi
for f in "$B1/kuda_cuda.c" "$B1/cuda_bridge.c" libs/gguf/src/quant.c; do
    if [ ! -f "$f" ]; then
        echo "缺少原始檔：$f" >&2
        exit 1
    fi
done
# 伺服器用到 EwokOS 系統庫裡的 tinyjson 與 mstr，它們在主倉庫的 system/ 底下，不在 projects 子模組裡。
for f in "$SYS/basic/libs/tinyjson/src/tinyjson.c" "$SYS/basic/libc/libewoksys/ewoksys/src/mstr.c"; do
    if [ ! -f "$f" ]; then
        echo "找不到 $f" >&2
        echo "這支腳本需要完整的 ewokos 檢出（主倉庫加上 projects 子模組），只有 projects 不夠。" >&2
        exit 1
    fi
done

mkdir -p "$OUT_DIR"

# -DLLM_HOST      ：POSIX 主機環境（socket、signal 的寫法）
# -DLLM_REAL_CUDA ：真的顯卡。llm.c 因此不會把裝置指標當成主機指標直接讀寫。
CFLAGS="-std=gnu99 -O2 -Wall -Wextra -DLLM_HOST -DLLM_REAL_CUDA $CFLAGS_EXTRA"
INCS="-Itests/host/shim -Iinclude -I$KUDA/include -I$KUDA/libs/kuda/ops -I$B1 \
-I$SYS/basic/libs/tinyjson/include -I$SYS/basic/libc/libewoksys/ewoksys/include -I$CUDA_INC"

# 引擎、分詞器、GGUF（含 quant.c）、轉接層，以及伺服器需要的 tinyjson 與小型墊片。
COMMON="libs/engine/src/llm.c libs/tok/src/tok.c \
libs/gguf/src/gguf.c libs/gguf/src/dequant.c libs/gguf/src/quant.c \
$B1/kuda_cuda.c $B1/cuda_bridge.c \
$SYS/basic/libs/tinyjson/src/tinyjson.c \
$SYS/basic/libc/libewoksys/ewoksys/src/mstr.c \
tests/host/vfs_shim.c $EXTRA_SRCS"

echo "== 建置 llm（命令列，含 -s 伺服器模式）=="
# shellcheck disable=SC2086
$CC $CFLAGS $INCS \
    bin/llm/llm.c bin/llm_server/llm_server.c $COMMON \
    $CUDA_LINK -lm -lpthread -o "$OUT_DIR/llm"

echo "== 建置 llm_server（獨立的 OpenAI 相容服務）=="
# shellcheck disable=SC2086
$CC $CFLAGS -DLLM_SERVER_STANDALONE $INCS \
    bin/llm_server/llm_server.c $COMMON \
    $CUDA_LINK -lm -lpthread -o "$OUT_DIR/llm_server"

echo
echo "完成："
echo "  $OUT_DIR/llm"
echo "  $OUT_DIR/llm_server"
echo
echo "下一步（核心檔用 build_cubins_sm120.sh 產生的那一份）："
echo "  $OUT_DIR/llm --gen <模型.gguf> --cubin $KUDA/cubin/sm_120/ops.cubin --prompt \"你好\""
echo "  $OUT_DIR/llm_server <模型.gguf> $KUDA/cubin/sm_120/ops.cubin --port 8080"
