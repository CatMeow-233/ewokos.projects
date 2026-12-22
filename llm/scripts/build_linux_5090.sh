#!/bin/sh
# build_linux_5090.sh - 在裝了 NVIDIA 官方驅動的 Linux 主機上建置 llm 與 llm_server，
#                       直接用真的顯卡（例如 RTX 5090）跑，不經 KUDA 的 CPU 模擬。
#
# 和 build_host_server.sh／run_sim_selftest.sh 的差別：
#   - 不編 libkuda 的核心與 CPU 模擬後端，改編
#     projects/kuda/backends/cuda_driver_b1/ 的轉接層（ku* 轉呼叫官方 CUDA Driver API）；
#   - 巨集用 -DLLM_HOST -DLLM_REAL_CUDA（POSIX 主機環境，但裝置記憶體不是主機記憶體）；
#   - 補上原本主機腳本漏掉的 libs/gguf/src/quant.c（llm.c 會用到 ggml_quantize_q4_K）
#     與 libs/gguf/src/iquant.c（llm.c 的 i-quant 路徑用到它的碼本，例如 ggml_iq2xxs_grid）；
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
#   KUDA_CUDA_IMPL  轉接層的版本：c（預設）或 rust（llm/experimental/rust/kuda-cuda，實驗性；
#                需要 cargo，執行時才載入 libcuda，不使用 CUDA_LINK；執行時可用 KUDA_RS_MODE=graph
#                把每個 token 的發射併成少數幾次 cuGraphLaunch，效果待 RTX 5090 實測）
#   LLM_ENGINE   引擎：stable（預設，llm/libs/engine/src/llm.c）或 ext（實驗版引擎
#                llm/experimental/engine/llm_ext_unit.c：掛鉤、發射設定檔、sm_120 實驗核心的轉接函式、
#                精確的快速取樣器；執行時用 LLM_X5090=1 打開給 RTX 5090 的部分）。可以和
#                KUDA_CUDA_IMPL=rust 一起用。細節見 scripts/host/build.sh 開頭與
#                projects/kuda/backends/cuda_driver_b1/README_5090.md
#
# 產出：$OUT_DIR/llm 與 $OUT_DIR/llm_server
#
# 需要完整的 ewokos 檢出：會編譯主倉庫 system/ 底下的 tinyjson 與 mstr。
#   system/ 的位置可用 EWOKOS_SYS 指定（預設是 projects 旁邊的 system/；相對路徑以執行時的目前目錄為準）。
# 建置本身不需要核心檔；執行 llm 之前要先有 sm_120 的核心檔：projects/kuda/scripts/build_cubins_sm120.sh
#
# 實際的原始檔清單與編譯參數在 scripts/host/targets.sh（主機建置唯一的清單），
# 編譯由 scripts/host/build.sh cuda 執行；這支腳本只保留原本的檢查、預設值與訊息，
# 然後轉呼叫它（-DLLM_HOST -DLLM_REAL_CUDA 等參數的說明也在 targets.sh）。

set -e
# EWOKOS_SYS is read after the cd below: make a relative value absolute from
# the caller's directory first (an absolute value is kept as it is).
if [ -n "${EWOKOS_SYS:-}" ]; then
    case $EWOKOS_SYS in
        /*) ;;
        *)  if [ -d "$EWOKOS_SYS" ]; then EWOKOS_SYS=$(cd "$EWOKOS_SYS" && pwd); else EWOKOS_SYS="$(pwd)/$EWOKOS_SYS"; fi ;;
    esac
fi
cd "$(dirname "$0")/.."
LLM_ROOT=$(pwd)
PROJS=$(dirname "$LLM_ROOT")
SYS=${EWOKOS_SYS:-$(dirname "$PROJS")/system}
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
for f in "$B1/kuda_cuda.c" "$B1/cuda_bridge.c" libs/gguf/src/quant.c libs/gguf/src/iquant.c; do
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

# 交給 scripts/host/build.sh：目前目錄（projects/llm）、OUT_DIR 預設值，以及
# CUDA_LINK「沒設定」和「設成空字串」的差別都原樣傳過去。
# build.sh 另有的開關（HOST_OPT、CUDA_MOCK）不屬於這支腳本的介面，清掉以免改變行為。
unset HOST_OPT CUDA_MOCK
export CC CUDA_HOME CUDA_INC CUDA_LINK OUT_DIR CFLAGS_EXTRA EXTRA_SRCS
KUDA_CUDA_IMPL=${KUDA_CUDA_IMPL:-c}
export KUDA_CUDA_IMPL
LLM_ENGINE=${LLM_ENGINE:-stable}
export LLM_ENGINE
EWOKOS_SYS=$SYS
export EWOKOS_SYS
exec sh "$LLM_ROOT/scripts/host/build.sh" cuda
