#!/bin/sh
# build.sh - 在 macOS／Linux 主機上建置 llm 與 llm_server。
#
# 用法：sh llm/scripts/host/build.sh <sim|cuda> [llm|llm_server|all]
#   sim   用 KUDA 的 CPU 模擬後端（不需要顯卡），核心檔用 kuda/cubin/ops.cubin 或 ops.fatbin；
#   cuda  路線 B1：ku* 轉接到 NVIDIA 官方 CUDA Driver API（例如 RTX 5090），連結官方的 libcuda。
#   第二個參數只建其中一個執行檔（預設兩個都建）。
#
# 產出：$OUT_DIR/llm 與 $OUT_DIR/llm_server
#   OUT_DIR 預設 projects/llm/build/host_<sim|cuda>（git 不追蹤的目錄）。
#
# 可以用環境變數調整（細節見同目錄的 targets.sh 開頭）：
#   CC CFLAGS_EXTRA EXTRA_SRCS OUT_DIR HOST_OPT EWOKOS_SYS
#   sim 專用：HOST_SIM_IMAGE＝glue（預設，主機接合層 kuda/backends/sim_host/sim_image_host.c）
#             或 bsp（主倉庫 hardwares 子模組裡機器 BSP 的 image.c；沒有檢出就停止）
#   cuda 專用：CUDA_HOME CUDA_INC CUDA_LINK（設成空字串＝不連結 libcuda）、
#              KUDA_CUDA_IMPL＝c（預設，C 轉接層）或 rust（Rust 轉接層 llm/experimental/rust/kuda-cuda）、
#              CUDA_MOCK=1（沒有 CUDA Toolkit 時改用 B1 測試的假驅動，只用來檢查編譯與連結）
#   LLM_ENGINE＝stable（預設；不設或空字串也是）或 ext：
#     stable  llm 與 llm_server 連結穩定版引擎 llm/libs/engine/src/llm.c（和以前完全一樣）；
#     ext     改連結實驗版引擎 llm/experimental/engine/llm_ext_unit.c（它 #include 未修改的
#             llm.c，再加上發射與查找的掛鉤、發射設定檔、實驗核心的轉接函式與精確的快速取樣器），
#             加上 llm/experimental 的 include 路徑；sim 另外編進 kuda/experimental 的模擬核心
#             （x_*.cu 與 sim_xkernels.c）。建置前會檢查 llm.c 的取樣程式碼和
#             llm/experimental/sampler/tests/test_sampler_exact.c 的逐字副本相同，不同就停止
#             （上游改了取樣器，快速取樣器的「逐位元相同」沒有根據了）。可以和 KUDA_CUDA_IMPL=rust
#             一起用。執行時的開關（LLM_X5090=1 等）見 kuda/backends/cuda_driver_b1/README_5090.md。
#     其他值：結束碼 2。
#
# 相對路徑的 OUT_DIR、EXTRA_SRCS、CUDA_INC 以「執行這支腳本時的目前目錄」為準
# （build_linux_5090.sh 會先切到 projects/llm 再轉呼叫這支腳本，行為和以前一樣）。
#
# 需要完整的 ewokos 檢出：會編譯主倉庫 system/ 底下的 tinyjson 與 mstr
# （位置可用 EWOKOS_SYS 指定）。

set -e
HOST_DIR=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$HOST_DIR/../../.." && pwd)
. "$HOST_DIR/targets.sh"

FLAVOUR=${1:-}
WHAT=${2:-all}
case $WHAT in
    llm|llm_server|all) ;;
    *)
        echo "用法：sh $0 <sim|cuda> [llm|llm_server|all]" >&2
        exit 2
        ;;
esac
case $FLAVOUR in
    sim|cuda) ;;
    *)
        echo "用法：sh $0 <sim|cuda> [llm|llm_server|all]" >&2
        exit 2
        ;;
esac
host_select "$FLAVOUR"
OUT_DIR=${OUT_DIR:-$HOST_LLM/build/host_$FLAVOUR}
LLM_ENGINE=${LLM_ENGINE:-stable}
case $LLM_ENGINE in
    stable|ext) ;;
    *)
        echo "不認得的 LLM_ENGINE「$LLM_ENGINE」（只有 stable 或 ext；不設就是 stable）" >&2
        exit 2
        ;;
esac
if [ "$LLM_ENGINE" = ext ]; then
    if [ -z "$SRC_X_ENGINE" ]; then
        echo "LLM_ENGINE=ext：缺少原始檔 $HOST_LLM/experimental/engine/llm_ext_unit.c" >&2
        exit 1
    fi
    if [ "$FLAVOUR" = sim ] && [ -z "$SRC_X_KERNELS_SIM" ]; then
        echo "LLM_ENGINE=ext：缺少 $HOST_KUDA/experimental/ops/x_*.cu 與 sim_xkernels.c" >&2
        exit 1
    fi
    # The fast sampler is exact against THIS sample_token(): the sampling
    # block of llm.c must still equal the verbatim copy in the sampler test
    # (rng_state .. the end of sample_token, trailing blank lines ignored).
    _xs_t=$HOST_LLM/experimental/sampler/tests/test_sampler_exact.c
    if [ ! -f "$_xs_t" ]; then
        echo "LLM_ENGINE=ext：缺少 $_xs_t（快速取樣器的參考副本）" >&2
        exit 1
    fi
    _xs_cut() {
        awk -v end="$2" '
            /^static uint64_t rng_state;/ { on = 1 }
            on && index($0, end) == 1 { exit }
            on { if ($0 == "") { nb++ } else { while (nb > 0) { print ""; nb-- } print } }' "$1"
    }
    _xs_a=$(_xs_cut "$SRC_ENGINE" "/* ---------------- generation")
    _xs_b=$(_xs_cut "$_xs_t" "/* ---- END VERBATIM llm.c sampling")
    if [ -z "$_xs_a" ] || [ "$_xs_a" != "$_xs_b" ]; then
        echo "LLM_ENGINE=ext：$SRC_ENGINE 的取樣程式碼（rng_state 到 sample_token）和" >&2
        echo "  $_xs_t 裡的逐字副本不同：上游改了取樣器，快速取樣器不再保證和它逐位元相同。" >&2
        echo "  先檢查上游的改動，更新 llm/experimental/engine/llm_x5090.inc 與測試裡的副本，" >&2
        echo "  跑過 sampler_exact 測試再建置；在那之前請用 LLM_ENGINE=stable。" >&2
        exit 1
    fi
    unset _xs_a _xs_b _xs_t
    SRC_ENGINE=$SRC_X_ENGINE
    HOST_INCS="$HOST_INCS $INC_X"
    [ "$FLAVOUR" != sim ] || HOST_BACKEND="$HOST_BACKEND $SRC_X_KERNELS_SIM"
fi

# ---- 事前檢查 ---------------------------------------------------------------
if [ "$FLAVOUR" = cuda ]; then
    if [ ! -f "$CUDA_INC/cuda.h" ]; then
        echo "找不到 $CUDA_INC/cuda.h。" >&2
        echo "請安裝 CUDA Toolkit，或用 CUDA_HOME／CUDA_INC 指定位置。" >&2
        exit 1
    fi
fi
for f in $HOST_BACKEND $SRC_ENGINE $SRC_TOK $SRC_GGUF $SRC_CLI $SRC_SERVER; do
    if [ ! -f "$f" ]; then
        echo "缺少原始檔：$f" >&2
        exit 1
    fi
done
# 伺服器用到 EwokOS 系統庫裡的 tinyjson 與 mstr，它們在主倉庫的 system/ 底下，不在 projects 子模組裡。
host_require_sys || exit 1

mkdir -p "$OUT_DIR"
if [ "$FLAVOUR" = cuda ] && [ "$KUDA_CUDA_IMPL" = rust ]; then
    echo "== 建置 Rust 轉接層（KUDA_CUDA_IMPL=rust，取代 kuda/backends/cuda_driver_b1 的 C 轉接層）=="
    host_build_rust_shim "$(cd "$OUT_DIR" && pwd)/kuda_cuda_rs" || exit 1
fi

# 引擎、分詞器、GGUF（含 quant.c）、後端，以及伺服器需要的 tinyjson 與小型墊片。
# 順序和以前的 build_linux_5090.sh 一樣：引擎、後端、系統庫、EXTRA_SRCS。
COMMON="$SRC_ENGINE $SRC_TOK $SRC_GGUF $HOST_BACKEND $SRC_SYSDEPS $EXTRA_SRCS"
# sim compiles with '-x c' (see XC below); let EXTRA_SRCS go by file extension
# again so an object file or library given there still links.
if [ "$FLAVOUR" = sim ] && [ -n "$EXTRA_SRCS" ]; then
    COMMON="$SRC_ENGINE $SRC_TOK $SRC_GGUF $HOST_BACKEND $SRC_SYSDEPS -x none $EXTRA_SRCS"
fi
# Run from projects/llm (what build_linux_5090.sh does): spell the llm/ paths
# relative, exactly as the pre-targets.sh script did, so the compile commands
# (and __FILE__ in the engine's error messages) stay byte-identical.
shorten() {
    _out=
    for _w in "$@"; do
        case $_w in
            "$HOST_LLM"/*) _w=${_w#"$HOST_LLM"/} ;;
            -I"$HOST_LLM"/*) _w=-I${_w#-I"$HOST_LLM"/} ;;
        esac
        _out="${_out:+$_out }$_w"
    done
    printf '%s\n' "$_out"
}
if [ "$(pwd)" = "$HOST_LLM" ]; then
    # shellcheck disable=SC2086
    HOST_INCS=$(shorten $HOST_INCS)
    # shellcheck disable=SC2086
    COMMON=$(shorten $COMMON)
    SRC_CLI=$(shorten "$SRC_CLI")
    SRC_SERVER=$(shorten "$SRC_SERVER")
fi

# 模擬後端的核心檔是 .cu（其實是 C 的對應版本），要用 -x c 當成 C 編譯。
XC=
if [ "$FLAVOUR" = sim ]; then
    XC="-x c"
    echo "== 模擬核心檔載入器：$HOST_SIM_IMAGE_KIND（HOST_SIM_IMAGE 選擇，見 targets.sh）"
fi

if [ "$LLM_ENGINE" = ext ]; then
    echo "== 引擎：ext（llm/experimental/engine/llm_ext_unit.c 取代 llm.c；不設 LLM_X5090 時行為和穩定版相同）=="
fi

if [ "$WHAT" != llm_server ]; then
    echo "== 建置 llm（命令列，含 -s 伺服器模式）=="
    # shellcheck disable=SC2086
    $CC $XC $HOST_FLAGS $HOST_INCS \
        $SRC_CLI $SRC_SERVER $COMMON \
        $HOST_LINK -o "$OUT_DIR/llm"
fi

if [ "$WHAT" != llm ]; then
    echo "== 建置 llm_server（獨立的 OpenAI 相容服務）=="
    # shellcheck disable=SC2086
    $CC $XC $HOST_FLAGS -DLLM_SERVER_STANDALONE $HOST_INCS \
        $SRC_SERVER $COMMON \
        $HOST_LINK -o "$OUT_DIR/llm_server"
fi

echo
echo "完成："
if [ "$WHAT" != llm_server ]; then echo "  $OUT_DIR/llm"; fi
if [ "$WHAT" != llm ]; then echo "  $OUT_DIR/llm_server"; fi
echo
if [ "$LLM_ENGINE" = ext ]; then
    echo "實驗版引擎：載入時印一行「llm_ext：引擎 ext；…」（設定檔、取代的核心、拒絕的項目與原因、取樣器）。"
    echo "  LLM_X5090=1 打開給 RTX 5090 的部分；每一部分另有自己的環境變數，設了就以它為準。"
    if [ "$FLAVOUR" = cuda ]; then
        echo "  實驗核心模組 ops_x.cubin：LLM_EXT_XMODULE 指定；不設時找 --cubin 同目錄的 ops_x.cubin，"
        echo "  再找 llm/build/cubin_<架構>/ops_x.cubin（--cubin 在 kuda/cubin/<架構>/ 底下時）。"
    else
        echo "  模擬版的實驗核心模組用內建的模擬描述表（有設 LLM_EXT_XMODULE 時改讀那個檔）。"
    fi
fi
if [ "$FLAVOUR" = cuda ]; then
    echo "下一步（核心檔用 build_cubins_sm120.sh 產生的那一份）："
    echo "  $OUT_DIR/llm --gen <模型.gguf> --cubin $HOST_KUDA/cubin/sm_120/ops.cubin --prompt \"你好\""
    echo "  $OUT_DIR/llm_server <模型.gguf> $HOST_KUDA/cubin/sm_120/ops.cubin --port 8080"
else
    echo "下一步（CPU 模擬，核心檔用 sm_87 的 ops.cubin 或 ops.fatbin）："
    echo "  $OUT_DIR/llm --gen <模型.gguf> --cubin $HOST_KUDA/cubin/ops.cubin --prompt \"你好\""
    echo "  sh $HOST_LLM/scripts/host/selftest_sim.sh    （自我測試，和基準比對）"
fi
