#!/bin/sh
# fake_nvcc.sh - 假的 nvcc，只用來測試 build_cubins_sm120.sh 的流程與摘要。
# 不做任何編譯，只依參數決定「成功（產生空的輸出檔）」或「失敗」。
#
# 行為：
#   --version                    印出版本字串
#   -arch=<架構>                 只認得 sm_120 與 sm_87，其他架構回報錯誤（模擬工具鏈太舊）
#   環境變數 FAKE_NVCC_FAIL      以空白分隔的核心檔名（不含 .cu）。
#                                輸入檔是其中之一、或輸入檔引入了其中之一，就回報失敗。

if [ "${1:-}" = "--version" ]; then
    echo "nvcc: fake NVIDIA (R) Cuda compiler driver"
    echo "Build cuda_13.5.r13.5/compiler.fake_0  release 13.5"
    exit 0
fi

arch=""
out=""
in=""
while [ $# -gt 0 ]; do
    case "$1" in
        -arch=*) arch=${1#-arch=} ;;
        -o) shift; out=$1 ;;
        *.cu) in=$1 ;;
        *) ;;
    esac
    shift
done

case "$arch" in
    sm_120|sm_87) ;;
    *)
        echo "nvcc fatal   : Value '$arch' is not defined for option 'gpu-architecture'" >&2
        exit 1
        ;;
esac

for bad in ${FAKE_NVCC_FAIL:-}; do
    if [ "$(basename "$in")" = "$bad.cu" ] || grep -q "/$bad\.cu\"" "$in" 2>/dev/null; then
        echo "$in: error: (fake) instruction not supported on $arch: $bad" >&2
        exit 1
    fi
done

: > "$out"
exit 0
