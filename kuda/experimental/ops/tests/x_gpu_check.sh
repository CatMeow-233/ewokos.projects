#!/bin/sh
# x_gpu_check.sh - 用 nvcc 把 kuda/experimental/ops/x_gpu.h 的每個函式編成 sm_120，
#                  檢查反組譯（SASS）裡有預期的指令。
#
# 用法：sh kuda/experimental/ops/tests/x_gpu_check.sh
#
# 做的事：
#   1. nvcc -arch=$CUDA_ARCH -cubin 編 tests/x_gpu_probe.cu（一個函式一個小核心）；
#   2. cuobjdump -sass 反組譯，依 x_gpu_probe.cu 開頭的「sass: <核心> <正規表示式>」行
#      逐個核心比對（「nosass:」行是不可以出現的指令，例如 _rn 寫法不可以變成 FFMA）；
#   3. 有支援 CUDA 的 clang 時，再用 tests/cuda_stub/ 的替身標頭把同一個檔編成 PTX，
#      也就是 x_gpu.h 沒有 CUDA 標頭時的形式（abi_check.sh 編核心檔用的就是這個）；
#      有 ptxas 時把那份 PTX 組譯一次（PTX 版本行改成 8.0，clang 18 寫的是 7.8）。
#
# 環境變數：
#   NVCC            nvcc 的指令（預設 nvcc；可以帶參數）
#   CUOBJDUMP       cuobjdump 的指令（預設：nvcc 所在目錄的 cuobjdump，再找 PATH）
#   CUDA_ARCH       目標架構（預設 sm_120）
#   CLANG           clang 的指令（預設 clang）；PTXAS 同理（預設 nvcc 旁邊的 ptxas）
#   X_GPU_WORK_DIR  暫存目錄（預設 llm/build/x_gpu_check，結束時刪掉自己建的子目錄）
#   X_GPU_KEEP      設成 1 保留暫存檔（cubin、sass、ptx）
# 結束碼：0 全部通過，或沒有可用的 nvcc（印「略過」）；1 有檢查失敗；2 用法錯誤。
# 這支腳本不需要顯卡，也不執行任何核心：它只確認 nvcc 為這些函式產生了預期的指令。

TESTS=$(cd "$(dirname "$0")" && pwd)
OPS=$(cd "$TESTS/.." && pwd)
PROJS=$(cd "$OPS/../../.." && pwd)
PROBE=$TESTS/x_gpu_probe.cu
STUB=$TESTS/cuda_stub

case ${1:-} in
    -h|--help)
        sed -n '2,/^$/s/^# \{0,1\}//p' "$0"
        exit 0
        ;;
    '') ;;
    *)
        echo "不認得的參數：$1（說明：sh $0 --help）" >&2
        exit 2
        ;;
esac
[ -f "$PROBE" ] || { echo "找不到 $PROBE" >&2; exit 2; }

NVCC=${NVCC:-nvcc}
ARCH=${CUDA_ARCH:-sm_120}
CLANG=${CLANG:-clang}
# shellcheck disable=SC2086
set -- $NVCC
if ! command -v "$1" > /dev/null 2>&1 || ! $NVCC --version > /dev/null 2>&1; then
    echo "略過：找不到可用的 nvcc（$NVCC），x_gpu.h 的指令檢查沒有執行。"
    exit 0
fi
NVDIR=$(dirname "$(command -v "$1")")
if [ -z "${CUOBJDUMP:-}" ]; then
    if [ -x "$NVDIR/cuobjdump" ]; then CUOBJDUMP=$NVDIR/cuobjdump; else CUOBJDUMP=cuobjdump; fi
fi
if [ -z "${PTXAS:-}" ]; then
    if [ -x "$NVDIR/ptxas" ]; then PTXAS=$NVDIR/ptxas; else PTXAS=ptxas; fi
fi

BASE=${X_GPU_WORK_DIR:-$PROJS/llm/build/x_gpu_check}
mkdir -p "$BASE" || { echo "無法建立 $BASE" >&2; exit 2; }
WORK=$BASE/run.$$
mkdir -p "$WORK/sass" || { echo "無法建立 $WORK" >&2; exit 2; }
cleanup() {
    if [ "${X_GPU_KEEP:-}" = 1 ]; then
        echo "暫存檔保留在 $WORK"
    else
        rm -rf "$WORK"
        rmdir "$BASE" 2> /dev/null
    fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM HUP

PASS=0
FAIL=0
ok() { PASS=$((PASS + 1)); echo "通過  $1"; }
bad() { FAIL=$((FAIL + 1)); echo "失敗  $1"; }

echo "nvcc：$($NVCC --version 2>/dev/null | grep -i release | tail -1)，目標 $ARCH"

# ---- 1. nvcc -------------------------------------------------------------------
# shellcheck disable=SC2086
if $NVCC -arch="$ARCH" -cubin -o "$WORK/probe.cubin" "$PROBE" > "$WORK/nvcc.log" 2>&1; then
    ok "nvcc 編譯 x_gpu_probe.cu（$ARCH）"
else
    bad "nvcc 編譯 x_gpu_probe.cu（$ARCH）："
    sed -n '1,20p' "$WORK/nvcc.log" | sed 's/^/    /'
    echo "x_gpu_check：失敗"
    exit 1
fi
if [ -s "$WORK/nvcc.log" ]; then
    echo "注意  nvcc 有訊息："
    sed -n '1,10p' "$WORK/nvcc.log" | sed 's/^/    /'
fi

# ---- 2. SASS --------------------------------------------------------------------
if ! $CUOBJDUMP -sass "$WORK/probe.cubin" > "$WORK/probe.sass" 2> "$WORK/cuobjdump.log"; then
    bad "cuobjdump -sass（$CUOBJDUMP）："
    sed -n '1,5p' "$WORK/cuobjdump.log" | sed 's/^/    /'
    echo "x_gpu_check：失敗"
    exit 1
fi
# one file per function: the instruction text only
awk -v d="$WORK/sass" '
    /Function :/ { f = d "/" $NF ".txt"; printf "" > f; next }
    f != "" && /^[ \t]+\/\*[0-9a-f]+\*\// {
        line = $0
        sub(/^[ \t]+\/\*[0-9a-f]+\*\/[ \t]+/, "", line)
        sub(/[ \t]*;.*$/, "", line)
        print line >> f
    }
' "$WORK/probe.sass"
NK=$(ls "$WORK/sass" | wc -l | tr -d ' ')
NE=$(grep -c '__global__ void p_' "$PROBE")
if [ "$NK" -eq "$NE" ]; then
    ok "反組譯裡有 $NK 個核心（x_gpu_probe.cu 定義了 $NE 個）"
else
    bad "反組譯裡有 $NK 個核心，x_gpu_probe.cu 定義了 $NE 個"
fi
# expectations: " * sass: <kernel> <ERE>" / " * nosass: <kernel> <ERE>"
sed -n 's/^ \* \(no\)\{0,1\}sass: /&/p' "$PROBE" | while IFS= read -r line; do
    kind=sass
    case $line in *" nosass: "*) kind=nosass ;; esac
    rest=${line#* sass: }
    rest=${rest#* nosass: }
    k=${rest%% *}
    re=${rest#* }
    f=$WORK/sass/$k.txt
    if [ ! -f "$f" ]; then
        echo "R|0|$k：反組譯裡沒有這個核心"
        continue
    fi
    if grep -Eq "$re" "$f"; then hit=1; else hit=0; fi
    if [ "$kind" = sass ]; then
        if [ "$hit" = 1 ]; then
            echo "R|1|$k 有 $re（$(grep -E "$re" "$f" | head -1)）"
        else
            echo "R|0|$k 沒有 $re"
        fi
    else
        if [ "$hit" = 0 ]; then
            echo "R|1|$k 沒有 $re"
        else
            echo "R|0|$k 不應該有 $re（$(grep -E "$re" "$f" | head -1)）"
        fi
    fi
done > "$WORK/results.txt"
while IFS='|' read -r _r v msg; do
    if [ "$v" = 1 ]; then ok "$msg"; else bad "$msg"; fi
done < "$WORK/results.txt"
if [ -f "$WORK/sass/p_mma_u4s4.txt" ]; then
    n8=$(grep -c 'IMMA\.16832\.U8\.S8' "$WORK/sass/p_mma_u4s4.txt")
    if grep -q 'IMMA\.16864' "$WORK/sass/p_mma_u4s4.txt"; then
        echo "說明  x_mma_u4s4_16864 在 $ARCH 上是原生的 IMMA.16864 指令"
    elif grep -q 'CALL' "$WORK/sass/p_mma_u4s4.txt"; then
        echo "說明  $ARCH 沒有原生的 u4 MMA：x_mma_u4s4_16864 是 CALL 到軟體常式（常式裡有 $n8 個 IMMA.16832.U8.S8）"
    fi
fi

# ---- 3. clang without CUDA headers (the abi_check.sh form) ------------------------
# shellcheck disable=SC2086
set -- $CLANG
RES=
if command -v "$1" > /dev/null 2>&1; then
    RES=$($CLANG -print-resource-dir 2> /dev/null)
fi
if [ -z "$RES" ] || [ ! -f "$RES/include/__clang_cuda_builtin_vars.h" ]; then
    echo "略過  clang（$CLANG）沒有 CUDA 支援：x_gpu.h 的替身標頭形式沒有檢查"
else
    # shellcheck disable=SC2086
    if $CLANG -x cuda --cuda-gpu-arch=sm_90 --cuda-device-only -nocudainc -nocudalib -nostdinc \
        -isystem "$STUB/include" -isystem "$RES/include" -include "$STUB/cuda_stub_pre.h" \
        -O2 -Wall -Wextra -S -o "$WORK/probe_stub.ptx" "$PROBE" > "$WORK/clang.log" 2>&1; then
        n=$(grep -c '^\.visible \.entry\|^\.entry' "$WORK/probe_stub.ptx")
        ok "clang 用替身標頭（沒有 CUDA SDK）編 x_gpu_probe.cu：$n 個入口"
        if [ -s "$WORK/clang.log" ]; then
            echo "注意  clang 有警告："
            sed -n '1,10p' "$WORK/clang.log" | sed 's/^/    /'
        fi
        set -- $PTXAS
        if command -v "$1" > /dev/null 2>&1; then
            sed 's/^\.version .*/.version 8.0/' "$WORK/probe_stub.ptx" > "$WORK/probe_stub8.ptx"
            if $PTXAS -arch=sm_90 -o "$WORK/probe_stub.cubin" "$WORK/probe_stub8.ptx" > "$WORK/ptxas.log" 2>&1; then
                ok "ptxas 組譯替身標頭形式的 PTX（sm_90）"
            else
                bad "ptxas 組譯替身標頭形式的 PTX（sm_90）："
                sed -n '1,10p' "$WORK/ptxas.log" | sed 's/^/    /'
            fi
        else
            echo "略過  找不到 ptxas：替身標頭形式的 PTX 沒有組譯"
        fi
    else
        bad "clang 用替身標頭編 x_gpu_probe.cu："
        sed -n '1,15p' "$WORK/clang.log" | sed 's/^/    /'
    fi
fi

if [ "$FAIL" -eq 0 ]; then
    echo "x_gpu_check：全部通過（$PASS 項，$ARCH）"
    exit 0
fi
echo "x_gpu_check：失敗（$FAIL 項失敗，$PASS 項通過）"
exit 1
