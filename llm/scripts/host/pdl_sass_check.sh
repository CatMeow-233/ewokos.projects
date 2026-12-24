#!/bin/sh
# pdl_sass_check.sh - 不需要顯卡的 sm_120 機器碼檢查：轉接層在 KUDA_B1_PDL=1 時
#                     用 programmatic dependent launch 發射的核心（x_q4k_mv、x_q6k_mv），
#                     在 griddepcontrol.wait（SASS 的 ACQBULK）之前只能做權重的非同步複製。
#
# 用法：
#   sh llm/scripts/host/pdl_sass_check.sh [--out <目錄>]       用 nvcc 把兩個核心各自編成 sm_120 再檢查
#   sh llm/scripts/host/pdl_sass_check.sh --cubin <ops_x.cubin> 檢查現成的 cubin
#   sh llm/scripts/host/pdl_sass_check.sh --parse <sass 文字檔>  只分析 cuobjdump -sass 的輸出
#   sh llm/scripts/host/pdl_sass_check.sh -h
#
# 每個允許清單裡的核心都要符合：
#   1. 至少有一個 ACQBULK。
#   2. 第一個 ACQBULK 之前，存取全域記憶體的指令只有 LDGSTS（cp.async）與 UBLKCP
#      （cp.async.bulk），也就是 x_mv_ring.h 在等待之前發出的權重複製；
#      沒有 LDG、STG、LD、ST、ATOM、ATOMG、RED、SULD、SUST。
#   3. 第一個 ACQBULK 之前的分支，目標都不在它之後（不能跳過等待）；
#      之後的分支，目標都不在它之前（不能繞回等待之前）。
# 這是靜態檢查：只看指令的線性順序與分支目標，不證明執行期的行為。
# 權重在等待之前讀，所以「前一個核心不寫權重」是轉接層那邊的前提（kuda_cuda.c 的 PDL 說明）。
#
# 環境變數：NVCC（預設 nvcc）、CUOBJDUMP（預設 nvcc 同目錄的 cuobjdump）、CUDA_ARCH（預設 sm_120）、
#           PDL_KERNELS（預設 "x_q4k_mv x_q6k_mv"，要和 kuda_cuda.c 的 g_pdl_names 相同）。
# 沒有 nvcc 或 cuobjdump 時印出「略過」並以結束碼 0 結束。產物只寫進 --out
# （預設 projects/llm/build/pdl_sass_check；git 不追蹤）。
#
# 結束碼：0 通過（或略過）；1 檢查不通過、建置或 cuobjdump 失敗；2 用法錯誤。

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
LLM=$(cd "$SCRIPT_DIR/../.." && pwd)
PROJS=$(dirname "$LLM")
XOPS=$PROJS/kuda/experimental/ops
NVCC=${NVCC:-nvcc}
CUDA_ARCH=${CUDA_ARCH:-sm_120}
PDL_KERNELS=${PDL_KERNELS:-x_q4k_mv x_q6k_mv}
OUT=$LLM/build/pdl_sass_check
CUBIN=
PARSE=

usage() { sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case $1 in
        --out) [ $# -ge 2 ] || { usage >&2; exit 2; }; OUT=$2; shift 2 ;;
        --cubin) [ $# -ge 2 ] || { usage >&2; exit 2; }; CUBIN=$2; shift 2 ;;
        --parse) [ $# -ge 2 ] || { usage >&2; exit 2; }; PARSE=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "不認得的參數：$1" >&2; usage >&2; exit 2 ;;
    esac
done

# check_sass <sass 檔>：印出每個核心的結果；全部通過時結束碼 0
check_sass() {
    awk -v kernels="$PDL_KERNELS" '
    function hex(s,   i, c, v) {
        sub(/^0x/, "", s); v = 0
        for (i = 1; i <= length(s); i++) {
            c = index("0123456789abcdef", tolower(substr(s, i, 1)))
            if (c == 0) return -1
            v = v * 16 + c - 1
        }
        return v
    }
    function finish(   k) {
        if (fn == "" || !(fn in want)) return
        seen[fn] = 1
        k = "  " fn "："
        if (wait_at < 0) { print k "不通過，沒有 ACQBULK（griddepcontrol.wait）"; bad = 1; return }
        if (pre_bad != "") { print k "不通過，等待之前有 " pre_bad; bad = 1; return }
        if (skip != "") { print k "不通過，" skip; bad = 1; return }
        print k "通過（ACQBULK 在 0x" sprintf("%x", wait_at) "；之前的全域存取只有 " npre " 個非同步權重複製）"
    }
    BEGIN { n = split(kernels, a, " "); for (i = 1; i <= n; i++) want[a[i]] = 1; fn = "" }
    /Function : / {
        finish()
        fn = $NF; wait_at = -1; pre_bad = ""; skip = ""; npre = 0; nb = 0
        next
    }
    fn == "" { next }
    /\/\*[0-9a-f]+\*\// {
        addr = $0; sub(/^[^\/]*\/\*/, "", addr); sub(/\*\/.*/, "", addr); addr = hex(addr)
        ins = $0; sub(/^[^\/]*\/\*[0-9a-f]+\*\/[ \t]*/, "", ins); sub(/[ \t]*;.*/, "", ins)
        sub(/^@!?U?P[0-9T]+[ \t]+/, "", ins)
        op = ins; sub(/[ \t].*/, "", op); base = op; sub(/\..*/, "", base)
        if (base == "ACQBULK" && wait_at < 0) {
            wait_at = addr
            for (j = 1; j <= nb; j++)
                if (bt[j] > wait_at && skip == "")
                    skip = sprintf("0x%x 的分支跳到等待之後（0x%x）", bf[j], bt[j])
            next
        }
        if (base == "BRA" || base == "BRX" || base == "JMP" || base == "CALL") {
            t = ins; if (match(t, /0x[0-9a-f]+/)) {
                t = hex(substr(t, RSTART, RLENGTH))
                if (wait_at < 0) { nb++; bf[nb] = addr; bt[nb] = t }
                else if (t < wait_at && skip == "")
                    skip = sprintf("0x%x 的分支繞回等待之前（0x%x）", addr, t)
            }
        }
        if (wait_at < 0) {
            if (base == "LDGSTS" || base == "UBLKCP") npre++
            else if (base ~ /^(LDG|STG|LD|ST|ATOM|ATOMG|RED|SULD|SUST|SUATOM|SURED)$/ && pre_bad == "")
                pre_bad = sprintf("%s（0x%x）", op, addr)
        }
    }
    END {
        finish()
        for (k in want) if (!(k in seen)) { print "  " k "：不通過，機器碼裡找不到這個核心"; bad = 1 }
        exit bad
    }' "$1"
}

if [ -n "$PARSE" ]; then
    [ -r "$PARSE" ] || { echo "讀不到 $PARSE" >&2; exit 2; }
    echo "PDL 機器碼檢查（$PARSE）"
    if check_sass "$PARSE"; then echo "結果：通過"; exit 0; fi
    echo "結果：不通過"; exit 1
fi

CUOBJDUMP=${CUOBJDUMP:-}
if [ -z "$CUOBJDUMP" ]; then
    NV=$(command -v "$NVCC" 2>/dev/null || true)
    if [ -n "$NV" ] && [ -x "$(dirname "$NV")/cuobjdump" ]; then
        CUOBJDUMP=$(dirname "$NV")/cuobjdump
    else
        CUOBJDUMP=cuobjdump
    fi
fi
if ! command -v "$CUOBJDUMP" > /dev/null 2>&1; then
    echo "略過：找不到 cuobjdump（需要 CUDA Toolkit；不需要顯卡）"; exit 0
fi
mkdir -p "$OUT" || { echo "無法建立輸出目錄 $OUT" >&2; exit 1; }
: > "$OUT/all.sass"
if [ -n "$CUBIN" ]; then
    "$CUOBJDUMP" -sass "$CUBIN" > "$OUT/all.sass" 2> "$OUT/cuobjdump.log" \
        || { echo "cuobjdump 失敗，見 $OUT/cuobjdump.log" >&2; exit 1; }
else
    if ! command -v "$NVCC" > /dev/null 2>&1; then
        echo "略過：找不到 nvcc（需要 CUDA Toolkit；不需要顯卡）"; exit 0
    fi
    for k in $PDL_KERNELS; do
        [ -f "$XOPS/$k.cu" ] || { echo "找不到 $XOPS/$k.cu" >&2; exit 1; }
        $NVCC -arch="$CUDA_ARCH" -cubin -I"$XOPS" -o "$OUT/$k.cubin" "$XOPS/$k.cu" > "$OUT/$k.log" 2>&1 \
            || { echo "nvcc 編譯 $k.cu 失敗，見 $OUT/$k.log" >&2; exit 1; }
        "$CUOBJDUMP" -sass "$OUT/$k.cubin" >> "$OUT/all.sass" 2>> "$OUT/cuobjdump.log" \
            || { echo "cuobjdump 失敗，見 $OUT/cuobjdump.log" >&2; exit 1; }
    done
fi
echo "PDL 機器碼檢查（$CUDA_ARCH；$OUT/all.sass）"
if check_sass "$OUT/all.sass"; then echo "結果：通過"; exit 0; fi
echo "結果：不通過"; exit 1
