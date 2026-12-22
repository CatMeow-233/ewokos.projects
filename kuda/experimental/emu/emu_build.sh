#!/bin/sh
# emu_build.sh - 用主機的 C++ 編譯器建置 SIMT 模擬器的測試程式。
#
# 用法：sh kuda/experimental/emu/emu_build.sh <輸出目錄> [測試檔...]
#   沒給測試檔時建置 kuda/experimental/ops/tests/test_*.cpp（照慣例找到，不必登記）。
#   每個測試檔 test_<名稱>.cpp 建成 <輸出目錄>/test_<名稱>；它最後要印出
#   「<名稱>: N passed, M failed」。
#
# 做的事：
#   1. 找 C++ 編譯器：CXX；沒設時由 CC 推導（gcc → g++、clang → clang++、cc → c++、
#      gcc-13 → g++-13、clang-18 → clang++-18，CC 裡的參數一起帶上）；推導的名稱找不到時
#      印一行注意，再依序試 c++、g++、clang++。都沒有時在狀態檔寫一行「-|skip|<原因>」，結束碼 0。
#   2. 把 kuda/libs/kuda/ops/ 的 .cu 與 .h 複製到 <輸出目錄>/stable/，複製時拿掉
#      「#define 名稱(...) asm volatile(...)」這種內嵌組合語言的巨集定義（主機編譯器
#      不能組譯 PTX）；測試要模擬穩定核心時，自己先定義這些巨集（用 x_gpu.h 的
#      x_mma_* 等函式），再 #include "stable/<檔名>.cu"。上游的檔本身不動。
#   3. 每個測試檔各自編譯（C++17、-ffp-contract=off、-DKUDA_EMU），結果寫進
#      <輸出目錄>/emu.status：「test_<名稱>|ok|」或「test_<名稱>|fail|<原因>」；
#      編譯記錄在 <輸出目錄>/logs/test_<名稱>.log。
#
# 環境變數：CXX、CC、EMU_OPT（最佳化旗標，預設 -O2）、CXXFLAGS_EXTRA（附加在最後）。
# 結束碼：0 全部建好，或沒有 C++ 編譯器（狀態檔有 skip 行）；1 有測試建置失敗；2 用法錯誤。
# 所有產出都在 <輸出目錄>（呼叫的人給的，例如 llm/build/ 底下），不寫進程式碼庫。

EMU_DIR=$(cd "$(dirname "$0")" && pwd)
KUDA=$(cd "$EMU_DIR/../.." && pwd)
OPS=$KUDA/libs/kuda/ops
XOPS=$KUDA/experimental/ops

if [ $# -lt 1 ] || [ -z "$1" ]; then
    echo "用法：sh $0 <輸出目錄> [測試檔...]" >&2
    exit 2
fi
OUT=$1
shift
mkdir -p "$OUT/logs" "$OUT/stable" || { echo "無法建立 $OUT" >&2; exit 2; }
OUT=$(cd "$OUT" && pwd)
case $OUT/ in
    "$KUDA"/*)
        echo "輸出目錄 $OUT 在 kuda/ 底下；建置產物只能放在 llm/build/ 或其他不受版本控制的目錄" >&2
        exit 2
        ;;
esac
ST=$OUT/emu.status
: > "$ST"

if [ $# -eq 0 ]; then
    for f in "$XOPS"/tests/test_*.cpp; do
        [ -f "$f" ] && set -- "$@" "$f"
    done
fi
for f in "$@"; do
    if [ ! -f "$f" ]; then
        echo "找不到測試檔 $f" >&2
        exit 2
    fi
    case ${f##*/} in
        test_*.cpp) ;;
        *) echo "測試檔要叫 test_<名稱>.cpp：$f" >&2; exit 2 ;;
    esac
done

# ---- 1. C++ compiler ---------------------------------------------------------
# CXX may carry arguments (like CC elsewhere): it is split on blanks.
pick_cxx() {
    if [ -n "${CXX:-}" ]; then
        echo "$CXX"
        return
    fi
    _c=${CC:-cc}
    set -- $_c
    _b=$1
    shift
    # versioned names: clang-18 -> clang++-18, gcc-13 -> g++-13
    _v=${_b##*-}
    _p=${_b%-*}
    case $_b in
        *clang) _g="${_b}++" ;;
        *gcc) _g="${_b%gcc}g++" ;;
        *clang-[0-9]*) _g="${_p}++-$_v" ;;
        *gcc-[0-9]*) _g="${_p%gcc}g++-$_v" ;;
        *cc) _g="${_b%cc}c++" ;;
        *) _g= ;;
    esac
    # the arguments of CC go along with the derived name
    if [ -n "$_g" ] && $_g --version > /dev/null 2>&1; then
        echo "$_g${*:+ $*}"
        return
    fi
    if [ -n "$_g" ]; then
        echo "注意：由 CC=$_c 推導的 C++ 編譯器 $_g 找不到，改試 c++、g++、clang++（模擬器測試可能用了和閘門不同的編譯器）" >&2
    else
        echo "注意：無法由 CC=$_c 推導 C++ 編譯器的名稱，改試 c++、g++、clang++（模擬器測試可能用了和閘門不同的編譯器）" >&2
    fi
    for _x in c++ g++ clang++; do
        if $_x --version > /dev/null 2>&1; then
            echo "$_x"
            return
        fi
    done
}
CXXC=$(pick_cxx)
if [ -z "$CXXC" ] || ! $CXXC --version > /dev/null 2>&1; then
    echo "-|skip|找不到 C++ 編譯器（試過 CXX、由 CC 推導的名稱、c++、g++、clang++）：模擬器測試沒有執行" >> "$ST"
    echo "略過：找不到 C++ 編譯器，模擬器測試沒有建置。"
    exit 0
fi
echo "C++ 編譯器：$CXXC（$($CXXC --version 2>/dev/null | sed -n 1p)）"

# ---- 2. filtered copies of the stable kernel sources -------------------------
# A macro whose definition starts "#define NAME(...) asm volatile(" (and runs
# on over backslash-continued lines) is dropped; nothing else changes.
for f in "$OPS"/*.cu "$OPS"/*.h; do
    [ -f "$f" ] || continue
    awk '
        skip {
            if ($0 !~ /\\$/) skip = 0
            next
        }
        /^[ \t]*#[ \t]*define[ \t]+[A-Za-z_][A-Za-z_0-9]*\(/ && /asm[ \t]+volatile/ {
            name = $0
            sub(/^[ \t]*#[ \t]*define[ \t]+/, "", name)
            sub(/\(.*/, "", name)
            print "/* emu: inline-asm macro " name " removed; the emulator test defines it */"
            if ($0 ~ /\\$/) skip = 1
            next
        }
        { print }
    ' "$f" > "$OUT/stable/${f##*/}" || { echo "無法寫入 $OUT/stable" >&2; exit 2; }
done

# ---- 3. tests --------------------------------------------------------------
OPT=${EMU_OPT:--O2}
NFAIL=0
for f in "$@"; do
    n=${f##*/}
    n=${n%.cpp}
    log=$OUT/logs/$n.log
    # shellcheck disable=SC2086
    if $CXXC -std=c++17 $OPT -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas \
        -DKUDA_EMU -I"$EMU_DIR" -I"$EMU_DIR/include" -I"$XOPS" -I"$OUT" \
        ${CXXFLAGS_EXTRA:-} -o "$OUT/$n" "$f" > "$log" 2>&1; then
        echo "$n|ok|" >> "$ST"
        echo "  通過  建置 $n"
    else
        echo "$n|fail|C++ 編譯失敗（記錄：$log）" >> "$ST"
        echo "  失敗  建置 $n（記錄：$log）"
        sed -n '1,15p' "$log" | sed 's/^/      /'
        NFAIL=$((NFAIL + 1))
    fi
done
[ "$NFAIL" -eq 0 ] || exit 1
exit 0
