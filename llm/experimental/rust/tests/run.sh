#!/bin/sh
# run.sh - Rust 工作區（llm/experimental/rust）的全部離線測試：先 fnet，再 kuda-cuda。
#
# 用法：sh llm/experimental/rust/tests/run.sh [--cc <C 編譯器>] [--quick]
#   --quick  fnet 的差分測試縮小規模；提交前不要加
#
# 依序：用 formula 模組的 C 原始碼編出 fnetc，執行 fnet/tests/run.sh（和 fnetc 差分比對），
# 再執行 kuda-cuda/tests/run.sh（對會執行的假驅動比對 C 轉接層與 Rust 層）。不需要顯卡。
#
# 環境變數：RUST_TESTS_OUT 輸出目錄（預設 projects/llm/build/rust_tests）；
#           EWOKOS_SYS 主倉庫的 system 目錄（kuda-cuda 的引擎比對需要它）。
# 最後一行：rust: N passed, M failed, K skipped
# 結束碼：0 全部通過（K 大於 0 時有小項略過，會印出以「略過」開頭的行）；1 有失敗；
#         2 用法錯誤；4 缺少 cargo 或 C 編譯器，什麼都沒有檢查。
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
WS=$(dirname "$HERE")
PROJS=$(cd "$WS/../../.." && pwd)
CC=${CC:-cc}
QUICK=
while [ $# -gt 0 ]; do
    case $1 in
        --cc) [ $# -ge 2 ] || { echo "--cc 後面要接編譯器" >&2; exit 2; }; CC=$2; shift 2 ;;
        --quick) QUICK=--quick; shift ;;
        *) echo "用法：sh $0 [--cc <C 編譯器>] [--quick]" >&2; exit 2 ;;
    esac
done
export CC
for t in cargo "$CC"; do
    command -v "$t" > /dev/null 2>&1 || {
        echo "略過：沒有 $t，Rust 工作區沒有檢查"
        exit 4
    }
done
OUT=${RUST_TESTS_OUT:-$PROJS/llm/build/rust_tests}
mkdir -p "$OUT" || exit 1
OUT=$(cd "$OUT" && pwd)
P=0; F=0; K=0

# add <passed> <failed> <skipped>
add() { P=$((P + $1)); F=$((F + $2)); K=$((K + $3)); }

echo "== [fnet] formula 模組的 Rust 執行環境 =="
FM=$PROJS/llm/experimental/formula
# shellcheck disable=SC2086
if $CC -std=gnu99 -O2 -ffp-contract=off -I"$FM/include" "$FM/bin/fnetc.c" "$FM"/src/*.c -lm -o "$OUT/fnetc" \
        > "$OUT/fnetc_build.log" 2>&1; then
    CARGO_TARGET_DIR=$OUT/target sh "$WS/fnet/tests/run.sh" "$OUT/fnetc" --cc "$CC" --out "$OUT/fnet" $QUICK \
        > "$OUT/fnet.log" 2>&1
    rc=$?
    cat "$OUT/fnet.log"
    p=$(grep -c '^  通過  ' "$OUT/fnet.log"); f=$(grep -c '^  失敗  ' "$OUT/fnet.log")
    k=$(grep -c '^  略過  ' "$OUT/fnet.log")
    # the script's own verdict wins over its rows
    if [ "$rc" -ne 0 ] && [ "$f" -eq 0 ]; then f=1; echo "  失敗  fnet/tests/run.sh 的結束碼 $rc"; fi
    if [ "$rc" -eq 0 ] && [ "$p" -eq 0 ]; then f=1; echo "  失敗  fnet/tests/run.sh 沒有任何通過的項目"; fi
    add "$p" "$f" "$k"
    [ "$k" -eq 0 ] || grep '^  略過  ' "$OUT/fnet.log" | sed 's/^  /fnet：/; s/^fnet：略過/略過  fnet：/'
else
    echo "  失敗  fnetc 建置（$OUT/fnetc_build.log）"
    add 0 1 0
fi

echo
echo "== [kuda-cuda] RTX 5090 驅動轉接層的 Rust 版 =="
KUDA_CUDA_OUT=$OUT/kuda_cuda sh "$WS/kuda-cuda/tests/run.sh" "$PROJS" > "$OUT/kuda_cuda.log" 2>&1
rc=$?
cat "$OUT/kuda_cuda.log"
if [ "$rc" -eq 4 ]; then
    add 0 0 1
else
    s=$(grep '^kuda_cuda: [0-9]* passed, [0-9]* failed$' "$OUT/kuda_cuda.log" | tail -1)
    p=$(printf '%s\n' "$s" | awk '{ print $2 + 0 }'); f=$(printf '%s\n' "$s" | awk '{ print $4 + 0 }')
    if [ -z "$s" ] || { [ "$rc" -ne 0 ] && [ "$f" -eq 0 ]; }; then
        f=$((f + 1)); echo "  失敗  kuda-cuda/tests/run.sh 的結束碼 $rc，摘要行「$s」"
    fi
    add "$p" "$f" "$(grep -c '^略過' "$OUT/kuda_cuda.log")"
fi

echo
echo "rust: $P passed, $F failed, $K skipped"
[ "$F" -eq 0 ]
