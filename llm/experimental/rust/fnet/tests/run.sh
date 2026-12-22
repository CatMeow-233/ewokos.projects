#!/bin/sh
# run.sh - fnet（Rust 執行環境）的完整測試：和 C 的 fnetc 做差分測試，再加上 C 介面、clippy、
# AArch64 編譯檢查，需要時再跑變異測試。
#
# 用法：sh llm/experimental/rust/fnet/tests/run.sh <fnetc 的路徑> [--out <目錄>] [--quick]
#                                                  [--mutants] [--cc <C 編譯器>]
#   <fnetc>    建好的 fnetc（llm/experimental/formula/bin/fnetc.c），例如
#              cc -std=gnu99 -O2 -Illm/experimental/formula/include \
#                 llm/experimental/formula/bin/fnetc.c llm/experimental/formula/src/*.c -lm -o fnetc
#   --out      暫存目錄（預設 llm/build/fnet_rs_test，git 不追蹤）；cargo 的 target 目錄預設
#              llm/build/rust_target（可用 CARGO_TARGET_DIR 改）
#   --quick    差分測試縮小規模（60 個模型、3000 個變異檔），給開發時用；提交前不要加
#   --mutants  另外跑 tests/mutants.sh（每個變異體都要讓測試失敗；要幾分鐘）
#   --cc       編 C 介面測試用的編譯器（預設 $CC，再不然 cc）
#
# 各項：
#   cargo-test  cargo test --release（模組內測試、所有路徑對純量路徑、與 fnetc 的差分測試：
#               至少 300 個隨機模型的 eval 位元比對、至少 20000 個變異檔的載入比對、gen 比對）
#   c-abi       用 libfnet.a 與 formula 的 C 原始碼編 tests/c/abi_test.c 並執行
#   clippy      cargo clippy --all-targets -- -D warnings
#   aarch64     cargo check --target aarch64-unknown-linux-gnu（沒有裝這個目標時列為略過）
#   mutants     只有加 --mutants 時
# 結束碼：0 全部通過（略過的項目會列出）；1 有項目失敗；2 用法錯誤。
set -u

CRATE=$(cd "$(dirname "$0")/.." && pwd)
PROJS=$(cd "$CRATE/../../../.." && pwd)
FORMULA=$PROJS/llm/experimental/formula
OUT=$PROJS/llm/build/fnet_rs_test
CCX=${CC:-cc}
QUICK=0
MUTANTS=0
FNETC=

usage() {
    echo "用法：sh $0 <fnetc 的路徑> [--out <目錄>] [--quick] [--mutants] [--cc <C 編譯器>]" >&2
    exit 2
}

while [ $# -gt 0 ]; do
    case $1 in
        --out) [ $# -ge 2 ] || usage; OUT=$2; shift 2 ;;
        --cc) [ $# -ge 2 ] || usage; CCX=$2; shift 2 ;;
        --quick) QUICK=1; shift ;;
        --mutants) MUTANTS=1; shift ;;
        -h|--help) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) usage ;;
        *) [ -z "$FNETC" ] || usage; FNETC=$1; shift ;;
    esac
done
[ -n "$FNETC" ] || usage
[ -x "$FNETC" ] || { echo "run.sh：$FNETC 不是可執行檔" >&2; exit 2; }
FNETC=$(cd "$(dirname "$FNETC")" && pwd)/$(basename "$FNETC")
command -v cargo > /dev/null 2>&1 || { echo "run.sh：找不到 cargo" >&2; exit 1; }
mkdir -p "$OUT/diff" || { echo "run.sh：無法建立 $OUT" >&2; exit 1; }
OUT=$(cd "$OUT" && pwd)
: "${CARGO_TARGET_DIR:=$PROJS/llm/build/rust_target}"
export CARGO_TARGET_DIR
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"

FAILS=0
SUMMARY=
note() { SUMMARY="$SUMMARY$1
"; }

step() {
    name=$1
    shift
    if "$@" > "$OUT/$name.log" 2>&1; then
        note "  通過  $name"
    else
        note "  失敗  $name（記錄：$OUT/$name.log）"
        FAILS=$((FAILS + 1))
    fi
}

cargo_test() {
    cd "$CRATE" || return 1
    if [ $QUICK = 1 ]; then
        FNET_DIFF_MODELS=60 FNET_DIFF_MUTANTS=3000 FNETC=$FNETC FNET_DIFF_OUT=$OUT/diff \
            cargo test --release --offline -- --test-threads=1 --nocapture
    else
        FNETC=$FNETC FNET_DIFF_OUT=$OUT/diff cargo test --release --offline -- --test-threads=1 --nocapture
    fi
}

c_abi() {
    cd "$CRATE" || return 1
    cargo build --release --offline --lib || return 1
    # shellcheck disable=SC2086
    $CCX -std=gnu99 -O2 -Wall -Wextra -I"$FORMULA/include" -I"$CRATE/include" \
        "$CRATE/tests/c/abi_test.c" "$FORMULA"/src/*.c "$CARGO_TARGET_DIR/release/libfnet.a" \
        -lpthread -ldl -lm -o "$OUT/abi_test" || return 1
    "$OUT/abi_test"
}

clippy() {
    cd "$CRATE" || return 1
    cargo clippy --offline --all-targets -- -D warnings
}

aarch64() {
    cd "$CRATE" || return 1
    cargo check --offline --all-targets --target aarch64-unknown-linux-gnu
}

echo "== fnet（Rust）測試：fnetc = $FNETC =="
step cargo-test cargo_test
if [ -d "$FORMULA/src" ]; then
    step c-abi c_abi
else
    note "  略過  c-abi（找不到 $FORMULA）"
fi
if cargo clippy --version > /dev/null 2>&1; then
    step clippy clippy
else
    note "  略過  clippy（沒有安裝 clippy）"
fi
if rustup target list --installed 2> /dev/null | grep -qx aarch64-unknown-linux-gnu; then
    step aarch64 aarch64
else
    note "  略過  aarch64（沒有安裝 aarch64-unknown-linux-gnu 目標）"
fi
if [ $MUTANTS = 1 ]; then
    step mutants sh "$CRATE/tests/mutants.sh" "$FNETC" --out "$OUT/mutants"
fi
printf '%s' "$SUMMARY"
grep -h -e "差分：" -e "C 介面測試：" "$OUT/cargo-test.log" "$OUT/c-abi.log" 2> /dev/null |
    sed -e 's/^test [a-z_]* \.\.\. //' -e 's/^/  /'
if [ $FAILS -eq 0 ]; then
    echo "結果：通過"
    exit 0
fi
echo "結果：$FAILS 項失敗"
exit 1
