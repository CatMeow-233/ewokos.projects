#!/bin/sh
# bench.sh - 在同一次執行裡輪流量 formula 模組的 fnet_eval、fnet_emit_c 產生的 C 程式碼與
# Rust 執行環境 fnet-rs（每個可用路徑的單筆與批次），每格取多輪的最小值與最大值。
# 只代表執行它的這台主機，不能拿來推論其他機器。
#
# 用法：sh llm/experimental/rust/fnet/bench.sh [--cc <編譯器>] [--iters N] [--rounds R]
#                                              [--batch B] [--out <目錄>]
#   --cc      C 編譯器（預設 $CC，再不然 cc）；旗標與 formula/bench.sh 相同：
#             fnetc 用 -std=gnu99 -O2（融合乘加列另建一個加 -mfma 的 fnetc），
#             產生的程式碼用 -O2 -ffp-contract=off（融合乘加列加 -mfma）
#   --iters   每一格的求值次數（預設 300000）
#   --rounds  輪數（預設 5）；每輪把每一格各量一次，最後印最小值–最大值
#   --batch   fnet-rs 批次的筆數（預設 4096）
#   --out     建置與暫存目錄（預設 llm/build/fnet_rs_bench，git 不追蹤）；
#             cargo 的 target 目錄預設 llm/build/rust_target（可用 CARGO_TARGET_DIR 改）
#
# 形狀與 formula/bench.sh 相同（每個閘 4 項）：16→1、16→9（M=8 D=4 S=4）、64→3（M=16 D=6 S=8）。
# 結束碼：0 成功；1 建置或執行失敗；2 用法錯誤。
set -u

CRATE=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$CRATE/../../../.." && pwd)
FORMULA=$PROJS/llm/experimental/formula
CCX=${CC:-cc}
ITERS=300000
ROUNDS=5
BATCH=4096
OUT=$PROJS/llm/build/fnet_rs_bench

usage() {
    echo "用法：sh $0 [--cc <編譯器>] [--iters N] [--rounds R] [--batch B] [--out <目錄>]" >&2
    exit 2
}

while [ $# -gt 0 ]; do
    case $1 in
        --cc) [ $# -ge 2 ] || usage; CCX=$2; shift 2 ;;
        --iters) [ $# -ge 2 ] || usage; ITERS=$2; shift 2 ;;
        --rounds) [ $# -ge 2 ] || usage; ROUNDS=$2; shift 2 ;;
        --batch) [ $# -ge 2 ] || usage; BATCH=$2; shift 2 ;;
        --out) [ $# -ge 2 ] || usage; OUT=$2; shift 2 ;;
        -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) usage ;;
    esac
done
for v in "$ITERS" "$ROUNDS" "$BATCH"; do
    case $v in ''|*[!0-9]*) echo "bench.sh：--iters、--rounds、--batch 要是正整數" >&2; exit 2 ;; esac
    [ "$v" -gt 0 ] || { echo "bench.sh：--iters、--rounds、--batch 要是正整數" >&2; exit 2; }
done
[ -d "$FORMULA/src" ] || { echo "bench.sh：找不到 formula 模組（$FORMULA）" >&2; exit 1; }
command -v cargo > /dev/null 2>&1 || { echo "bench.sh：找不到 cargo" >&2; exit 1; }

mkdir -p "$OUT" || { echo "bench.sh：無法建立 $OUT" >&2; exit 1; }
OUT=$(cd "$OUT" && pwd)
: "${CARGO_TARGET_DIR:=$PROJS/llm/build/rust_target}"
export CARGO_TARGET_DIR

FMA_FLAG=none
case $(uname -m 2>/dev/null) in
    x86_64|amd64)
        if grep -qw fma /proc/cpuinfo 2>/dev/null; then FMA_FLAG=-mfma; fi ;;
    aarch64|arm64) FMA_FLAG= ;;
esac

echo "== formula 與 fnet-rs 求值時間（只代表這台主機：$(uname -m 2>/dev/null)，編譯器「$CCX」） =="
# shellcheck disable=SC2086
$CCX -std=gnu99 -O2 -Wall -Wextra -I"$FORMULA/include" "$FORMULA"/bin/fnetc.c "$FORMULA"/src/*.c \
    -lm -o "$OUT/fnetc" > "$OUT/fnetc.cc.log" 2>&1 || {
    echo "bench.sh：建置 fnetc 失敗（記錄：$OUT/fnetc.cc.log）" >&2
    exit 1
}
if [ "$FMA_FLAG" != none ]; then
    # shellcheck disable=SC2086
    $CCX -std=gnu99 -O2 $FMA_FLAG -Wall -Wextra -I"$FORMULA/include" "$FORMULA"/bin/fnetc.c \
        "$FORMULA"/src/*.c -lm -o "$OUT/fnetc_fma" > "$OUT/fnetc_fma.cc.log" 2>&1 || {
        echo "bench.sh：建置 fnetc_fma 失敗（記錄：$OUT/fnetc_fma.cc.log）" >&2
        exit 1
    }
fi
(cd "$CRATE" && cargo build --release --offline -j 2 --bin fnet-rs) > "$OUT/cargo.log" 2>&1 || {
    echo "bench.sh：建置 fnet-rs 失敗（記錄：$OUT/cargo.log）" >&2
    exit 1
}
RS=$CARGO_TARGET_DIR/release/fnet-rs

# The harness of formula/bench.sh: times bm(x, y) on 256 fixed inputs.
cat > "$OUT/harness.c" <<'EOF'
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "bm.h"

static float xs[256][NX];

int main(int argc, char **argv)
{
    long iters = argc > 1 ? atol(argv[1]) : 1000000, it;
    unsigned long long st = 12345;
    struct timespec a, b;
    double sink = 0, ns;
    float y[NY];
    int i, j;

    for (i = 0; i < 256; i++)
        for (j = 0; j < NX; j++) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            xs[i][j] = (float)((long)(st >> 40) - 8388608L) * (1.0f / 8388608.0f);
        }
    for (it = 0; it < 1000; it++)
        bm(xs[it & 255], y);
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (it = 0; it < iters; it++) {
        bm(xs[it & 255], y);
        for (j = 0; j < NY; j++)
            sink += y[j];
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    ns = ((double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec)) / (double)iters;
    printf("%.1f %g\n", ns, sink);
    return 0;
}
EOF

STATUS=0
RES=$OUT/results.txt
: > "$RES"
SHAPES="16:1:8:4:4 16:9:8:4:4 64:3:16:6:8"
for shape in $SHAPES; do
    IFS=: read -r n k m d s <<EOF2
$shape
EOF2
    "$OUT/fnetc" gen --inputs "$n" --outputs "$k" --tables "$m" --gates "$d" --support "$s" \
        --gate-nnz 4 --seed 1 -o "$OUT/m_${n}_${k}.fnet" > /dev/null || STATUS=1
    for mode in sep fma; do
        fopt= cflag=
        if [ $mode = fma ]; then
            [ "$FMA_FLAG" = none ] && continue
            fopt=--fma cflag=$FMA_FLAG
        fi
        # shellcheck disable=SC2086
        if "$OUT/fnetc" emit "$OUT/m_${n}_${k}.fnet" -o "$OUT/bm.h" --name bm $fopt > /dev/null &&
            $CCX -std=gnu99 -O2 -ffp-contract=off $cflag -DNX="$n" -DNY="$k" -I"$OUT" \
                "$OUT/harness.c" -o "$OUT/harness_${n}_${k}_$mode" > "$OUT/harness.cc.log" 2>&1; then :
        else
            echo "bench.sh：建置產生的程式碼失敗（記錄：$OUT/harness.cc.log）" >&2
            STATUS=1
        fi
    done
done

r=1
while [ "$r" -le "$ROUNDS" ]; do
    for shape in $SHAPES; do
        IFS=: read -r n k m d s <<EOF2
$shape
EOF2
        model=$OUT/m_${n}_${k}.fnet
        for mode in sep fma; do
            fopt= tool=$OUT/fnetc
            if [ $mode = fma ]; then
                [ "$FMA_FLAG" = none ] && continue
                fopt=--fma tool=$OUT/fnetc_fma
            fi
            # shellcheck disable=SC2086
            v=$("$tool" bench "$model" --iters "$ITERS" $fopt | sed -n 's/.*每次 \([0-9.]*\) ns.*/\1/p')
            [ -n "$v" ] && echo "$n:$k $mode fnet_eval $v" >> "$RES"
            if [ -x "$OUT/harness_${n}_${k}_$mode" ]; then
                v=$("$OUT/harness_${n}_${k}_$mode" "$ITERS" | cut -d' ' -f1)
                [ -n "$v" ] && echo "$n:$k $mode emit_c $v" >> "$RES"
            fi
            # shellcheck disable=SC2086
            "$RS" bench "$model" --iters "$ITERS" --batch "$BATCH" --repeat 1 --raw $fopt |
                awk -v key="$n:$k $mode" '$1 == "raw" { print key, "rs_" $2 "_單筆", $3; print key, "rs_" $2 "_批次", $5 }' >> "$RES" ||
                STATUS=1
        done
    done
    r=$((r + 1))
done

printf '%-8s %-8s %-20s %22s\n' "形狀" "算術" "實作" "ns/次 最小–最大"
awk '{ key = $1 " " $2 " " $3; v = $4 + 0
       if (!(key in mn)) { order[++no] = key; mn[key] = v; mx[key] = v }
       if (v < mn[key]) mn[key] = v
       if (v > mx[key]) mx[key] = v }
     END { for (i = 1; i <= no; i++) { split(order[i], f, " ")
             printf "%-8s %-8s %-20s %10.1f – %-10.1f\n", f[1], (f[2] == "fma" ? "融合" : "分開"), f[3], mn[order[i]], mx[order[i]] } }' "$RES"
echo "注意：$ROUNDS 輪、每格 $ITERS 次；fnet_eval 與產生的程式碼每次一筆（256 組固定輸入輪流），"
echo "fnet-rs 的「批次」是 $BATCH 筆一次呼叫、換算成每筆的時間。只代表這台主機這一次執行；主機忙碌時數字會變大。"
exit $STATUS
