#!/bin/sh
# bench.sh - 量 formula 模組在這台主機上每次求值的時間：程式庫的 fnet_eval，以及
# fnet_emit_c 產生的直線程式碼。只代表執行它的這台主機，不能拿來推論其他機器。
#
# 用法：sh llm/experimental/formula/bench.sh [--cc <編譯器>] [--iters N] [--out <目錄>]
#   --cc     C 編譯器（預設 $CC，再不然 cc）；可以含參數，例如「gcc -march=native」
#   --iters  每一列的求值次數（預設 2000000）
#   --out    建置與暫存目錄（預設 llm/build/formula_bench，git 不追蹤）
#
# 量的形狀（每個子表的閘都有 4 項）：
#   16 輸入 → 1 輸出、16 輸入 → 9 輸出：8 個子表，depth 4，support 4
#   64 輸入 → 3 輸出：16 個子表，depth 6，support 8
# 每種形狀量兩種算術：分開的乘法與加法、融合乘加。融合乘加只在這台主機有 FMA 指令時量
# （x86-64：/proc/cpuinfo 有 fma，編譯時加 -mfma；aarch64：一律有）；否則那幾列寫「略過」。
# 融合乘加列的 fnet_eval 用另一個加了 -mfma 編譯的 fnetc 量（不加的話 fmaf 是函式庫呼叫）。
# 產生的程式碼用 -O2 -ffp-contract=off 編譯（和測試一樣）；計時迴圈把每個輸出都加進校驗值。
#
# 結束碼：0 成功；1 建置或執行失敗；2 用法錯誤。
set -u

MOD_DIR=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$MOD_DIR/../../.." && pwd)
CCX=${CC:-cc}
ITERS=2000000
OUT=$PROJS/llm/build/formula_bench

usage() {
    echo "用法：sh $0 [--cc <編譯器>] [--iters N] [--out <目錄>]" >&2
    exit 2
}

while [ $# -gt 0 ]; do
    case $1 in
        --cc) [ $# -ge 2 ] || usage; CCX=$2; shift 2 ;;
        --iters) [ $# -ge 2 ] || usage; ITERS=$2; shift 2 ;;
        --out) [ $# -ge 2 ] || usage; OUT=$2; shift 2 ;;
        -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) usage ;;
    esac
done
case $ITERS in ''|*[!0-9]*) echo "bench.sh：--iters 要是正整數" >&2; exit 2 ;; esac
[ "$ITERS" -gt 0 ] || { echo "bench.sh：--iters 要是正整數" >&2; exit 2; }

mkdir -p "$OUT" || { echo "bench.sh：無法建立 $OUT" >&2; exit 1; }
OUT=$(cd "$OUT" && pwd)

FMA_FLAG=none
case $(uname -m 2>/dev/null) in
    x86_64|amd64)
        if grep -qw fma /proc/cpuinfo 2>/dev/null; then FMA_FLAG=-mfma; fi ;;
    aarch64|arm64) FMA_FLAG= ;;
esac

echo "== formula 求值時間（只代表這台主機：$(uname -m 2>/dev/null)，編譯器「$CCX」） =="
# fnetc for the separate rows; fnetc_fma (built with the FMA flag, so that
# fmaf is one instruction instead of a libm call) for the FMA rows.
# shellcheck disable=SC2086
$CCX -std=gnu99 -O2 -Wall -Wextra -I"$MOD_DIR/include" "$MOD_DIR"/bin/fnetc.c "$MOD_DIR"/src/*.c \
    -lm -o "$OUT/fnetc" > "$OUT/fnetc.cc.log" 2>&1 || {
    echo "bench.sh：建置 fnetc 失敗（記錄：$OUT/fnetc.cc.log）" >&2
    exit 1
}
if [ "$FMA_FLAG" != none ]; then
    # shellcheck disable=SC2086
    $CCX -std=gnu99 -O2 $FMA_FLAG -Wall -Wextra -I"$MOD_DIR/include" "$MOD_DIR"/bin/fnetc.c \
        "$MOD_DIR"/src/*.c -lm -o "$OUT/fnetc_fma" > "$OUT/fnetc_fma.cc.log" 2>&1 || {
        echo "bench.sh：建置 fnetc_fma 失敗（記錄：$OUT/fnetc_fma.cc.log）" >&2
        exit 1
    }
fi

cat > "$OUT/harness.c" <<'EOF'
/* Times the generated function bm(x, y) on 256 fixed input vectors. */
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
    /* every output feeds the checksum, so no output can be optimised away */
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
printf '%-26s %-12s %18s %18s\n' "形狀" "算術" "fnet_eval ns/次" "產生的程式 ns/次"
for shape in "16 1 8 4 4" "16 9 8 4 4" "64 3 16 6 8"; do
    # shellcheck disable=SC2086
    set -- $shape
    n=$1 k=$2 m=$3 d=$4 s=$5
    model=$OUT/m_${n}_${k}.fnet
    "$OUT/fnetc" gen --inputs "$n" --outputs "$k" --tables "$m" --gates "$d" --support "$s" \
        --gate-nnz 4 --seed 1 -o "$model" > /dev/null || { STATUS=1; continue; }
    label="$n→$k（M=$m D=$d S=$s）"
    for mode in sep fma; do
        fopt= cflag= tool=$OUT/fnetc
        if [ $mode = fma ]; then
            if [ "$FMA_FLAG" = none ]; then
                printf '%-26s %-12s %18s %18s\n' "$label" "融合乘加" "略過" "略過（沒有 FMA）"
                continue
            fi
            fopt=--fma cflag=$FMA_FLAG tool=$OUT/fnetc_fma
        fi
        # shellcheck disable=SC2086
        lib=$("$tool" bench "$model" --iters "$ITERS" $fopt | sed -n 's/.*每次 \([0-9.]*\) ns.*/\1/p')
        # shellcheck disable=SC2086
        if "$OUT/fnetc" emit "$model" -o "$OUT/bm.h" --name bm $fopt > /dev/null &&
            $CCX -std=gnu99 -O2 -ffp-contract=off $cflag -DNX="$n" -DNY="$k" -I"$OUT" \
                "$OUT/harness.c" -o "$OUT/harness" > "$OUT/harness.cc.log" 2>&1; then
            gen=$("$OUT/harness" "$ITERS" | cut -d' ' -f1)
        else
            gen="失敗"
            STATUS=1
        fi
        [ -n "$lib" ] || { lib="失敗"; STATUS=1; }
        printf '%-26s %-12s %18s %18s\n' "$label" "$([ $mode = fma ] && echo 融合乘加 || echo 分開乘加)" "$lib" "$gen"
    done
done
echo "注意：每一列各量 $ITERS 次（256 組固定的輸入輪流用），只是這台主機上這一次執行的結果。"
exit $STATUS
