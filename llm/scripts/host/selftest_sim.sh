#!/bin/sh
# selftest_sim.sh - 在 CPU 模擬上跑 llm --selftest，並和記錄下來的基準比對。
#
# 用法：sh llm/scripts/host/selftest_sim.sh [選項]
#   （不帶選項）    建置模擬版的 llm，跑自我測試，和基準比對
#   --update        跑完之後用這次的結果改寫基準檔（確認新結果是對的再用）
#   --image <路徑>  自我測試用的核心檔：目錄（預設 projects/kuda/cubin）、ops.cubin 或 ops.fatbin
#   --baseline <檔> 改用另一個基準檔（預設是同目錄的 selftest_sim.baseline）
#   --log <檔>      測試用：不建置也不執行，直接拿這份自我測試的輸出和基準比對
#   --selftest      驗證比對邏輯本身：用合成的輸出與基準（暫存目錄）跑各種會失敗與會通過的情況
#   -h, --help      顯示這段說明
#
# 比對規則（DESIGN 1.4）：
#   1. 輸出裡一定要有「selftest: N passed, M failed」這一行；
#   2. N 不得少於基準記錄的通過項數；
#   3. 這次失敗的項目必須是基準失敗項目的子集（不能有新的失敗）；
#   4. 輸出裡出現「load failed」一律算失敗；程式被訊號中止也算失敗。
#   基準裡失敗、這次卻通過的項目只列為「資訊」，並提示可以用 --update 更新基準。
#   失敗項目的鍵是「<區段標題> :: <檢查名稱>」，兩者裡的數字都換成 #。
#
# 結束碼：0 通過；1 退步（或拒絕用有問題的結果更新基準）；2 用法錯誤或基準檔有問題；
#         3 建置失敗；4 缺少前置條件（system 目錄或核心檔不存在）。
#
# 環境變數：CC（預設 cc）、HOST_OPT（預設 -O2）、CFLAGS_EXTRA、EWOKOS_SYS、
#           OUT_DIR（建置與執行的目錄，預設 projects/llm/build/selftest_sim）。
# 自我測試會在目前目錄寫暫存的 GGUF，所以一律在 $OUT_DIR/run 裡執行，不會寫進程式碼庫。

set -u
HOST_DIR=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$HOST_DIR/../../.." && pwd)
. "$HOST_DIR/targets.sh" || exit 2

usage() {
    sed -n '2,/^$/s/^# \{0,1\}//p' "$HOST_DIR/selftest_sim.sh"
}

# ---- --selftest: the comparator against synthetic logs (no build, no run) ----
selftest() {
    W=$(mktemp -d "${TMPDIR:-/tmp}/selftest_sim.XXXXXX") || exit 2
    trap 'rm -rf "$W"' EXIT
    cat > "$W/base.log" <<'EOF_LOG'
== famA F32: famA embd=256 L=2 heads=4/2 ==
  [PASS] logits pos 0 vs double ref         max_diff=1.000e-06 (tol 2.0e-03)
  [PASS] logits pos 1 vs double ref         max_diff=1.000e-06 (tol 2.0e-03)
  [PASS] greedy generate~=logits argmax
== famB F32: famB embd=256 L=8 heads=2/2 ==
  [FAIL] logits pos 0 vs double ref         max_diff=1.729e+00 (tol 2.0e-03)
  [FAIL] logits pos 1 vs double ref         max_diff=1.999e+00 (tol 2.0e-03)
  [PASS] batch==incr pos 1                  max_diff=0.000e+00 (tol 1.0e-05)
  [FAIL] token pos 3 vs ref argmax
selftest: 4 passed, 3 failed
EOF_LOG
    SPASS=0
    SFAIL=0
    run() { # <expected rc> <description> <log> [grep pattern that must appear]
        OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --baseline "$W/baseline" --log "$3" > "$W/out" 2>&1
        rc=$?
        if [ "$rc" = "$1" ] && { [ -z "${4:-}" ] || grep -q "$4" "$W/out"; }; then
            SPASS=$((SPASS + 1)); echo "  通過  $2（結束碼 ${rc}）"
        else
            SFAIL=$((SFAIL + 1)); echo "  失敗  $2（預期結束碼 ${1}，實際 ${rc}）"; sed 's/^/        /' "$W/out"
        fi
    }
    # mutate <name> <awk program>: derive a doctored log from base.log
    mutate() { awk "$2" "$W/base.log" > "$W/$1.log"; }

    if OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --update --baseline "$W/baseline" --log "$W/base.log" > "$W/out" 2>&1 \
            && grep -q '^passed 4$' "$W/baseline" && [ "$(grep -c '^fail ' "$W/baseline")" = 2 ]; then
        SPASS=$((SPASS + 1)); echo "  通過  --update 產生基準（passed 4、2 個失敗鍵）"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  --update 產生基準"; sed 's/^/        /' "$W/out" "$W/baseline" 2>/dev/null
    fi
    run 0 "和基準相同" "$W/base.log"
    mutate newkey '/greedy generate/ { sub(/PASS/, "FAIL") } /^selftest:/ { $0 = "selftest: 3 passed, 4 failed" } { print }'
    run 1 "新的失敗項目（通過數也少了）" "$W/newkey.log" "基準裡沒有的失敗項目"
    mutate swap '/famA/ { a = 1 } /famB/ { a = 0 } a && /logits pos 1/ { sub(/PASS/, "FAIL") } !a && /logits pos 1/ { sub(/FAIL/, "PASS") } { print }'
    run 1 "新的失敗項目（通過數不變）" "$W/swap.log" "基準裡沒有的失敗項目"
    mutate nosum '!/^selftest:/'
    run 1 "沒有摘要行" "$W/nosum.log" "摘要行"
    mutate loadfail '/^== famB/ { print "load failed: llm_selftest_famB.gguf"; next } { print }'
    run 1 "出現 load failed" "$W/loadfail.log" "load failed"
    mutate fewer '/^selftest:/ { $0 = "selftest: 3 passed, 3 failed" } { print }'
    run 1 "通過數少於基準" "$W/fewer.log" "少於基準"
    mutate better '/token pos 3/ { sub(/FAIL/, "PASS") } /^selftest:/ { $0 = "selftest: 5 passed, 2 failed" } { print }'
    run 0 "原本失敗的項目通過了（只列資訊）" "$W/better.log" "資訊.*--update"
    mutate renum '{ sub(/logits pos 0 vs double ref/, "logits pos 5 vs double ref") } { print }'
    run 0 "只有數字不同的失敗項目算同一個鍵" "$W/renum.log"
    cp "$W/baseline" "$W/baseline.keep"
    OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --update --baseline "$W/baseline" --log "$W/nosum.log" > "$W/out" 2>&1
    rc=$?
    if [ "$rc" = 1 ] && cmp -s "$W/baseline" "$W/baseline.keep"; then
        SPASS=$((SPASS + 1)); echo "  通過  有問題的結果不能拿來 --update（結束碼 1，基準沒動）"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  有問題的結果不能拿來 --update（結束碼 ${rc}）"
    fi
    echo "garbage line" >> "$W/baseline"
    run 2 "基準檔格式不對" "$W/base.log"
    echo
    echo "自我測試：通過 ${SPASS}、失敗 $SFAIL"
    [ "$SFAIL" -eq 0 ]
}

UPDATE=0
IMAGE=$HOST_KUDA/cubin
BASELINE=$HOST_DIR/selftest_sim.baseline
LOG=
while [ $# -gt 0 ]; do
    case $1 in
        --update) UPDATE=1 ;;
        --image|--baseline|--log)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "selftest_sim：$1 後面要接一個路徑" >&2
                exit 2
            fi
            case $1 in
                --image) IMAGE=$2 ;;
                --baseline) BASELINE=$2 ;;
                --log) LOG=$2 ;;
            esac
            shift
            ;;
        --selftest)
            echo "== selftest_sim.sh 自我測試（合成的輸出，不建置也不執行 llm）"
            selftest
            exit $?
            ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "selftest_sim：不認得的參數「$1」（用 --help 看用法）" >&2
            exit 2
            ;;
    esac
    shift
done

OUT_DIR=${OUT_DIR:-$HOST_LLM/build/selftest_sim}
mkdir -p "$OUT_DIR" || exit 2
OUT_DIR=$(cd "$OUT_DIR" && pwd)

# ---- 1. 取得自我測試的輸出 ----------------------------------------------------
RC=0
FROM_LOG=0
if [ -n "$LOG" ]; then
    FROM_LOG=1
    if [ ! -f "$LOG" ]; then
        echo "selftest_sim：找不到 --log 指定的檔案：$LOG" >&2
        exit 2
    fi
    echo "== 比對指定的輸出：$LOG"
else
    host_require_sys || exit 4
    if [ ! -e "$IMAGE" ]; then
        echo "selftest_sim：找不到核心檔：$IMAGE" >&2
        exit 4
    fi
    IMAGE=$(cd "$(dirname "$IMAGE")" && pwd)/$(basename "$IMAGE")

    echo "== 建置模擬版 llm（${CC}，${HOST_OPT}）→ $OUT_DIR/llm"
    if ! OUT_DIR=$OUT_DIR sh "$HOST_DIR/build.sh" sim llm > "$OUT_DIR/build.log" 2>&1; then
        echo "selftest_sim：建置失敗，完整紀錄在 $OUT_DIR/build.log" >&2
        grep -i "error\|undefined" "$OUT_DIR/build.log" | head -8 | sed 's/^/    /' >&2
        exit 3
    fi

    echo "== 執行 llm --selftest $IMAGE（目錄 $OUT_DIR/run）"
    mkdir -p "$OUT_DIR/run" || exit 2
    rm -f "$OUT_DIR/run"/llm_selftest_*.gguf
    LOG=$OUT_DIR/selftest.log
    (cd "$OUT_DIR/run" && "$OUT_DIR/llm" --selftest "$IMAGE") > "$LOG" 2>&1
    RC=$?
    echo "   輸出存在 $LOG（結束碼 $RC）"
fi

# ---- 2. 從輸出整理出摘要與失敗項目的鍵 ------------------------------------------
# Key = "<section header> :: <check label>", numbers replaced by '#'.  A
# "number" is a digit run (with optional fraction/exponent) that does not
# continue a word, so names like F32, Q4_K or gemma4 stay intact.
KEYS=$OUT_DIR/fail_keys.txt
awk '
/^== .* ==$/ { sec = substr($0, 4, length($0) - 6); next }
/^  \[FAIL\] / {
    l = substr($0, 10)
    sub(/ +max_diff=.*$/, "", l)
    sub(/ +$/, "", l)
    print (sec == "" ? "(no section)" : sec) " :: " l
}' "$LOG" |
    sed -E -e ':a' -e 's/(^|[^A-Za-z0-9_#.])[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?/\1#/' -e 'ta' |
    LC_ALL=C sort -u > "$KEYS"

SUMMARY=$(grep -E '^selftest: [0-9]+ passed, [0-9]+ failed$' "$LOG" | tail -n 1)
NPASS=
NFAIL=
if [ -n "$SUMMARY" ]; then
    NPASS=$(echo "$SUMMARY" | sed -E 's/^selftest: ([0-9]+) passed.*/\1/')
    NFAIL=$(echo "$SUMMARY" | sed -E 's/.* ([0-9]+) failed$/\1/')
fi

BAD=0
problem() { BAD=1; echo "  失敗  $1"; }

echo "== 檢查輸出"
if [ -z "$SUMMARY" ]; then
    problem "輸出裡沒有「selftest: N passed, M failed」摘要行（程式沒有跑完？）"
fi
if grep -q 'load failed' "$LOG"; then
    problem "輸出裡有「load failed」（模型載入失敗）："
    grep 'load failed' "$LOG" | head -3 | sed 's/^/          /'
fi
if [ "$RC" -ge 128 ]; then
    problem "llm 被訊號中止（結束碼 ${RC}）"
fi

# ---- 3a. --update：改寫基準 ---------------------------------------------------
if [ "$UPDATE" = 1 ]; then
    if [ "$BAD" = 1 ]; then
        echo "selftest_sim：這次的結果有問題，不能拿來當基準（基準檔沒有改動）。" >&2
        exit 1
    fi
    case $IMAGE in
        "$HOST_PROJS"/*) IMG_NOTE=${IMAGE#"$HOST_PROJS"/} ;;
        *) IMG_NOTE=$IMAGE ;;
    esac
    if [ "$FROM_LOG" = 1 ]; then IMG_NOTE="（不明：結果取自 --log 指定的輸出）"; fi
    TMPB=$BASELINE.tmp.$$
    {
        echo "# selftest_sim.baseline - CPU 模擬自我測試（llm --selftest）的基準。"
        echo "# 由 llm/scripts/host/selftest_sim.sh --update 產生，請不要手動修改。"
        echo "# 格式："
        echo "#   passed <N>   通過項數：之後的執行不得少於這個數"
        echo "#   failed <M>   失敗項數（僅供參考）"
        echo "#   fail <鍵>    已知的失敗項目，鍵是「<區段標題> :: <檢查名稱>」，數字換成 #；"
        echo "#                之後的失敗項目必須是這些的子集。依字典序排列。"
        echo "# 產生時的核心檔：$IMG_NOTE"
        echo "passed $NPASS"
        echo "failed $NFAIL"
        sed 's/^/fail /' "$KEYS"
    } > "$TMPB" && mv "$TMPB" "$BASELINE" || { rm -f "$TMPB"; echo "selftest_sim：寫不進 $BASELINE" >&2; exit 2; }
    echo "已更新基準：$BASELINE（通過 ${NPASS}、失敗 ${NFAIL}、已知失敗鍵 $(wc -l < "$KEYS" | tr -d ' ') 個）"
    exit 0
fi

# ---- 3b. 和基準比對 -----------------------------------------------------------
if [ ! -f "$BASELINE" ]; then
    echo "selftest_sim：找不到基準檔 $BASELINE（第一次請用 --update 產生）" >&2
    exit 2
fi
BKEYS=$OUT_DIR/baseline_keys.txt
if ! awk '
/^[ \t]*(#|$)/ { next }
$1 == "passed" && NF == 2 && $2 ~ /^[0-9]+$/ { np++; next }
$1 == "failed" && NF == 2 && $2 ~ /^[0-9]+$/ { next }
$1 == "fail" && NF >= 2 { next }
{ print "  第 " NR " 行看不懂：" $0 > "/dev/stderr"; bad = 1 }
END { exit (bad || np != 1) }' "$BASELINE"; then
    echo "selftest_sim：基準檔格式不對：$BASELINE（要剛好一行 passed <N>）" >&2
    exit 2
fi
BPASS=$(awk '$1 == "passed" { print $2 }' "$BASELINE")
BFAIL=$(awk '$1 == "failed" { print $2 }' "$BASELINE")
sed -n 's/^fail //p' "$BASELINE" | LC_ALL=C sort -u > "$BKEYS"

echo "== 和基準比對（$BASELINE）"
echo "   這次：通過 ${NPASS:-?}、失敗 ${NFAIL:-?}；基準：通過 ${BPASS}、失敗 ${BFAIL:-?}"

if [ -n "$NPASS" ] && [ "$NPASS" -lt "$BPASS" ]; then
    problem "通過項數 $NPASS 少於基準的 $BPASS"
fi
NEW=$(LC_ALL=C comm -23 "$KEYS" "$BKEYS")
if [ -n "$NEW" ]; then
    problem "出現基準裡沒有的失敗項目："
    echo "$NEW" | sed 's/^/          /'
fi

FIXED=$(LC_ALL=C comm -13 "$KEYS" "$BKEYS")
if [ "$BAD" = 0 ]; then
    if [ -n "$FIXED" ]; then
        echo "  資訊  基準裡失敗的這些項目這次通過了："
        echo "$FIXED" | sed 's/^/          /'
    fi
    if [ -n "$FIXED" ] || [ "$NPASS" -gt "$BPASS" ]; then
        echo "  資訊  結果比基準好；確認無誤後可以用 --update 更新基準：sh $HOST_DIR/selftest_sim.sh --update"
    fi
    echo "結果：通過（沒有退步）"
    exit 0
fi
echo "結果：失敗（和基準相比有退步）"
exit 1
