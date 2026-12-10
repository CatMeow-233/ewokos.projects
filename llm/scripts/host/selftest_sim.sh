#!/bin/sh
# selftest_sim.sh - 在 CPU 模擬上跑 llm --selftest，並和記錄下來的基準比對。
#
# 用法：sh llm/scripts/host/selftest_sim.sh [選項]
#   （不帶選項）    建置模擬版的 llm，跑自我測試，和基準比對
#   --update        跑完之後用這次的結果改寫基準檔（確認新結果是對的再用）
#   --image <路徑>  自我測試用的核心檔：目錄（預設 projects/kuda/cubin）、ops.cubin 或 ops.fatbin
#   --image-strict  嚴格模式：核心檔裡沒有的核心就是沒有（不補齊；也會清掉繼承來的
#                   KUDA_SIM_FILL_TWINS）。預設是補齊模式，見下面的說明
#   --tree <目錄>   拿另一份 projects 檢出（例如同一個上游 commit 的乾淨上游樹）來建置與
#                   執行，用這裡的主機腳本與模擬接合層，和這裡的基準比對；用來分辨新的
#                   失敗項目是上游在這台主機上的差異，還是 fork 的退步（不能和 --update 合用）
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
#   出現新的失敗項目或通過數變少時，會印出怎麼分辨上游造成的差異與 fork 退步的步驟。
#
# 補齊模式（預設）：執行 llm 時設 KUDA_SIM_FILL_TWINS=1。上游提交的預建核心檔
# （kuda/cubin/ops.cubin，sm_87）常常比 ops/sim_kernels.c 的 C 對應版本舊，缺少最新的
# 核心；主機的模擬接合層（kuda/backends/sim_host/sim_image_host.c）在這個模式下會把
# 核心檔缺少、但有 C 對應版本的核心補進模組的核心表（上限 64 個，KUDA_MAX_KERNELS），
# 參數版面和核心本身對描述表模組的做法相同。腳本會列出核心檔缺少的核心。
# 只有主機接合層有補齊模式：targets.sh 改用機器 BSP 的 image.c 時沒有作用（會提示）。
# 基準檔會記錄產生它的模式。
#
# 結束碼：0 通過；1 退步（或拒絕用有問題的結果更新基準）；2 用法錯誤或基準檔有問題；
#         3 建置失敗；4 缺少前置條件（system 目錄或核心檔不存在）。
#
# 環境變數：CC（預設 cc）、HOST_OPT（預設 -O2）、CFLAGS_EXTRA、EWOKOS_SYS、
#           OUT_DIR（建置與執行的目錄，預設 projects/llm/build/selftest_sim）、
#           KUDA_SIM_FILL_TWINS（由這支腳本設定：補齊模式 1，--image-strict 時清掉）。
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
    run 1 "新的失敗項目時印出分辨上游差異與 fork 退步的步驟" "$W/newkey.log" "selftest_sim.sh --tree"
    mutate filled '/^== famA/ { print "kuda sim: KUDA_SIM_FILL_TWINS=1: image (sm_87) lacks kernels that have C twins; filled: k_new k_two" } { print }'
    run 0 "補齊模式：列出核心檔缺少、已補上的核心" "$W/filled.log" "已用 C 對應版本補上.*k_new k_two"
    if OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --update --baseline "$W/b2" --log "$W/filled.log" > "$W/out" 2>&1 \
            && grep -q '^# 產生時的模式：unknown' "$W/b2" && grep -q '^# 核心檔缺少、由 C 對應版本補上的核心：k_new k_two$' "$W/b2"; then
        SPASS=$((SPASS + 1)); echo "  通過  --update 在基準開頭記錄模式與補上的核心"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  --update 在基準開頭記錄模式與補上的核心"; sed 's/^/        /' "$W/out" "$W/b2" 2>/dev/null
    fi
    mutate full '/^== famB/ { print "kuda sim: KUDA_SIM_FILL_TWINS=1: not filled (kernel table full or invalid twin descriptor): k_late"; print "llm: famB needs kernel k_late, absent from ops.cubin"; print "load failed: llm_selftest_famB.gguf"; exit } { print }'
    run 1 "核心表已滿、補不上而載入失敗：說明原因" "$W/full.log" "64 格"
    mutate absent '/^== famB/ { print "llm: famB needs kernel k_gone, absent from ops.cubin"; print "load failed: llm_selftest_famB.gguf"; exit } { print }'
    run 1 "缺少沒有 C 對應版本的核心而載入失敗" "$W/absent.log" "k_gone"
    OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --tree "$W" --update > "$W/out" 2>&1
    rc=$?
    if [ "$rc" = 2 ]; then
        SPASS=$((SPASS + 1)); echo "  通過  --tree 不能和 --update 合用（結束碼 2）"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  --tree 不能和 --update 合用（結束碼 ${rc}）"
    fi
    OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --tree "$W" > "$W/out" 2>&1
    rc=$?
    if [ "$rc" = 2 ] && grep -q '不是 projects 目錄' "$W/out"; then
        SPASS=$((SPASS + 1)); echo "  通過  --tree 指向不是 projects 的目錄（結束碼 2）"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  --tree 指向不是 projects 的目錄（結束碼 ${rc}）"
    fi
    echo "garbage line" >> "$W/baseline"
    run 2 "基準檔格式不對" "$W/base.log"
    echo
    echo "自我測試：通過 ${SPASS}、失敗 $SFAIL"
    [ "$SFAIL" -eq 0 ]
}

UPDATE=0
IMAGE=$HOST_KUDA/cubin
IMAGE_SET=0
BASELINE=$HOST_DIR/selftest_sim.baseline
LOG=
FILL=1
TREE=
while [ $# -gt 0 ]; do
    case $1 in
        --update) UPDATE=1 ;;
        --image-strict) FILL=0 ;;
        --image|--baseline|--log|--tree)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "selftest_sim：$1 後面要接一個路徑" >&2
                exit 2
            fi
            case $1 in
                --image) IMAGE=$2; IMAGE_SET=1 ;;
                --baseline) BASELINE=$2 ;;
                --log) LOG=$2 ;;
                --tree) TREE=$2 ;;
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
case $BASELINE in /*) ;; *) BASELINE=$(pwd)/$BASELINE ;; esac

# ---- --tree：在另一份檢出上跑（這裡的主機腳本與接合層，這裡的基準）---------------
if [ -n "$TREE" ]; then
    if [ "$UPDATE" = 1 ] || [ -n "$LOG" ]; then
        echo "selftest_sim：--tree 不能和 --update 或 --log 一起用" >&2
        exit 2
    fi
    if [ ! -d "$TREE/kuda" ] || [ ! -d "$TREE/llm" ]; then
        echo "selftest_sim：--tree 指定的不是 projects 目錄（要含 kuda/ 與 llm/）：$TREE" >&2
        exit 2
    fi
    TREE=$(cd "$TREE" && pwd)
    if [ "$TREE" = "$HOST_PROJS" ]; then
        echo "selftest_sim：--tree 指向這份檢出本身；直接執行就好" >&2
        exit 2
    fi
    host_require_sys || exit 4
    TW=$OUT_DIR/tree
    echo "== 複製 $TREE 的 kuda/ 與 llm/ 到 $TW（加上這裡的主機腳本與模擬接合層）"
    rm -rf "$TW" "$OUT_DIR/tree_out"
    mkdir -p "$TW" || exit 2
    cp -R "$TREE/kuda" "$TREE/llm" "$TW/" || exit 2
    rm -rf "$TW/llm/build"
    mkdir -p "$TW/llm/scripts/host" "$TW/kuda/backends/sim_host" || exit 2
    for f in targets.sh build.sh selftest_sim.sh; do
        cp "$HOST_DIR/$f" "$TW/llm/scripts/host/$f" || exit 2
    done
    cp "$HOST_KUDA/backends/sim_host/sim_image_host.c" "$TW/kuda/backends/sim_host/" || exit 2
    set -- --baseline "$BASELINE"
    [ "$FILL" = 1 ] || set -- "$@" --image-strict
    [ "$IMAGE_SET" = 0 ] || set -- "$@" --image "$(cd "$(dirname "$IMAGE")" && pwd)/$(basename "$IMAGE")"
    SELFTEST_SIM_TREE_RUN=1 OUT_DIR=$OUT_DIR/tree_out EWOKOS_SYS=$HOST_SYS \
        sh "$TW/llm/scripts/host/selftest_sim.sh" "$@"
    rc=$?
    echo "（以上是 $TREE 的結果：原始碼與核心檔來自那份檢出，主機腳本、模擬接合層與基準來自 $HOST_PROJS）"
    exit $rc
fi

# The fill mode lives in the host glue only; targets.sh may pick the machine
# BSP parser instead.
GLUE=0
case " $SRC_KUDA_SIM " in *"/kuda/backends/sim_host/sim_image_host.c "*) GLUE=1 ;; esac
if [ "$FILL" = 1 ] && [ "$GLUE" = 1 ]; then
    MODE=fill
    MODE_NOTE="fill（補齊模式：KUDA_SIM_FILL_TWINS=1）"
elif [ "$FILL" = 1 ]; then
    MODE=strict
    MODE_NOTE="strict（用的是機器 BSP 的 image.c，沒有補齊模式）"
else
    MODE=strict
    MODE_NOTE="strict（嚴格模式：--image-strict）"
fi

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

    if [ "$FILL" = 1 ] && [ "$GLUE" = 0 ]; then
        echo "  注意  這次連結的是機器 BSP 的 image.c（$HOST_ORIN_BSP），補齊模式只存在於主機接合層"
        echo "        kuda/backends/sim_host/sim_image_host.c，所以這次等於嚴格模式。"
    fi
    if [ "$FILL" = 1 ]; then
        KUDA_SIM_FILL_TWINS=1
        export KUDA_SIM_FILL_TWINS
    else
        unset KUDA_SIM_FILL_TWINS
    fi
    echo "== 執行 llm --selftest $IMAGE（目錄 $OUT_DIR/run；模式 $MODE_NOTE）"
    mkdir -p "$OUT_DIR/run" || exit 2
    rm -f "$OUT_DIR/run"/llm_selftest_*.gguf
    LOG=$OUT_DIR/selftest.log
    # stdout (block-buffered into the file) and stderr (unbuffered: the
    # glue's fill notice, engine errors) go to separate files, so a stderr
    # line can never land inside a check line; stderr is appended after.
    (cd "$OUT_DIR/run" && "$OUT_DIR/llm" --selftest "$IMAGE") > "$LOG" 2> "$OUT_DIR/stderr.log"
    RC=$?
    if [ -s "$OUT_DIR/stderr.log" ]; then
        { echo "---- stderr ----"; cat "$OUT_DIR/stderr.log"; } >> "$LOG"
    fi
    unset KUDA_SIM_FILL_TWINS
    echo "   輸出存在 $LOG（結束碼 $RC）"
fi
[ "$FROM_LOG" = 0 ] || { MODE=unknown; MODE_NOTE="unknown（不明：結果取自 --log 指定的輸出）"; }

# Kernels the glue filled / could not fill (its one-line stderr notice, once
# per module load) and kernels the engine reported missing.
FILLED=$(awk '/^kuda sim: KUDA_SIM_FILL_TWINS=1: / {
    n = split($0, seg, ";")
    for (i = 1; i <= n; i++) {
        s = seg[i]
        if (s ~ /not filled/) continue
        if ((k = index(s, "filled:")) > 0) print substr(s, k + 7)
    } }' "$LOG" | tr ' ' '\n' | sed '/^$/d' | LC_ALL=C sort -u | tr '\n' ' ' | sed 's/ $//')
UNFILLED=$(awk '/^kuda sim: KUDA_SIM_FILL_TWINS=1: / {
    n = split($0, seg, ";")
    for (i = 1; i <= n; i++) if (seg[i] ~ /not filled/) { s = seg[i]; sub(/^.*: /, "", s); print s }
    }' "$LOG" | tr ' ' '\n' | sed '/^$/d' | LC_ALL=C sort -u | tr '\n' ' ' | sed 's/ $//')
ABSENT=$(sed -n 's/.*needs kernel \([A-Za-z0-9_]*\), absent from.*/\1/p' "$LOG" | LC_ALL=C sort -u | tr '\n' ' ' | sed 's/ $//')
if [ -n "$FILLED" ]; then
    echo "  注意  核心檔缺少這些核心，已用 C 對應版本補上（補齊模式）：$FILLED"
fi
if [ -n "$UNFILLED" ]; then
    echo "  注意  核心檔缺少這些核心，但補不上（核心表已滿：上限 KUDA_MAX_KERNELS＝64，或對應版本的描述不合法）：$UNFILLED"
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
    if [ -n "$ABSENT" ]; then
        echo "        原因：引擎需要的核心不在核心檔裡：$ABSENT"
        for k in $ABSENT; do
            case " $UNFILLED " in
                *" $k "*)
                    echo "        $k：補齊模式也補不上，因為核心檔已經用完模組核心表的 64 格（KUDA_MAX_KERNELS，"
                    echo "        上游的 kuda/libs/kuda/src/internal.h）。這不是 fork 的程式造成的；要等上游提高上限、"
                    echo "        換一份核心較少的核心檔，或由維護者決定先接受這個失敗。"
                    ;;
                *)
                    case " $FILLED " in
                        *" $k "*) ;;
                        *)
                            if [ "$MODE" = strict ]; then
                                echo "        $k：這次是嚴格模式；不加 --image-strict（補齊模式）可以用 C 對應版本補上有對應版本的核心。"
                            else
                                echo "        $k：ops/sim_kernels.c 裡也沒有這個核心的 C 對應版本。"
                            fi
                            ;;
                    esac
                    ;;
            esac
        done
    fi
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
        echo "# 產生時的模式：$MODE_NOTE"
        echo "# 核心檔缺少、由 C 對應版本補上的核心：${FILLED:-（無）}"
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
BMODE=$(sed -n 's/^# 產生時的模式：\([a-z]*\).*/\1/p' "$BASELINE" | head -n 1)
if [ -n "$BMODE" ] && [ "$MODE" != unknown ] && [ "$BMODE" != "$MODE" ]; then
    echo "  注意  基準是用 $BMODE 模式產生的，這次是 $MODE 模式；結果不同時請先用相同的模式再跑一次"
fi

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
if [ -n "${SELFTEST_SIM_TREE_RUN:-}" ]; then
    echo "   （--tree 的比對：同樣的失敗鍵如果也出現在 fork 的樹上，就是來自那份檢出，不是 fork 的退步）"
elif [ -n "$NEW" ] || { [ -n "$NPASS" ] && [ "$NPASS" -lt "$BPASS" ]; }; then
    cat <<EOF_TRIAGE
== 怎麼處理新的失敗項目／變少的通過數
   這些數字是這台主機（CPU、編譯器、最佳化選項）上的結果。先分清楚來源再動基準：
   1. 用同一個上游 commit 的乾淨上游樹（不含 fork 的修改）跑同樣的檢查，例如：
        git -C $HOST_PROJS worktree add <暫存目錄> <上游 commit>
        sh $HOST_DIR/selftest_sim.sh --tree <暫存目錄>$( [ "$MODE" = strict ] && printf ' --image-strict' )
      （用完用 git -C $HOST_PROJS worktree remove <暫存目錄> 移除）
      乾淨上游樹也出現同樣的失敗鍵 → 是上游的程式在這台主機上的差異，不是 fork 的退步。
   2. 或和 fork 合併上游之前的 HEAD 比：在那個 commit 用同一個編譯器跑一次；合併前沒有、
      合併後才有，而且 fork 沒有改過相關的引擎檔（git diff <上游 commit> HEAD -- llm/libs kuda/libs）
      → 來自上游。
   3. 只有 fork 的樹出現 → fork 的退步，要先修好。
   4. 確認來自上游、而且可以接受之後，用 --update 記錄審查過的新基準（基準檔受版本控制，
      請在提交說明裡寫明原因與上面比對的結果）：
        sh $HOST_DIR/selftest_sim.sh --update$( [ "$MODE" = strict ] && printf ' --image-strict' )
      --update 只接受有摘要行、沒有 load failed 的結果。
EOF_TRIAGE
fi
echo "結果：失敗（和基準相比有退步）"
exit 1
