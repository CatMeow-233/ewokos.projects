#!/bin/sh
# check_host.sh - 主機端一次跑完的離線檢查（不需要顯卡、不需要 CUDA Toolkit）。
#
# 用法：sh llm/scripts/check_host.sh [選項]          （可以在任何目錄執行）
#   --only <清單>   只跑這些項目（逗號分隔，例如 --only api,x）
#   --skip <清單>   跳過這些項目
#   --cc <編譯器>   指定 C 編譯器（等同 CC=<編譯器>；預設 cc）
#   --image-strict  模擬自我測試用嚴格模式（核心檔缺少的核心不補齊；傳給 selftest_sim.sh）
#   --list          列出項目後結束
#   -h, --help      顯示這段說明
#
# 項目（依序執行）：
#   b1        路線 B1 轉接層自檢     kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh
#   selftest  CPU 模擬自我測試與基準比對  llm/scripts/host/selftest_sim.sh（含 --selftest）
#   api       穩定版標頭的 API 鎖     llm/scripts/host/api_lock.sh（含 --selftest）
#   x         實驗層全部測試          llm/experimental/tests/run.sh
#   abi       實驗核心的參數版面檢查  kuda/experimental/ops/tests/abi_check.sh
#
# 每一項的完整輸出存在 <輸出目錄>/<項目>.log，建置與執行的暫存目錄也都在 <輸出目錄> 底下
# （<項目>_work），最後印出總表。全部通過（略過不算失敗）時結束碼 0，有失敗時 1，用法錯誤 2。
# 缺少前置條件的項目列為「略過」：例如沒有主倉庫的 system/ 目錄時，模擬自我測試略過，
# B1 自檢裡需要它的小項也會各自略過；clang 不支援 CUDA 時 ABI 檢查略過。
#
# system/ 目錄（tinyjson、mstr）的位置：EWOKOS_SYS，預設是 projects 旁邊的 system/
# （projects 是主倉庫子模組時就是 ../system）。
#
# 輸出目錄：CHECK_HOST_OUT，預設 projects/llm/build/check_host（git 不追蹤）。所有記錄與
# 建置、執行用的目錄都在它底下（各項的暫存檔另外只用 mktemp 產生的目錄），所以同一份
# 檢出可以同時跑兩次，只要給不同的 CHECK_HOST_OUT，例如：
#   CHECK_HOST_OUT=<目錄 A> sh llm/scripts/check_host.sh &
#   CHECK_HOST_OUT=<目錄 B> sh llm/scripts/check_host.sh --cc clang

SCRIPTS=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$SCRIPTS/../.." && pwd)
LLM=$PROJS/llm
KUDA=$PROJS/kuda
SYS=${EWOKOS_SYS:-$(dirname "$PROJS")/system}
CH=${CHECK_HOST_OUT:-$LLM/build/check_host}
ALL_STEPS="b1 selftest api x abi"
SELFTEST_OPTS=

usage_err() {
    echo "$1（說明：sh $0 --help）" >&2
    exit 2
}

# check_list <選項名> <清單>: every name must be a known step
check_list() {
    _l=$(printf '%s' "$2" | tr ',' ' ')
    [ -n "$_l" ] || usage_err "$1 後面要接項目清單"
    for _s in $_l; do
        case " $ALL_STEPS " in
            *" $_s "*) ;;
            *) usage_err "$1：不認得的項目「$_s」（可用：$ALL_STEPS）" ;;
        esac
    done
    printf '%s\n' "$_l"
}

ONLY=
SKIP=
while [ $# -gt 0 ]; do
    case $1 in
        --only)
            [ $# -ge 2 ] || usage_err "--only 後面要接項目清單"
            ONLY=$(check_list --only "$2") || exit 2
            shift
            ;;
        --only=*) ONLY=$(check_list --only "${1#--only=}") || exit 2 ;;
        --skip)
            [ $# -ge 2 ] || usage_err "--skip 後面要接項目清單"
            SKIP=$(check_list --skip "$2") || exit 2
            shift
            ;;
        --skip=*) SKIP=$(check_list --skip "${1#--skip=}") || exit 2 ;;
        --cc)
            [ $# -ge 2 ] && [ -n "$2" ] || usage_err "--cc 後面要接編譯器名稱"
            CC=$2
            shift
            ;;
        --cc=*)
            CC=${1#--cc=}
            [ -n "$CC" ] || usage_err "--cc 後面要接編譯器名稱"
            ;;
        --image-strict) SELFTEST_OPTS=--image-strict ;;
        --list)
            echo "$ALL_STEPS"
            exit 0
            ;;
        -h|--help)
            sed -n '2,/^$/s/^# \{0,1\}//p' "$SCRIPTS/check_host.sh"
            exit 0
            ;;
        *) usage_err "不認得的參數：$1" ;;
    esac
    shift
done
CC=${CC:-cc}
export CC
# The sub-scripts resolve the system dir the same way; pass it on explicitly
# so that every step agrees even when the default is used.
EWOKOS_SYS=$SYS
export EWOKOS_SYS

want() {
    if [ -n "$ONLY" ]; then
        case " $(echo $ONLY) " in *" $1 "*) ;; *) return 1 ;; esac
    fi
    case " $(echo $SKIP) " in *" $1 "*) return 1 ;; esac
    return 0
}

SELECTED=
for s in $ALL_STEPS; do
    want "$s" && SELECTED="$SELECTED $s"
done
if [ -z "$SELECTED" ]; then
    echo "沒有選到任何項目（--only／--skip）" >&2
    exit 2
fi

mkdir -p "$CH" || { echo "無法建立 $CH" >&2; exit 1; }
CH=$(cd "$CH" && pwd)
TABLE=$CH/table.txt
: > "$TABLE"
N_FAIL=0
N_SKIP=0
T_ALL=$(date +%s)

echo "== 主機離線檢查 =="
echo "projects 目錄：$PROJS"
if [ -f "$SYS/basic/libs/tinyjson/src/tinyjson.c" ]; then
    echo "system 目錄：$SYS"
else
    echo "system 目錄：$SYS（不存在；需要它的項目會略過。可用 EWOKOS_SYS 指定）"
fi
echo "編譯器：$CC（$($CC --version 2>/dev/null | head -1)）"
echo "記錄目錄：$CH"
echo

# row <項目> <結果> <秒> <說明>
row() {
    printf '%s|%s|%s|%s\n' "$1" "$2" "$3" "$4" >> "$TABLE"
    case $2 in
        失敗) N_FAIL=$((N_FAIL + 1)) ;;
        略過) N_SKIP=$((N_SKIP + 1)) ;;
    esac
    echo "  → $2（$3 秒）$4"
    echo
}

elapsed() {
    echo $(($(date +%s) - STEP_T0))
}

rc_note() {
    if [ "$1" -ge 128 ]; then
        echo "結束碼 $1，被訊號 $(($1 - 128)) 中止"
    else
        echo "結束碼 $1"
    fi
}

# run_log <log> <cmd...>: runs the command, output to the log; returns its rc
run_log() {
    _log=$1
    shift
    echo "\$ $*" >> "$_log"
    "$@" >> "$_log" 2>&1
}

# ---- b1 ---------------------------------------------------------------------
step_b1() {
    log=$CH/b1.log
    : > "$log"
    rm -rf "$CH/b1_work"
    OUT_DIR=$CH/b1_work run_log "$log" sh "$KUDA/backends/cuda_driver_b1/tests/run_selfcheck.sh"
    rc=$?
    tot=$(grep '^共 [0-9]* 項' "$log" | tail -1)
    nsk=$(grep -c '略過' "$log")
    if [ "$rc" -eq 0 ]; then
        note=$tot
        [ "$nsk" -eq 0 ] || note="$note（其中有 $nsk 行略過訊息，見記錄）"
        row b1 通過 "$(elapsed)" "$note"
        rm -rf "$CH/b1_work"
    else
        row b1 失敗 "$(elapsed)" "$(rc_note "$rc")；${tot:-沒有總計行}；記錄：$log"
        grep -E '失敗  |^失敗' "$log" | head -8 | sed 's/^/      /'
    fi
}

# ---- selftest -------------------------------------------------------------------
step_selftest() {
    log=$CH/selftest.log
    : > "$log"
    rm -rf "$CH/selftest_work"
    # shellcheck disable=SC2086
    OUT_DIR=$CH/selftest_work run_log "$log" sh "$LLM/scripts/host/selftest_sim.sh" $SELFTEST_OPTS
    rc=$?
    cnt=$(grep '這次：' "$log" | tail -1 | sed 's/^ *//')
    fill=$(grep '已用 C 對應版本補上' "$log" | tail -1 | sed 's/^.*：//')
    [ -z "$fill" ] || cnt="$cnt；核心檔缺少、已補上的核心：$fill"
    run_log "$log" sh "$LLM/scripts/host/selftest_sim.sh" --selftest
    rc2=$?
    st=$(grep '^自我測試：' "$log" | tail -1)
    if [ "$rc" -eq 4 ] && [ "$rc2" -eq 0 ]; then
        row selftest 略過 "$(elapsed)" "缺少前置條件（system 目錄或核心檔），見 $log；比對邏輯自我測試通過"
    elif [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ]; then
        row selftest 通過 "$(elapsed)" "$cnt；比對邏輯 $st"
        rm -rf "$CH/selftest_work"
    else
        row selftest 失敗 "$(elapsed)" "自我測試 $(rc_note "$rc")（$cnt），比對邏輯 $(rc_note "$rc2")；記錄：$log"
        grep -E '^  (失敗|注意)  |^        (原因：|[A-Za-z0-9_]+：)|^          [^ ]' "$log" | head -14 | sed 's/^/      /'
        if grep -q '^== 怎麼處理新的失敗項目' "$log"; then
            echo "      分辨上游差異與 fork 退步的步驟、以及用 --update 記錄新基準的方法：見 $log"
        fi
    fi
}

# ---- api ----------------------------------------------------------------------------
step_api() {
    log=$CH/api.log
    : > "$log"
    run_log "$log" sh "$LLM/scripts/host/api_lock.sh"
    rc=$?
    run_log "$log" sh "$LLM/scripts/host/api_lock.sh" --selftest
    rc2=$?
    st=$(grep '^自我測試：' "$log" | tail -1)
    if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ]; then
        row api 通過 "$(elapsed)" "$(grep '^結果：' "$log" | head -1)；鎖定邏輯 $st"
    else
        row api 失敗 "$(elapsed)" "API 鎖 $(rc_note "$rc")，鎖定邏輯自我測試 $(rc_note "$rc2")；記錄：$log"
        grep -E '破壞|不見|^結果' "$log" | head -8 | sed 's/^/      /'
    fi
}

# ---- x --------------------------------------------------------------------------------
step_x() {
    log=$CH/x.log
    : > "$log"
    OUT_DIR=$CH/x_work run_log "$log" sh "$LLM/experimental/tests/run.sh" --cc "$CC"
    rc=$?
    res=$(grep '^結果：' "$log" | tail -1)
    cnts=$(grep '^合計：' "$log" | tail -1 | sed 's/^合計：//')
    if [ "$rc" -eq 0 ]; then
        row x 通過 "$(elapsed)" "$res（$cnts）"
    else
        row x 失敗 "$(elapsed)" "$(rc_note "$rc")；${res:-沒有結果行}；記錄：$log（建置與執行目錄 $CH/x_work）"
        sed -n '/^== 實驗測試總表/,$p' "$log" | grep '失敗' | head -12 | sed 's/^/      /'
    fi
}

# ---- abi --------------------------------------------------------------------------------
step_abi() {
    log=$CH/abi.log
    : > "$log"
    ABI_WORK_DIR=$CH/abi_work run_log "$log" sh "$KUDA/experimental/ops/tests/abi_check.sh"
    rc=$?
    last=$(tail -1 "$log")
    if [ "$rc" -eq 0 ] && grep -q '^略過' "$log"; then
        row abi 略過 "$(elapsed)" "$(grep '^略過' "$log" | head -1)"
    elif [ "$rc" -eq 0 ]; then
        row abi 通過 "$(elapsed)" "$last"
    else
        row abi 失敗 "$(elapsed)" "$(rc_note "$rc")；$last；記錄：$log"
        grep '失敗' "$log" | head -8 | sed 's/^/      /'
    fi
}

TITLE_b1="B1 轉接層自檢"
TITLE_selftest="模擬自我測試與基準"
TITLE_api="API 鎖"
TITLE_x="實驗層測試"
TITLE_abi="實驗核心 ABI"

for s in $SELECTED; do
    eval "title=\$TITLE_$s"
    echo "== [$s] $title =="
    STEP_T0=$(date +%s)
    "step_$s"
done

echo "== 主機離線檢查總表（編譯器 $CC，共 $(($(date +%s) - T_ALL)) 秒）=="
while IFS='|' read -r n r s note; do
    eval "title=\$TITLE_$n"
    printf '  %-9s %-4s %5s 秒  %s：%s\n' "$n" "$r" "$s" "$title" "$note"
done < "$TABLE"
echo
if [ "$N_FAIL" -eq 0 ]; then
    if [ "$N_SKIP" -gt 0 ]; then
        echo "結果：通過（$N_SKIP 項略過）"
    else
        echo "結果：全部通過"
    fi
    exit 0
fi
echo "結果：有 $N_FAIL 項失敗（記錄在 $CH）"
exit 1
