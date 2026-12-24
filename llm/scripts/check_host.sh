#!/bin/sh
# check_host.sh - 主機端一次跑完的離線檢查（不需要顯卡、不需要 CUDA Toolkit）。
#
# 用法：sh llm/scripts/check_host.sh [選項]          （可以在任何目錄執行）
#   --only <清單>   只跑這些項目（逗號分隔，例如 --only api,x）
#   --skip <清單>   跳過這些項目
#                   （沒有執行的項目在總表裡列為「未執行」並註明原因；這時最後一行是
#                   「結果：通過（N 項未執行：<項目>）」而不是「全部通過」，結束碼不變）
#   --cc <編譯器>   指定 C 編譯器（等同 CC=<編譯器>；預設 cc）
#   --image-fill    模擬自我測試只跑讀核心檔的補齊模式（傳給 selftest_sim.sh）
#   --image-strict  模擬自我測試只跑讀核心檔的嚴格模式（核心檔缺少的核心不補齊；傳給 selftest_sim.sh）
#                   （兩者都不加：描述表模式與補齊模式各跑一次；見下面的 selftest 與 selftest_sim.sh）
#   --list          列出項目後結束
#   -h, --help      顯示這段說明
#
# 項目（依序執行）：
#   b1        路線 B1 轉接層自檢     kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh
#   selftest  CPU 模擬自我測試與基準比對  llm/scripts/host/selftest_sim.sh（含 --selftest）
#             兩次：描述表模式（selftest_sim.baseline）與讀 kuda/cubin 的補齊模式
#             （selftest_sim.fill.baseline）；加 --image-fill 只跑後者，加 --image-strict 只跑嚴格模式
#   simimg    主機模擬接合層的測試    kuda/backends/sim_host/tests/run.sh（整個 sim_host 目錄不存在時略過）
#   api       穩定版標頭的 API 鎖     llm/scripts/host/api_lock.sh（含 --selftest）
#   x         實驗層全部測試          llm/experimental/tests/run.sh
#   abi       實驗核心的參數版面檢查  kuda/experimental/ops/tests/abi_check.sh
#   rust      Rust 工作區的全部測試    llm/experimental/rust/tests/run.sh（沒有 cargo 時略過）
#
# 每一項的完整輸出存在 <輸出目錄>/<項目>.log，建置與執行的暫存目錄也都在 <輸出目錄> 底下
# （<項目>_work），最後印出總表。全部通過（略過、未執行不算失敗）時結束碼 0，有失敗時 1，
# 用法錯誤（含路徑不合用）2。
# 缺少前置條件的項目列為「略過」：例如沒有主倉庫的 system/ 目錄時，模擬自我測試略過，
# B1 自檢與 rust 裡需要它的小項也會各自略過；沒有 cargo 時 rust 略過；clang 不支援 CUDA 時 ABI 檢查略過；沒有實驗層
# （llm/experimental 或 kuda/experimental 整個目錄不存在）時 x 或 abi 略過，但目錄還在、
# 裡面的測試腳本不見了算失敗。simimg 也一樣：kuda/backends/sim_host 整個不存在才略過，
# 它還在、tests/run.sh 卻不見了算失敗（那個腳本自己回報缺少前置條件時才略過）。
# 項目本身通過、但裡面有小項略過的（b1 的記錄裡有略過訊息、x 的結果是「通過（N 項略過）」），
# 算「部分略過」：最後一行不是「全部通過」，而是「結果：通過（…；N 項部分略過：<項目>）」
# （結束碼 0）。最後一行括號裡依序是：略過、部分略過、未執行、已接受的例外。
# 模擬自我測試用了基準裡審查過的例外（selftest_sim.sh 印出「已接受的例外：…」）時，
# 那一列仍是「通過」，但說明裡會帶著那段文字，最後一行也不是「全部通過」，而是
# 「結果：通過（…；N 項用了已接受的例外：selftest）」（結束碼 0）。
#
# system/ 目錄（tinyjson、mstr）的位置：EWOKOS_SYS，預設是 projects 旁邊的 system/
# （projects 是主倉庫子模組時就是 ../system）。相對路徑以執行時所在的目錄為準，
# 傳給各項之前會換成絕對路徑。projects、system 與輸出目錄（CHECK_HOST_OUT，換成
# 絕對路徑後）的路徑不能含空白（結束碼 2）。
#
# 環境變數 LLMX_NO_WRAP：實驗層的建置會讀它（設成 1 時 test_dev 不用 --wrap，少跑錯誤注入
# 與記憶體帳目的檢查）。檢查一律跑完整的測試，所以跑 x 之前有設定就清掉，並印一行「注意」。
#
# 時間上限：有 timeout 指令時，每一項最多跑 CHECK_HOST_STEP_TIMEOUT 秒（預設 3600；
# 0 表示不設上限），超過的項目列為失敗。沒有 timeout 指令時不設上限。
#
# 輸出目錄：CHECK_HOST_OUT，預設 projects/llm/build/check_host（git 不追蹤；無法建立時
# 結束碼 2）。所有記錄與建置、執行用的目錄都在它底下（各項的暫存檔另外只用 mktemp
# 產生的目錄），所以同一份檢出可以同時跑兩次，只要給不同的 CHECK_HOST_OUT，例如：
#   CHECK_HOST_OUT=<目錄 A> sh llm/scripts/check_host.sh &
#   CHECK_HOST_OUT=<目錄 B> sh llm/scripts/check_host.sh --cc clang

SCRIPTS=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$SCRIPTS/../.." && pwd)
LLM=$PROJS/llm
KUDA=$PROJS/kuda
SYS=${EWOKOS_SYS:-$(dirname "$PROJS")/system}
CH=${CHECK_HOST_OUT:-$LLM/build/check_host}
ALL_STEPS="b1 selftest simimg api x abi rust"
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
        --image-fill|--image-strict)
            [ -z "$SELFTEST_OPTS" ] || [ "$SELFTEST_OPTS" = "$1" ] ||
                usage_err "--image-fill 與 --image-strict 只能選一個"
            SELFTEST_OPTS=$1
            ;;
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

# Paths: the sub-scripts are run from other directories (build_linux_5090.sh
# cds into llm/ before it reads EWOKOS_SYS), so a relative system dir must
# become absolute here.  Spaces break the compile command lines of the steps.
if [ ! -d "$PROJS/llm" ] || [ ! -d "$PROJS/kuda" ]; then
    echo "這不是 projects 目錄：$PROJS 底下沒有 llm/ 與 kuda/。" >&2
    echo "請直接執行 projects 檢出裡的 llm/scripts/check_host.sh（不要透過符號連結或複製到別處的腳本）。" >&2
    exit 2
fi
[ -d "$SYS" ] && SYS=$(cd "$SYS" && pwd)
# The output dir goes into the steps' build command lines too; check its
# absolute form before anything is created.
case $CH in
    /*) ;;
    *) CH=$(pwd)/$CH ;;
esac
for _p in "$PROJS" "$SYS" "$CH"; do
    case $_p in
        *" "*|*"	"*)
            echo "路徑含空白，不支援：「$_p」" >&2
            echo "請把 projects 檢出、system 目錄與輸出目錄放在不含空白的路徑底下（或用 EWOKOS_SYS、CHECK_HOST_OUT 指定另一個位置）。" >&2
            exit 2
            ;;
    esac
done
# The sub-scripts resolve the system dir the same way; pass it on explicitly
# so that every step agrees even when the default is used.
EWOKOS_SYS=$SYS
export EWOKOS_SYS

STEP_TO=${CHECK_HOST_STEP_TIMEOUT:-3600}
case $STEP_TO in
    ''|*[!0-9]*) usage_err "CHECK_HOST_STEP_TIMEOUT 要是秒數（非負整數），現在是「$STEP_TO」" ;;
esac
# Strip leading zeros before the arithmetic: "010" would otherwise be read
# as octal and "08" would abort the shell. All zeros stay 0 (no limit).
STEP_TO=$(printf '%s' "$STEP_TO" | sed 's/^0*//')
STEP_TO=$((${STEP_TO:-0} + 0))
HAVE_TIMEOUT=0
if [ "$STEP_TO" -gt 0 ] && command -v timeout > /dev/null 2>&1; then
    HAVE_TIMEOUT=1
fi

want() {
    if [ -n "$ONLY" ]; then
        case " $(echo $ONLY) " in *" $1 "*) ;; *) return 1 ;; esac
    fi
    case " $(echo $SKIP) " in *" $1 "*) return 1 ;; esac
    return 0
}

# why_not <step>: the reason a step was excluded on request
why_not() {
    case " $(echo $SKIP) " in *" $1 "*) echo "--skip"; return ;; esac
    echo "--only"
}

SELECTED=
for s in $ALL_STEPS; do
    want "$s" && SELECTED="$SELECTED $s"
done
if [ -z "$SELECTED" ]; then
    echo "沒有選到任何項目（--only／--skip）" >&2
    exit 2
fi

mkdir -p "$CH" && CH=$(cd "$CH" && pwd) || {
    echo "無法建立輸出目錄：「$CH」（CHECK_HOST_OUT）" >&2
    exit 2
}
TABLE=$CH/table.txt
: > "$TABLE"
N_FAIL=0
N_SKIP=0
N_EXCL=0
N_ACC=0
ACC_NAMES=
N_PART=0
PART_NAMES=
EXCL_NAMES=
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
if [ "$HAVE_TIMEOUT" = 1 ]; then
    echo "每項時間上限：$STEP_TO 秒（CHECK_HOST_STEP_TIMEOUT）"
elif [ "$STEP_TO" -gt 0 ]; then
    echo "每項時間上限：沒有 timeout 指令，不設上限"
fi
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

# partly <step>: the step passed, but some of its sub-items were skipped
partly() {
    N_PART=$((N_PART + 1))
    PART_NAMES="${PART_NAMES:+$PART_NAMES }$1"
}

rc_note() {
    if [ "$1" -ge 128 ]; then
        echo "結束碼 $1，被訊號 $(($1 - 128)) 中止"
    else
        echo "結束碼 $1"
    fi
}

# run_log <log> <cmd...>: runs the command, output to the log; returns its rc.
# With timeout(1) the command gets what is left of the step's time limit
# (STEP_T0 + STEP_TO); hitting it sets STEP_TIMED_OUT=1 (rc 124).
run_log() {
    _log=$1
    shift
    echo "\$ $*" >> "$_log"
    if [ "$HAVE_TIMEOUT" = 1 ]; then
        _left=$((STEP_T0 + STEP_TO - $(date +%s)))
        [ "$_left" -ge 1 ] || _left=1
        timeout "$_left" "$@" >> "$_log" 2>&1
        _rc=$?
        if [ "$_rc" -eq 124 ]; then
            STEP_TIMED_OUT=1
            echo "（超過時間上限 $STEP_TO 秒，被 timeout 中止）" >> "$_log"
        fi
        return "$_rc"
    fi
    "$@" >> "$_log" 2>&1
}

# timed_out <step> <log>: when the step hit its time limit, writes its 失敗
# row and returns 0
timed_out() {
    [ "$STEP_TIMED_OUT" = 1 ] || return 1
    row "$1" 失敗 "$(elapsed)" "超過時間上限 $STEP_TO 秒（CHECK_HOST_STEP_TIMEOUT），被中止；記錄：$2"
    return 0
}

# ---- b1 ---------------------------------------------------------------------
step_b1() {
    log=$CH/b1.log
    : > "$log"
    rm -rf "$CH/b1_work"
    OUT_DIR=$CH/b1_work run_log "$log" sh "$KUDA/backends/cuda_driver_b1/tests/run_selfcheck.sh"
    rc=$?
    timed_out b1 "$log" && return
    tot=$(grep '^共 [0-9]* 項' "$log" | tail -1)
    nsk=$(grep -c '略過' "$log")
    if [ "$rc" -eq 0 ]; then
        note=$tot
        [ "$nsk" -eq 0 ] || note="$note（其中有 $nsk 行略過訊息，見記錄）"
        row b1 通過 "$(elapsed)" "$note"
        [ "$nsk" -eq 0 ] || partly b1
        rm -rf "$CH/b1_work"
    else
        row b1 失敗 "$(elapsed)" "$(rc_note "$rc")；${tot:-沒有總計行}；記錄：$log"
        grep -E '失敗  |^失敗' "$log" | head -8 | sed 's/^/      /'
        if grep -q '失敗.*kernels.manifest 沒有涵蓋全部核心檔' "$log"; then
            echo "      怎麼分類未分類的核心檔（分組的意思、怎麼判斷、也要照抄進 FALLBACK_MANIFEST）：見 $log 的 [7]"
        fi
    fi
}

# ---- selftest -------------------------------------------------------------------
# Without --image-fill / --image-strict the step runs two passes: the
# descriptor mode (ops, selftest_sim.baseline), and the fill mode against the
# shipped kuda/cubin image (selftest_sim.fill.baseline), the only pass in
# which the engine looks up its kernels and lays out their arguments against
# that image.  --image-fill runs only the fill pass, --image-strict only the
# strict one (against selftest_sim.baseline, as before).
# selftest_pass <log> <work dir> <selftest_sim.sh options...>: sets P_RC and
# P_CNT (the counts line, with filled / left-out kernels and an accepted
# exception) and P_ACC (the accepted exception, or empty).
selftest_pass() {
    _pl=$1; _pw=$2
    shift 2
    rm -rf "$_pw"
    OUT_DIR=$_pw run_log "$_pl" sh "$LLM/scripts/host/selftest_sim.sh" "$@"
    P_RC=$?
    P_CNT=$(grep '這次：' "$_pl" | tail -1 | sed 's/^ *//')
    _fill=$(grep '已用 C 對應版本補上' "$_pl" | tail -1 | sed 's/^.*：//')
    [ -z "$_fill" ] || P_CNT="$P_CNT；核心檔缺少、已補上的核心：$_fill"
    _drop=$(grep '已從模組拿掉' "$_pl" | tail -1 | sed 's/^.*：//')
    [ -z "$_drop" ] || P_CNT="$P_CNT；沒有 C 對應版本、沒有檢查到的核心：$_drop"
    P_ACC=$(grep '^已接受的例外：' "$_pl" | tail -1)
    [ -z "$P_ACC" ] || P_CNT="$P_ACC（用了基準裡審查過的例外，不是乾淨的通過）；$P_CNT"
}
step_selftest() {
    log=$CH/selftest.log
    : > "$log"
    rm -rf "$CH/selftest_work" "$CH/selftest_fill_work"
    rc=0; cnt=""; acc=""
    if [ "$SELFTEST_OPTS" != --image-fill ]; then
        # shellcheck disable=SC2086
        selftest_pass "$log" "$CH/selftest_work" $SELFTEST_OPTS
        rc=$P_RC; acc=$P_ACC
        cnt="$( [ -z "$SELFTEST_OPTS" ] && printf '描述表模式 ')$P_CNT"
    fi
    if [ -z "$SELFTEST_OPTS" ] || [ "$SELFTEST_OPTS" = --image-fill ]; then
        flog=$CH/selftest_fill.log
        : > "$flog"
        selftest_pass "$flog" "$CH/selftest_fill_work" --image-fill \
            --baseline "$LLM/scripts/host/selftest_sim.fill.baseline"
        cat "$flog" >> "$log"
        rm -f "$flog"
        # A failure of either pass wins over a missing prerequisite (4),
        # and that over a pass.
        if [ "$rc" -eq 0 ] || { [ "$rc" -eq 4 ] && [ "$P_RC" -ne 0 ]; }; then
            rc=$P_RC
        fi
        [ -z "$P_ACC" ] || acc="${acc:+$acc；}$P_ACC"
        cnt="${cnt:+$cnt；}補齊模式（讀 kuda/cubin）$P_CNT"
    fi
    run_log "$log" sh "$LLM/scripts/host/selftest_sim.sh" --selftest
    rc2=$?
    timed_out selftest "$log" && return
    st=$(grep '^自我測試：' "$log" | tail -1)
    if [ "$rc" -eq 4 ] && [ "$rc2" -eq 0 ]; then
        row selftest 略過 "$(elapsed)" "缺少前置條件（system 目錄或核心檔），見 $log；比對邏輯自我測試通過"
    elif [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ]; then
        row selftest 通過 "$(elapsed)" "$cnt；比對邏輯 $st"
        [ -z "$acc" ] || { N_ACC=$((N_ACC + 1)); ACC_NAMES="${ACC_NAMES:+$ACC_NAMES }selftest"; }
        rm -rf "$CH/selftest_work" "$CH/selftest_fill_work"
    else
        row selftest 失敗 "$(elapsed)" "自我測試 $(rc_note "$rc")（$cnt），比對邏輯 $(rc_note "$rc2")；記錄：$log"
        grep -E '^  (失敗|注意)  |^        (原因：|[A-Za-z0-9_]+：)|^          [^ ]' "$log" | head -14 | sed 's/^/      /'
        if grep -q '^== 怎麼處理新的失敗項目' "$log"; then
            echo "      分辨上游差異與 fork 退步的步驟、以及用 --update 記錄新基準的方法：見 $log"
        fi
    fi
}

# ---- simimg ------------------------------------------------------------------
step_simimg() {
    log=$CH/simimg.log
    : > "$log"
    sc=$KUDA/backends/sim_host/tests/run.sh
    if [ ! -d "$KUDA/backends/sim_host" ]; then
        row simimg 略過 "$(elapsed)" "沒有主機模擬接合層（kuda/backends/sim_host 不存在）"
        return
    fi
    if [ ! -f "$sc" ]; then
        row simimg 失敗 "$(elapsed)" "kuda/backends/sim_host 還在，但 kuda/backends/sim_host/tests/run.sh 不見了"
        return
    fi
    rm -rf "$CH/simimg_work"
    SIMIMG_OUT=$CH/simimg_work run_log "$log" sh "$sc"
    rc=$?
    timed_out simimg "$log" && return
    sum=$(grep '^sim_image: [0-9]* passed, [0-9]* failed' "$log" | tail -1)
    if [ "$rc" -eq 4 ]; then
        row simimg 略過 "$(elapsed)" "缺少前置條件，見 $log（$(tail -1 "$log")）"
    elif [ "$rc" -eq 0 ] && [ -n "$sum" ] && printf '%s\n' "$sum" | grep -q ' 0 failed$'; then
        row simimg 通過 "$(elapsed)" "$sum"
        rm -rf "$CH/simimg_work"
    else
        row simimg 失敗 "$(elapsed)" "$(rc_note "$rc")；${sum:-沒有摘要行}；記錄：$log"
        grep -E 'FAIL|失敗' "$log" | head -8 | sed 's/^/      /'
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
    timed_out api "$log" && return
    st=$(grep '^自我測試：' "$log" | tail -1)
    if [ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ]; then
        row api 通過 "$(elapsed)" "$(grep '^結果：' "$log" | head -1)；鎖定邏輯 $st"
        sed -n '/^== API 鎖定檢查/,/^結果：/p' "$log" |
            awk '/^  注意/ { on = 1; print; next } on && /^        / { print; next } { on = 0 }' | sed 's/^/      /'
    else
        row api 失敗 "$(elapsed)" "API 鎖 $(rc_note "$rc")，鎖定邏輯自我測試 $(rc_note "$rc2")；記錄：$log"
        {
            sed -n '/^== API 鎖定檢查/,/^結果：/p' "$log" | grep -E '^  失敗|^          |^結果'
            sed -n '/^== api_lock.sh 自我測試/,$p' "$log" | grep -E '^  失敗|^自我測試'
        } | head -10 | sed 's/^/      /'
    fi
}

# ---- x --------------------------------------------------------------------------------
step_x() {
    log=$CH/x.log
    : > "$log"
    if [ ! -d "$LLM/experimental" ]; then
        row x 略過 "$(elapsed)" "沒有實驗層（llm/experimental 不存在）"
        return
    fi
    if [ ! -f "$LLM/experimental/tests/run.sh" ]; then
        row x 失敗 "$(elapsed)" "llm/experimental 還在，但 llm/experimental/tests/run.sh 不見了"
        return
    fi
    # The gate always runs the full test_dev (with --wrap): drop the opt-out.
    if [ -n "${LLMX_NO_WRAP+set}" ]; then
        echo "  注意  已清掉環境變數 LLMX_NO_WRAP（原本是「$LLMX_NO_WRAP」）：它會讓 test_dev 少跑錯誤注入與記憶體帳目的檢查"
        unset LLMX_NO_WRAP
    fi
    X_TESTS_OUT=$CH/x_work run_log "$log" sh "$LLM/experimental/tests/run.sh" --cc "$CC"
    rc=$?
    timed_out x "$log" && return
    res=$(grep '^結果：' "$log" | tail -1)
    cnts=$(grep '^合計：' "$log" | tail -1 | sed 's/^合計：//')
    if [ "$rc" -eq 0 ]; then
        row x 通過 "$(elapsed)" "$res（$cnts）"
        case $res in 結果：通過（*) partly x ;; esac
    else
        row x 失敗 "$(elapsed)" "$(rc_note "$rc")；${res:-沒有結果行}；記錄：$log（建置與執行目錄 $CH/x_work）"
        sed -n '/^== 實驗測試總表/,$p' "$log" | grep '失敗' | head -12 | sed 's/^/      /'
        # the detail lines run.sh prints before its table (they carry the hints)
        sed '/^== 實驗測試總表/,$d' "$log" | grep -E '^      (  )?(FAIL|失敗)' | head -10 | sed 's/^/  /'
    fi
}

# ---- abi --------------------------------------------------------------------------------
step_abi() {
    log=$CH/abi.log
    : > "$log"
    if [ ! -d "$KUDA/experimental" ]; then
        row abi 略過 "$(elapsed)" "沒有實驗層（kuda/experimental 不存在）"
        return
    fi
    if [ ! -f "$KUDA/experimental/ops/tests/abi_check.sh" ]; then
        row abi 失敗 "$(elapsed)" "kuda/experimental 還在，但 kuda/experimental/ops/tests/abi_check.sh 不見了"
        return
    fi
    ABI_WORK_DIR=$CH/abi_work run_log "$log" sh "$KUDA/experimental/ops/tests/abi_check.sh"
    rc=$?
    timed_out abi "$log" && return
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

# ---- rust -------------------------------------------------------------------------------
step_rust() {
    log=$CH/rust.log
    : > "$log"
    if [ ! -d "$LLM/experimental/rust" ]; then
        row rust 略過 "$(elapsed)" "沒有 Rust 工作區（llm/experimental/rust 不存在）"
        return
    fi
    if [ ! -f "$LLM/experimental/rust/tests/run.sh" ]; then
        row rust 失敗 "$(elapsed)" "llm/experimental/rust 還在，但 llm/experimental/rust/tests/run.sh 不見了"
        return
    fi
    rm -rf "$CH/rust_work"
    RUST_TESTS_OUT=$CH/rust_work run_log "$log" sh "$LLM/experimental/rust/tests/run.sh" --cc "$CC"
    rc=$?
    timed_out rust "$log" && return
    sum=$(grep '^rust: [0-9]* passed, [0-9]* failed, [0-9]* skipped$' "$log" | tail -1)
    if [ "$rc" -eq 4 ]; then
        row rust 略過 "$(elapsed)" "$(tail -1 "$log")"
    elif [ "$rc" -eq 0 ] && [ -n "$sum" ]; then
        row rust 通過 "$(elapsed)" "$sum"
        case $sum in *" 0 skipped") ;; *) partly rust ;; esac
        rm -rf "$CH/rust_work"
    else
        row rust 失敗 "$(elapsed)" "$(rc_note "$rc")；${sum:-沒有摘要行}；記錄：$log"
        grep -E '^  失敗  ' "$log" | head -8 | sed 's/^/      /'
    fi
}

TITLE_b1="B1 轉接層自檢"
TITLE_selftest="模擬自我測試與基準"
TITLE_simimg="主機模擬接合層"
TITLE_api="API 鎖"
TITLE_x="實驗層測試"
TITLE_abi="實驗核心 ABI"
TITLE_rust="Rust 工作區"

for s in $ALL_STEPS; do
    if ! want "$s"; then
        # excluded on request: a table row, but not a run
        r=$(why_not "$s")
        printf '%s|%s|%s|%s\n' "$s" 未執行 - "依要求沒有執行（$r）" >> "$TABLE"
        N_EXCL=$((N_EXCL + 1))
        EXCL_NAMES="${EXCL_NAMES:+$EXCL_NAMES }$s"
        continue
    fi
    eval "title=\$TITLE_$s"
    echo "== [$s] $title =="
    STEP_T0=$(date +%s)
    STEP_TIMED_OUT=0
    "step_$s"
done

echo "== 主機離線檢查總表（編譯器 $CC，共 $(($(date +%s) - T_ALL)) 秒）=="
while IFS='|' read -r n r s note; do
    eval "title=\$TITLE_$n"
    printf '  %-9s %-4s %5s 秒  %s：%s\n' "$n" "$r" "$s" "$title" "$note"
done < "$TABLE"
echo
if [ "$N_FAIL" -eq 0 ]; then
    res=
    [ "$N_SKIP" -eq 0 ] || res="$N_SKIP 項略過"
    [ "$N_PART" -eq 0 ] || res="${res:+$res；}$N_PART 項部分略過：$PART_NAMES"
    [ "$N_EXCL" -eq 0 ] || res="${res:+$res；}$N_EXCL 項未執行：$EXCL_NAMES"
    [ "$N_ACC" -eq 0 ] || res="${res:+$res；}$N_ACC 項用了已接受的例外：$ACC_NAMES"
    if [ -n "$res" ]; then
        echo "結果：通過（$res）"
    else
        echo "結果：全部通過"
    fi
    exit 0
fi
echo "結果：有 $N_FAIL 項失敗（記錄在 $CH）"
exit 1
