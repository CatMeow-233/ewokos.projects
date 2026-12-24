#!/bin/sh
# run.sh - 建置並執行全部實驗測試（CPU 模擬），加上 llm_x 的煙霧測試，
#          以及真顯卡版（假驅動）的離線連結檢查。
#
# 用法：sh llm/experimental/tests/run.sh [選項]
#   --keep        保留建置與執行目錄（預設：全部通過就刪掉，有失敗就保留以便查看）
#   --cc <編譯器> 指定 C 編譯器（等同 CC=<編譯器>；預設 cc）
#   -h, --help    顯示這段說明
#
# 做的事：
#   1. sh llm/experimental/build.sh sim --tests：llm_x 與全部測試程式；
#   2. 每個測試程式在建置目錄底下自己的暫存目錄裡執行（有些會寫暫存 GGUF），
#      從「名稱: N passed, M failed」這一行讀出通過／失敗數，並檢查沒有留下暫存檔：
#        test_xkernels  test_ref  test_fold  test_dev  test_ext  test_e2e  llm_x selftest
#      再加上每個實驗模組的測試程式（llm/experimental/<模組>/tests/test_*.c，照慣例找到，
#      每個一列）：在自己的空目錄裡執行，唯一的參數是 kuda/cubin 目錄；結束碼 0、最後的
#      「<名稱>: N passed, M failed」（<名稱>＝檔名去掉 test_ 與 .c）M＝0、N>0，
#      而且沒有留下暫存檔，才算通過。模組測試程式因為主機缺少條件而略過的小項，要各印
#      一行以「略過 」開頭的訊息（不算通過）；記錄裡有這種行時另外列一列
#      「<名稱>_skips」略過（附行數；執行時在這一列下面印出前 10 行，超過時再印一行
#      說明還有幾行、記錄在哪裡；比對以位元組為準，不受語系影響），所以結果不會是
#      「全部通過」。有 src/*.c 或
#      bin/*.c、卻沒有 tests/test_*.c 的模組列一列「略過」（沒有測試），理由相同；
#      模擬器測試（kuda/experimental/ops/tests/test_*.cpp，照慣例找到）由
#      kuda/experimental/emu/emu_build.sh 用主機的 C++ 編譯器（由 CC 推導）建置，每個一列，
#      規則同模組測試；沒有 C++ 編譯器時列一列「emu」略過；
#      每個測試程式（上面的與模組的）執行時都有三個環境變數：
#        X_MOD_BIN   放模組工具（llm/experimental/<模組>/bin/*.c）建好的執行檔的目錄（絕對路徑），
#                    工具 <名稱> 就是 $X_MOD_BIN/<名稱>
#        X_MOD_SRC   受測這棵樹的 llm/experimental 目錄（絕對路徑），測試程式用它找模組裡
#                    不必建置的檔案（例如 $X_MOD_SRC/formula/py/fnetpy.py）；只能讀，不能寫進去
#        X_TEST_CC   這次用的 C 編譯器（等於 CC，可能含參數，例如「gcc -pipe」；使用時要
#                    按空白拆開，不要加引號當成一個字）
#      建置失敗的工具各列一列「tool:<名稱>」失敗（建好的工具不另外列）；
#      test_dev 沒有用 --wrap 建置（LLMX_NO_WRAP=1，或連結器不支援）時，它的故障
#      注入與裝置記憶體帳目檢查沒有執行，另外列一列 test_dev_wrap「略過」；
#   3. llm_x 煙霧測試：--help、用法錯誤回傳 2、合成的 F32 模型（llama、qwen2）
#      fold 之後原檔與折疊檔的 ce --check 都一致且 CE 相同、gemma 拒絕、bench 小尺寸；
#   4. 真顯卡版的離線檢查：CUDA_MOCK=1 sh llm/experimental/build.sh cuda（B1 假驅動，
#      只檢查編譯與連結），再用假驅動跑 llm_x：嚴格模式要回報 named symbol not found，
#      寬鬆模式（MOCK_CUDA_ANY_KERNEL=1）要正常跑完、不能當掉（結果沒有意義）。
#   5. 引擎 A/B（一列 engine_ab，llm/experimental/tests/engine_ab.sh）：用 LLM_ENGINE=stable 與
#      ext 建置 llm／llm_server（sim，另外 ext 的真顯卡設定連結假驅動），比較 --selftest 的通過／失敗數、
#      --gen-ids 與取樣生成的 token、伺服器的回答（也加 LLM_X5090=1），以及取樣器轉接的編譯期檢查。
#      它在第 2 步開始時於背景執行，總表前收回；需要主倉庫的 system/，沒有時這一列「略過」。
#   最後印出總表。全部通過時結束碼 0，有失敗時 1，用法錯誤 2。
#   缺少前置條件（例如 kuda/cubin/ops.cubin）的項目列為「略過」，不算失敗。
#
# 主倉庫的 system/ 目錄：只有用到穩定版 CLI 合成模型的項目（test_ext、test_e2e、mksyn，
# 以及要用 mksyn 的煙霧測試與假驅動版 ce 檢查）在上游較新的 CLI 下需要它的標頭；
# 這時沒有 system/ 就列為「略過」（附原因），其他項目照常執行。fork 目前的 CLI 不需要。
# 環境變數：CC、HOST_OPT、CFLAGS_EXTRA、EWOKOS_SYS（傳給建置腳本），
#           X_TESTS_OUT（建置與執行的目錄，預設 projects/llm/build/x_tests_run），
#           X_TEST_TIMEOUT（每個測試程式與每個煙霧測試命令的時間上限，秒，預設 1800；
#           0 表示不設上限；沒有 timeout 指令時不設上限。超過的算失敗）。
#           通用的 OUT_DIR 不會被讀取（那是別的腳本的設定）。
#           LLM_SIM_OPS：一律設成 1（不管原本的值）。模擬器只執行得了有 C 對應版本
#           （kuda/libs/kuda/ops/sim_kernels.c）的核心；上游預建的 kuda/cubin/ops.cubin 裡有
#           沒有 C 對應版本的核心（例如 rms_rope_qk），引擎載入核心檔就會選用它們，模擬器
#           啟動時找不到而中止。設了 LLM_SIM_OPS=1，模擬版引擎改載入 C 描述表
#           （上游 llm.c 在 LLM_HOST_UNIFIED_PTR 下的開關，上游 run_sim_selftest.sh 也這樣用）；
#           測試程式照樣收到 kuda/cubin 的路徑。真顯卡版（假驅動）的檢查不受影響。
# 所有產出都在 X_TESTS_OUT（預設在 git 不追蹤的 llm/build/ 底下），不會寫進程式碼庫。
# 目錄安全：run.sh 在它建立或接手（原本是空的）的目錄裡寫一個標記檔 .x_tests_run；
# 已經存在、不是空的、又沒有標記檔的目錄一律拒絕使用（結束碼 2）。清理時只刪它自己
# 產生的子目錄與檔案（logs run sim cuda_mock engine table.txt 與標記檔），目錄本身只有在是
# run.sh 建立的、而且清完是空的時候才移除。

TESTS_DIR=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$TESTS_DIR/../../.." && pwd)
LLM=$PROJS/llm
KUDA=$PROJS/kuda
BUILD_SH=$LLM/experimental/build.sh
CUBIN_DIR=$KUDA/cubin
CUBIN=$CUBIN_DIR/ops.cubin

KEEP=0
while [ $# -gt 0 ]; do
    case $1 in
        --keep) KEEP=1 ;;
        --cc)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "--cc 後面要接編譯器名稱" >&2
                exit 2
            fi
            CC=$2
            export CC
            shift
            ;;
        --cc=*)
            CC=${1#--cc=}
            [ -n "$CC" ] || { echo "--cc 後面要接編譯器名稱" >&2; exit 2; }
            export CC
            ;;
        -h|--help)
            sed -n '2,/^$/s/^# \{0,1\}//p' "$TESTS_DIR/run.sh"
            exit 0
            ;;
        *)
            echo "不認得的參數：$1（說明：sh $0 --help）" >&2
            exit 2
            ;;
    esac
    shift
done
CC=${CC:-cc}
export CC
# Engine loads the C descriptor instead of the prebuilt image (see the header).
LLM_SIM_OPS=1
export LLM_SIM_OPS

TMO=${X_TEST_TIMEOUT:-1800}
case $TMO in
    ''|*[!0-9]*)
        echo "X_TEST_TIMEOUT 要是秒數（非負整數），現在是「$TMO」" >&2
        exit 2
        ;;
esac
HAVE_TIMEOUT=0
if [ "$TMO" -gt 0 ] && command -v timeout > /dev/null 2>&1; then
    HAVE_TIMEOUT=1
fi

# ---- work directory ------------------------------------------------------------
# Only X_TESTS_OUT names it (the generic OUT_DIR belongs to other scripts and
# is ignored).  run.sh deletes only what it created: the marker file records
# that the directory was created ("created") or adopted while empty
# ("adopted") by run.sh; a non-empty directory without it is refused.
W=${X_TESTS_OUT:-$LLM/build/x_tests_run}
MARK=.x_tests_run
WKIND=
if [ -e "$W" ] && [ ! -d "$W" ]; then
    echo "X_TESTS_OUT 指的「$W」已經存在，但不是目錄；請換一個目錄。" >&2
    exit 2
elif [ -d "$W" ]; then
    if [ -f "$W/$MARK" ]; then
        WKIND=$(sed -n 1p "$W/$MARK")
    elif [ -z "$(ls -A "$W" 2>/dev/null)" ]; then
        WKIND=adopted
        echo adopted > "$W/$MARK" || { echo "無法寫入 $W" >&2; exit 1; }
    else
        echo "拒絕使用「$W」：目錄已經存在、不是空的，而且沒有 run.sh 的標記檔 $MARK。" >&2
        echo "run.sh 只會清理它自己建立的目錄，不會動別人的檔案。請用 X_TESTS_OUT 指定一個" >&2
        echo "不存在或空的目錄；如果這是舊版 run.sh 留下的目錄，確認內容不需要之後自己刪掉。" >&2
        exit 2
    fi
else
    mkdir -p "$W" || { echo "無法建立 $W" >&2; exit 1; }
    WKIND=created
    echo created > "$W/$MARK" || { echo "無法寫入 $W" >&2; exit 1; }
fi
W=$(cd "$W" && pwd)
# clean_work: removes the entries run.sh creates, never anything else
clean_work() {
    rm -rf "$W/logs" "$W/run" "$W/sim" "$W/cuda_mock" "$W/engine"
    rm -f "$W/table.txt"
}
clean_work
mkdir -p "$W/logs" "$W/run" || { echo "無法建立 $W" >&2; exit 1; }
B=$W/sim
M=$W/cuda_mock
TABLE=$W/table.txt
: > "$TABLE"
N_FAIL=0
N_SKIP=0
T_ALL=$(date +%s)

echo "== 實驗測試（編譯器 $CC，目錄 $W）=="

# row <名稱> <結果> <通過> <失敗> <秒> [備註]
row() {
    printf '%s|%s|%s|%s|%s|%s\n' "$1" "$2" "$3" "$4" "$5" "${6:-}" >> "$TABLE"
    case $2 in
        失敗) N_FAIL=$((N_FAIL + 1)) ;;
        略過) N_SKIP=$((N_SKIP + 1)) ;;
    esac
    printf '  %-16s %s  %s/%s  %ss  %s\n' "$1" "$2" "$3" "$4" "$5" "${6:-}"
}

# summary <log> <prefix>: prints "N M" of the last "<prefix>: N passed, M failed" line
summary() {
    sed -n "s/^$2: \([0-9][0-9]*\) passed, \([0-9][0-9]*\) failed\$/\1 \2/p" "$1" | tail -1
}

# tmo <cmd...>: runs the command under timeout(1) with X_TEST_TIMEOUT when
# available; its exit status 124 then means the limit was exceeded.
tmo() {
    if [ "$HAVE_TIMEOUT" = 1 ]; then
        timeout "$TMO" "$@"
    else
        "$@"
    fi
}

# rc_note <rc>: explanation of an exit status
rc_note() {
    if [ "$1" = 124 ] && [ "$HAVE_TIMEOUT" = 1 ]; then
        echo "超過 $TMO 秒（X_TEST_TIMEOUT），被 timeout 中止"
    elif [ "$1" -ge 128 ]; then
        echo "結束碼 $1（被訊號 $(($1 - 128)) 中止）"
    else
        echo "結束碼 $1"
    fi
}

# run_test <名稱> <摘要前綴> <命令...>: runs in its own empty cwd, which must
# stay empty (temporary files deleted by the test).
run_test() {
    _name=$1
    _pfx=$2
    shift 2
    _cwd=$W/run/$_name
    _log=$W/logs/$_name.log
    mkdir -p "$_cwd"
    _t0=$(date +%s)
    (cd "$_cwd" && tmo "$@") > "$_log" 2>&1
    _rc=$?
    judge_test "$_name" "$_pfx" "$_rc" $(($(date +%s) - _t0))
}

# judge_test <名稱> <摘要前綴> <結束碼> <秒>: the row of a finished run_test
# (log $W/logs/<名稱>.log, cwd $W/run/<名稱>)
judge_test() {
    _name=$1
    _pfx=$2
    _rc=$3
    _dt=$4
    _cwd=$W/run/$_name
    _log=$W/logs/$_name.log
    _s=$(summary "$_log" "$_pfx")
    _p=${_s% *}
    _f=${_s#* }
    [ -n "$_s" ] || { _p=-; _f=-; }
    _left=$(ls -A "$_cwd" | wc -l | tr -d ' ')
    if [ "$_rc" -eq 0 ] && [ -n "$_s" ] && [ "$_f" -eq 0 ] && [ "$_p" -gt 0 ] && [ "$_left" -eq 0 ]; then
        row "$_name" 通過 "$_p" "$_f" "$_dt"
    else
        _why=$(rc_note "$_rc")
        [ -n "$_s" ] || _why="$_why，沒有摘要行（最後要印出「$_pfx: N passed, M failed」）"
        [ "$_left" -eq 0 ] || _why="$_why，留下 $_left 個暫存檔"
        row "$_name" 失敗 "$_p" "$_f" "$_dt" "$_why（記錄：$_log）"
        grep -E '^(FAIL|  失敗)' "$_log" | head -5 | sed 's/^/      /'
    fi
}

# ---- 1. 建置（sim + 測試程式）-----------------------------------------------
# build.sh builds every test binary on its own and records each one in
# $B/targets.status ("<name>|ok|", "<name>|fail|<why>", "<name>|skip|<why>");
# llm_x itself is built first and stops the build when it fails.
T0=$(date +%s)
OUT_DIR=$B sh "$BUILD_SH" sim --tests > "$W/logs/build_sim.log" 2>&1
BRC=$?
BUILT=0
[ -x "$B/llm_x" ] && BUILT=1
TST=$B/targets.status
[ -f "$TST" ] || : > "$TST"
NBSKIP=$(grep -c '|skip|' "$TST")
if [ "$BRC" -eq 0 ] && [ "$BUILT" = 1 ]; then
    row build_sim 通過 1 0 $(($(date +%s) - T0)) "$( [ "$NBSKIP" -eq 0 ] || echo "$NBSKIP 個測試程式略過（見下面）" )"
else
    row build_sim 失敗 0 1 $(($(date +%s) - T0)) "記錄：$W/logs/build_sim.log"
    grep -E '^  (失敗|略過)  |^  工具 .*：建置失敗' "$W/logs/build_sim.log" | sed 's/^/    /'
    tail -20 "$W/logs/build_sim.log" | sed 's/^/      /'
fi

# tstate <name>: ok | skip | fail for one test binary of build.sh
tstate() {
    if [ "$BUILT" != 1 ]; then echo fail; return; fi
    _ts=$(awk -F'|' -v n="$1" '$1 == n { s = $2 } END { print s }' "$TST")
    case $_ts in
        ok) [ -x "$B/$1" ] && echo ok || echo fail ;;
        skip) echo skip ;;
        *) echo fail ;;
    esac
}
# twhy <name>: the reason build.sh recorded
twhy() {
    _tw=$(awk -F'|' -v n="$1" '$1 == n { r = $3 } END { print r }' "$TST")
    [ -n "$_tw" ] || _tw="沒有執行（建置失敗）"
    echo "$_tw"
}
# trun <name> <needs cubin 0/1> <summary prefix> <cmd...>
trun() {
    _rn=$1
    _rc=$2
    shift 2
    case $(tstate "$_rn") in
        skip) row "$_rn" 略過 - - 0 "$(twhy "$_rn")" ;;
        fail) row "$_rn" 失敗 - - 0 "$(twhy "$_rn")" ;;
        *)
            if [ "$_rc" = 1 ] && [ "$HAVE_CUBIN" != 1 ]; then
                row "$_rn" 略過 - - 0 "找不到 $CUBIN"
            else
                run_test "$_rn" "$@"
            fi
            ;;
    esac
}

HAVE_CUBIN=0
[ -f "$CUBIN" ] && HAVE_CUBIN=1

# Environment of every test program: where the module tools are, where the
# module sources are (read only) and which C compiler is in use (it may
# carry arguments: tests word-split it).
X_MOD_BIN=$B
X_MOD_SRC=$LLM/experimental
X_TEST_CC=$CC
export X_MOD_BIN X_MOD_SRC X_TEST_CC

# ---- 5.（在這裡開始，總表前收回）引擎 A/B ----------------------------------------
# engine_ab.sh builds llm/llm_server with LLM_ENGINE=stable and ext and
# compares them (see its header); it needs the system dir.  It runs in the
# background next to the tests below (it is the longest part of this step:
# the self test of the ext engine); its row is added before the table.
EAB=$TESTS_DIR/engine_ab.sh
EAB_PID=
EAB_SKIP=
EAB_T0=$(date +%s)
if [ ! -f "$EAB" ]; then
    EAB_SKIP="缺少 $EAB"
elif ! (. "$LLM/scripts/host/targets.sh" > /dev/null 2>&1 && host_have_sys); then
    EAB_SKIP="找不到主倉庫的 system 目錄（${EWOKOS_SYS:-projects 旁邊的 system/}；用 EWOKOS_SYS 指定）：llm 與 llm_server 需要它"
else
    mkdir -p "$W/run/engine_ab"
    (cd "$W/run/engine_ab" && tmo sh "$EAB" "$W/engine") > "$W/logs/engine_ab.log" 2>&1 &
    EAB_PID=$!
fi

# ---- 2. 測試程式 --------------------------------------------------------------
trun test_xkernels 1 xkernels "$B/test_xkernels" "$CUBIN"
trun test_ref 0 ref "$B/test_ref"
trun test_fold 0 fold "$B/test_fold" .
trun test_dev 0 dev "$B/test_dev" -q
# test_dev built without --wrap skips its fault-injection and device-memory
# accounting checks (it prints a 略過 line): make that visible in the table,
# so the run does not end with 全部通過.
if [ -f "$W/logs/test_dev.log" ] && grep -q '^略過 fault injection' "$W/logs/test_dev.log"; then
    if [ "${LLMX_NO_WRAP:-}" = 1 ]; then
        _nw="設了 LLMX_NO_WRAP=1"
    else
        _nw="連結器不支援 --wrap（見 $W/logs/build_sim.log）"
    fi
    row test_dev_wrap 略過 - - 0 "$_nw：test_dev 的故障注入與裝置記憶體帳目檢查沒有執行"
fi
trun test_ext 1 ext "$B/test_ext" "$CUBIN_DIR"
trun test_e2e 1 e2e "$B/test_e2e" "$CUBIN_DIR"
if [ "$BUILT" = 1 ]; then
    run_test llm_x_selftest "llm_x selftest" "$B/llm_x" selftest
else
    row llm_x_selftest 失敗 - - 0 "沒有執行（建置失敗）"
fi
# skip_lines <name>: sub-checks the test <name> skipped for lack of something
# on this host (each printed as a line starting with "略過 "): not checked,
# so one 略過 row and the run does not end with 全部通過 (as for
# test_dev_wrap).  LC_ALL=C and -a: the match is on bytes, so a log line
# that is not valid UTF-8 is still counted and shown (in a UTF-8 locale GNU
# grep would call the log binary and stop showing lines).
skip_lines() {
    if [ -f "$W/logs/$1.log" ]; then
        _xk=$(LC_ALL=C grep -a -c '^略過 ' "$W/logs/$1.log")
        if [ "$_xk" -gt 0 ]; then
            row "${1}_skips" 略過 - - 0 "$1 有 $_xk 項小檢查因為這台主機缺少條件而略過（各行以「略過」開頭，執行時印在這一列的下面，最多 10 行）"
            LC_ALL=C grep -a '^略過 ' "$W/logs/$1.log" | head -10 | sed 's/^/      /'
            if [ "$_xk" -gt 10 ]; then
                echo "      …另外 $((_xk - 10)) 行沒有印出：見 $W/logs/$1.log（沒有失敗時這個記錄會被刪掉；要保留請加 --keep）"
            fi
        fi
    fi
}

# Module tests: llm/experimental/<mod>/tests/test_*.c, found by convention
# through targets.sh (X_MOD_TESTS); build.sh builds each as $B/test_<x> and
# the test must end with "<x>: N passed, M failed".  One row each.
XMODT=$( (. "$LLM/scripts/host/targets.sh" > /dev/null 2>&1 && echo $X_MOD_TESTS) )
XMODN=$( (. "$LLM/scripts/host/targets.sh" > /dev/null 2>&1 && echo $X_MOD_NAMES) )
XSEEN=" "
for _xs in $XMODT; do
    _xn=${_xs##*/}
    _xn=${_xn%.c}
    case $XSEEN in *" $_xn "*) continue ;; esac
    XSEEN="$XSEEN$_xn "
    trun "$_xn" 0 "${_xn#test_}" "$B/$_xn" "$CUBIN_DIR"
    skip_lines "$_xn"
done
# Emulator tests: kuda/experimental/ops/tests/test_*.cpp, found by
# convention; kuda/experimental/emu/emu_build.sh builds each with the host
# C++ compiler (derived from CC: gcc -> g++, clang -> clang++, cc -> c++)
# into $B/emu and records it in $B/emu/emu.status.  One row each, run like
# the module tests (own empty cwd, "<name>: N passed, M failed", 略過
# lines); without a C++ compiler one 略過 row "emu".
EMU_SH=$KUDA/experimental/emu/emu_build.sh
if [ -f "$EMU_SH" ]; then
    T0=$(date +%s)
    CC=$CC sh "$EMU_SH" "$B/emu" > "$W/logs/emu_build.log" 2>&1
    _erc=$?
    _est=$B/emu/emu.status
    if [ "$_erc" -eq 2 ] || [ ! -f "$_est" ]; then
        row emu_build 失敗 - - $(($(date +%s) - T0)) "kuda/experimental/emu/emu_build.sh 結束碼 $_erc（記錄：$W/logs/emu_build.log）"
        tail -5 "$W/logs/emu_build.log" | sed 's/^/      /'
    else
        while IFS='|' read -r _en _es _ew; do
            case $_es in
                skip) row emu 略過 - - 0 "$_ew" ;;
                fail) row "$_en" 失敗 - - 0 "$_ew" ;;
                ok)
                    run_test "$_en" "${_en#test_}" "$B/emu/$_en" < /dev/null
                    skip_lines "$_en"
                    ;;
            esac
        done < "$_est"
    fi
fi

# Module tools (llm/experimental/<mod>/bin/*.c): build.sh records each as
# "tool:<name>" in targets.status; one 失敗 row per tool that was not built
# (a tool that was built needs no row: the tests that use it run it).
XTSEEN=" "
for _xn in $(awk -F'|' '$1 ~ /^tool:/ && $2 == "fail" { print $1 }' "$TST"); do
    case $XTSEEN in *" $_xn "*) continue ;; esac
    XTSEEN="$XTSEEN$_xn "
    row "$_xn" 失敗 - - 0 "$(twhy "$_xn")"
done
# A module with sources or tools but no test program: one 略過 row each, so
# an untested module (also one with only bin/*.c) is visible and the result
# is not 全部通過.
for _xm in $XMODN; do
    _xd=$LLM/experimental/$_xm
    _xt=0
    for _xf in "$_xd"/tests/test_*.c; do
        [ -f "$_xf" ] && _xt=1
    done
    [ "$_xt" = 1 ] && continue
    _xs=0
    _xb=0
    for _xf in "$_xd"/src/*.c; do
        [ -f "$_xf" ] && _xs=1
    done
    for _xf in "$_xd"/bin/*.c; do
        [ -f "$_xf" ] && _xb=1
    done
    case $_xs$_xb in
        10) _xw="src/*.c" ;;
        01) _xw="bin/*.c（工具）" ;;
        11) _xw="src/*.c 與 bin/*.c（工具）" ;;
        *) continue ;;
    esac
    row "mod:$_xm" 略過 - - 0 "沒有測試：模組 llm/experimental/$_xm 有 $_xw，但沒有 tests/test_<名稱>.c（最後要印出「<名稱>: N passed, M failed」）"
done

# ---- 3. llm_x 煙霧測試 ------------------------------------------------------------
SP=0
SF=0
SLOG=$W/logs/smoke.log
: > "$SLOG"
# sk <ok 0/1> <描述>
sk() {
    if [ "$1" = 1 ]; then
        SP=$((SP + 1))
        echo "通過  $2" >> "$SLOG"
    else
        SF=$((SF + 1))
        echo "失敗  $2" >> "$SLOG"
        echo "      失敗  $2"
    fi
}
# sx <預期結束碼> <描述> <命令...>: output goes to $SD/out.txt
sx() {
    _want=$1
    _d=$2
    shift 2
    (cd "$SD" && tmo "$@") > "$SD/out.txt" 2>&1
    _rc=$?
    {
        echo "---- $_d：$*"
        cat "$SD/out.txt"
    } >> "$SLOG"
    if [ "$_rc" = "$_want" ]; then
        sk 1 "$_d（結束碼 $_rc）"
    else
        sk 0 "$_d（$(rc_note "$_rc")，預期 $_want）"
    fi
}
# ce_val <file>: the CE value printed by llm_x ce
ce_val() {
    sed -n 's/^平均交叉熵 CE = \([-0-9.eE+]*\)$/\1/p' "$1" | tail -1
}
same_ce() { # <a> <b>: |a-b| <= 1e-5*max(1,|a|)
    awk -v a="$1" -v b="$2" 'BEGIN { d = a - b; if (d < 0) d = -d; s = a < 0 ? -a : a;
        if (s < 1) s = 1; exit !(d <= 1e-5 * s) }'
}

T0=$(date +%s)
MKSYN=$(tstate mksyn)
if [ "$BUILT" = 1 ] && [ "$MKSYN" = skip ]; then
    row smoke 略過 - - 0 "需要 mksyn：$(twhy mksyn)"
elif [ "$BUILT" = 1 ] && [ "$MKSYN" = fail ]; then
    row smoke 失敗 - - 0 "需要 mksyn：$(twhy mksyn)"
elif [ "$BUILT" = 1 ] && [ "$HAVE_CUBIN" = 1 ]; then
    SD=$W/run/smoke
    mkdir -p "$SD"
    X=$B/llm_x
    sx 0 "llm_x --help" "$X" --help
    grep -q '用法：llm_x <子命令>' "$SD/out.txt"; sk $((1 - $?)) "--help 有用法說明"
    sx 0 "llm_x ce --help" "$X" ce --help
    sx 2 "沒有參數 → 用法錯誤" "$X"
    sx 2 "不認得的子命令" "$X" bogus
    sx 2 "ce 不認得的選項" "$X" ce m.gguf --cubin "$CUBIN" --ids 1,2 --nope
    sx 2 "ce 缺 --ids" "$X" ce m.gguf --cubin "$CUBIN"
    sx 2 "ce --ids 格式錯誤" "$X" ce m.gguf --cubin "$CUBIN" --ids 1,x
    sx 2 "ce --chunk 0" "$X" ce m.gguf --cubin "$CUBIN" --ids 1,2 --chunk 0
    sx 2 "fold 少一個參數" "$X" fold a.gguf
    sx 2 "bench --k 大於 --v" "$X" bench --v 10 --k 11
    sx 2 "bench --n 缺值" "$X" bench --n
    sx 2 "selftest 多餘參數" "$X" selftest extra
    for arch in llama qwen2; do
        sx 0 "mksyn $arch F32" "$B/mksyn" "$arch" f32 "$arch.gguf" 16
        sx 0 "fold $arch" "$X" fold "$arch.gguf" "$arch.folded.gguf"
        grep -q '^架構 .*折疊 [1-9][0-9]* 個 norm' "$SD/out.txt"; sk $((1 - $?)) "fold $arch 有折疊 norm"
        sx 0 "ce --check $arch 原檔" "$X" ce "$arch.gguf" --cubin "$CUBIN_DIR" \
            --ids 1,7,42,3,99,200,5,17,250,0,128,64 --chunk 64 --check
        grep -q '：一致$' "$SD/out.txt"; sk $((1 - $?)) "ce --check $arch 原檔與 llm_step 一致"
        CE0=$(ce_val "$SD/out.txt")
        sx 0 "ce --check $arch 折疊檔" "$X" ce "$arch.folded.gguf" --cubin "$CUBIN" \
            --ids 1,7,42,3,99,200,5,17,250,0,128,64 --chunk=7 --check
        grep -q '：一致$' "$SD/out.txt"; sk $((1 - $?)) "ce --check $arch 折疊檔與 llm_step 一致"
        CE1=$(ce_val "$SD/out.txt")
        if [ -n "$CE0" ] && [ -n "$CE1" ] && same_ce "$CE0" "$CE1"; then
            sk 1 "$arch 原檔 CE $CE0 與折疊檔 CE $CE1 相同（容許 1e-5×max(1,CE)）"
        else
            sk 0 "$arch 原檔 CE ${CE0:-?} 與折疊檔 CE ${CE1:-?} 相同（容許 1e-5×max(1,CE)）"
        fi
    done
    sx 1 "fold 輸入＝輸出 → 拒絕" "$X" fold llama.gguf llama.gguf
    sx 0 "mksyn gemma F32" "$B/mksyn" gemma f32 gemma.gguf
    sx 1 "fold gemma → 拒絕" "$X" fold gemma.gguf gemma.folded.gguf
    [ ! -e "$SD/gemma.folded.gguf" ]; sk $((1 - $?)) "fold gemma 沒有產生輸出檔"
    sx 1 "ce gemma（有 softcap）→ 拒絕" "$X" ce gemma.gguf --cubin "$CUBIN" --ids 1,2,3
    grep -q 'softcap' "$SD/out.txt"; sk $((1 - $?)) "ce gemma 說明是 softcap 的關係"
    sx 1 "ce token id 超出詞彙" "$X" ce llama.gguf --cubin "$CUBIN" --ids 1,256
    sx 1 "ce 找不到模型" "$X" ce no_such.gguf --cubin "$CUBIN" --ids 1,2
    sx 0 "bench 小尺寸" "$X" bench --n 4 --v 300 --e 24 --k 5 --chunk 64 --iters 1
    grep -q 'CPU 模擬器的耗時' "$SD/out.txt"; sk $((1 - $?)) "bench 標明是模擬器的耗時"
    # GEMM mode line and gradient digests: untiled, tiled, and an empty
    # LLMX_DEV_TILED (counts as set, so off even with LLM_X5090=1)
    for _bm in 0 1 e; do
        case $_bm in
            e) sx 0 "bench LLMX_DEV_TILED= LLM_X5090=1" env LLMX_DEV_TILED= LLM_X5090=1 \
                   "$X" bench --n 5 --v 300 --e 24 --k 5 --chunk 64 --iters 1 ;;
            *) sx 0 "bench LLMX_DEV_TILED=$_bm" env LLMX_DEV_TILED=$_bm \
                   "$X" bench --n 5 --v 300 --e 24 --k 5 --chunk 64 --iters 1 ;;
        esac
        case $_bm in 1) _bw='^GEMM 模式：分塊' ;; *) _bw='^GEMM 模式：未分塊' ;; esac
        grep -q "$_bw" "$SD/out.txt"; sk $((1 - $?)) "bench（$_bm）印出 GEMM 模式"
        grep '^梯度摘要' "$SD/out.txt" > "$SD/dig_$_bm.txt"
        [ "$(wc -l < "$SD/dig_$_bm.txt")" -eq 2 ]; sk $((1 - $?)) "bench（$_bm）印出兩行梯度摘要"
    done
    cmp -s "$SD/dig_0.txt" "$SD/dig_1.txt"; sk $((1 - $?)) "bench 分塊與未分塊的梯度摘要相同"
    cmp -s "$SD/dig_0.txt" "$SD/dig_e.txt"; sk $((1 - $?)) "bench 空的 LLMX_DEV_TILED 與未分塊相同"
    rm -f "$SD"/dig_*.txt
    rm -f "$SD"/*.gguf "$SD/out.txt"
    row smoke "$( [ "$SF" -eq 0 ] && echo 通過 || echo 失敗 )" "$SP" "$SF" $(($(date +%s) - T0)) \
        "$( [ "$SF" -eq 0 ] || echo "記錄：$SLOG" )"
elif [ "$BUILT" = 1 ]; then
    row smoke 略過 - - 0 "找不到 $CUBIN"
else
    row smoke 失敗 - - 0 "沒有執行（建置失敗）"
fi

# ---- 4. 真顯卡版（假驅動）連結與執行檢查 ----------------------------------------
CP=0
CF=0
CS=0
CLOG=$W/logs/cuda_mock.log
: > "$CLOG"
ck() {
    if [ "$1" = skip ]; then
        CS=$((CS + 1))
        echo "略過  $2" >> "$CLOG"
        echo "      略過  $2"
        return
    fi
    if [ "$1" = 1 ]; then
        CP=$((CP + 1))
        echo "通過  $2" >> "$CLOG"
    else
        CF=$((CF + 1))
        echo "失敗  $2" >> "$CLOG"
        echo "      失敗  $2"
    fi
}
T0=$(date +%s)
if [ ! -f "$KUDA/backends/cuda_driver_b1/tests/mock_cuda/cuda.h" ]; then
    row cuda_mock 略過 - - 0 "找不到 B1 假驅動"
else
    # A real toolkit named in the caller's environment must not replace the mock.
    if (unset CUDA_HOME CUDA_INC CUDA_LINK KUDA_CUDA_IMPL
        CUDA_MOCK=1 OUT_DIR=$M sh "$BUILD_SH" cuda) >> "$CLOG" 2>&1; then
        ck 1 "CUDA_MOCK=1 build.sh cuda：編譯與連結（只用轉接層的 ku* 函式）"
        MD=$W/run/cuda_mock
        mkdir -p "$MD"
        # mod: any existing file; the mock only checks that it exists
        MOD=$CUBIN
        (cd "$MD" && tmo "$M/llm_x" selftest) > "$MD/o.txt" 2>&1
        rc=$?
        cat "$MD/o.txt" >> "$CLOG"
        [ "$rc" = 2 ]; ck $((1 - $?)) "真顯卡版 selftest 沒有 --module → 用法錯誤（$(rc_note "$rc")）"
        if [ -f "$MOD" ]; then
            (unset MOCK_CUDA_ANY_KERNEL; cd "$MD" && tmo "$M/llm_x" selftest --module "$MOD") > "$MD/o.txt" 2>&1
            rc=$?
            cat "$MD/o.txt" >> "$CLOG"
            [ "$rc" = 1 ] && grep -q 'named symbol not found' "$MD/o.txt"
            ck $((1 - $?)) "嚴格模式：找不到 x_* 核心而失敗（$(rc_note "$rc")，named symbol not found）"
            (cd "$MD" && MOCK_CUDA_ANY_KERNEL=1 tmo "$M/llm_x" selftest --module "$MOD") > "$MD/o.txt" 2>&1
            rc=$?
            cat "$MD/o.txt" >> "$CLOG"
            [ "$rc" -lt 128 ] && [ "$rc" != 124 ] && grep -q '^llm_x selftest: [0-9]* passed' "$MD/o.txt" &&
                grep -q '^mock: ' "$MD/o.txt"
            ck $((1 - $?)) "寬鬆模式：selftest 跑完、沒有當掉（$(rc_note "$rc")；結果沒有意義）"
            (cd "$MD" && MOCK_CUDA_ANY_KERNEL=1 tmo "$M/llm_x" bench --n 4 --v 100 --e 8 --k 2 \
                --chunk 16 --iters 1 --module "$MOD") > "$MD/o.txt" 2>&1
            rc=$?
            cat "$MD/o.txt" >> "$CLOG"
            [ "$rc" -lt 128 ] && [ "$rc" != 124 ] && grep -q '^mock: ' "$MD/o.txt"
            ck $((1 - $?)) "寬鬆模式：bench 跑完、沒有當掉（$(rc_note "$rc")）"
            if [ "$MKSYN" = skip ]; then
                ck skip "寬鬆模式：ce（需要 mksyn 寫的合成模型：$(twhy mksyn)）"
            elif [ "$MKSYN" = ok ] && (cd "$MD" && tmo "$B/mksyn" llama f32 m.gguf 16) >> "$CLOG" 2>&1; then
                (cd "$MD" && MOCK_CUDA_ANY_KERNEL=1 tmo "$M/llm_x" ce m.gguf --cubin "$MOD" \
                    --ids 1,2,3,4,5 --check --module "$MOD") > "$MD/o.txt" 2>&1
                rc=$?
                cat "$MD/o.txt" >> "$CLOG"
                [ "$rc" -lt 128 ] && [ "$rc" != 124 ] && grep -q '^mock: ' "$MD/o.txt"
                ck $((1 - $?)) "寬鬆模式：ce（載入引擎、llm_ext_hidden、上傳 lm_head）跑完、沒有當掉（$(rc_note "$rc")）"
                # no --module and no ops_x.cubin next to --cubin (nor in a
                # kuda/cubin/<arch> layout): refused up front, before loading
                (cd "$MD" && MOCK_CUDA_ANY_KERNEL=1 tmo "$M/llm_x" ce m.gguf --cubin "$MD/ops.cubin" \
                    --ids 1,2) > "$MD/o.txt" 2>&1
                rc=$?
                cat "$MD/o.txt" >> "$CLOG"
                [ "$rc" = 2 ] && grep -q '找不到實驗核心模組' "$MD/o.txt"
                ck $((1 - $?)) "ce 沒有 --module、也找不到 ops_x.cubin → 先拒絕（$(rc_note "$rc")，找不到實驗核心模組）"
                rm -f "$MD/m.gguf"
            else
                ck 0 "寫出合成模型給假驅動版 ce 用"
            fi
            rm -f "$MD/o.txt"
        fi
    else
        ck 0 "CUDA_MOCK=1 build.sh cuda：編譯與連結"
        tail -20 "$CLOG" | sed 's/^/      /'
    fi
    CNOTE=
    [ "$CS" -eq 0 ] || CNOTE="其中 $CS 小項略過（需要 mksyn）"
    [ "$CF" -eq 0 ] || CNOTE="${CNOTE:+$CNOTE；}記錄：$CLOG"
    row cuda_mock "$( [ "$CF" -eq 0 ] && echo 通過 || echo 失敗 )" "$CP" "$CF" \
        $(($(date +%s) - T0)) "$CNOTE"
fi

# ---- 5.（收回）引擎 A/B --------------------------------------------------------------
if [ -n "$EAB_PID" ]; then
    wait "$EAB_PID"
    _rc=$?
    judge_test engine_ab engine_ab "$_rc" $(($(date +%s) - EAB_T0))
    skip_lines engine_ab
elif [ -f "$EAB" ]; then
    row engine_ab 略過 - - 0 "$EAB_SKIP"
else
    row engine_ab 失敗 - - 0 "$EAB_SKIP"
fi

# ---- 總表 --------------------------------------------------------------------------
echo
echo "== 實驗測試總表（編譯器 $CC，共 $(($(date +%s) - T_ALL)) 秒）=="
printf '%-18s %-6s %8s %8s %6s  %s\n' "項目" "結果" "通過" "失敗" "秒" "備註"
while IFS='|' read -r n r p f s note; do
    printf '%-16s %-4s %8s %8s %6s  %s\n' "$n" "$r" "$p" "$f" "$s" "$note"
done < "$TABLE"
awk -F'|' '$3 ~ /^[0-9]+$/ && $4 ~ /^[0-9]+$/ { p += $3; f += $4 } END {
    printf "合計：%d 項，檢查通過 %d、失敗 %d\n", NR, p, f }' "$TABLE"
echo
if [ "$N_FAIL" -eq 0 ]; then
    if [ "$N_SKIP" -gt 0 ]; then
        echo "結果：通過（$N_SKIP 項略過）"
    else
        echo "結果：全部通過"
    fi
    if [ "$KEEP" = 1 ]; then
        echo "建置與執行目錄保留在 $W"
    else
        clean_work
        rm -f "$W/$MARK"
        # only a directory run.sh created itself, and only when now empty
        [ "$WKIND" != created ] || rmdir "$W" 2>/dev/null
    fi
    exit 0
fi
echo "結果：有 $N_FAIL 項失敗（建置與執行目錄保留在 $W）"
exit 1
