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
#   3. llm_x 煙霧測試：--help、用法錯誤回傳 2、合成的 F32 模型（llama、qwen2）
#      fold 之後原檔與折疊檔的 ce --check 都一致且 CE 相同、gemma 拒絕、bench 小尺寸；
#   4. 真顯卡版的離線檢查：CUDA_MOCK=1 sh llm/experimental/build.sh cuda（B1 假驅動，
#      只檢查編譯與連結），再用假驅動跑 llm_x：嚴格模式要回報 named symbol not found，
#      寬鬆模式（MOCK_CUDA_ANY_KERNEL=1）要正常跑完、不能當掉（結果沒有意義）。
#   最後印出總表。全部通過時結束碼 0，有失敗時 1，用法錯誤 2。
#   缺少前置條件（例如 kuda/cubin/ops.cubin）的項目列為「略過」，不算失敗。
#
# 主倉庫的 system/ 目錄：只有用到穩定版 CLI 合成模型的項目（test_ext、test_e2e、mksyn，
# 以及要用 mksyn 的煙霧測試與假驅動版 ce 檢查）在上游較新的 CLI 下需要它的標頭；
# 這時沒有 system/ 就列為「略過」（附原因），其他項目照常執行。fork 目前的 CLI 不需要。
# 環境變數：CC、HOST_OPT、CFLAGS_EXTRA、EWOKOS_SYS（傳給建置腳本），
#           OUT_DIR（建置與執行的目錄，預設 projects/llm/build/x_tests_run）。
# 所有產出都在 OUT_DIR（git 不追蹤的 llm/build/ 底下），不會寫進程式碼庫。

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

W=${OUT_DIR:-$LLM/build/x_tests_run}
rm -rf "$W"
mkdir -p "$W/logs" "$W/run" || { echo "無法建立 $W" >&2; exit 1; }
W=$(cd "$W" && pwd)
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

# rc_note <rc>: explanation of an exit status
rc_note() {
    if [ "$1" -ge 128 ]; then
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
    (cd "$_cwd" && "$@") > "$_log" 2>&1
    _rc=$?
    _dt=$(($(date +%s) - _t0))
    _s=$(summary "$_log" "$_pfx")
    _p=${_s% *}
    _f=${_s#* }
    [ -n "$_s" ] || { _p=-; _f=-; }
    _left=$(ls -A "$_cwd" | wc -l | tr -d ' ')
    if [ "$_rc" -eq 0 ] && [ -n "$_s" ] && [ "$_f" -eq 0 ] && [ "$_p" -gt 0 ] && [ "$_left" -eq 0 ]; then
        row "$_name" 通過 "$_p" "$_f" "$_dt"
    else
        _why=$(rc_note "$_rc")
        [ -n "$_s" ] || _why="$_why，沒有摘要行"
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
    grep -E '^  (失敗|略過)  ' "$W/logs/build_sim.log" | sed 's/^/    /'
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

# ---- 2. 測試程式 --------------------------------------------------------------
trun test_xkernels 1 xkernels "$B/test_xkernels" "$CUBIN"
trun test_ref 0 ref "$B/test_ref"
trun test_fold 0 fold "$B/test_fold" .
trun test_dev 0 dev "$B/test_dev" -q
trun test_ext 1 ext "$B/test_ext" "$CUBIN_DIR"
trun test_e2e 1 e2e "$B/test_e2e" "$CUBIN_DIR"
if [ "$BUILT" = 1 ]; then
    run_test llm_x_selftest "llm_x selftest" "$B/llm_x" selftest
else
    row llm_x_selftest 失敗 - - 0 "沒有執行（建置失敗）"
fi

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
    (cd "$SD" && "$@") > "$SD/out.txt" 2>&1
    _rc=$?
    {
        echo "---- $_d：$*"
        cat "$SD/out.txt"
    } >> "$SLOG"
    if [ "$_rc" = "$_want" ]; then sk 1 "$_d（結束碼 $_rc）"; else sk 0 "$_d（結束碼 $_rc，預期 $_want）"; fi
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
    if CUDA_MOCK=1 OUT_DIR=$M sh "$BUILD_SH" cuda >> "$CLOG" 2>&1; then
        ck 1 "CUDA_MOCK=1 build.sh cuda：編譯與連結（只用轉接層的 ku* 函式）"
        MD=$W/run/cuda_mock
        mkdir -p "$MD"
        # mod: any existing file; the mock only checks that it exists
        MOD=$CUBIN
        (cd "$MD" && "$M/llm_x" selftest) > "$MD/o.txt" 2>&1
        rc=$?
        cat "$MD/o.txt" >> "$CLOG"
        [ "$rc" = 2 ]; ck $((1 - $?)) "真顯卡版 selftest 沒有 --module → 用法錯誤（結束碼 $rc）"
        if [ -f "$MOD" ]; then
            (unset MOCK_CUDA_ANY_KERNEL; cd "$MD" && "$M/llm_x" selftest --module "$MOD") > "$MD/o.txt" 2>&1
            rc=$?
            cat "$MD/o.txt" >> "$CLOG"
            [ "$rc" = 1 ] && grep -q 'named symbol not found' "$MD/o.txt"
            ck $((1 - $?)) "嚴格模式：找不到 x_* 核心而失敗（結束碼 $rc，named symbol not found）"
            (cd "$MD" && MOCK_CUDA_ANY_KERNEL=1 "$M/llm_x" selftest --module "$MOD") > "$MD/o.txt" 2>&1
            rc=$?
            cat "$MD/o.txt" >> "$CLOG"
            [ "$rc" -lt 128 ] && grep -q '^llm_x selftest: [0-9]* passed' "$MD/o.txt" &&
                grep -q '^mock: ' "$MD/o.txt"
            ck $((1 - $?)) "寬鬆模式：selftest 跑完、沒有當掉（$(rc_note "$rc")；結果沒有意義）"
            (cd "$MD" && MOCK_CUDA_ANY_KERNEL=1 "$M/llm_x" bench --n 4 --v 100 --e 8 --k 2 \
                --chunk 16 --iters 1 --module "$MOD") > "$MD/o.txt" 2>&1
            rc=$?
            cat "$MD/o.txt" >> "$CLOG"
            [ "$rc" -lt 128 ] && grep -q '^mock: ' "$MD/o.txt"
            ck $((1 - $?)) "寬鬆模式：bench 跑完、沒有當掉（$(rc_note "$rc")）"
            if [ "$MKSYN" = skip ]; then
                ck skip "寬鬆模式：ce（需要 mksyn 寫的合成模型：$(twhy mksyn)）"
            elif [ "$MKSYN" = ok ] && (cd "$MD" && "$B/mksyn" llama f32 m.gguf 16) >> "$CLOG" 2>&1; then
                (cd "$MD" && MOCK_CUDA_ANY_KERNEL=1 "$M/llm_x" ce m.gguf --cubin "$MOD" \
                    --ids 1,2,3,4,5 --check --module "$MOD") > "$MD/o.txt" 2>&1
                rc=$?
                cat "$MD/o.txt" >> "$CLOG"
                [ "$rc" -lt 128 ] && grep -q '^mock: ' "$MD/o.txt"
                ck $((1 - $?)) "寬鬆模式：ce（載入引擎、llm_ext_hidden、上傳 lm_head）跑完、沒有當掉（$(rc_note "$rc")）"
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
        rm -rf "$W"
    fi
    exit 0
fi
echo "結果：有 $N_FAIL 項失敗（建置與執行目錄保留在 $W）"
exit 1
