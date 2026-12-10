#!/bin/sh
# run_selfcheck.sh - 不需要 NVIDIA 顯卡與工具鏈的本機自檢（Mac 或 Linux 都能跑）。
#
# 目的：在把東西帶到 RTX 5090 的機器之前，先排除低級錯誤。
# 這裡用的是 tests/mock_cuda/ 的假標頭與假驅動，所以它能證明的是
# 「轉接層自己前後一致、行為符合設計」，不能證明和真的 CUDA 完全相容。
# 後者列在 README_5090.md 的「待真機驗證」。
#
# 檢查項目：
#   1. 轉接層兩個檔在 -Wall -Wextra -Werror 下編譯無警告
#   2. 符號：使用端（llm、llm_server 與實驗元件，以真顯卡設定編譯）用到的 ku* 符號
#      都由轉接層提供，而轉接層提供的每個 ku* 都是 kuda.h 宣告的函式（不寫死個數）
#   3. 單元測試（含跨執行緒自動綁定 context、重建 context、讀回順序）
#   4. 反向驗證：故意拿掉綁定、故意把發射排到別條 stream，測試必須失敗
#   5. llm.c 的開關：模擬建置不變；真顯卡建置走 GPU 分支
#   6. 用真的建置腳本 build_linux_5090.sh 對假驅動連結出 llm 與 llm_server
#   7. build_cubins_sm120.sh 在各種情況下的摘要與結束碼（用假的 nvcc）
#   8. 真顯卡建置的引擎載入煙霧測試：假驅動的寬鬆模式（MOCK_CUDA_ANY_KERNEL=1）下
#      跑 llm --selftest，要正常結束（不能因訊號結束，例如記憶體區段錯誤）、
#      至少進到第一個模型的檢查段落、真的發射過核心、而且沒有模型載入失敗。
#      數值沒有意義，所以不看摘要行，也不看任何數值檢查有沒有通過
#
# 所有產物都寫到暫存目錄，不會寫進這個程式碼庫。
# 用法：sh run_selfcheck.sh        （可用 CC、OUT_DIR 覆寫編譯器與暫存目錄）
# 需要主倉庫 system 目錄的項目（[2] 的 llm 與 llm_server、[6]、[8]）預設找 projects 旁邊的
# system/；可用 EWOKOS_SYS 指定。找不到時那些項目會略過並說明，不算失敗。

set -u

TESTS=$(cd "$(dirname "$0")" && pwd)
B1=$(dirname "$TESTS")
KUDA=$(cd "$B1/../.." && pwd)
PROJS=$(dirname "$KUDA")
LLM="$PROJS/llm"
SYS=${EWOKOS_SYS:-$(dirname "$PROJS")/system}
MOCK="$TESTS/mock_cuda"
# The mock's permissive mode is switched on for [8] only; all else runs strict.
unset MOCK_CUDA_ANY_KERNEL

CC=${CC:-cc}
OUT=${OUT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/kuda_b1_selfcheck.XXXXXX")}
mkdir -p "$OUT"

PASS=0
FAIL=0
ok()   { PASS=$((PASS + 1)); echo "  通過  $1"; }
bad()  { FAIL=$((FAIL + 1)); echo "  失敗  $1"; }
# check <說明> <指令...>：指令成功算通過
check() { what=$1; shift; if "$@" > "$OUT/last.log" 2>&1; then ok "$what"; else bad "$what"; sed 's/^/        /' "$OUT/last.log" | tail -6; fi; }
# check_fails <說明> <指令...>：指令失敗才算通過
check_fails() { what=$1; shift; if "$@" > "$OUT/last.log" 2>&1; then bad "$what"; else ok "$what"; fi; }

STRICT="-std=gnu99 -O1 -Wall -Wextra -Werror"

echo "暫存目錄：$OUT"
echo
echo "[1] 轉接層編譯（-Wall -Wextra -Werror）"
# shellcheck disable=SC2086
check "kuda_cuda.c（只引入 kuda.h）"      $CC $STRICT -I"$KUDA/include" -I"$B1" -c "$B1/kuda_cuda.c" -o "$OUT/kuda_cuda.o"
# shellcheck disable=SC2086
check "cuda_bridge.c（只引入假的 cuda.h）" $CC $STRICT -I"$MOCK" -I"$B1" -c "$B1/cuda_bridge.c" -o "$OUT/cuda_bridge.o"
# shellcheck disable=SC2086
check "mock_cuda.c"                        $CC $STRICT -I"$MOCK" -c "$MOCK/mock_cuda.c" -o "$OUT/mock_cuda.o"
# shellcheck disable=SC2086
check "test_kuda_cuda.c"                   $CC $STRICT -I"$KUDA/include" -I"$TESTS" -c "$TESTS/test_kuda_cuda.c" -o "$OUT/test.o"

echo
echo "[2] 符號：轉接層提供的 ku* 與使用端用到的 ku*"
# Consumers = the targets.sh components that link against the shim, compiled
# in the real-CUDA configuration (-DLLM_HOST -DLLM_REAL_CUDA, mock cuda.h);
# "used" = their undefined ku* symbols (nm -u).  Only calls that really link
# count: comments, strings and #ifdef KUDA_SIM code drop out, and kuda.h's
# _v2 aliases are already applied.  An absent experimental component (empty
# list) is skipped; one that exists but does not compile is a failure.
NM="$OUT/nm"
mkdir -p "$NM"
# ku* symbols of object files (macOS nm adds a leading underscore: strip it).
syms_defined() { nm -g "$@" 2>/dev/null | awk '$2 == "T" { s = $3; sub(/^_/, "", s); print s }' | grep '^ku' | sort -u; }
syms_undefined() { nm -u "$@" 2>/dev/null | awk 'NF { s = $NF; sub(/^_/, "", s); print s }' | grep '^ku' | sort -u; }
# Functions kuda.h declares: ku* names followed by "(" in the preprocessed
# header (the #define aliases are resolved to the real _v2 names there).
$CC -x c -std=gnu99 -E -P "$KUDA/include/kuda.h" 2> "$NM/declared.err" \
    | grep -oE '(^|[^A-Za-z0-9_])ku[A-Za-z0-9_]+[[:space:]]*\(' \
    | sed 's/^[^k]*//; s/[[:space:]]*($//' | sort -u > "$NM/declared.txt"
# sym_check <used.txt> <defined.txt>: passes iff used is a subset of defined and
# defined is a subset of declared; otherwise prints the offending names, returns 1.
sym_check() {
    sc_missing=$(comm -13 "$2" "$1" | tr '\n' ' ')
    sc_undecl=$(comm -23 "$2" "$NM/declared.txt" | tr '\n' ' ')
    [ -n "$sc_missing" ] && echo "使用端用到、轉接層沒有提供：$sc_missing"
    [ -n "$sc_undecl" ] && echo "轉接層提供、但 kuda.h 沒有宣告：$sc_undecl"
    [ -z "$sc_missing" ] && [ -z "$sc_undecl" ]
}

syms_defined "$OUT/kuda_cuda.o" "$OUT/cuda_bridge.o" > "$NM/defined.txt"
NDECL=$(wc -l < "$NM/declared.txt" | tr -d ' ')
NDEF=$(wc -l < "$NM/defined.txt" | tr -d ' ')

TARGETS="$LLM/scripts/host/targets.sh"
if [ ! -f "$TARGETS" ]; then
    bad "找不到 $TARGETS（使用端的原始檔清單）"
else
    # Source targets.sh in a subshell so its variables do not leak into the
    # later sections.  One line per component in components.txt:
    #   <component> <ok|absent|nosys|fail> <number of sources>
    (
        CUDA_INC=$MOCK
        CUDA_LINK=
        CUDA_MOCK=
        EXTRA_SRCS=
        EWOKOS_SYS=$SYS
        # shellcheck disable=SC1090
        . "$TARGETS" || exit 1
        host_select cuda || exit 1
        : > "$NM/components.txt"
        for comp in ENGINE TOK GGUF CLI SERVER X_ENGINE X_SPEED X_CLI; do
            eval "srcs=\$SRC_$comp"
            nsrc=$(echo $srcs | wc -w | tr -d ' ')
            if [ -z "$srcs" ]; then
                echo "$comp absent 0" >> "$NM/components.txt"
                continue
            fi
            # llm_server.c includes tinyjson.h from the system dir, and
            # upstream's newer bin/llm/llm.c includes ewoksys headers from it:
            # both are checked only when the system dir exists (as in [6]).
            if { [ "$comp" = SERVER ] || [ "$comp" = CLI ]; } && ! host_have_sys; then
                echo "$comp nosys $nsrc" >> "$NM/components.txt"
                continue
            fi
            # shellcheck disable=SC2086
            if host_compile_objs "$NM/obj_$comp" "$HOST_FLAGS $HOST_INCS $INC_X" $srcs > "$NM/$comp.log" 2>&1; then
                echo "$HOST_OBJS" > "$NM/$comp.objs"
                echo "$comp ok $nsrc" >> "$NM/components.txt"
            else
                echo "$comp fail $nsrc" >> "$NM/components.txt"
            fi
        done
    ) > "$NM/targets.log" 2>&1
    if [ ! -s "$NM/components.txt" ]; then
        bad "載入 targets.sh 失敗"; sed 's/^/        /' "$NM/targets.log" | tail -6
    else
        COMP_OK=""
        COMP_FAIL=""
        : > "$NM/consumer_objs.txt"
        while read -r comp st nsrc; do
            case $st in
                ok)     COMP_OK="$COMP_OK $comp"; cat "$NM/$comp.objs" >> "$NM/consumer_objs.txt" ;;
                absent) echo "  略過  元件 $comp：還沒有原始檔" ;;
                nosys)  echo "  略過  元件 $comp：找不到 ${SYS}（llm 與 llm_server 需要 system 目錄的標頭）" ;;
                *)      COMP_FAIL="$COMP_FAIL $comp"
                        bad "元件 $comp（$nsrc 個原始檔）以真顯卡設定編譯失敗，無法檢查它用到的符號"
                        grep -i 'error' "$NM/$comp.log" | head -6 | sed 's/^/        /' ;;
            esac
        done < "$NM/components.txt"
        # shellcheck disable=SC2046
        syms_undefined $(cat "$NM/consumer_objs.txt") > "$NM/used.txt"
        NUSE=$(wc -l < "$NM/used.txt" | tr -d ' ')
        if [ "$NDECL" -gt 0 ] && [ "$NDEF" -gt 0 ] && [ "$NUSE" -gt 0 ] \
                && sym_check "$NM/used.txt" "$NM/defined.txt" > "$NM/check.log"; then
            ok "轉接層定義 $NDEF 個 ku* 符號，都是 kuda.h 宣告的函式（共 $NDECL 個）；使用端（${COMP_OK# }）用到的 $NUSE 個都有提供"
            UNUSED=$(comm -23 "$NM/defined.txt" "$NM/used.txt" | tr '\n' ' ')
            [ -n "$UNUSED" ] && echo "        註：轉接層有、但使用端沒用到的：$UNUSED"
        else
            bad "符號檢查不通過（轉接層 $NDEF 個、kuda.h 宣告 $NDECL 個、使用端用到 $NUSE 個）"
            sed 's/^/        /' "$NM/check.log"
            [ "$NDECL" -gt 0 ] || sed 's/^/        /' "$NM/declared.err" | tail -4
        fi

        # Negative controls: the check itself must catch both kinds of problem.
        printf '%s\n' '#include <kuda.h>' \
            'int neg_consumer(CUdeviceptr p);' \
            'int neg_consumer(CUdeviceptr p) { kuMemsetD8(p, 0, 4); return (int)kuCtxSynchronize(); }' > "$NM/neg_consumer.c"
        printf '%s\n' '#include <kuda.h>' \
            'CUresult kuNotInKudaH(void);' \
            'CUresult kuNotInKudaH(void) { return KUDA_SUCCESS; }' > "$NM/neg_shim.c"
        printf '%s\n' '#include <kuda.h>' \
            'CUresult kuMemGetInfo(size_t *free_b, size_t *total_b) { *free_b = *total_b = 0; return KUDA_SUCCESS; }' > "$NM/pos_shim.c"
        if $CC -std=gnu99 -I"$KUDA/include" -c "$NM/neg_consumer.c" -o "$NM/neg_consumer.o" > "$NM/neg.log" 2>&1 \
                && $CC -std=gnu99 -I"$KUDA/include" -c "$NM/neg_shim.c" -o "$NM/neg_shim.o" >> "$NM/neg.log" 2>&1 \
                && $CC -std=gnu99 -I"$KUDA/include" -c "$NM/pos_shim.c" -o "$NM/pos_shim.o" >> "$NM/neg.log" 2>&1; then
            # Each control starts from a set that passes (used = defined) and
            # differs only in the point under test.
            { cat "$NM/defined.txt"; syms_undefined "$NM/neg_consumer.o"; } | sort -u > "$NM/used_neg.txt"
            if ! sym_check "$NM/used_neg.txt" "$NM/defined.txt" > "$NM/neg_a.log" \
                    && grep -q 'kuMemsetD8_v2' "$NM/neg_a.log" && grep -q 'kuCtxSynchronize' "$NM/neg_a.log"; then
                ok "反向驗證：使用端呼叫轉接層沒有的 kuMemsetD8、kuCtxSynchronize 時，檢查會失敗"
            else
                bad "反向驗證：使用端呼叫轉接層沒有的函式，檢查卻沒有失敗"
            fi
            { cat "$NM/defined.txt"; syms_defined "$NM/neg_shim.o"; } | sort -u > "$NM/defined_neg.txt"
            if ! sym_check "$NM/defined.txt" "$NM/defined_neg.txt" > "$NM/neg_b.log" && grep -q 'kuNotInKudaH' "$NM/neg_b.log"; then
                ok "反向驗證：轉接層多定義 kuda.h 沒有宣告的 ku* 符號時，檢查會失敗"
            else
                bad "反向驗證：轉接層定義了 kuda.h 沒有的符號，檢查卻沒有失敗"
            fi
            { cat "$NM/defined.txt"; syms_defined "$NM/pos_shim.o"; } | sort -u > "$NM/defined_pos.txt"
            if sym_check "$NM/defined.txt" "$NM/defined_pos.txt" > "$NM/pos.log"; then
                ok "轉接層新增 kuda.h 有宣告的函式（例如 kuMemGetInfo）不會讓檢查失敗"
            else
                bad "轉接層新增 kuda.h 有宣告的函式，檢查卻失敗了"; sed 's/^/        /' "$NM/pos.log"
            fi
        else
            bad "反向驗證的暫存檔編譯失敗"; sed 's/^/        /' "$NM/neg.log" | tail -6
        fi
    fi
fi

echo
echo "[3] 單元測試"
check "連結測試程式" $CC "$OUT/kuda_cuda.o" "$OUT/cuda_bridge.o" "$OUT/mock_cuda.o" "$OUT/test.o" -lpthread -o "$OUT/test_kuda_cuda"
if "$OUT/test_kuda_cuda" "$B1/kuda_cuda.c" > "$OUT/unit.log" 2>&1; then
    ok "單元測試全部通過（$(tail -1 "$OUT/unit.log")）"
else
    bad "單元測試有失敗"; sed 's/^/        /' "$OUT/unit.log" | tail -12
fi

echo
echo "[4] 反向驗證：把關鍵行為拿掉後，測試必須失敗"
# (a) 拿掉跨執行緒綁定：把 bind_current 裡真正呼叫驅動的那一行換成「假裝成功」。
sed 's|r = kb_ctx_set_current(ctx);    /\* 新執行緒.*|r = 0;|' "$B1/kuda_cuda.c" > "$OUT/mut_a.c"
if cmp -s "$B1/kuda_cuda.c" "$OUT/mut_a.c"; then
    bad "反向驗證 (a) 沒有改到程式碼（kuda_cuda.c 的寫法變了，請更新這支腳本）"
else
    # shellcheck disable=SC2086
    if $CC -std=gnu99 -O1 -I"$KUDA/include" -I"$B1" -c "$OUT/mut_a.c" -o "$OUT/mut_a.o" > "$OUT/last.log" 2>&1 \
        && $CC "$OUT/mut_a.o" "$OUT/cuda_bridge.o" "$OUT/mock_cuda.o" "$OUT/test.o" -lpthread -o "$OUT/test_mut_a" >> "$OUT/last.log" 2>&1; then
        check_fails "拿掉跨執行緒綁定後，測試會失敗" "$OUT/test_mut_a" "$B1/kuda_cuda.c"
    else
        bad "反向驗證 (a) 編譯失敗"
    fi
fi
# (b) 把發射排到別條 stream。
sed 's|NULL /\* 預設 stream \*/|(CUstream)(void *)1|' "$B1/cuda_bridge.c" > "$OUT/mut_b.c"
if cmp -s "$B1/cuda_bridge.c" "$OUT/mut_b.c"; then
    bad "反向驗證 (b) 沒有改到程式碼（cuda_bridge.c 的寫法變了，請更新這支腳本）"
else
    # shellcheck disable=SC2086
    if $CC -std=gnu99 -O1 -I"$MOCK" -I"$B1" -c "$OUT/mut_b.c" -o "$OUT/mut_b.o" > "$OUT/last.log" 2>&1 \
        && $CC "$OUT/kuda_cuda.o" "$OUT/mut_b.o" "$OUT/mock_cuda.o" "$OUT/test.o" -lpthread -o "$OUT/test_mut_b" >> "$OUT/last.log" 2>&1; then
        check_fails "把發射排到別條 stream 後，測試會失敗" "$OUT/test_mut_b" "$B1/kuda_cuda.c"
    else
        bad "反向驗證 (b) 編譯失敗"
    fi
fi

echo
echo "[5] llm.c 的建置開關"
LLMC="$LLM/libs/engine/src/llm.c"
INCS="-I$LLM/tests/host/shim -I$LLM/include -I$KUDA/include -I$KUDA/libs/kuda/ops"
# 前處理後的內容，用來比較不同巨集組合實際編進去的程式碼。
pp() { out=$1; shift; # shellcheck disable=SC2086
       $CC -x c -std=gnu99 -E -P $INCS "$@" "$LLMC" -o "$out" 2> "$OUT/last.log"; }
pp "$OUT/pp_sim.c"   -DKUDA_SIM -DLLM_HOST
pp "$OUT/pp_sim2.c"  -DKUDA_SIM -DLLM_HOST -DLLM_HOST_UNIFIED_PTR
pp "$OUT/pp_board.c"
pp "$OUT/pp_real.c"  -DLLM_HOST -DLLM_REAL_CUDA
if [ -s "$OUT/pp_sim.c" ] && cmp -s "$OUT/pp_sim.c" "$OUT/pp_sim2.c"; then
    ok "模擬建置（-DKUDA_SIM -DLLM_HOST）預設就是「裝置指標即主機指標」"
else
    bad "模擬建置的預設行為變了"
fi
if [ -s "$OUT/pp_real.c" ] && cmp -s "$OUT/pp_board.c" "$OUT/pp_real.c"; then
    ok "真顯卡建置（-DLLM_HOST -DLLM_REAL_CUDA）編進去的引擎程式碼與板端相同"
else
    bad "真顯卡建置與板端的引擎程式碼不同"
fi
if grep -q 'launch1d(f_scale' "$OUT/pp_real.c" && ! grep -q 'launch1d(f_scale' "$OUT/pp_sim.c"; then
    ok "k_scale：真顯卡走核心發射，模擬才直接讀寫指標"
else
    bad "k_scale 的分支不對"
fi
if grep -q 'gemma4 requires' "$OUT/pp_real.c" && ! grep -q 'gemma4 requires' "$OUT/pp_sim.c"; then
    ok "gemma4 的核心檢查：真顯卡建置有保留"
else
    bad "gemma4 的核心檢查分支不對"
fi
# shellcheck disable=SC2086
check_fails "同時定義 LLM_REAL_CUDA 與 LLM_HOST_UNIFIED_PTR 會在編譯時報錯" \
    $CC -x c -std=gnu99 -fsyntax-only $INCS -DLLM_HOST -DLLM_REAL_CUDA -DLLM_HOST_UNIFIED_PTR "$LLMC"
# shellcheck disable=SC2086
check "llm.c 在真顯卡模式下 -Wall -Wextra -Werror 編譯無警告" \
    $CC -x c -std=gnu99 -Wall -Wextra -Werror -fsyntax-only $INCS -DLLM_HOST -DLLM_REAL_CUDA "$LLMC"

echo
echo "[6] 用 build_linux_5090.sh 對假驅動連結"
if [ -f "$SYS/basic/libs/tinyjson/src/tinyjson.c" ]; then
    if CC="$CC" CUDA_INC="$MOCK" CUDA_LINK="" EXTRA_SRCS="$MOCK/mock_cuda.c" OUT_DIR="$OUT/build" EWOKOS_SYS="$SYS" \
            sh "$LLM/scripts/build_linux_5090.sh" > "$OUT/build.log" 2>&1 \
            && [ -x "$OUT/build/llm" ] && [ -x "$OUT/build/llm_server" ]; then
        ok "llm 與 llm_server 都連結成功（沒有缺少的符號）"
        # 連結用的是假驅動，不能真的推論；只確認執行檔起得來：不帶參數時會印出用法。
        if "$OUT/build/llm" < /dev/null 2>&1 | grep -q "usage: llm"; then ok "llm 執行檔可以啟動（不帶參數時印出用法）"; else bad "llm 執行檔無法啟動"; fi
    else
        bad "build_linux_5090.sh 建置失敗"; grep -i "error\|undefined" "$OUT/build.log" | head -8 | sed 's/^/        /'
    fi
else
    echo "  略過  找不到 ${SYS}（只有 projects 子模組時無法做完整連結）"
fi

echo
echo "[7] build_cubins_sm120.sh 的流程（用假的 nvcc）"
CUB="$KUDA/scripts/build_cubins_sm120.sh"
FAKE="sh $TESTS/fake_nvcc.sh"
MANIFEST="$KUDA/scripts/kernels.manifest"
XOPS="$KUDA/experimental/ops"
# The experimental module also goes to the scratch dir (X_OUT_DIR), never llm/build/.
run_cub() { dir=$1; shift; env "$@" NVCC="$FAKE" OUT_DIR="$OUT/$dir" X_OUT_DIR="$OUT/$dir.x" sh "$CUB" > "$OUT/$dir.log" 2>&1; echo $?; }
# Expected aggregate size: files included by ops_all.cu, minus ops/gpu/ and
# minus the manifest's gpu group.
GPU_LISTED=$(sed 's/#.*//' "$MANIFEST" 2>/dev/null | awk '$1 == "gpu" { print $2 }')
NAGG=$(sed -n 's|^[[:space:]]*#include[[:space:]]*"\.\./libs/kuda/ops/\([^"]*\)".*|\1|p' "$KUDA/scripts/ops_all.cu" \
    | grep -v '^gpu/' | grep -cvxF "${GPU_LISTED:-/}")
# Manifest entries depending on q4k_gemv.cu (reported as dependency failures
# when q4k_gemv fails).
Q4K_DEPENDENTS=$(sed 's/#.*//' "$MANIFEST" 2>/dev/null | awk '{ for (i = 3; i <= NF; i++) if ($i == "q4k_gemv.cu") print $2 }')
# First kernel file of the experimental module (used to inject a failure).
XK=$(sed 's/#.*//' "$XOPS/manifest" 2>/dev/null | awk 'NF >= 2 { sub(/\.cu$/, "", $2); print $2; exit }')

rc=$(run_cub cub_ok FAKE_NVCC_FAIL=)
if [ "$rc" = 0 ] && [ -f "$OUT/cub_ok/ops.cubin" ] && [ -f "$OUT/cub_ok/ops_full.cubin" ]; then ok "全部編得過：結束碼 0，產生 ops.cubin 與 ops_full.cubin"; else bad "全部編得過的情況不對（結束碼 ${rc}）"; fi
if [ -f "$OUT/cub_ok/ops_llm.cu" ] && ! grep '^#include' "$OUT/cub_ok/ops_llm.cu" | grep -q '/gpu/' \
        && [ "$NAGG" -gt 0 ] && [ "$(grep -c '^#include' "$OUT/cub_ok/ops_llm.cu")" -eq "$NAGG" ]; then
    ok "彙總檔含 $NAGG 個核心檔（依 ops_all.cu 與清單算出），不含 ops/gpu/"
else
    bad "彙總檔內容不對（預期 $NAGG 個核心檔）"
fi
# Deliberately a failure: a merge that adds kernel files must classify them.
UNCL=$(awk -F'\t' '$1 == "E" && $5 == "unclassified" { printf "%s ", $3 }' "$OUT/cub_ok/logs/classes.txt" 2>/dev/null)
if [ -n "$UNCL" ] || grep -q '未分類' "$OUT/cub_ok.log"; then
    bad "kernels.manifest 沒有涵蓋全部核心檔。未分類的檔：${UNCL:-（見 $OUT/cub_ok.log）}"
    cat <<EOF
        請在 kuda/scripts/kernels.manifest 為每個未分類的檔加一行：<分組> <檔名.cu> [相依檔.cu ...]
        分組決定這個檔在 5090 上（build_cubins_sm120.sh）編不過時的後果：
          required  llm.c 用 CHECK(kuModuleGetFunction(...)) 取用、每個模型都要的核心。
                    編不過時建置失敗（結束碼 1），不產生 ops.cubin。只有這一組會擋下建置。
          optional  llm.c 選用表裡的核心（缺了退回較慢路徑），或只有某些模型架構載入時
                    才要的核心（例如 qwen35、gemma4；請在註解寫明是哪個架構）。
                    編不過時從 ops.cubin 拿掉再合併，結束碼 0，那些架構會無法載入。
          other     ops_all.cu 有、llm 用不到。編不過時同樣拿掉，結束碼 0。
          gpu       ops/gpu/ 底下的純 GPU 效能核心。不進 ops.cubin，編不過不影響結束碼。
        怎麼判斷：在 llm/libs/engine/src/llm.c 的 kuda_setup() 找這個檔的核心名稱
        （CHECK(...) 是 required；opt[] 表或「needs kernel」「requires」的架構檢查是 optional）。
        用到別的核心檔的裝置函式或巨集時，把那些檔寫在後面當相依檔。
        例：optional rms_add.cu
            optional gemv_an.cu q4k_gemv.cu q6k_gemv.cu
        同一批行也要照抄進 kuda/scripts/build_cubins_sm120.sh 的 FALLBACK_MANIFEST（下一項會比對兩者）。
EOF
else
    ok "kernels.manifest 涵蓋全部核心檔（沒有未分類的檔）"
fi
# The embedded fallback of build_cubins_sm120.sh must equal the manifest
# (group, file and deps of every line, in order; comments and spacing ignored).
# Compared directly: comparing build results alone cannot see a difference in
# the order or the deps of optional entries.
sed 's/#.*//' "$MANIFEST" 2>/dev/null | awk 'NF { $1 = $1; print }' > "$OUT/manifest.norm"
awk 'BEGIN { q = sprintf("%c", 39) }
     !on && index($0, "FALLBACK_MANIFEST=" q) == 1 { on = 1; $0 = substr($0, length("FALLBACK_MANIFEST=") + 2) }
     on { last = (substr($0, length($0), 1) == q); if (last) $0 = substr($0, 1, length($0) - 1)
          if (NF) { $1 = $1; print }
          if (last) exit }' "$CUB" > "$OUT/fallback.norm"
if [ -s "$OUT/manifest.norm" ] && cmp -s "$OUT/manifest.norm" "$OUT/fallback.norm"; then
    ok "build_cubins_sm120.sh 內建的 FALLBACK_MANIFEST 和 kernels.manifest 一致（$(wc -l < "$OUT/manifest.norm" | tr -d ' ') 行）"
else
    bad "build_cubins_sm120.sh 內建的 FALLBACK_MANIFEST 和 kernels.manifest 不一致"
    echo "        把 kernels.manifest 去掉註解後的每一行照順序抄進 FALLBACK_MANIFEST。差異（< 清單、> 內建）："
    diff "$OUT/manifest.norm" "$OUT/fallback.norm" | grep '^[<>]' | head -12 | sed 's/^/          /'
fi

if [ -f "$OUT/cub_ok/.gitignore" ] && grep -q '^ops_llm.cu$' "$OUT/cub_ok/.gitignore" && grep -q '^trial/$' "$OUT/cub_ok/.gitignore"; then
    ok "輸出目錄有 .gitignore，擋掉中間產物與含絕對路徑的彙總檔"
else
    bad "輸出目錄沒有產生 .gitignore"
fi

if [ -z "$XK" ]; then
    echo "  略過  沒有實驗模組（$XOPS/manifest），不檢查 ops_x.cubin"
else
    if [ "$rc" = 0 ] && [ -f "$OUT/cub_ok.x/ops_x.cubin" ] && [ ! -f "$OUT/cub_ok/ops_x.cubin" ] \
            && grep -qx 'ops_x.cubin' "$OUT/cub_ok.x/.gitignore"; then
        ok "實驗模組：產生在 X_OUT_DIR 的 ops_x.cubin（不在 ops.cubin 的目錄）"
    else
        bad "實驗模組沒有照預期產生 ops_x.cubin"
    fi
    rc=$(run_cub cub_x FAKE_NVCC_FAIL="$XK")
    if [ "$rc" = 0 ] && [ -f "$OUT/cub_x/ops.cubin" ] && [ ! -f "$OUT/cub_x.x/ops_x.cubin" ] \
            && grep -q '實驗模組 ops_x（不影響結束碼）：失敗' "$OUT/cub_x.log" && grep -q "$XK.cu" "$OUT/cub_x.log"; then
        ok "實驗核心 $XK 編不過：結束碼仍為 0，照樣產生 ops.cubin，沒有 ops_x.cubin，另外回報"
    else
        bad "實驗核心編不過的情況不對（結束碼 ${rc}）"
    fi
fi

rc=$(run_cub cub_req FAKE_NVCC_FAIL=q4k_gemv)
if [ "$rc" = 1 ] && [ ! -f "$OUT/cub_req/ops.cubin" ] && grep -q "q4k_gemv.cu" "$OUT/cub_req.log"; then ok "必備核心編不過：結束碼 1，指出是哪個檔"; else bad "必備核心編不過的情況不對（結束碼 ${rc}）"; fi
DEP_BAD=""
for f in $Q4K_DEPENDENTS; do
    grep -qF "失敗（相依 q4k_gemv.cu 失敗）  [加速] $f" "$OUT/cub_req.log" || \
        grep -qF "失敗（相依 q4k_gemv.cu 失敗）  [必備] $f" "$OUT/cub_req.log" || \
        grep -qF "失敗（相依 q4k_gemv.cu 失敗）  [其他] $f" "$OUT/cub_req.log" || DEP_BAD="$DEP_BAD $f"
done
if [ -n "$Q4K_DEPENDENTS" ] && [ -z "$DEP_BAD" ]; then
    ok "相依 q4k_gemv 的檔（$(echo $Q4K_DEPENDENTS)）回報成「失敗（相依 q4k_gemv.cu 失敗）」，不是各自編不過"
else
    bad "相依失敗的回報不對：${DEP_BAD:-清單裡沒有相依 q4k_gemv.cu 的檔}"
fi

rc=$(run_cub cub_gpu FAKE_NVCC_FAIL=wmma_gemm)
if [ "$rc" = 0 ] && [ -f "$OUT/cub_gpu/ops.cubin" ] && [ ! -f "$OUT/cub_gpu/ops_full.cubin" ]; then ok "只有純 GPU 核心編不過：結束碼仍為 0，照樣產生 ops.cubin"; else bad "純 GPU 核心編不過的情況不對（結束碼 ${rc}）"; fi

rc=$(run_cub cub_opt FAKE_NVCC_FAIL=gemv_an)
if [ "$rc" = 0 ] && [ -f "$OUT/cub_opt/ops.cubin" ] && ! grep -q 'gemv_an' "$OUT/cub_opt/ops_llm.cu" \
        && [ "$(grep -c '^#include' "$OUT/cub_opt/ops_llm.cu")" -eq $((NAGG - 1)) ] && grep -q "不含這些編不過的非必備核心" "$OUT/cub_opt.log"; then
    ok "加速核心編不過：拿掉它重新合併，結束碼 0，並提醒速度會受影響"
else
    bad "加速核心編不過的情況不對（結束碼 ${rc}）"
fi

rc=$(run_cub cub_nomf KERNELS_MANIFEST="$OUT/沒有這個清單")
if [ "$rc" = 0 ] && grep -q '找不到核心分組清單' "$OUT/cub_nomf.log" && [ -f "$OUT/cub_ok/logs/result.txt" ] \
        && cmp -s "$OUT/cub_ok/logs/result.txt" "$OUT/cub_nomf/logs/result.txt" && cmp -s "$OUT/cub_ok/ops_llm.cu" "$OUT/cub_nomf/ops_llm.cu"; then
    ok "找不到 kernels.manifest：說明後改用內建分組，結果和清單完全相同"
else
    bad "找不到 kernels.manifest 的情況不對（結束碼 ${rc}）"
fi

# Simulate an upstream merge that adds a kernel: scratch copies of ops/ and
# ops_all.cu plus a file the manifest does not list.
rm -rf "$OUT/uncl_src"
mkdir -p "$OUT/uncl_src"
if cp -R "$KUDA/libs/kuda/ops" "$OUT/uncl_src/ops" 2> "$OUT/last.log"; then
    printf '%s\n' 'extern "C" __global__ void selfcheck_new_kernel(float *p) { p[0] = 1.0f; }' > "$OUT/uncl_src/ops/selfcheck_new.cu"
    # ops_all.cu has no newline after its last line: add one first.
    { cat "$KUDA/scripts/ops_all.cu"; echo; echo '#include "../libs/kuda/ops/selfcheck_new.cu"'; } > "$OUT/uncl_src/ops_all.cu"
    rc=$(run_cub cub_new OPS_DIR="$OUT/uncl_src/ops" OPS_ALL="$OUT/uncl_src/ops_all.cu")
    if [ "$rc" = 0 ] && grep -q '未分類.*selfcheck_new.cu' "$OUT/cub_new.log" && grep -q '通過  \[加速\] selfcheck_new.cu' "$OUT/cub_new.log" \
            && [ "$(grep -c '^#include' "$OUT/cub_new/ops_llm.cu")" -eq $((NAGG + 1)) ]; then
        ok "清單沒有列到的新核心檔：當成加速核心試編並合併，標成未分類，結束碼 0"
    else
        bad "未分類核心檔的情況不對（結束碼 ${rc}）"
    fi
else
    bad "無法複製 ops 目錄來模擬新核心檔"
fi

rc=$(run_cub cub_arch CUDA_ARCH=sm_999)
if [ "$rc" = 2 ] && grep -q "工具鏈" "$OUT/cub_arch.log"; then ok "工具鏈不認得架構：結束碼 2，訊息說明是工具鏈的問題"; else bad "架構不被支援的情況不對（結束碼 ${rc}）"; fi

rc=$(env NVCC=/不存在/nvcc OUT_DIR="$OUT/cub_none" X_OUT_DIR="$OUT/cub_none.x" sh "$CUB" > "$OUT/cub_none.log" 2>&1; echo $?)
if [ "$rc" = 2 ]; then ok "找不到 nvcc：結束碼 2"; else bad "找不到 nvcc 的情況不對（結束碼 ${rc}）"; fi

echo
echo "[8] 真顯卡建置的引擎載入煙霧測試（假驅動的寬鬆模式）"
# The llm from [6] is linked against the mock driver.  With
# MOCK_CUDA_ANY_KERNEL=1 every kernel name resolves to a no-op, so the engine
# can load every synthetic model and step it, but every number it computes is
# garbage.  What this section must catch is a crash while loading or stepping
# (the missing ALLOCs in weights_bind() died with SIGSEGV in weights_upload),
# NOT the outcome of any numeric check: upstream's selftest keeps growing and
# may stop early on a data-dependent check (e.g. "qwen35 verify step of 8
# tokens > 4", exit 1) before its summary line.  The smoke passes iff ALL of:
#   (a) exit code < 128 and not the timeout's 124: the process ended on its
#       own, not by a signal (the shell reports 128+N) and not by a hang;
#   (b) the mock's exit report "mock: N no-op launches" with N > 0: it is
#       printed by a destructor of mock_cuda.c, which runs only on a normal
#       exit()/return from main (never after a signal or abort), and N > 0
#       proves the engine got past loading and launched kernels;
#   (c) at least one selftest section header ("== ... ==", printed after the
#       first model loaded): the first model section was reached;
#   (d) no "load failed" line: under the permissive mock kernel lookup cannot
#       fail, so any model that fails to load is a load-time regression.
# Not required: the summary line, exit code 0, or any [PASS] line.
# --selftest writes temporary .gguf files into the cwd: run in the scratch dir.
SMOKE_CUBIN="$KUDA/cubin/ops.cubin"
# Upper bound for one --selftest run (seconds), used only when timeout(1) exists.
SMOKE_TIMEOUT=${SMOKE_TIMEOUT:-900}
smoke_run() { # <dir> <log> [env assignments...]
    sr_dir=$1; sr_log=$2; shift 2
    if command -v timeout > /dev/null 2>&1; then
        (cd "$sr_dir" && env "$@" timeout "$SMOKE_TIMEOUT" "$OUT/build/llm" --selftest "$SMOKE_CUBIN" > "$sr_log" 2>&1; echo $?)
    else
        (cd "$sr_dir" && env "$@" "$OUT/build/llm" --selftest "$SMOKE_CUBIN" > "$sr_log" 2>&1; echo $?)
    fi
}
if [ ! -f "$SYS/basic/libs/tinyjson/src/tinyjson.c" ]; then
    echo "  略過  找不到 ${SYS}（需要 [6] 連結出的 llm）"
elif [ ! -x "$OUT/build/llm" ]; then
    bad "沒有 [6] 連結出的 $OUT/build/llm，無法做煙霧測試"
elif [ ! -f "$SMOKE_CUBIN" ]; then
    bad "找不到 $SMOKE_CUBIN"
else
    rm -rf "$OUT/smoke" "$OUT/smoke_neg"
    mkdir -p "$OUT/smoke" "$OUT/smoke_neg"
    rc=$(smoke_run "$OUT/smoke" "$OUT/smoke.log" MOCK_CUDA_ANY_KERNEL=1)
    # (b): the report may share a line with unflushed stdout, so match anywhere.
    nnop=$(grep -o 'mock: [0-9]* no-op launches' "$OUT/smoke.log" | tail -1 | awk '{ print $2 }')
    nsec=$(grep -c '^== .* ==$' "$OUT/smoke.log")
    nlf=$(grep -c 'load failed' "$OUT/smoke.log")
    why=""
    if [ "$rc" -ge 128 ]; then why="被訊號 $((rc - 128)) 結束"
    elif [ "$rc" = 124 ] && command -v timeout > /dev/null 2>&1; then why="超過 ${SMOKE_TIMEOUT} 秒沒有結束"
    elif [ -z "$nnop" ] || [ "$nnop" -eq 0 ]; then why="沒有假驅動的結束報告（不是正常結束，或沒有發射過任何核心）"
    elif [ "$nsec" -eq 0 ]; then why="沒有進到第一個模型的檢查段落"
    elif [ "$nlf" -gt 0 ]; then why="有模型載入失敗：$(grep -m1 'load failed' "$OUT/smoke.log")"
    fi
    if [ -z "$why" ]; then
        summary=$(grep -E '^selftest: [0-9]+ passed' "$OUT/smoke.log" | tail -1)
        ok "寬鬆模式下真顯卡建置的引擎能載入並執行（結束碼 ${rc}，走過 $nsec 個檢查段落，${summary:-沒有摘要行（數值檢查提早結束，不影響判定）}；$(grep -o 'mock: [0-9]* no-op launches, max [0-9]* between syncs' "$OUT/smoke.log" | tail -1)）"
    else
        bad "寬鬆模式下真顯卡建置的引擎沒有通過煙霧測試：$why（結束碼 ${rc}）"
        tail -4 "$OUT/smoke.log" | sed 's/^/        /'
    fi
    rc=$(smoke_run "$OUT/smoke_neg" "$OUT/smoke_neg.log")
    if [ "$rc" != 0 ] && [ "$rc" -lt 128 ] && grep -q 'named symbol not found' "$OUT/smoke_neg.log"; then
        ok "對照組：不開寬鬆模式時，假驅動照樣回報 named symbol not found（結束碼 ${rc}）"
    else
        bad "對照組不對：不開寬鬆模式時應該因 named symbol not found 結束（結束碼 ${rc}）"
        tail -4 "$OUT/smoke_neg.log" | sed 's/^/        /'
    fi
fi
echo
echo "共 $((PASS + FAIL)) 項：通過 ${PASS}、失敗 $FAIL"
[ "$FAIL" -eq 0 ]
