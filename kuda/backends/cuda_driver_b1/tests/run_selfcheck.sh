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
#   3. 單元測試（含跨執行緒自動綁定 context、重建 context、讀回順序、KUDA_B1_PDL 的允許清單）
#   4. 反向驗證：故意拿掉綁定、故意把發射排到別條 stream、故意讓 kuCtxSynchronize 不等驅動、
#      故意把驅動的 719 原樣交給引擎、
#      故意轉交錯的函式屬性或區塊大小、故意讓 programmatic 屬性（KUDA_B1_PDL=1）
#      不看允許清單、不等同步點、卸載模組或銷毀 context 時不清把手表、拒絕延續到新 context、
#      KUDA_B1_PDL=0 也開啟、一般錯誤當成拒絕或只把 801 當成拒絕，測試必須失敗
#   5. llm.c 的開關：模擬建置不變；真顯卡建置走 GPU 分支
#   6. 用真的建置腳本 build_linux_5090.sh 對假驅動連結出 llm 與 llm_server
#   7. build_cubins_sm120.sh 在各種情況下的摘要與結束碼（用假的 nvcc），
#      以及 kernels.manifest 的必備組涵蓋 llm.c 用 CHECK 取用的每個核心
#   8. 真顯卡建置的引擎載入煙霧測試：假驅動的寬鬆模式（MOCK_CUDA_ANY_KERNEL=1）下
#      跑 llm --selftest，要正常結束（不能因訊號結束，例如記憶體區段錯誤）、
#      至少進到第一個模型的檢查段落、真的發射過核心、沒有模型載入失敗、
#      沒有任何驅動呼叫失敗（引擎 CHECK 的錯誤行），而且要嘛跑到摘要行，
#      要嘛停在允許清單裡的、和資料有關的中止訊息。
#      數值沒有意義，所以不看任何數值檢查有沒有通過。
#      判定規則另外用幾份固定的記錄，以及讓假驅動故意配置失敗的一次執行做反向驗證；
#      再讓假驅動在第 200 次發射回報 719（context 失效，之後每個呼叫都失敗），
#      引擎必須在第一個失敗的 CHECK 停下，不可以當成提醒繼續跑
#
# 所有產物都寫到暫存目錄，不會寫進這個程式碼庫。
# 用法：sh run_selfcheck.sh        （可用 CC、OUT_DIR 覆寫編譯器與暫存目錄）
# 沒有指定 OUT_DIR 時，腳本自己用 mktemp 建暫存目錄：全部通過就刪掉，有失敗就保留並印出位置。
# 需要主倉庫 system 目錄的項目（[2] 的 llm 與 llm_server、[6]、[8]）預設找 projects 旁邊的
# system/；可用 EWOKOS_SYS 指定。找不到時那些項目會略過並說明，不算失敗。

set -u

TESTS=$(cd "$(dirname "$0")" && pwd)
B1=$(dirname "$TESTS")
KUDA=$(cd "$B1/../.." && pwd)
PROJS=$(dirname "$KUDA")
LLM="$PROJS/llm"
SYS=${EWOKOS_SYS:-$(dirname "$PROJS")/system}
# Later steps run from other directories (build_linux_5090.sh changes to
# projects/llm): a relative system dir is taken from the caller's cwd here.
case $SYS in
    /*) ;;
    *)  if [ -d "$SYS" ]; then SYS=$(cd "$SYS" && pwd); else SYS="$(pwd)/$SYS"; fi ;;
esac
MOCK="$TESTS/mock_cuda"
# The mock's permissive mode is switched on for [8] only; all else runs strict.
unset MOCK_CUDA_ANY_KERNEL MOCK_CUDA_STICKY_719_AT KUDA_CUDA_IMPL

CC=${CC:-cc}
# OWN_OUT=1: the scratch dir was created here by mktemp, so it is ours to
# remove at the end (only after a run without failures).  A given OUT_DIR is
# never removed.
OWN_OUT=0
OWN_PATH=
if [ -n "${OUT_DIR:-}" ]; then
    OUT=$OUT_DIR
else
    OUT=$(mktemp -d "${TMPDIR:-/tmp}/kuda_b1_selfcheck.XXXXXX") || OUT=""
    if [ -z "$OUT" ] || [ ! -d "$OUT" ]; then
        echo "無法建立暫存目錄（mktemp 失敗），請用 OUT_DIR 指定。" >&2
        exit 1
    fi
    OWN_OUT=1
    OWN_PATH=$OUT
fi
mkdir -p "$OUT" || { echo "無法建立暫存目錄 $OUT" >&2; exit 1; }
# Absolute from here on: [6] builds from projects/llm, [8] runs in subdirs.
OUT=$(cd "$OUT" && pwd)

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
        # Stable components: a fixed list (upstream's binaries).  Experimental
        # components: every SRC_X_* list that targets.sh defines (X_ENGINE,
        # X_SPEED, X_CLI, X_MODS = every further llm/experimental/<mod>/src,
        # X_MOD_TOOLS = every llm/experimental/<mod>/bin/*.c command-line
        # tool, and whatever is added later), so a new one is checked without
        # editing this script.  Excluded, because they never link against the
        # shim: X_KERNELS_SIM (the C twins of the experimental kernels and
        # their descriptor table, built only into the CPU simulator; the real
        # GPU runs the .cu files through ops_x.cubin).
        X_COMPS=$(set | sed -n 's/^SRC_\(X_[A-Za-z0-9_]*\)=.*/\1/p' | grep -vx 'X_KERNELS_SIM' | sort -u)
        : > "$NM/components.txt"
        # shellcheck disable=SC2086
        for comp in ENGINE TOK GGUF CLI SERVER $X_COMPS; do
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
                # No further experimental module (or module tool) is the
                # normal state: a note, not a skip (check_host counts the
                # skip lines).
                absent) if [ "$comp" = X_MODS ]; then echo "        註：沒有其他實驗模組（llm/experimental/<模組>/src/*.c）"
                        elif [ "$comp" = X_MOD_TOOLS ]; then echo "        註：沒有實驗模組的工具（llm/experimental/<模組>/bin/*.c）"
                        else echo "  略過  元件 $comp：還沒有原始檔"; fi ;;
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
            'int neg_consumer(CUdeviceptr p) { kuMemsetD8(p, 0, 4); return (int)kuStreamQuery(NULL); }' > "$NM/neg_consumer.c"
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
                    && grep -q 'kuMemsetD8_v2' "$NM/neg_a.log" && grep -q 'kuStreamQuery' "$NM/neg_a.log"; then
                ok "反向驗證：使用端呼叫轉接層沒有的 kuMemsetD8、kuStreamQuery 時，檢查會失敗"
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
# (c)-(e): mutations of kuda_cuda.c for the three calls the merged engine
# added.  Each sed must change the file (otherwise the script is out of date)
# and the mutated shim must fail the unit test.
# mut_shim <tag> <sed script> <description>
mut_shim() {
    sed "$2" "$B1/kuda_cuda.c" > "$OUT/mut_$1.c"
    if cmp -s "$B1/kuda_cuda.c" "$OUT/mut_$1.c"; then
        bad "反向驗證 ($1) 沒有改到程式碼（kuda_cuda.c 的寫法變了，請更新這支腳本）"
    elif $CC -std=gnu99 -O1 -I"$KUDA/include" -I"$B1" -c "$OUT/mut_$1.c" -o "$OUT/mut_$1.o" > "$OUT/last.log" 2>&1 \
            && $CC "$OUT/mut_$1.o" "$OUT/cuda_bridge.o" "$OUT/mock_cuda.o" "$OUT/test.o" -lpthread -o "$OUT/test_mut_$1" >> "$OUT/last.log" 2>&1; then
        check_fails "$3" "$OUT/test_mut_$1" "$B1/kuda_cuda.c"
    else
        bad "反向驗證 ($1) 編譯失敗"
    fi
}
# (c) kuCtxSynchronize answers success without waiting for the driver.
mut_shim c 's|return from_drv(kb_ctx_synchronize());   /\* kuCtxSynchronize：.*|return KUDA_SUCCESS;|' \
    "kuCtxSynchronize 不轉交驅動、直接回成功時，測試會失敗"
# (d) kuFuncGetAttribute passes a fixed attribute instead of the caller's.
mut_shim d 's|kb_func_attr(&v, (int)attrib, (void \*)hfunc)|kb_func_attr(\&v, 0, (void *)hfunc)|' \
    "kuFuncGetAttribute 轉交錯的屬性編號時，測試會失敗"
# (e) kuOccupancyMaxActiveBlocksPerMultiprocessor passes a fixed block size.
mut_shim e 's|kb_occupancy_max_blocks(&n, (void \*)func, blockSize, dynamicSMemSize)|kb_occupancy_max_blocks(\&n, (void *)func, 32, dynamicSMemSize)|' \
    "kuOccupancyMaxActiveBlocksPerMultiprocessor 轉交錯的區塊大小時，測試會失敗"
# (f) A sticky CUDA_ERROR_LAUNCH_FAILED (719) reaches the engine unchanged,
# where CHECK() would treat it as advisory and keep going.
mut_shim f 's|if (k != KUDA_ERROR_LAUNCH_FAILED)|if (1)|' \
    "驅動的 719 原樣交給引擎（引擎會當成提醒繼續跑）時，測試會失敗"
# (g) KUDA_B1_PDL=1 gives the attribute to every looked-up kernel, not only
# to x_q4k_mv / x_q6k_mv (x_attn_split and stable kernels would race).
mut_shim g 's|if (g_pdl_fn\[i\] == fn)|if (1)|' \
    "programmatic 屬性不看允許清單時，測試會失敗"
# (h) The attribute is used before the first synchronizing call (while the
# weights may still be written by k3_prepack).
mut_shim h 's|if (g_pdl_armed)|if (1)|' \
    "programmatic 屬性不等同步點就啟用時，測試會失敗"
# (i)/(j) The handle tables survive kuModuleUnload / kuCtxDestroy, so a
# reused handle value could inherit the attribute.
mut_shim i '/^CUresult kuModuleUnload/,/^}/s|    pdl_forget();||' \
    "kuModuleUnload 不清把手表時，測試會失敗"
mut_shim j '/^CUresult kuCtxDestroy_v2/,/^}/s|    pdl_forget();||' \
    "kuCtxDestroy 不清把手表時，測試會失敗"
# (k) A refusal lasts beyond kuCtxDestroy.
mut_shim k 's|    g_pdl_refused = 0;                   /\* a new context asks the driver again \*/||' \
    "驅動拒絕過屬性之後，新的 context 不再嘗試時，測試會失敗"
# (l) Any value of KUDA_B1_PDL (also 0) turns it on.
mut_shim l 's|return v != NULL && strcmp(v, "1") == 0;|return v != NULL;|' \
    "KUDA_B1_PDL=0 也當成開啟時，測試會失敗"
# (m) Every failed attributed launch counts as a refusal, also when the plain
# retry fails too (the error was not the attribute's).
mut_shim m 's|        if (k2 == 0)|        if (1)|' \
    "一般的發射錯誤也當成驅動拒絕屬性時，測試會失敗"
# (n) Only 801 counts as a refusal; other codes go to the engine.
mut_shim n 's|        if (k2 == 0)|        if (k == 801 \&\& k2 == 0)|' \
    "只把 801 當成拒絕（其他錯誤碼交給引擎）時，測試會失敗"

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
# Every kernel file of the aggregate must sit under the same preprocessor
# conditionals as in ops_all.cu (e.g. q4_0_gemv.cu under #ifdef
# KUDACC_PORTABLE, which nvcc does not define): the include count above is
# the same with or without them.
# agg_guards <file>: one line per include, "<file under ops/><TAB><stack of
# the conditionals around it>", sorted.
agg_guards() {
    awk '{
        l = $0; sub(/^[ \t]+/, "", l); gsub(/[ \t]+/, " ", l); sub(/^# /, "#", l)
        if (l ~ /^#(if|ifdef|ifndef)([^A-Za-z0-9_]|$)/) { st[++n] = l; next }
        if (l ~ /^#(elif|else)([^A-Za-z0-9_]|$)/) { if (n > 0) st[n] = st[n] " / " l; next }
        if (l ~ /^#endif([^A-Za-z0-9_]|$)/) { if (n > 0) n--; next }
        if (l ~ /^#include "/) {
            f = l; sub(/^[^"]*"/, "", f); sub(/".*/, "", f); sub(/.*\/ops\//, "", f)
            g = ""; for (i = 1; i <= n; i++) g = g st[i] ";"
            print f "\t" g
        }
    }' "$1" | sort
}
if [ -f "$OUT/cub_ok/ops_llm.cu" ]; then
    agg_guards "$KUDA/scripts/ops_all.cu" > "$OUT/guards_all.txt"
    agg_guards "$OUT/cub_ok/ops_llm.cu" > "$OUT/guards_llm.txt"
    NGUARD=$(awk -F'\t' '$2 != ""' "$OUT/guards_all.txt" | wc -l | tr -d ' ')
    GUARD_BAD=$(comm -23 "$OUT/guards_llm.txt" "$OUT/guards_all.txt" | cut -f1 | tr '\n' ' ')
    # Negative control: the aggregate with its conditionals stripped.
    grep -vE '^[[:space:]]*#[[:space:]]*(if|ifdef|ifndef|elif|else|endif)([^A-Za-z0-9_]|$)' "$OUT/cub_ok/ops_llm.cu" > "$OUT/ops_llm_noguard.cu"
    agg_guards "$OUT/ops_llm_noguard.cu" > "$OUT/guards_neg.txt"
    if [ "$NGUARD" -gt 0 ] && [ -z "$GUARD_BAD" ] && [ -s "$OUT/guards_llm.txt" ] \
            && [ -n "$(comm -23 "$OUT/guards_neg.txt" "$OUT/guards_all.txt")" ]; then
        ok "彙總檔裡每個核心檔都在和 ops_all.cu 相同的條件編譯之下（ops_all.cu 有 $NGUARD 個檔在條件編譯裡；拿掉條件編譯的對照組會被抓到）"
    elif [ "$NGUARD" -eq 0 ]; then
        bad "ops_all.cu 裡找不到任何在條件編譯之下的核心檔（ops_all.cu 的寫法變了，請更新這支腳本）"
    else
        bad "彙總檔的條件編譯和 ops_all.cu 不同：${GUARD_BAD:-（對照組沒有被抓到）}"
    fi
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
        例：optional gelu_mul.cu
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

# Every kernel llm.c fetches with CHECK(kuModuleGetFunction(...)) stops the
# engine when missing, so the file that defines it must be 'required' (only
# that group stops build_cubins_sm120.sh; any other group is dropped from
# ops.cubin with exit code 0).  Names: the string literal of each such call;
# when the name is a variable (rope_name), every literal of that variable's
# "const char *<var> = ...;" initialiser.  File: the ops/ .cu that has
# "__global__ void <name>(".
# chk_kernels <llm.c>: one name per line.
chk_kernels() {
    awk 'function lits(t) {
            while (match(t, /"[A-Za-z_][A-Za-z0-9_]*"/)) {
                print substr(t, RSTART + 1, RLENGTH - 2)
                t = substr(t, RSTART + RLENGTH)
            }
        }
        NR == FNR {
            if (index($0, "CHECK(kuModuleGetFunction(") == 0) next
            t = substr($0, index($0, "CHECK(kuModuleGetFunction("))
            if (t ~ /"[A-Za-z_][A-Za-z0-9_]*"/) { lits(t); next }
            if (match(t, /, *[A-Za-z_][A-Za-z0-9_]* *\) *\)/)) {
                v = substr(t, RSTART + 1, RLENGTH - 1); gsub(/[ )]/, "", v); var[v] = 1
            }
            next
        }
        on { lits($0); if (index($0, ";")) on = 0; next }
        {
            for (v in var)
                if (match($0, "const char \\*" v " *=")) {
                    t = substr($0, RSTART); lits(t)
                    if (!index(t, ";")) on = 1
                }
        }' "$1" "$1" | sort -u
}
# req_check <manifest>: prints one line per problem; returns 1 if any.
req_check() {
    rq_req=$(sed 's/#.*//' "$1" 2>/dev/null | awk '$1 == "required" { print $2 }')
    rq_bad=0
    for k in $CHK_NAMES; do
        rq_files=$(cd "$KUDA/libs/kuda/ops" && grep -lE "__global__[[:space:]]+void[[:space:]]+$k[[:space:]]*\(" ./*.cu gpu/*.cu 2>/dev/null | sed 's|^\./||')
        if [ -z "$rq_files" ]; then
            echo "核心 $k：llm.c 用 CHECK 取用它，但 kuda/libs/kuda/ops/ 裡沒有任何 .cu 定義它（__global__ void $k）"
            rq_bad=1
            continue
        fi
        rq_hit=""
        for f in $rq_files; do
            if printf '%s\n' "$rq_req" | grep -qxF "$f"; then rq_hit=$f; fi
        done
        if [ -z "$rq_hit" ]; then
            echo "核心 $k：llm.c 用 CHECK(kuModuleGetFunction(...)) 取用，定義在 $(echo $rq_files)，但這個檔不在 kernels.manifest 的 required 組；請把它那一行的分組改成 required（FALLBACK_MANIFEST 也要一起改）"
            rq_bad=1
        fi
    done
    [ "$rq_bad" -eq 0 ]
}
CHK_NAMES=$(chk_kernels "$LLMC" 2>/dev/null)
NCHK=$(echo $CHK_NAMES | wc -w | tr -d ' ')
if [ "$NCHK" -eq 0 ]; then
    bad "從 $LLMC 找不到任何 CHECK(kuModuleGetFunction(...)) 取用的核心名稱（llm.c 的寫法變了，請更新這支腳本）"
else
    if req_check "$MANIFEST" > "$OUT/req_check.log"; then
        ok "llm.c 用 CHECK 取用的 $NCHK 個核心（$(echo $CHK_NAMES)）都定義在 kernels.manifest 的 required 組的檔裡"
    else
        bad "kernels.manifest 的 required 組沒有涵蓋 llm.c 用 CHECK 取用的核心"
        sed 's/^/        /' "$OUT/req_check.log"
    fi
    # Negative control: the same check on a copy that demotes q6k_row.cu.
    sed 's/^required[[:space:]][[:space:]]*q6k_row\.cu/optional q6k_row.cu/' "$MANIFEST" > "$OUT/manifest_neg"
    if ! req_check "$OUT/manifest_neg" > "$OUT/req_neg.log" && grep -q '核心 q6k_row：' "$OUT/req_neg.log"; then
        ok "反向驗證：把 q6k_row.cu 改成 optional 時，這項檢查會失敗並指出核心 q6k_row"
    else
        bad "反向驗證：把 q6k_row.cu 改成 optional，必備組檢查卻沒有失敗"
    fi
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
    # A copy of the module with a file (and manifest line) that breaks the
    # naming rule, built from inside $OUT with OUT_DIR and X_OUT_DIR naming
    # the same directory in two spellings (relative, trailing slash).
    rm -rf "$OUT/xops_name" "$OUT/cub_xn"
    cp -R "$XOPS" "$OUT/xops_name"
    printf 'extern "C" __global__ void x_ab(float *p) { p[0] = 1.0f; }\n' > "$OUT/xops_name/x_a-b.cu"
    echo 'optional x_a-b.cu' >> "$OUT/xops_name/manifest"
    rc=$(cd "$OUT" && env NVCC="$FAKE" X_OPS_DIR="$OUT/xops_name" OUT_DIR=cub_xn X_OUT_DIR=./cub_xn/ \
        sh "$CUB" > "$OUT/cub_xn.log" 2>&1; echo $?)
    if [ "$rc" = 0 ] && [ -f "$OUT/cub_xn/ops_x.cubin" ] && ! grep -q 'x_a-b' "$OUT/cub_xn/ops_x_all.cu" \
            && grep -q 'x_a-b.cu 不符合命名規則' "$OUT/cub_xn.log" && ! grep -q '照樣編進模組' "$OUT/cub_xn.log"; then
        ok "實驗核心檔名不符合命名規則（x_a-b.cu）：提醒後不採用，不編進 ops_x.cubin"
    else
        bad "實驗核心檔名不符合命名規則的情況不對（結束碼 ${rc}，見 $OUT/cub_xn.log）"
    fi
    if [ "$rc" = 0 ] && grep -q '不給 --module 也會在這裡找到它' "$OUT/cub_xn.log"; then
        ok "OUT_DIR 與 X_OUT_DIR 用不同寫法指向同一個目錄：摘要照樣說 llm_x 會在那裡找到 ops_x.cubin"
    else
        bad "OUT_DIR 與 X_OUT_DIR 用不同寫法指向同一個目錄時，摘要說錯 ops_x.cubin 的位置（見 $OUT/cub_xn.log）"
    fi
fi

# rms_add.cu is required although llm.c fetches it from its optional table
# (see kernels.manifest): without it gemma4's layer end falls back to a path
# that overwrites the residual.  It must stop the build like any required file.
rc=$(run_cub cub_rms FAKE_NVCC_FAIL=rms_add)
if [ "$rc" = 1 ] && [ ! -f "$OUT/cub_rms/ops.cubin" ] && grep -q "\[必備\] rms_add.cu" "$OUT/cub_rms.log"; then
    ok "rms_add.cu 編不過：結束碼 1，不產生 ops.cubin（gemma4 層尾的退路會蓋掉殘差，所以它是必備）"
else
    bad "rms_add.cu 編不過時建置沒有失敗（結束碼 ${rc}）：沒有它時 gemma4 會算出錯的 logits 卻照樣載入"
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

# A failing run into a directory that holds an earlier good build (the
# bring-up loop reuses kuda/cubin/sm_120) must not leave the old images.
if [ -f "$OUT/cub_ok/ops.cubin" ] && [ -f "$OUT/cub_ok/ops_full.cubin" ]; then
    rm -rf "$OUT/cub_stale" "$OUT/cub_stale2"
    cp -R "$OUT/cub_ok" "$OUT/cub_stale" && cp -R "$OUT/cub_ok" "$OUT/cub_stale2"
    rc=$(run_cub cub_stale FAKE_NVCC_FAIL="q4k_gemv wmma_gemm")
    if [ "$rc" = 1 ] && [ ! -f "$OUT/cub_stale/ops.cubin" ] && [ ! -f "$OUT/cub_stale/ops_full.cubin" ] \
            && [ ! -f "$OUT/cub_stale/ops.cubin.tmp" ]; then
        ok "在已有上次成功產物的目錄重建、必備與純 GPU 核心編不過：結束碼 1，舊的 ops.cubin 與 ops_full.cubin 都被刪掉"
    else
        bad "在已有上次成功產物的目錄重建失敗時，留下了舊的 ops.cubin 或 ops_full.cubin（結束碼 ${rc}）"
    fi
    rc=$(run_cub cub_stale2 FAKE_NVCC_FAIL=wmma_gemm)
    if [ "$rc" = 0 ] && [ -f "$OUT/cub_stale2/ops.cubin" ] && [ ! -f "$OUT/cub_stale2/ops_full.cubin" ] \
            && [ ! -f "$OUT/cub_stale2/ops.cubin.tmp" ]; then
        ok "在已有上次成功產物的目錄重建、只有純 GPU 核心編不過：產生新的 ops.cubin，舊的 ops_full.cubin 被刪掉"
    else
        bad "在已有上次成功產物的目錄重建、只有純 GPU 核心編不過的情況不對（結束碼 ${rc}）"
    fi
else
    bad "沒有全部編得過的產物（$OUT/cub_ok），無法檢查重建時會不會留下舊產物"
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

rc=$(run_cub cub_noops OPS_DIR="$OUT/沒有這個目錄")
if [ "$rc" = 2 ] && grep -q "找不到核心原始檔目錄" "$OUT/cub_noops.log" && [ ! -f "$OUT/cub_noops/ops.cubin" ]; then
    ok "找不到核心原始檔目錄：結束碼 2，訊息指出是哪個目錄"
else
    bad "找不到核心原始檔目錄的情況不對（結束碼 ${rc}）"
fi

echo
echo "[8] 真顯卡建置的引擎載入煙霧測試（假驅動的寬鬆模式）"
# The llm from [6] is linked against the mock driver.  With
# MOCK_CUDA_ANY_KERNEL=1 every kernel name resolves to a no-op, so the engine
# can load every synthetic model and step it, but every number it computes is
# garbage.  What this section must catch is a crash while loading or stepping
# (the missing ALLOCs in weights_bind() died with SIGSEGV in weights_upload)
# and any failing driver call, NOT the outcome of any numeric check.
# smoke_judge applies the rules; it passes iff ALL of:
#   (a) exit code < 128 and not the timeout's 124: the process ended on its
#       own, not by a signal (the shell reports 128+N) and not by a hang;
#   (b) the mock's exit report "mock: N no-op launches" with N > 0: it is
#       printed by a destructor of mock_cuda.c, which runs only on a normal
#       exit()/return from main (never after a signal or abort), and N > 0
#       proves the engine got past loading and launched kernels;
#   (c) at least one selftest section header ("== ... ==", printed after the
#       first model loaded): the first model section was reached;
#   (d) no "load failed" line: under the permissive mock kernel lookup cannot
#       fail, so any model that fails to load is a load-time regression;
#   (e) no failed driver call: the engine's CHECK() prints
#       "llm: <file>.c:<line>: <call> -> <error>" and calls exit(1), a normal
#       exit that (a)-(c) alone accept; a weight upload that fails prints
#       "llm: device alloc failed ...".  The shim itself (kuda_cuda.c,
#       cuda_bridge.c) prints nothing: its errors reach the log only as
#       return codes, i.e. through these two engine lines;
#   (f) the run either printed the summary line ("selftest: N passed, M
#       failed"; its numbers are garbage and not looked at) or its last line
#       is one of SMOKE_ALLOWED_ABORTS below.
# Not required: exit code 0 or any [PASS] line.
# SMOKE_ALLOWED_ABORTS: the ONLY early stops tolerated, one extended regex per
# line, each a data-dependent abort of upstream's engine that does not depend
# on the backend.  Add a line only after reading the engine code behind it.
#   - "llm: qwen35 verify step of 8 tokens > 4": q35_forward() exits when a
#     prefill step is longer than its verify limit (upstream llm.c, qwen35;
#     the selftest's 10-token MTP prompt hits it on every backend).
SMOKE_ALLOWED_ABORTS='^llm: [a-z0-9_]+ verify step of [0-9]+ tokens > [0-9]+$'
# Driver failures of (e), one extended regex per line.
SMOKE_DRIVER_FAIL='^llm: [^ :]+\.c:[0-9]+: .* -> 
^llm: device alloc failed '
# Upper bound for one --selftest run (seconds), used only when timeout(1) exists.
SMOKE_TIMEOUT=${SMOKE_TIMEOUT:-900}
# smoke_judge <log> <exit code>: sets SJ_RULE (empty = pass, otherwise the
# rule that failed: signal hang nomock nosection load driver abort), SJ_WHY
# (the reason, for the message), SJ_NSEC and SJ_SUMMARY.  Works on any log,
# so the canned cases below exercise exactly the code that judges the run.
smoke_judge() {
    sj_log=$1; sj_rc=$2
    SJ_RULE=""; SJ_WHY=""
    # The mock's report goes to stderr (unbuffered) from a destructor, before
    # exit() flushes stdout, so it can land in the middle of a stdout line:
    # drop it and glue the two halves together again.
    awk '{
        if (match($0, /mock: [0-9]+ no-op launches, max [0-9]+ between syncs$/)) {
            held = held substr($0, 1, RSTART - 1)
            next
        }
        print held $0; held = ""
    } END { if (held != "") print held }' "$sj_log" > "$sj_log.clean"
    printf '%s\n' "$SMOKE_ALLOWED_ABORTS" > "$sj_log.allow"
    printf '%s\n' "$SMOKE_DRIVER_FAIL" > "$sj_log.drv"
    # (b): the report may share a line with unflushed stdout, so match anywhere.
    sj_nnop=$(grep -o 'mock: [0-9]* no-op launches' "$sj_log" | tail -1 | awk '{ print $2 }')
    SJ_NSEC=$(grep -c '^== .* ==$' "$sj_log.clean")
    SJ_SUMMARY=$(grep -E '^selftest: [0-9]+ passed' "$sj_log.clean" | tail -1)
    sj_drv=$(grep -m1 -Ef "$sj_log.drv" "$sj_log.clean")
    sj_last=$(grep -v '^[[:space:]]*$' "$sj_log.clean" | tail -1)
    if [ "$sj_rc" -ge 128 ]; then SJ_RULE=signal; SJ_WHY="被訊號 $((sj_rc - 128)) 結束"
    elif [ "$sj_rc" = 124 ] && command -v timeout > /dev/null 2>&1; then SJ_RULE=hang; SJ_WHY="超過 ${SMOKE_TIMEOUT} 秒沒有結束"
    elif [ -z "$sj_nnop" ] || [ "$sj_nnop" -eq 0 ]; then SJ_RULE=nomock; SJ_WHY="沒有假驅動的結束報告（不是正常結束，或沒有發射過任何核心）"
    elif [ "$SJ_NSEC" -eq 0 ]; then SJ_RULE=nosection; SJ_WHY="沒有進到第一個模型的檢查段落"
    elif grep -q 'load failed' "$sj_log.clean"; then SJ_RULE=load; SJ_WHY="有模型載入失敗：$(grep -m1 'load failed' "$sj_log.clean")"
    elif [ -n "$sj_drv" ]; then SJ_RULE=driver; SJ_WHY="有驅動呼叫失敗：$sj_drv"
    elif [ -z "$SJ_SUMMARY" ] && ! printf '%s\n' "$sj_last" | grep -qEf "$sj_log.allow"; then
        SJ_RULE=abort
        SJ_WHY="沒有摘要行，而且停在允許清單（run_selfcheck.sh 的 SMOKE_ALLOWED_ABORTS）以外的地方：${sj_last:-（記錄是空的）}"
    fi
}

# Canned logs: the judge must give every one of them the expected verdict
# (no build and no system dir needed).  One case per line: <name> <exit code>
# <expected rule> ("-" = pass), then the log lines, "|" separated
# ("@MOCK@" stands for the mock's exit report).
SMOKE_MOCK='mock: 12 no-op launches, max 5 between syncs'
mkdir -p "$OUT/smoke_cases"
CASES_BAD=""
NCASES=0
while read -r sc_name sc_rc sc_want sc_lines; do
    [ -n "$sc_name" ] || continue
    NCASES=$((NCASES + 1))
    printf '%s\n' "$sc_lines" | tr '|' '\n' | sed "s/@MOCK@/$SMOKE_MOCK/" > "$OUT/smoke_cases/$sc_name.log"
    smoke_judge "$OUT/smoke_cases/$sc_name.log" "$sc_rc"
    [ "${SJ_RULE:--}" = "$sc_want" ] || CASES_BAD="$CASES_BAD $sc_name（預期 $sc_want，判成 ${SJ_RULE:--}）"
done <<EOF
summary        1   -         llm: device 0: Mock|== a F32: load ==|[FAIL] x|selftest: 3 passed, 1 failed|@MOCK@
allowed_abort  1   -         == a F32: load ==|== qwen35 F32: MTP drafting ==|@MOCK@|llm: qwen35 verify step of 8 tokens > 4
check          1   driver    == a F32: load ==|== b F32: load ==|@MOCK@|llm: libs/engine/src/llm.c:757: kuMemAlloc(&p, nfloats * sizeof(float)) -> out of memory
check_split    1   driver    == a F32: load ==|llm: libs/engine/src/llm.c:7@MOCK@|57: kuMemAlloc(&p, n) -> out of memory
dev_alloc      1   driver    == a F32: load ==|llm: device alloc failed blk.0.attn_q.weight (4096 B), rc=2|selftest: 3 passed, 0 failed|@MOCK@
other_abort    1   abort     == a F32: load ==|@MOCK@|llm: tensor x: unsupported type Q9_K
load           1   load      == a F32: load ==|load failed: llm_selftest_b.gguf|selftest: 3 passed, 1 failed|@MOCK@
no_section     1   nosection llm: device 0: Mock|selftest: 0 passed, 0 failed|@MOCK@
signal         139 signal    == a F32: load ==|== b F32: load ==
no_report      1   nomock    == a F32: load ==|selftest: 3 passed, 0 failed
EOF
if [ "$NCASES" -gt 0 ] && [ -z "$CASES_BAD" ]; then
    ok "判定規則：$NCASES 份固定的記錄都判對（驅動呼叫失敗、允許清單以外的中止、載入失敗、訊號等都判失敗）"
else
    bad "判定規則對固定的記錄判錯了：${CASES_BAD:- 沒有任何記錄}"
fi

# --selftest writes temporary .gguf files into the cwd: run in the scratch dir.
SMOKE_CUBIN="$KUDA/cubin/ops.cubin"
# Negative control: the mock fails this cuMemAlloc call (MOCK_CUDA_FAIL_ALLOC_AT,
# honoured only by mock_cuda.c).  150 lands after the first sections, where
# the engine stops through CHECK(kuMemAlloc(...)) with a normal exit.
SMOKE_FAIL_ALLOC_AT=150
# Launch number that fails stickily with 719 (MOCK_CUDA_STICKY_719_AT, also
# honoured only by mock_cuda.c), and the time limit of that run (seconds).
SMOKE_STICKY_AT=200
SMOKE_STICKY_TIMEOUT=${SMOKE_STICKY_TIMEOUT:-300}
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
    rm -rf "$OUT/smoke" "$OUT/smoke_neg" "$OUT/smoke_fail" "$OUT/smoke_719"
    mkdir -p "$OUT/smoke" "$OUT/smoke_neg" "$OUT/smoke_fail" "$OUT/smoke_719"
    rc=$(smoke_run "$OUT/smoke" "$OUT/smoke.log" MOCK_CUDA_ANY_KERNEL=1 MOCK_CUDA_FAIL_ALLOC_AT=)
    smoke_judge "$OUT/smoke.log" "$rc"
    if [ -z "$SJ_RULE" ]; then
        ok "寬鬆模式下真顯卡建置的引擎能載入並執行（結束碼 ${rc}，走過 $SJ_NSEC 個檢查段落，${SJ_SUMMARY:-沒有摘要行（停在允許的中止訊息：$(grep -v '^[[:space:]]*$' "$OUT/smoke.log.clean" | tail -1)）}；$(grep -o 'mock: [0-9]* no-op launches, max [0-9]* between syncs' "$OUT/smoke.log" | tail -1)）"
    else
        bad "寬鬆模式下真顯卡建置的引擎沒有通過煙霧測試：$SJ_WHY（結束碼 ${rc}）"
        tail -4 "$OUT/smoke.log" | sed 's/^/        /'
    fi
    rc=$(smoke_run "$OUT/smoke_neg" "$OUT/smoke_neg.log" MOCK_CUDA_FAIL_ALLOC_AT=)
    if [ "$rc" != 0 ] && [ "$rc" -lt 128 ] && grep -q 'named symbol not found' "$OUT/smoke_neg.log"; then
        ok "對照組：不開寬鬆模式時，假驅動照樣回報 named symbol not found（結束碼 ${rc}）"
    else
        bad "對照組不對：不開寬鬆模式時應該因 named symbol not found 結束（結束碼 ${rc}）"
        tail -4 "$OUT/smoke_neg.log" | sed 's/^/        /'
    fi
    rc=$(smoke_run "$OUT/smoke_fail" "$OUT/smoke_fail.log" MOCK_CUDA_ANY_KERNEL=1 MOCK_CUDA_FAIL_ALLOC_AT=$SMOKE_FAIL_ALLOC_AT)
    smoke_judge "$OUT/smoke_fail.log" "$rc"
    if [ -n "$SJ_RULE" ]; then
        ok "反向驗證：假驅動讓第 $SMOKE_FAIL_ALLOC_AT 次 cuMemAlloc 失敗時，煙霧測試判為失敗（$SJ_WHY）"
    else
        bad "反向驗證：假驅動讓第 $SMOKE_FAIL_ALLOC_AT 次 cuMemAlloc 失敗，煙霧測試卻判為通過（結束碼 ${rc}）"
        tail -4 "$OUT/smoke_fail.log" | sed 's/^/        /'
    fi
    # Sticky launch failure: the mock fails launch number SMOKE_STICKY_AT with
    # CUDA_ERROR_LAUNCH_FAILED (719) and every later call on that context
    # with 719 too, as the official driver does.  The engine's CHECK() treats
    # KUDA_ERROR_LAUNCH_FAILED as advisory (a GA10B workaround, upstream
    # llm.c), so the shim must hand it on as a fatal code: the engine has to
    # stop on its own with a normal non-zero exit, print a CHECK error line
    # that names 719, and never print an "(advisory #N, continuing)" line.
    # Its own time limit: without the mapping the engine keeps running.
    rc=$(SMOKE_TIMEOUT=$SMOKE_STICKY_TIMEOUT smoke_run "$OUT/smoke_719" "$OUT/smoke_719.log" MOCK_CUDA_ANY_KERNEL=1 MOCK_CUDA_FAIL_ALLOC_AT= MOCK_CUDA_STICKY_719_AT=$SMOKE_STICKY_AT)
    st_why=""
    if [ "$rc" = 0 ] || [ "$rc" -ge 124 ]; then
        st_why="結束碼 ${rc}（應是引擎自己以非零結束碼停下；124 是逾時，128 以上是訊號）"
    elif grep -q '(advisory #[0-9]*, continuing)' "$OUT/smoke_719.log"; then
        st_why="引擎把 719 當成提醒繼續跑：$(grep -m1 '(advisory #' "$OUT/smoke_719.log")"
    elif ! grep -Eq '^llm: [^ :]+\.c:[0-9]+: .* -> .*CUDA_ERROR_LAUNCH_FAILED 719' "$OUT/smoke_719.log"; then
        st_why="沒有指出 719 的 CHECK 錯誤行（最後一行：$(grep -v '^[[:space:]]*$' "$OUT/smoke_719.log" | tail -1)）"
    fi
    if [ -z "$st_why" ]; then
        ok "假驅動讓第 $SMOKE_STICKY_AT 次發射回報 719（context 失效）時，引擎在第一個失敗的 CHECK 停下（結束碼 ${rc}）"
    else
        bad "假驅動讓第 $SMOKE_STICKY_AT 次發射回報 719 時，引擎沒有停下：$st_why"
        tail -4 "$OUT/smoke_719.log" | sed 's/^/        /'
    fi
fi
echo
echo "共 $((PASS + FAIL)) 項：通過 ${PASS}、失敗 $FAIL"
if [ "$OWN_OUT" = 1 ]; then
    if [ "$FAIL" -eq 0 ]; then
        # Only the directory mktemp created above, by the path it returned.
        rm -rf "$OWN_PATH"
        echo "已刪除暫存目錄 $OUT"
    else
        echo "暫存目錄保留在 $OUT（記錄檔在裡面）"
    fi
fi
[ "$FAIL" -eq 0 ]
