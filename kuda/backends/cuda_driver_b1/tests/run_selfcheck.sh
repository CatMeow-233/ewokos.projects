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
#   2. 轉接層剛好提供 21 個 ku* 符號，而且涵蓋 projects/llm 用到的每一個
#   3. 單元測試（含跨執行緒自動綁定 context、重建 context、讀回順序）
#   4. 反向驗證：故意拿掉綁定、故意把發射排到別條 stream，測試必須失敗
#   5. llm.c 的開關：模擬建置不變；真顯卡建置走 GPU 分支
#   6. 用真的建置腳本 build_linux_5090.sh 對假驅動連結出 llm 與 llm_server
#   7. build_cubins_sm120.sh 在各種情況下的摘要與結束碼（用假的 nvcc）
#
# 所有產物都寫到暫存目錄，不會寫進這個程式碼庫。
# 用法：sh run_selfcheck.sh        （可用 CC、OUT_DIR 覆寫編譯器與暫存目錄）

set -u

TESTS=$(cd "$(dirname "$0")" && pwd)
B1=$(dirname "$TESTS")
KUDA=$(cd "$B1/../.." && pwd)
PROJS=$(dirname "$KUDA")
LLM="$PROJS/llm"
SYS="$(dirname "$PROJS")/system"
MOCK="$TESTS/mock_cuda"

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
echo "[2] 符號：轉接層提供的 ku* 與 llm 用到的 ku*"
# 轉接層實際定義的全域符號（macOS 的 nm 會在前面多一個底線，先拿掉）。
nm -g "$OUT/kuda_cuda.o" 2>/dev/null | awk '$2 == "T" { sub(/^_/, "", $3); print $3 }' | grep '^ku' | sort > "$OUT/defined.txt"
# llm 原始碼裡出現的 ku* 名稱，再依 kuda.h 的巨集換成實際的符號名（例如 kuMemAlloc 對到 kuMemAlloc_v2）。
grep -rhoE '\bku[A-Z][A-Za-z0-9]+\b' "$LLM/libs" "$LLM/bin" --include='*.c' --include='*.h' | sort -u > "$OUT/used_names.txt"
awk '/^#define ku[A-Za-z0-9_]+ +ku[A-Za-z0-9_]+/ { print $2, $3 }' "$KUDA/include/kuda.h" > "$OUT/alias.txt"
while read -r name; do
    real=$(awk -v n="$name" '$1 == n { print $2 }' "$OUT/alias.txt")
    echo "${real:-$name}"
done < "$OUT/used_names.txt" | sort -u > "$OUT/used.txt"
NDEF=$(wc -l < "$OUT/defined.txt" | tr -d ' ')
NUSE=$(wc -l < "$OUT/used.txt" | tr -d ' ')
MISSING=$(comm -13 "$OUT/defined.txt" "$OUT/used.txt" | tr '\n' ' ')
EXTRA=$(comm -23 "$OUT/defined.txt" "$OUT/used.txt" | tr '\n' ' ')
if [ "$NDEF" -eq 21 ]; then ok "轉接層定義了 21 個 ku* 符號"; else bad "轉接層定義了 $NDEF 個 ku* 符號（應為 21）"; fi
if [ -z "$MISSING" ]; then ok "llm 用到的 $NUSE 個 ku* 符號全部都有定義"; else bad "llm 用到但轉接層沒有的符號：$MISSING"; fi
if [ -z "$EXTRA" ]; then ok "沒有多餘的符號"; else bad "轉接層多出 llm 沒用到的符號：$EXTRA"; fi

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
    if CC="$CC" CUDA_INC="$MOCK" CUDA_LINK="" EXTRA_SRCS="$MOCK/mock_cuda.c" OUT_DIR="$OUT/build" \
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
run_cub() { dir=$1; shift; env "$@" NVCC="$FAKE" OUT_DIR="$OUT/$dir" sh "$CUB" > "$OUT/$dir.log" 2>&1; echo $?; }

rc=$(run_cub cub_ok FAKE_NVCC_FAIL=)
if [ "$rc" = 0 ] && [ -f "$OUT/cub_ok/ops.cubin" ] && [ -f "$OUT/cub_ok/ops_full.cubin" ]; then ok "全部編得過：結束碼 0，產生 ops.cubin 與 ops_full.cubin"; else bad "全部編得過的情況不對（結束碼 ${rc}）"; fi
if [ -f "$OUT/cub_ok/ops_llm.cu" ] && ! grep '^#include' "$OUT/cub_ok/ops_llm.cu" | grep -q '/gpu/' && [ "$(grep -c '^#include' "$OUT/cub_ok/ops_llm.cu")" -eq 25 ]; then
    ok "彙總檔含 25 個核心檔，不含 ops/gpu/"
else
    bad "彙總檔內容不對"
fi

if [ -f "$OUT/cub_ok/.gitignore" ] && grep -q '^ops_llm.cu$' "$OUT/cub_ok/.gitignore" && grep -q '^trial/$' "$OUT/cub_ok/.gitignore"; then
    ok "輸出目錄有 .gitignore，擋掉中間產物與含絕對路徑的彙總檔"
else
    bad "輸出目錄沒有產生 .gitignore"
fi

rc=$(run_cub cub_req FAKE_NVCC_FAIL=q4k_gemv)
if [ "$rc" = 1 ] && [ ! -f "$OUT/cub_req/ops.cubin" ] && grep -q "q4k_gemv.cu" "$OUT/cub_req.log"; then ok "必備核心編不過：結束碼 1，指出是哪個檔"; else bad "必備核心編不過的情況不對（結束碼 ${rc}）"; fi

rc=$(run_cub cub_gpu FAKE_NVCC_FAIL=wmma_gemm)
if [ "$rc" = 0 ] && [ -f "$OUT/cub_gpu/ops.cubin" ] && [ ! -f "$OUT/cub_gpu/ops_full.cubin" ]; then ok "只有純 GPU 核心編不過：結束碼仍為 0，照樣產生 ops.cubin"; else bad "純 GPU 核心編不過的情況不對（結束碼 ${rc}）"; fi

rc=$(run_cub cub_opt FAKE_NVCC_FAIL=gemv_an)
if [ "$rc" = 0 ] && [ -f "$OUT/cub_opt/ops.cubin" ] && ! grep -q 'gemv_an' "$OUT/cub_opt/ops_llm.cu" \
        && [ "$(grep -c '^#include' "$OUT/cub_opt/ops_llm.cu")" -eq 24 ] && grep -q "不含這些編不過的非必備核心" "$OUT/cub_opt.log"; then
    ok "加速核心編不過：拿掉它重新合併，結束碼 0，並提醒速度會受影響"
else
    bad "加速核心編不過的情況不對（結束碼 ${rc}）"
fi

rc=$(run_cub cub_arch CUDA_ARCH=sm_999)
if [ "$rc" = 2 ] && grep -q "工具鏈" "$OUT/cub_arch.log"; then ok "工具鏈不認得架構：結束碼 2，訊息說明是工具鏈的問題"; else bad "架構不被支援的情況不對（結束碼 ${rc}）"; fi

rc=$(env NVCC=/不存在/nvcc OUT_DIR="$OUT/cub_none" sh "$CUB" > "$OUT/cub_none.log" 2>&1; echo $?)
if [ "$rc" = 2 ]; then ok "找不到 nvcc：結束碼 2"; else bad "找不到 nvcc 的情況不對（結束碼 ${rc}）"; fi

echo
echo "共 $((PASS + FAIL)) 項：通過 ${PASS}、失敗 $FAIL"
[ "$FAIL" -eq 0 ]
