#!/bin/sh
# test_sass_audit.sh - 不需要 nvcc 的 sass_audit_sm120.sh 測試。
#
# 用法：sh llm/scripts/host/tests/test_sass_audit.sh
#
# 檢查：
#   1. --parse 讀固定資料（sass_fixture_sass.txt、sass_fixture_res.txt），輸出要和
#      sass_fixture_expect.txt 逐位元組相同：原生／模擬的 u4.s4、子程式、最內層迴圈、
#      LDG 結果的四種歸類（同一輪、交給子程式、留到下一輪、被覆寫）、溢出、摘要。
#   2. 找不到 nvcc：印出「略過」，結束碼 0。
#   3. 有 nvcc、找不到 cuobjdump：同樣「略過」，結束碼 0。
#   4. 整個流程：假的 nvcc（kuda/backends/cuda_driver_b1/tests/fake_nvcc.sh）加上這裡臨時產生的
#      假 cuobjdump（印出固定資料），要寫出 audit.txt、audit.tsv，探測結果與摘要要對。
#   5. 用法錯誤：結束碼 2。
# 暫存檔只放在 llm/build/test_sass_audit/ 底下，結束時刪掉。
# 最後一行：「sass_audit: N passed, M failed」；全部通過時結束碼 0，否則 1。

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
HOST=$(dirname "$HERE")
LLM=$(cd "$HOST/../.." && pwd)
PROJS=$(dirname "$LLM")
AUDIT=$HOST/sass_audit_sm120.sh
FAKE_NVCC=$PROJS/kuda/backends/cuda_driver_b1/tests/fake_nvcc.sh
W=$LLM/build/test_sass_audit
PASS=0
FAIL=0

ok() { PASS=$((PASS + 1)); echo "通過 $1"; }
bad() { FAIL=$((FAIL + 1)); echo "失敗 $1"; }

case $W in
    */llm/build/test_sass_audit) ;;
    *) echo "工作目錄不對：$W" >&2; exit 1 ;;
esac
if [ -e "$W" ]; then
    rm -rf -- "$W"
fi
mkdir -p "$W" || { echo "無法建立 $W" >&2; exit 1; }

# 1. parser against the fixture
if sh "$AUDIT" --parse "$HERE/sass_fixture_sass.txt" "$HERE/sass_fixture_res.txt" fixture \
        > "$W/parse.txt" 2>&1 && cmp -s "$W/parse.txt" "$HERE/sass_fixture_expect.txt"; then
    ok "固定資料的分析結果與 sass_fixture_expect.txt 相同"
else
    bad "固定資料的分析結果不同（diff $W/parse.txt $HERE/sass_fixture_expect.txt）"
    diff "$HERE/sass_fixture_expect.txt" "$W/parse.txt" | head -20
fi

# 2. no nvcc
out=$(NVCC=/nonexistent/nvcc sh "$AUDIT" --out "$W/a2" 2>&1)
rc=$?
case $out in
    略過*) [ "$rc" -eq 0 ] && ok "沒有 nvcc：略過，結束碼 0" || bad "沒有 nvcc：結束碼 $rc" ;;
    *) bad "沒有 nvcc：沒有印出略過（$out）" ;;
esac
[ ! -e "$W/a2" ] && ok "沒有 nvcc：沒有建立輸出目錄" || bad "沒有 nvcc：卻建立了輸出目錄"

# 3. nvcc but no cuobjdump
out=$(NVCC="sh $FAKE_NVCC" CUOBJDUMP=/nonexistent/cuobjdump sh "$AUDIT" --out "$W/a3" 2>&1)
rc=$?
case $out in
    略過*cuobjdump*) [ "$rc" -eq 0 ] && ok "沒有 cuobjdump：略過，結束碼 0" || bad "沒有 cuobjdump：結束碼 $rc" ;;
    *) bad "沒有 cuobjdump：沒有印出略過（$out）" ;;
esac

# 4. whole flow with the fake nvcc and a fake cuobjdump
FO=$W/fake_cuobjdump.sh
cat > "$FO" <<EOF
#!/bin/sh
# fake cuobjdump for test_sass_audit.sh: prints the fixtures
case "\$1" in
    --version) echo "cuobjdump: fake release 13.5"; exit 0 ;;
    -res-usage) cat "$HERE/sass_fixture_res.txt"; exit 0 ;;
esac
case "\$2" in
    */probe/MMA_U4.cubin)
        printf '\t\tFunction : probe_mma_u4\n'
        printf '        /*0000*/                   CALL.REL.NOINC 0x20 ;\n'
        printf '        /*0010*/                   EXIT ;\n'
        printf '        /*0020*/                   IMMA.16832.U8.S8 R4, R8.ROW, R12.COL, RZ ;\n'
        printf '        /*0030*/                   RET.REL.NODEC R2 0x0 ;\n' ;;
    */probe/PDL.cubin)
        printf '\t\tFunction : probe_pdl\n'
        printf '        /*0000*/                   ACQBULK ;\n'
        printf '        /*0010*/                   PREEXIT ;\n'
        printf '        /*0020*/                   EXIT ;\n' ;;
    */probe/*)
        printf '\t\tFunction : probe\n'
        printf '        /*0000*/                   EXIT ;\n' ;;
    *) cat "$HERE/sass_fixture_sass.txt" ;;
esac
EOF
chmod +x "$FO"
NVCC="sh $FAKE_NVCC" CUOBJDUMP="$FO" sh "$AUDIT" --out "$W/a4" > "$W/a4.log" 2>&1
rc=$?
A=$W/a4/audit.txt
if [ "$rc" -eq 0 ] && [ -f "$A" ] && [ -f "$W/a4/audit.tsv" ]; then
    ok "假工具鏈：稽核完成，結束碼 0"
else
    bad "假工具鏈：結束碼 $rc（記錄 $W/a4.log）"
    tail -5 "$W/a4.log"
fi
chk() { # chk <description> <fixed string>
    if [ -f "$A" ] && grep -F -q -- "$2" "$A"; then ok "假工具鏈：$1"; else bad "假工具鏈：$1（找不到「$2」）"; fi
}
chk "探測 MMA_U4 判定為模擬" "u4.s4 矩陣指令（探測）：模擬"
chk "探測 PDL 列出 ACQBULK、PREEXIT" "ACQBULK×1 PREEXIT×1"
chk "探測 BULK 組譯成功、沒有預期指令時照實寫出" "BULK    組譯成功  cp.async.bulk + mbarrier；SASS：（沒有預期的指令）"
chk "摘要：模擬的核心" "呼叫內含 IMMA 的子程式（u4.s4 等以軟體常式模擬）的核心 1 個： q4k_fix(2)"
chk "摘要：暫存器超過 64" "暫存器超過 64 的核心 6 個： q4k_fix(66) q6k_fix(70) attention_decode_fix(72) q4k_fix(66) q6k_fix(70) attention_decode_fix(72)"
chk "摘要：共享記憶體超過 48 KB" "靜態共享記憶體超過 48 KB 的核心 2 個"
chk "逐核心細節" "啟發式判讀：有跨迭代預取的跡象"
n=$(awk 'END { print NR }' "$W/a4/audit.tsv" 2> /dev/null)
[ "${n:-0}" -eq 9 ] && ok "假工具鏈：audit.tsv 有表頭加 8 行（ops 與 ops_x 各 4 個核心）" ||
    bad "假工具鏈：audit.tsv 有 ${n:-0} 行，應該是 9"
if git -C "$PROJS" status --porcelain 2> /dev/null | grep -q 'sass_audit\|probe_sm120\.cubin'; then
    bad "git status 出現稽核產物"
else
    ok "稽核產物沒有出現在 git status"
fi

# 5. usage errors
sh "$AUDIT" --bogus > /dev/null 2>&1
[ $? -eq 2 ] && ok "不認得的參數：結束碼 2" || bad "不認得的參數：結束碼不是 2"
sh "$AUDIT" --parse "$W/none" > /dev/null 2>&1
[ $? -eq 2 ] && ok "--parse 參數不足：結束碼 2" || bad "--parse 參數不足：結束碼不是 2"

if [ "$FAIL" -eq 0 ]; then
    rm -rf -- "$W"
else
    echo "保留 $W 以便查看"
fi
echo "sass_audit: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
