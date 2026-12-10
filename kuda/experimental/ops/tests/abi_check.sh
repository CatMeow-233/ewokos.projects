#!/bin/sh
# abi_check.sh - 實驗核心模組 ops_x 的參數 ABI 檢查（離線，不需要 nvcc 或 CUDA SDK）。
#
# 用 clang -x cuda --cuda-device-only -S 把每個 x_*.cu 編成 PTX（搭配 tests/cuda_stub/
# 的替身標頭），再把每個入口函式的 .param 寬度和 sim_xkernels.c 描述表裡的
# param_size[] 逐一比對。CPU 模擬靠這張表打包參數，真卡靠 nvcc 編出來的版面；
# 兩邊不一致時模擬會「看起來正常」，到了真卡才讀錯參數，所以要在這裡擋下來。
#
# 用法：
#   sh kuda/experimental/ops/tests/abi_check.sh [核心目錄]
#   核心目錄預設是本腳本的上一層（kuda/experimental/ops）；也可以用環境變數
#   X_OPS_DIR 指定（參數優先）。拿來檢查一份改過的副本時就指向那個目錄。
#
# 可以用環境變數調整：
#   CLANG         clang 的指令（預設 clang；可以帶參數，例如 "ccache clang"）
#   X_ABI_ARCH    給 clang 的 --cuda-gpu-arch（預設 sm_90；.param 版面和架構無關，
#                 clang 18 還不認得 sm_120）
#   ABI_WORK_DIR  暫存 PTX 的目錄（預設 projects/llm/build/x_abi_check，已被 .gitignore
#                 忽略；每次執行用自己的子目錄，結束時刪掉）
#   ABI_KEEP      設成 1 就保留這次的 PTX 與編譯紀錄
#
# 會檢查：
#   1. manifest：目錄裡每個 x_*.cu 都要列在 manifest；manifest 列的檔案都要存在，
#      群組只能是 required/optional/other/gpu，不能重複。命名規則：核心檔一律叫
#      x_<名稱>.cu（<名稱> 只用英數字與底線）；manifest 裡不符合的項目、以及目錄裡
#      名稱不符合的 .cu 檔都算失敗（模擬、測試與 ops_x.cubin 只認 x_<名稱>.cu）；
#      名稱不符合的 x_*.cu（例如 x_a-b.cu）不做後面的檢查，build_cubins_sm120.sh
#      也不會把它編進 ops_x.cubin。
#   2. 描述表：每一列 nparams 等於 param_size 的個數，每個大小是 4 或 8
#      （只允許指標、int、float），最多 32 個參數、最多 64 個核心。
#   3. PTX：每個 x_<名稱>.cu 剛好定義一個入口，名稱就是 x_<名稱>（extern "C"，沒有
#      C++ 名稱修飾）；入口的參數寬度和表格完全一樣；表格裡有、PTX 沒有（或反過來）
#      都算失敗。
#   4. 合併：像 build_cubins_sm120.sh 建 ops_x.cubin 那樣，在另一個目錄用絕對路徑
#      把全部核心檔引入同一個編譯單元，要編得過，入口和逐檔編的一樣。
#
# 結束碼：0 全部通過，或沒有可用的 clang／clang 不能產生 NVPTX（印「略過」）；
#         1 有檢查失敗；2 用法錯誤（目錄不對、少了 sim_xkernels.c 或 manifest）。

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$SCRIPT_DIR/../../../.." && pwd)
STUB="$SCRIPT_DIR/cuda_stub"
CLANG=${CLANG:-clang}
X_ABI_ARCH=${X_ABI_ARCH:-sm_90}

OPS=${1:-${X_OPS_DIR:-$SCRIPT_DIR/..}}
if [ ! -d "$OPS" ]; then
    echo "abi_check：找不到核心目錄 $OPS" >&2
    exit 2
fi
OPS=$(cd "$OPS" && pwd)
# How messages name the kernel directory: repository-relative for the real one.
if [ "$OPS" = "$PROJS/kuda/experimental/ops" ]; then
    ODISP=kuda/experimental/ops
else
    ODISP=$OPS
fi
TABLE="$OPS/sim_xkernels.c"
MANIFEST="$OPS/manifest"
for f in "$TABLE" "$MANIFEST"; do
    if [ ! -f "$f" ]; then
        echo "abi_check：缺少 $f" >&2
        exit 2
    fi
done

echo "== ops_x 參數 ABI 檢查：$OPS"

# ---- prerequisites: clang with NVPTX support --------------------------------
# CLANG may carry arguments (like CC and NVCC elsewhere): it is split on
# blanks where it is run, and only its first word must be a command.
# shellcheck disable=SC2086
set -- $CLANG
if [ $# -eq 0 ] || ! command -v "$1" > /dev/null 2>&1; then
    echo "略過：找不到 clang（$CLANG），無法離線檢查 PTX 參數版面。"
    exit 0
fi
# shellcheck disable=SC2086
RES=$($CLANG -print-resource-dir 2> /dev/null)
if [ -z "$RES" ] || [ ! -f "$RES/include/__clang_cuda_builtin_vars.h" ]; then
    echo "略過：$CLANG 沒有 CUDA 支援（找不到 __clang_cuda_builtin_vars.h）。"
    exit 0
fi

WORK_BASE=${ABI_WORK_DIR:-$PROJS/llm/build/x_abi_check}
mkdir -p "$WORK_BASE" || exit 2
WORK="$WORK_BASE/run.$$"
rm -rf "$WORK"
mkdir -p "$WORK" || exit 2
cleanup() {
    if [ "${ABI_KEEP:-0}" = 1 ]; then
        echo "（保留暫存檔：$WORK）"
    else
        rm -rf "$WORK"
    fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM HUP

ptx_compile() { # <src.cu> <out.ptx> <log>
    # shellcheck disable=SC2086
    $CLANG -x cuda --cuda-gpu-arch="$X_ABI_ARCH" --cuda-device-only \
        -nocudainc -nocudalib -nostdinc \
        -isystem "$STUB/include" -isystem "$RES/include" \
        -include "$STUB/cuda_stub_pre.h" \
        -O2 -Wall -Wextra -S -o "$2" "$1" > "$3" 2>&1
}

printf '__global__ void abi_probe(int n) { (void)n; }\n' > "$WORK/probe.cu"
if ! ptx_compile "$WORK/probe.cu" "$WORK/probe.ptx" "$WORK/probe.log" ||
   ! grep -q '\.entry' "$WORK/probe.ptx"; then
    echo "略過：$CLANG 無法產生 NVPTX（--cuda-gpu-arch=$X_ABI_ARCH）："
    sed -n '1,5p' "$WORK/probe.log" | sed 's/^/    /'
    exit 0
fi

FAIL=0

# ---- 1. manifest --------------------------------------------------------------
# Listed files: "<group> <file>" per non-comment line.  Entries that do not
# follow the naming rule x_<name>.cu are rejected (not used below): the sim
# build, the tests and this check only know x_*.cu files.
awk '
    { sub(/#.*/, "") }
    NF == 0 { next }
    NF < 2 { printf "BAD 第 %d 行只有一個欄位：%s\n", FNR, $0; next }
    { print "LIST", $2 }
    $1 != "required" && $1 != "optional" && $1 != "other" && $1 != "gpu" {
        printf "BAD 第 %d 行的群組「%s」不是 required/optional/other/gpu\n", FNR, $1
    }
    $2 !~ /^x_[A-Za-z0-9_]+\.cu$/ {
        printf "BAD 第 %d 行的 %s 不符合命名規則：實驗核心檔要叫 x_<名稱>.cu（<名稱> 只用英數字與底線，入口函式也叫 x_<名稱>），這一行不採用；請把檔案和這一行都改名\n", FNR, $2
        next
    }
    seen[$2]++ { printf "BAD %s 在 manifest 裡重複\n", $2; next }
    { print "FILE", $2 }
' "$MANIFEST" > "$WORK/manifest.txt"
NLIST=$(grep -c '^LIST ' "$WORK/manifest.txt")
if grep -q '^BAD ' "$WORK/manifest.txt"; then
    sed -n 's/^BAD /失敗  manifest：/p' "$WORK/manifest.txt"
    FAIL=1
fi
for f in $(sed -n 's/^FILE //p' "$WORK/manifest.txt"); do
    if [ ! -f "$OPS/$f" ]; then
        echo "失敗  manifest 列了 $f，但目錄裡沒有這個檔案"
        FAIL=1
    fi
done
# x_*.cu files whose name breaks the rule (x_a-b.cu, x_.cu) are reported once
# here and left out of the PTX and aggregate steps, as build_cubins_sm120.sh
# leaves them out of ops_x.cubin; asking for a manifest line would not help,
# because such a line is rejected above.
valid_name() { printf '%s\n' "$1" | grep -Eq '^x_[A-Za-z0-9_]+\.cu$'; }
: > "$WORK/badname.txt"
NCU=0
for src in "$OPS"/x_*.cu; do
    [ -f "$src" ] || continue
    NCU=$((NCU + 1))
    base=$(basename "$src")
    if ! valid_name "$base"; then
        echo "失敗  $base 不符合命名規則：實驗核心檔要叫 x_<名稱>.cu（<名稱> 只用英數字與底線，入口函式也叫 x_<名稱>）；這個檔不採用（不檢查、不編進 ops_x.cubin），請改名（manifest 裡有它的那一行也要一起改）"
        echo "$base" >> "$WORK/badname.txt"
        FAIL=1
    elif ! grep -qx "FILE $base" "$WORK/manifest.txt"; then
        echo "失敗  $base 沒有列在 manifest（$ODISP/manifest 要加一行「optional $base」）"
        FAIL=1
    fi
done
# .cu files outside the naming rule are not kernels to anything that builds
# ops_x: report them instead of ignoring them silently.
for src in "$OPS"/*.cu; do
    [ -f "$src" ] || continue
    base=$(basename "$src")
    case $base in
        x_*.cu) ;;
        *)
            echo "失敗  $base 不符合命名規則：實驗核心檔要叫 x_<名稱>.cu，否則模擬、測試與 ops_x.cubin 都不會用到它"
            FAIL=1
            ;;
    esac
done
if [ "$NCU" -eq 0 ]; then
    echo "失敗  $OPS 裡沒有任何 x_*.cu"
    FAIL=1
fi

# ---- 2. descriptor table ----------------------------------------------------
# One row per line: { "name", nparams, { s0, s1, ... }, invoker, flags },
# Output: T <name> <nparams> <sizes,comma,separated or ->
awk '
    /^[ \t]*\{[ \t]*"[A-Za-z_0-9]+"[ \t]*,/ {
        line = $0
        q = index(line, "\""); rest = substr(line, q + 1)
        q = index(rest, "\""); name = substr(rest, 1, q - 1)
        rest = substr(rest, q + 1)
        b = index(rest, "{")
        if (b == 0) { print "X", name; next }
        n = substr(rest, 1, b - 1); gsub(/[^0-9]/, "", n)
        rest = substr(rest, b + 1)
        e = index(rest, "}")
        if (e == 0 || n == "") { print "X", name; next }
        sz = substr(rest, 1, e - 1); gsub(/[ \t]/, "", sz)
        print "T", name, n, (sz == "" ? "-" : sz)
    }
' "$TABLE" > "$WORK/table.txt"

# ---- 3. PTX of every kernel file ----------------------------------------------
# Output: P <file> <entry> <widths,comma,separated or ->
: > "$WORK/ptx.txt"
for src in "$OPS"/x_*.cu; do
    [ -f "$src" ] || continue
    grep -qxF "$(basename "$src")" "$WORK/badname.txt" && continue
    base=$(basename "$src" .cu)
    if ! ptx_compile "$src" "$WORK/$base.ptx" "$WORK/$base.log"; then
        echo "失敗  $base.cu：clang -x cuda 編譯失敗："
        sed -n '1,15p' "$WORK/$base.log" | sed 's/^/    /'
        echo "C $base.cu" >> "$WORK/ptx.txt"
        FAIL=1
        continue
    fi
    if [ -s "$WORK/$base.log" ]; then
        echo "注意  $base.cu 有編譯警告："
        sed -n '1,10p' "$WORK/$base.log" | sed 's/^/    /'
    fi
    awk -v src="$base.cu" '
        function width(t) {
            if (t ~ /^[usbf]8$/) return 1
            if (t ~ /^[usbf]16$/) return 2
            if (t ~ /^[usbf]32$/) return 4
            if (t ~ /^[usbf]64$/) return 8
            return "?" t
        }
        function emit(s,    name, out, p, t, w) {
            sub(/.*\.entry[ \t]+/, "", s)
            name = s; sub(/[ \t(].*/, "", name)
            s = substr(s, index(s, "(") + 1)
            sub(/\).*/, "", s)
            out = ""
            while ((p = index(s, ".param")) > 0) {
                s = substr(s, p + 6)
                t = s; sub(/^[ \t]+/, "", t)
                if (t ~ /^\.align/) {           # by-value aggregate: .b8 name[size]
                    w = t; sub(/^[^[]*\[/, "", w); sub(/\].*/, "", w)
                    w = "agg" w
                } else {
                    sub(/^\./, "", t); sub(/[ \t,].*/, "", t)
                    w = width(t)
                }
                out = out (out == "" ? "" : ",") w
            }
            print "P", src, name, (out == "" ? "-" : out)
        }
        /\.entry[ \t]/ { inent = 1; buf = "" }
        inent { buf = buf " " $0; if (index($0, ")")) { emit(buf); inent = 0 } }
    ' "$WORK/$base.ptx" >> "$WORK/ptx.txt"
    if ! grep -q "^P $base.cu " "$WORK/ptx.txt"; then
        echo "P $base.cu - -" >> "$WORK/ptx.txt"
    fi
done

# ---- compare ------------------------------------------------------------------
cat "$WORK/table.txt" "$WORK/ptx.txt" | awk -v odisp="$ODISP" '
    $1 == "X" { printf "失敗  描述表裡 %s 這一列無法解析（每列要寫在同一行：{ \"名稱\", 個數, { 大小... }, 呼叫函式, 旗標 }）\n", $2; bad++; next }
    $1 == "T" {
        if ($2 in tab) { printf "失敗  描述表裡 %s 重複\n", $2; bad++; next }
        tab[$2] = $4; ntab[$2] = $3; order[++nt] = $2; next
    }
    $1 == "C" { failed[$2] = 1; next }
    $1 == "P" {
        file = $2; ent = $3
        want = file; sub(/\.cu$/, "", want)
        nent[file]++
        if (ent == "-") { printf "失敗  %s 沒有任何 __global__ 入口\n", file; bad++; next }
        if (ent ~ /^_Z/) {
            printf "失敗  %s 的入口 %s 有 C++ 名稱修飾（少了 extern \"C\"）\n", file, ent; bad++
        } else if (ent != want) {
            printf "失敗  %s 定義了入口 %s（一個檔案只能有一個核心，且名稱要是 %s）\n", file, ent, want; bad++
        }
        if (ent in ptx) { printf "失敗  入口 %s 在 %s 與 %s 重複定義\n", ent, ptxfile[ent], file; bad++; next }
        ptx[ent] = $4; ptxfile[ent] = file; next
    }
    END {
        if (nt > 64) { printf "失敗  描述表有 %d 個核心，超過 kuda 模組上限 64\n", nt; bad++ }
        for (i = 1; i <= nt; i++) {
            k = order[i]; s = tab[k]
            cnt = (s == "-") ? 0 : split(s, arr, ",")
            rowok = 1
            if (cnt != ntab[k] + 0) {
                printf "失敗  %s：nparams=%s，但 param_size 有 %d 個\n", k, ntab[k], cnt; rowok = 0
            }
            if (cnt > 32) { printf "失敗  %s：%d 個參數，超過上限 32\n", k, cnt; rowok = 0 }
            for (j = 1; j <= cnt; j++)
                if (arr[j] != "4" && arr[j] != "8") {
                    printf "失敗  %s：第 %d 個參數大小 %s 不是 4 或 8（只允許指標、int、float）\n", k, j - 1, arr[j]; rowok = 0
                }
            if (!(k in ptx)) {
                printf "失敗  %s：在描述表裡，但沒有任何 x_*.cu 的 PTX 定義它\n", k; rowok = 0
            } else if (ptx[k] != s) {
                printf "失敗  %s：描述表 [%s]，PTX（%s）[%s]\n", k, s, ptxfile[k], ptx[k]; rowok = 0
            }
            if (rowok) printf "通過  %-16s [%s]\n", k, s
            else bad++
        }
        for (k in ptx)
            if (!(k in tab)) {
                printf "失敗  %s：%s 定義了它，但描述表 %s/sim_xkernels.c 裡沒有。新增核心要改四個地方：" \
                    "manifest 一行；xkernels.h 的原型；sim_xkernels.c 的呼叫函式 inv_%s 與描述表一列；" \
                    "tests/test_xkernels.c 的 g_expect[] 一列\n", k, ptxfile[k], odisp, k
                bad++
            }
        for (f in nent)
            if (nent[f] > 1) { printf "失敗  %s 定義了 %d 個入口（一個檔案只能有一個核心）\n", f, nent[f]; bad++ }
        exit bad ? 1 : 0
    }
' || FAIL=1

# ---- 4. the nvcc aggregate --------------------------------------------------
# build_cubins_sm120.sh builds ops_x.cubin from ONE generated file in another
# directory that #includes every kernel file by absolute path (nvcc -cubin
# takes a single input).  Compile the same shape here: it catches helpers
# that clash once all files share a translation unit (duplicate definitions,
# a missing include guard) and include paths that only resolve per file.
# Order: manifest order, then unlisted files (as the build script does).
mkdir -p "$WORK/agg"
{
    echo "/* abi_check: aggregate in the shape of build_cubins_sm120.sh's ops_x_all.cu */"
    for f in $(sed -n 's/^FILE //p' "$WORK/manifest.txt"); do
        if [ -f "$OPS/$f" ]; then echo "#include \"$OPS/$f\""; fi
    done
    for src in "$OPS"/x_*.cu; do
        [ -f "$src" ] || continue
        grep -qxF "$(basename "$src")" "$WORK/badname.txt" && continue
        grep -qx "FILE $(basename "$src")" "$WORK/manifest.txt" || echo "#include \"$src\""
    done
} > "$WORK/agg/ops_x_all.cu"
NAGG=$(grep -c '^#include' "$WORK/agg/ops_x_all.cu")
if ! ptx_compile "$WORK/agg/ops_x_all.cu" "$WORK/agg/ops_x_all.ptx" "$WORK/agg/ops_x_all.log"; then
    echo "失敗  $NAGG 個核心檔合在同一個編譯單元（nvcc 建 ops_x.cubin 的方式）時編譯失敗："
    sed -n '1,15p' "$WORK/agg/ops_x_all.log" | sed 's/^/    /'
    FAIL=1
else
    # Same entry set as the per-file PTX (nothing lost or renamed by the merge).
    sed -n 's/^P [^ ]* \([^ ]*\) .*/\1/p' "$WORK/ptx.txt" | grep -v '^-$' | sort > "$WORK/agg/want.txt"
    sed -n 's/.*\.entry[[:blank:]]*\([A-Za-z_0-9]*\).*/\1/p' "$WORK/agg/ops_x_all.ptx" | sort > "$WORK/agg/got.txt"
    if cmp -s "$WORK/agg/want.txt" "$WORK/agg/got.txt"; then
        echo "通過  $NAGG 個核心檔合在同一個編譯單元也編得過，入口一樣（$(wc -l < "$WORK/agg/got.txt" | tr -d ' ') 個）"
    else
        echo "失敗  合在同一個編譯單元後的入口和逐檔的不一樣（< 逐檔、> 合併）："
        diff "$WORK/agg/want.txt" "$WORK/agg/got.txt" | grep '^[<>]' | sed 's/^/    /'
        FAIL=1
    fi
fi

if [ "$FAIL" -ne 0 ]; then
    NOK=$(grep -c '^FILE ' "$WORK/manifest.txt")
    if [ "$NLIST" -eq "$NCU" ] && [ "$NOK" -eq "$NCU" ]; then
        echo "abi_check：失敗（$NCU 個核心檔）"
    else
        echo "abi_check：失敗（manifest 列了 $NLIST 個檔，其中 $NOK 個可用；目錄裡有 $NCU 個 x_*.cu）"
    fi
    exit 1
fi
echo "abi_check：全部通過（$NCU 個核心檔，clang $X_ABI_ARCH）"
exit 0
