#!/bin/sh
# sass_audit_sm120.sh - 不需要顯卡的 sm_120 機器碼稽核：用 nvcc 把 KUDA 的核心編成 sm_120，
#                       再用 cuobjdump 讀出機器碼（SASS），把下面幾件事記錄成可以重現的文字檔。
#
# 用法：
#   sh llm/scripts/host/sass_audit_sm120.sh [--out <目錄>] [--cubin <ops.cubin>] [--xcubin <ops_x.cubin>]
#   sh llm/scripts/host/sass_audit_sm120.sh --parse <sass 文字檔> <res-usage 文字檔> [<名稱>]
#   sh llm/scripts/host/sass_audit_sm120.sh -h
#
# 記錄的內容（audit.txt，另有一行一個核心的 audit.tsv）：
#   1. 工具鏈：nvcc 與 cuobjdump 的版本字串、目標架構、兩個映像檔的 cksum。
#   2. 指令探測（llm/scripts/host/probe_sm120.cu，每個探測單獨編譯）：基本核心、
#      cp.async.bulk 加 mbarrier、griddepcontrol.wait／launch_dependents、
#      createpolicy evict_first 加 cache_hint 載入、cp.async.bulk.prefetch.L2、
#      mma m16n8k64 u4.s4（原生 IMMA 還是呼叫軟體常式）、mma m16n8k32 u8.s8。
#      每項記錄「組譯成功／失敗」與產生的關鍵 SASS 指令。
#   3. 每個核心（ops.cubin 與 ops_x.cubin 全部）：暫存器、靜態共享記憶體、堆疊、區域記憶體
#      （溢出）、STL／LDL 指令數、指令數、各種 IMMA 的個數、CALL 的個數與其中呼叫
#      「內含 IMMA 的子程式」的次數，以及 u4.s4 矩陣指令是原生、模擬（呼叫子程式），還是沒有。
#   4. 名稱符合 AUDIT_LOOP_RE 的核心（預設 q4k_／q6k_／attention_decode／x_ 開頭）再逐一列出
#      最內層的迴圈（以往回跳的分支界定）：每一輪的指令數、LDG／LDS 數、直接的 IMMA 數、
#      子程式呼叫數與等效 IMMA 數、BAR 數；並對迴圈內每個 LDG 做暫存器的使用追蹤：
#      結果在同一輪就被用掉、先交給子程式（保守地算同一輪），或一直留到下一輪
#      （跨迭代預取的跡象）。這是啟發式：只看機器碼的暫存器名稱，不知道硬體實際的
#      排程，所以只能說「有沒有跡象」，不能當成量測結果。
#
# 選項：
#   --out <目錄>       輸出目錄（預設 projects/llm/build/sass_audit；git 不追蹤）
#   --cubin <檔>       不重新建置，直接稽核這個 ops.cubin（例如之前 build_cubins_sm120.sh 的產出）
#   --xcubin <檔>      同上，實驗模組的 ops_x.cubin（沒給時：有重新建置就用建出來的，否則不稽核）
#   --parse <sass> <res> [<名稱>]
#                      只做分析：讀 cuobjdump -sass 與 -res-usage 的文字輸出，把稽核結果印到
#                      標準輸出。不需要 nvcc（測試用的固定資料就是這樣檢查的）
#   -h, --help         顯示這段說明
#
# 環境變數：
#   NVCC          nvcc 的指令（預設 nvcc，可以帶參數）
#   CUOBJDUMP     cuobjdump 的路徑（預設：nvcc 同一個目錄裡的，否則 PATH 上的）
#   CUDA_ARCH     目標架構（預設 sm_120）
#   NVCC_FLAGS    額外傳給 nvcc 的參數（也傳給 build_cubins_sm120.sh）
#   AUDIT_LOOP_RE 要列出迴圈細節的核心名稱（awk 正規表示式，預設 ^(q4k_|q6k_|attention_decode|x_)）
#
# 需要：CUDA Toolkit 12.8 以上的 nvcc 與 cuobjdump（建議 13.x），不需要顯卡，也不需要驅動。
# 沒有 nvcc 或 cuobjdump 時印出「略過」並以結束碼 0 結束（可以用 get_nvcc.sh 取得工具鏈）。
# 建置交給 kuda/scripts/build_cubins_sm120.sh（OUT_DIR、X_OUT_DIR 指到輸出目錄底下），
# 不會寫進受版本控制的路徑，也不會動 kuda/cubin/。
#
# 結束碼：0 稽核完成（或略過）；1 建置或 cuobjdump 失敗；2 用法錯誤。

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
LLM=$(cd "$SCRIPT_DIR/../.." && pwd)
PROJS=$(dirname "$LLM")
PROBE_SRC=$SCRIPT_DIR/probe_sm120.cu
BUILD_SH=$PROJS/kuda/scripts/build_cubins_sm120.sh
NVCC=${NVCC:-nvcc}
CUDA_ARCH=${CUDA_ARCH:-sm_120}
NVCC_FLAGS=${NVCC_FLAGS:-}
AUDIT_LOOP_RE=${AUDIT_LOOP_RE:-^(q4k_|q6k_|attention_decode|x_)}
TAB=$(printf '\t')

usage() {
    sed -n '2,/^$/s/^# \{0,1\}//p' "$SCRIPT_DIR/sass_audit_sm120.sh"
}

# ---- analyzer ------------------------------------------------------------------
# Input: the -res-usage text (first file) and the -sass text (second file)
# of one image.  Output: human-readable lines, and lines starting with
# "#TSV<TAB>" that make up audit.tsv.  POSIX awk (runs under mawk).
AWK_SASS='
function hexv(s,   i, c, v) {
    s = tolower(s); sub(/^0x/, "", s); v = 0
    for (i = 1; i <= length(s); i++) {
        c = index("0123456789abcdef", substr(s, i, 1))
        if (c == 0) break
        v = v * 16 + c - 1
    }
    return v
}
function hx(v) { return sprintf("0x%04x", v) }
function lasthex(s,   r) {
    r = ""
    while (match(s, /0x[0-9a-fA-F]+/)) { r = substr(s, RSTART, RLENGTH); s = substr(s, RSTART + RLENGTH) }
    return r
}
function is_mma(op) { return op ~ /^(IMMA|HMMA|OMMA|QMMA)/ }
function wsuf(op) {
    if (op ~ /\.128/) return 4
    if (op ~ /\.64/ || op ~ /^IMAD\.WIDE/ || op ~ /\.WIDE/) return 2
    return 1
}
# register ranges of one operand string: fills RB[], RW[], returns count
function regs(q, w,   k, s, t, b) {
    k = 0; s = " " q
    while (match(s, /[^A-Za-z0-9_]R[0-9]+/)) {
        t = substr(s, RSTART + 2, RLENGTH - 2); b = t + 0
        s = substr(s, RSTART + RLENGTH)
        k++; RB[k] = b
        if (substr(s, 1, 3) == ".64") RW[k] = 2; else RW[k] = w
    }
    return k
}
# 1 if instruction j reads any register of [d, d+w)
function reads(j, d, w,   na, i, q, k, m, ww, nod, mma) {
    nod = (OP[j] ~ /^(ST|RED|BRX|JMX|RET)/)
    mma = is_mma(OP[j])
    na = split(AR[j], AA, ",")
    for (i = 1; i <= na; i++) {
        if (i == 1 && !nod) continue
        ww = 1
        if (mma) { if (i == 2 || i == 4) ww = 4; else if (i == 3) ww = 2 }
        else if (nod && OP[j] ~ /^ST/ && i == na) ww = wsuf(OP[j])
        k = regs(AA[i], ww)
        for (m = 1; m <= k; m++)
            if (RB[m] < d + w && d < RB[m] + RW[m]) return 1
    }
    return 0
}
# 1 if instruction j (unpredicated) overwrites a register of [d, d+w)
function kills(j, d, w,   na, k, m, ww) {
    if (PR[j] != "" || OP[j] ~ /^(ST|RED|BRX|JMX|RET|BRA|BAR|CALL|EXIT)/) return 0
    na = split(AR[j], AA, ",")
    if (na < 1) return 0
    ww = is_mma(OP[j]) ? 4 : wsuf(OP[j])
    k = regs(AA[1], ww)
    for (m = 1; m <= k; m++)
        if (RB[m] < d + w && d < RB[m] + RW[m]) return 1
    return 0
}
function out(s) { print s }
function analyze(   i, j, k, t, s, e, nl, L, LS, LE, inner, c, nsub, SB, SE, SI, SN, SL,
                    ni, nldg, nlds, nimma, nu4, nu8, ns8, noth, nhmma, ncall, ncsub, nldl, nstl,
                    st, lp, li, cnt, a_ldg, a_lds, a_imma, a_call, a_csub, a_eff, a_bar, a_n,
                    fm, lm, b_first, a_after, same, carry, bycall, dead, d, w, res, detail, shown,
                    u4s, reg, shm, stk, loc, key, pass) {
    # subroutines: CALL targets up to the next RET
    nsub = 0
    for (i = 1; i <= n; i++) if (OP[i] ~ /^CALL/) {
        t = lasthex(AR[i]); if (t == "") continue
        t = hexv(t)
        if (!((t) in IX)) continue
        for (k = 1; k <= nsub; k++) if (SB[k] == IX[t]) break
        if (k > nsub) {
            nsub++; SB[nsub] = IX[t]; SE[nsub] = n; SI[nsub] = 0; SN[nsub] = 0; SL[nsub] = 0
            for (j = IX[t]; j <= n; j++) if (OP[j] ~ /^RET/) { SE[nsub] = j; break }
            for (j = SB[nsub]; j <= SE[nsub]; j++) if (is_mma(OP[j])) SI[nsub]++
        }
        CS[i] = k; SN[k]++
    }
    for (i = 1; i <= n; i++) INSUB[i] = 0
    for (k = 1; k <= nsub; k++) for (j = SB[k]; j <= SE[k]; j++) INSUB[j] = k
    # whole-kernel counts (subroutine bodies included: they are part of the image)
    ni = 0; nldg = nlds = nimma = nu4 = nu8 = ns8 = noth = nhmma = ncall = ncsub = nldl = nstl = 0
    for (i = 1; i <= n; i++) {
        if (OP[i] ~ /^NOP/) continue
        ni++
        if (OP[i] ~ /^LDG/) nldg++
        if (OP[i] ~ /^LDS/) nlds++
        if (OP[i] ~ /^LDL/) nldl++
        if (OP[i] ~ /^STL/) nstl++
        if (OP[i] ~ /^IMMA/) {
            nimma++
            if (OP[i] ~ /U4|S4|16864/) nu4++
            else if (OP[i] ~ /U8\.S8|S8\.U8|U8\.U8/) nu8++
            else if (OP[i] ~ /S8\.S8/) ns8++
            else noth++
        }
        if (OP[i] ~ /^HMMA/) nhmma++
        if (OP[i] ~ /^CALL/) { ncall++; if ((i in CS) && SI[CS[i]] > 0) ncsub++ }
    }
    reg = ((cur, "REG") in R) ? R[cur, "REG"] : "?"
    shm = ((cur, "SHARED") in R) ? R[cur, "SHARED"] : "?"
    stk = ((cur, "STACK") in R) ? R[cur, "STACK"] : "?"
    loc = ((cur, "LOCAL") in R) ? R[cur, "LOCAL"] : "?"
    if (nu4 > 0) u4s = "原生"; else if (ncsub > 0) u4s = "模擬"; else u4s = "無"
    key = (nu4 > 0) ? "native" : (ncsub > 0) ? "emulated" : "none"
    printf "#TSV\t%s\t%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\n", \
        img, cur, reg, shm, stk, loc, ni, nimma, nu4, nu8, ns8, noth, nhmma, ncall, ncsub, nldl + nstl, key
    NK++
    if (nu4 > 0) { NNAT++; LNAT = LNAT " " cur }
    if (ncsub > 0) { NEMU++; LEMU = LEMU " " cur "(" ncsub ")" }
    if ((loc != "?" && loc + 0 > 0) || nldl + nstl > 0) { NSPL++; LSPL = LSPL " " cur }
    detail = (cur ~ loopre)
    if (!detail) return
    out("")
    out("== 核心 " cur "（" img "）==")
    printf "暫存器 %s、靜態共享記憶體 %s B、堆疊 %s B、區域記憶體 %s B、LDL/STL %d/%d\n", reg, shm, stk, loc, nldl, nstl
    printf "指令 %d；IMMA %d（U4.S4 %d、U8.S8 %d、S8.S8 %d、其他 %d）、HMMA %d；CALL %d（其中呼叫內含 IMMA 的子程式 %d 次）\n", \
        ni, nimma, nu4, nu8, ns8, noth, nhmma, ncall, ncsub
    printf "u4.s4 矩陣指令：%s\n", u4s
    for (k = 1; k <= nsub; k++)
        printf "  子程式 %s-%s：指令 %d、矩陣指令 %d、被呼叫 %d 次\n", hx(AD[SB[k]]), hx(AD[SE[k]]), SE[k] - SB[k] + 1, SI[k], SN[k]
    # loops: backward branches outside subroutines
    nl = 0
    for (i = 1; i <= n; i++) if (OP[i] ~ /^BRA/ && OP[i] !~ /DIV/ && !INSUB[i]) {
        t = lasthex(AR[i]); if (t == "") continue
        t = hexv(t)
        if (t > AD[i] || !((t) in IX)) continue
        nl++; LS[nl] = IX[t]; LE[nl] = i
    }
    shown = 0
    # loops with matrix instructions first, then the others
    for (pass = 1; pass <= 2; pass++) for (L = 1; L <= nl; L++) {
        inner = 1
        for (k = 1; k <= nl; k++)
            if (k != L && LS[L] <= LS[k] && LE[k] <= LE[L] && (LS[k] != LS[L] || LE[k] != LE[L])) { inner = 0; break }
        if (!inner) continue
        a_ldg = a_lds = a_imma = a_call = a_csub = a_eff = a_bar = a_n = 0; fm = lm = 0
        for (j = LS[L]; j <= LE[L]; j++) {
            if (OP[j] ~ /^NOP/) continue
            a_n++
            if (OP[j] ~ /^LDG/) a_ldg++
            if (OP[j] ~ /^LDS/) a_lds++
            if (OP[j] ~ /^BAR/) a_bar++
            if (is_mma(OP[j])) { a_imma++; a_eff++; if (!fm) fm = j; lm = j }
            if (OP[j] ~ /^CALL/) {
                a_call++
                if ((j in CS) && SI[CS[j]] > 0) { a_csub++; a_eff += SI[CS[j]]; if (!fm) fm = j; lm = j }
            }
        }
        if (a_ldg == 0 && a_eff == 0) continue
        if ((pass == 1) != (a_eff > 0)) continue
        b_first = a_after = 0
        same = carry = bycall = dead = 0
        for (j = LS[L]; j <= LE[L]; j++) {
            if (OP[j] !~ /^LDG/) continue
            if (fm && j < fm) b_first++
            if (lm && j > lm) a_after++
            st = split(AR[j], AA, ",")
            if (!regs(AA[1], wsuf(OP[j]))) continue
            d = RB[1]; w = RW[1]; res = "carry"
            for (k = j + 1; k <= LE[L]; k++) {
                if (OP[k] ~ /^CALL/) { res = "call"; break }
                if (reads(k, d, w)) { res = "same"; break }
                if (kills(k, d, w)) { res = "dead"; break }
            }
            if (res == "same") same++; else if (res == "call") bycall++; else if (res == "dead") dead++; else carry++
        }
        shown++
        if (shown > 12) continue
        printf "  迴圈 %s-%s（最內層）：每輪指令 %d、LDG %d、LDS %d、BAR %d、IMMA %d、子程式呼叫 %d（含 IMMA 的 %d 次）、等效矩陣指令 %d\n", \
            hx(AD[LS[L]]), hx(AD[LE[L]]), a_n, a_ldg, a_lds, a_bar, a_imma, a_call, a_csub, a_eff
        if (a_ldg > 0) {
            printf "    LDG 結果：同一輪用掉 %d、先交給子程式 %d、留到下一輪 %d、沒用就被覆寫 %d", same, bycall, carry, dead
            if (a_eff > 0) printf "；第一個矩陣運算之前的 LDG %d、最後一個之後的 %d", b_first, a_after
            printf "\n"
            if (carry > 0) out("    啟發式判讀：有跨迭代預取的跡象（有 LDG 的結果留到下一輪才用）")
            else out("    啟發式判讀：沒有跨迭代預取的跡象（每一輪載入的資料在同一輪用掉）")
        }
    }
    if (shown > 12) printf "  （另有 %d 個最內層迴圈沒有列出）\n", shown - 12
    if (shown == 0) out("  沒有含 LDG 或矩陣指令的迴圈")
}
FNR == 1 { fi++ }
fi == 1 {
    if ($1 == "Function") { fn = $2; sub(/:$/, "", fn); next }
    if (fn != "" && $1 ~ /^REG:/) {
        for (i = 1; i <= NF; i++) { split($i, kv, ":"); R[fn, kv[1]] = kv[2] }
        fn = ""
    }
    next
}
/Function :/ {
    if (cur != "") analyze()
    cur = $NF; n = 0
    for (x in IX) delete IX[x]
    for (x in CS) delete CS[x]
    next
}
/^[ \t]*\/\*[0-9a-fA-F]+\*\// {
    a = $0; sub(/^[ \t]*\/\*/, "", a); sub(/\*\/.*/, "", a)
    t = $0; sub(/^[ \t]*\/\*[0-9a-fA-F]+\*\/[ \t]*/, "", t); sub(/[ \t]*;.*$/, "", t)
    if (t == "") next
    p = ""
    if (substr(t, 1, 1) == "@") { p = t; sub(/[ \t].*/, "", p); sub(/^@[^ \t]*[ \t]+/, "", t) }
    o = t; sub(/[ \t].*/, "", o)
    g = ""; if (index(t, " ")) { g = t; sub(/^[^ \t]*[ \t]+/, "", g) }
    n++; AD[n] = hexv(a); OP[n] = o; AR[n] = g; PR[n] = p; IX[AD[n]] = n
}
END {
    if (cur != "") analyze()
    out("")
    printf "#SUM\t%s：核心 %d 個；原生 u4.s4 IMMA 的核心 %d 個%s\n", img, NK, NNAT + 0, (NNAT ? "：" LNAT : "")
    printf "#SUM\t%s：呼叫內含 IMMA 的子程式（u4.s4 等以軟體常式模擬）的核心 %d 個%s\n", img, NEMU + 0, (NEMU ? "：" LEMU : "")
    printf "#SUM\t%s：有區域記憶體或 LDL/STL（暫存器溢出）的核心 %d 個%s\n", img, NSPL + 0, (NSPL ? "：" LSPL : "")
}
'

# analyze <res file> <sass file> <label>
analyze() {
    awk -v img="$3" -v loopre="$AUDIT_LOOP_RE" "$AWK_SASS" "$1" "$2"
}

# ---- arguments -------------------------------------------------------------------
OUT=$LLM/build/sass_audit
CUBIN=
XCUBIN=
while [ $# -gt 0 ]; do
    case $1 in
        --out)
            [ $# -ge 2 ] && [ -n "$2" ] || { echo "--out 後面要接目錄" >&2; exit 2; }
            OUT=$2; shift ;;
        --cubin)
            [ $# -ge 2 ] && [ -n "$2" ] || { echo "--cubin 後面要接 ops.cubin" >&2; exit 2; }
            CUBIN=$2; shift ;;
        --xcubin)
            [ $# -ge 2 ] && [ -n "$2" ] || { echo "--xcubin 後面要接 ops_x.cubin" >&2; exit 2; }
            XCUBIN=$2; shift ;;
        --parse)
            if [ $# -lt 3 ]; then
                echo "--parse 後面要接 <sass 文字檔> <res-usage 文字檔> [<名稱>]" >&2
                exit 2
            fi
            for f in "$2" "$3"; do
                [ -f "$f" ] || { echo "找不到檔案 $f" >&2; exit 2; }
            done
            analyze "$3" "$2" "${4:-fixture}" | sed "s/^#TSV$TAB/TSV$TAB/;s/^#SUM$TAB//"
            exit 0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "不認得的參數：$1（說明：sh $0 --help）" >&2; exit 2 ;;
    esac
    shift
done

# ---- toolchain -------------------------------------------------------------------
# shellcheck disable=SC2086
set -- $NVCC
if [ $# -eq 0 ] || ! command -v "$1" > /dev/null 2>&1; then
    echo "略過：找不到 nvcc（NVCC=$NVCC）。這項稽核需要 CUDA Toolkit 12.8 以上的 nvcc 與 cuobjdump，不需要顯卡。"
    echo "      可以用 sh llm/scripts/host/get_nvcc.sh <目錄> 安裝一份獨立的編譯器，再把它印出的那一行加進 PATH。"
    exit 0
fi
NVCC_BIN=$(command -v "$1")
if [ -z "${CUOBJDUMP:-}" ]; then
    if [ -x "$(dirname "$NVCC_BIN")/cuobjdump" ]; then
        CUOBJDUMP=$(dirname "$NVCC_BIN")/cuobjdump
    else
        CUOBJDUMP=cuobjdump
    fi
fi
if ! command -v "$CUOBJDUMP" > /dev/null 2>&1; then
    echo "略過：找不到 cuobjdump（CUOBJDUMP=$CUOBJDUMP）。它和 nvcc 一起出現在 CUDA Toolkit 裡（PyPI 套件 nvidia-cuda-cuobjdump）。"
    exit 0
fi
if ! NVV=$($NVCC --version 2>&1 < /dev/null); then
    echo "失敗：執行「$NVCC --version」失敗：" >&2
    printf '%s\n' "$NVV" | tail -3 >&2
    exit 1
fi
NVV_LINE=$(printf '%s\n' "$NVV" | grep -i 'release' | tail -1)
[ -n "$NVV_LINE" ] || NVV_LINE=$(printf '%s\n' "$NVV" | tail -1)
REL=$(printf '%s\n' "$NVV_LINE" | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1 \2/p')
OLD=0
if [ -n "$REL" ]; then
    # shellcheck disable=SC2086
    set -- $REL
    if [ "$1" -lt 12 ] || { [ "$1" -eq 12 ] && [ "$2" -lt 8 ]; }; then
        OLD=1
    fi
fi
COV=$("$CUOBJDUMP" --version 2>&1 < /dev/null | grep -i 'release\|version' | tail -1)

mkdir -p "$OUT/probe" || { echo "無法建立輸出目錄 $OUT" >&2; exit 1; }
OUT=$(cd "$OUT" && pwd)
echo "== sm_120 機器碼稽核 =="
echo "   nvcc      : $NVCC（$NVV_LINE）"
echo "   cuobjdump : $CUOBJDUMP"
echo "   目標架構  : $CUDA_ARCH"
echo "   輸出目錄  : $OUT"
[ "$OLD" -eq 1 ] && echo "   注意：這個 nvcc 早於 12.8，多半不認得 sm_120。"

# ---- images ----------------------------------------------------------------------
if [ -z "$CUBIN" ]; then
    echo "建置核心（kuda/scripts/build_cubins_sm120.sh，記錄：$OUT/build.log）…"
    OUT_DIR=$OUT/ops X_OUT_DIR=$OUT/x NVCC=$NVCC CUDA_ARCH=$CUDA_ARCH NVCC_FLAGS=$NVCC_FLAGS \
        sh "$BUILD_SH" > "$OUT/build.log" 2>&1 < /dev/null
    brc=$?
    CUBIN=$OUT/ops/ops.cubin
    if [ ! -f "$CUBIN" ]; then
        echo "失敗：build_cubins_sm120.sh 沒有產生 ops.cubin（結束碼 $brc）。最後幾行：" >&2
        tail -8 "$OUT/build.log" | sed 's/^/    /' >&2
        exit 1
    fi
    [ -n "$XCUBIN" ] || { [ -f "$OUT/x/ops_x.cubin" ] && XCUBIN=$OUT/x/ops_x.cubin; }
    echo "   建置結束碼 $brc"
fi
[ -f "$CUBIN" ] || { echo "找不到 $CUBIN" >&2; exit 2; }
[ -z "$XCUBIN" ] || [ -f "$XCUBIN" ] || { echo "找不到 $XCUBIN" >&2; exit 2; }

dump() { # dump <image> <label>
    if ! "$CUOBJDUMP" -sass "$1" > "$OUT/sass_$2.txt" 2> "$OUT/cuobjdump_$2.log" ||
       ! "$CUOBJDUMP" -res-usage "$1" > "$OUT/res_$2.txt" 2>> "$OUT/cuobjdump_$2.log"; then
        echo "失敗：cuobjdump 讀不了 $1（記錄：$OUT/cuobjdump_$2.log）" >&2
        exit 1
    fi
}
dump "$CUBIN" ops
[ -z "$XCUBIN" ] || dump "$XCUBIN" ops_x

# ---- probes ----------------------------------------------------------------------
# probe <name> <expected SASS opcodes (ERE)> <description>
PROBES_TXT=$OUT/probes.txt
: > "$PROBES_TXT"
probe() {
    pc=$OUT/probe/$1.cubin
    rm -f "$pc"
    # shellcheck disable=SC2086
    if $NVCC $NVCC_FLAGS -arch="$CUDA_ARCH" -cubin -DPROBE_$1 -o "$pc" "$PROBE_SRC" \
            > "$OUT/probe/$1.log" 2>&1 < /dev/null && [ -f "$pc" ]; then
        "$CUOBJDUMP" -sass "$pc" > "$OUT/probe/$1.sass" 2>> "$OUT/probe/$1.log"
        ops=$(sed -n 's/^[ 	]*\/\*[0-9a-fA-F]*\*\/[ 	]*//p' "$OUT/probe/$1.sass" |
              sed 's/^@[^ 	]*[ 	]*//;s/[ 	;].*//' | grep -E "$2" | sort | uniq -c |
              awk '{ printf "%s%s×%s", (NR > 1 ? " " : ""), $2, $1 }')
        printf '  %-7s 組譯成功  %s；SASS：%s\n' "$1" "$3" "${ops:-（沒有預期的指令）}" >> "$PROBES_TXT"
    else
        printf '  %-7s 組譯失敗  %s；訊息：%s\n' "$1" "$3" \
            "$(grep -i 'error\|fatal' "$OUT/probe/$1.log" | head -1)" >> "$PROBES_TXT"
    fi
}
probe BASE '^(EXIT)$' '基本核心'
probe BULK '^(UBLKCP|SYNCS|CALL)' 'cp.async.bulk + mbarrier'
probe PDL '^(ACQBULK|PREEXIT)' 'griddepcontrol.wait/launch_dependents'
probe EVICT '^(LDG|ULOP3)' 'createpolicy evict_first + cache_hint 載入'
probe L2PF '^UBLKPF' 'cp.async.bulk.prefetch.L2'
probe MMA_U4 '^(IMMA|CALL)' 'mma m16n8k64 u4.s4'
probe MMA_U8 '^(IMMA|CALL)' 'mma m16n8k32 u8.s8'
U4P=$(grep '^  MMA_U4 ' "$PROBES_TXT")
case $U4P in
    *組譯失敗*) U4V="組譯失敗" ;;
    *IMMA.*U4*|*IMMA.16864*) U4V="原生（SASS 有 U4 的 IMMA）" ;;
    *CALL*) U4V="模擬（SASS 沒有 U4 的 IMMA，改呼叫軟體常式）" ;;
    *) U4V="無法判斷" ;;
esac

# ---- report ----------------------------------------------------------------------
AUD=$OUT/audit.txt
TSV=$OUT/audit.tsv
{
    echo "# sm_120 機器碼稽核（sass_audit_sm120.sh）"
    echo "# 只看編譯器的產出，沒有在顯卡上執行：速度、佔用率的實際效果待 RTX 5090 實測。"
    echo "nvcc：$NVV_LINE"
    echo "cuobjdump：$COV"
    echo "目標架構：$CUDA_ARCH"
    echo "ops.cubin：$(cksum < "$CUBIN" | awk '{ print $1, $2 }')（cksum、位元組）"
    [ -z "$XCUBIN" ] || echo "ops_x.cubin：$(cksum < "$XCUBIN" | awk '{ print $1, $2 }')（cksum、位元組）"
    echo
    echo "== 指令探測（llm/scripts/host/probe_sm120.cu）=="
    cat "$PROBES_TXT"
    echo "  u4.s4 矩陣指令（探測）：$U4V"
    echo
    echo "== 摘要 =="
} > "$AUD"
printf 'image\tkernel\treg\tshared\tstack\tlocal\tinstr\timma\timma_u4\timma_u8s8\timma_s8s8\timma_other\thmma\tcall\tcall_mma_sub\tldl_stl\tu4\n' > "$TSV"
BODY=$OUT/kernels.txt
: > "$BODY"
for img in ops ops_x; do
    [ -f "$OUT/sass_$img.txt" ] || continue
    [ "$img" = ops_x ] && [ -z "$XCUBIN" ] && continue
    analyze "$OUT/res_$img.txt" "$OUT/sass_$img.txt" "$img" > "$OUT/analysis_$img.txt"
    grep "^#TSV$TAB" "$OUT/analysis_$img.txt" | sed "s/^#TSV$TAB//" >> "$TSV"
    grep "^#SUM$TAB" "$OUT/analysis_$img.txt" | sed "s/^#SUM$TAB/  /" >> "$AUD"
    grep -v "^#TSV$TAB" "$OUT/analysis_$img.txt" | grep -v "^#SUM$TAB" >> "$BODY"
done
# kernels above 64 registers (they halve the resident blocks of 512 threads)
awk -F "$TAB" 'NR > 1 && $3 + 0 > 64 { s = s " " $2 "(" $3 ")"; k++ }
    END { printf "  暫存器超過 64 的核心 %d 個%s\n", k + 0, (k ? "：" s : "") }' "$TSV" >> "$AUD"
awk -F "$TAB" 'NR > 1 && $4 + 0 > 49152 { s = s " " $2 "(" $4 ")"; k++ }
    END { printf "  靜態共享記憶體超過 48 KB 的核心 %d 個%s\n", k + 0, (k ? "：" s : "") }' "$TSV" >> "$AUD"
{
    echo
    echo "== 逐核心細節（AUDIT_LOOP_RE=$AUDIT_LOOP_RE）=="
    echo "# 迴圈的判讀是啟發式（只看暫存器名稱），不是量測。"
    cat "$BODY"
} >> "$AUD"
rm -f "$BODY"

sed -n '/^== 指令探測/,/^== 逐核心細節/p' "$AUD" | sed '$d'
echo "稽核結果：$AUD"
echo "每個核心一行：$TSV"
exit 0
