#!/bin/sh
# pdl_sass_check.sh - 不需要顯卡的 sm_120 機器碼檢查：轉接層在 KUDA_B1_PDL=1 時
#                     用 programmatic dependent launch 發射的核心（x_q4k_mv、x_q6k_mv），
#                     在 griddepcontrol.wait（SASS 的 ACQBULK）之前只能做權重的非同步複製。
#
# 用法：
#   sh llm/scripts/host/pdl_sass_check.sh [--out <目錄>]       用 nvcc 把兩個核心各自編成 sm_120 再檢查
#   sh llm/scripts/host/pdl_sass_check.sh --cubin <ops_x.cubin> 檢查現成的 cubin
#   sh llm/scripts/host/pdl_sass_check.sh --parse <sass 文字檔>  只分析 cuobjdump -sass 的輸出
#   sh llm/scripts/host/pdl_sass_check.sh --selftest            用手寫的小段機器碼測這個檢查本身（不需要 nvcc）
#   sh llm/scripts/host/pdl_sass_check.sh -h
#
# 每個允許清單裡的核心，從入口沿控制流走（有條件的分支兩邊都走），每一條沒有經過
# 無條件的 ACQBULK 就走得到的路都要符合：
#   1. 最後一定走到 ACQBULK：路上沒有 EXIT、RET（有條件的也不行），也不會走出最後一條指令。
#      不能有一部分執行緒或整個 grid 沒等待就結束：PDL 底下，下一個一般發射的核心只排在
#      這個 grid 之後，這個 grid 不等就結束時，前一個核心可能還沒寫完（N = 0 的空發射也一樣）。
#   2. 存取全域記憶體的指令只有 LDGSTS（cp.async）與 UBLKCP（cp.async.bulk），也就是
#      x_mv_ring.h 在等待之前發出的權重複製；沒有 LDG、STG、LD、ST、ATOM、ATOMG、RED、SULD、SUST。
#   3. 沒有間接分支或呼叫（BRX、JMX、JMP、CALL）：這些不分析，直接算不通過。
# 這是靜態檢查：只看指令與分支目標，不證明執行期的行為。
# 權重在等待之前讀，所以「前一個核心不寫權重」是轉接層那邊的前提（kuda_cuda.c 的 PDL 說明）。
#
# 環境變數：NVCC（預設 nvcc）、CUOBJDUMP（預設 nvcc 同目錄的 cuobjdump）、CUDA_ARCH（預設 sm_120）、
#           PDL_KERNELS（預設 "x_q4k_mv x_q6k_mv"，要和 kuda_cuda.c 的 g_pdl_names 相同）。
# 沒有 nvcc 或 cuobjdump 時印出「略過」並以結束碼 0 結束。產物只寫進 --out
# （預設 projects/llm/build/pdl_sass_check；git 不追蹤）。
#
# 結束碼：0 通過（或略過）；1 檢查不通過、建置或 cuobjdump 失敗；2 用法錯誤。

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
LLM=$(cd "$SCRIPT_DIR/../.." && pwd)
PROJS=$(dirname "$LLM")
XOPS=$PROJS/kuda/experimental/ops
NVCC=${NVCC:-nvcc}
CUDA_ARCH=${CUDA_ARCH:-sm_120}
PDL_KERNELS=${PDL_KERNELS:-x_q4k_mv x_q6k_mv}
OUT=$LLM/build/pdl_sass_check
CUBIN=
PARSE=
SELFTEST=

usage() { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case $1 in
        --out) [ $# -ge 2 ] || { usage >&2; exit 2; }; OUT=$2; shift 2 ;;
        --cubin) [ $# -ge 2 ] || { usage >&2; exit 2; }; CUBIN=$2; shift 2 ;;
        --parse) [ $# -ge 2 ] || { usage >&2; exit 2; }; PARSE=$2; shift 2 ;;
        --selftest) SELFTEST=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "不認得的參數：$1" >&2; usage >&2; exit 2 ;;
    esac
done

# check_sass <sass 檔>：印出每個核心的結果；全部通過時結束碼 0
#
# 每個核心從入口（第一條指令）沿控制流走：走到無條件的 ACQBULK 就停（那條路已經等過）。
# 沒有經過 ACQBULK 就走得到的指令都屬於「等待之前」。有條件的分支兩邊都走，無條件的
# BRA 只走目標，@!PT 的指令視為不執行。
check_sass() {
    awk -v kernels="$PDL_KERNELS" '
    function hex(s,   i, c, v) {
        sub(/^0x/, "", s); v = 0
        for (i = 1; i <= length(s); i++) {
            c = index("0123456789abcdef", tolower(substr(s, i, 1)))
            if (c == 0) return -1
            v = v * 16 + c - 1
        }
        return v
    }
    # one finding per kernel: the first one found wins
    function fail(msg) { if (why == "") why = msg }
    function push(i) {
        if (i > ni) { fail(sprintf("0x%x 之後沒有指令了，還沒等待", A[ni])); return }
        if (!(i in vis)) { vis[i] = 1; sp++; stk[sp] = i }
    }
    function walk(   i, b, g, t, u, k, c) {
        sp = 0; split("", vis); wait_at = -1; npre = 0
        if (ni == 0) { fail("沒有指令"); return }
        push(1)
        while (sp > 0 && why == "") {
            i = stk[sp]; sp--
            b = B[i]; g = G[i]
            if (g == "@!PT") { push(i + 1); continue }
            c = (g != "" && g != "@PT")              # guarded by a predicate
            if (b == "ACQBULK" && !c) {
                if (wait_at < 0 || A[i] < wait_at) wait_at = A[i]
                continue
            }
            if (b == "LDGSTS" || b == "UBLKCP") npre++
            else if (b ~ /^(LDG|STG|LD|ST|ATOM|ATOMG|RED|SULD|SUST|SUATOM|SURED)$/) {
                fail(sprintf("等待之前有 %s（0x%x）", O[i], A[i])); return
            }
            if (b == "EXIT" || b == "RET") {
                fail(sprintf("0x%x 的 %s 在等待之前（沒有等待就結束）", A[i], O[i])); return
            }
            if (b == "BRX" || b == "JMX" || b == "CALL" || b == "JMP") {
                fail(sprintf("0x%x 的 %s 在等待之前（不分析）", A[i], O[i])); return
            }
            if (b == "BRA") {
                if (T[i] < 0) { fail(sprintf("0x%x 的 BRA 讀不到目標", A[i])); return }
                u = -1
                for (k = 1; k <= ni; k++) if (A[k] == T[i]) { u = k; break }
                if (u < 0) { fail(sprintf("0x%x 的分支目標 0x%x 不是指令", A[i], T[i])); return }
                push(u)
                # BRA.DIV and "BRA Px, target" are conditional as well
                if (c || O[i] ~ /\./ || BC[i]) push(i + 1)
                continue
            }
            push(i + 1)
        }
        if (why == "" && wait_at < 0) fail("沒有 ACQBULK（griddepcontrol.wait）")
    }
    function finish(   k) {
        if (fn == "" || !(fn in want)) return
        seen[fn] = 1
        why = ""
        walk()
        k = "  " fn "："
        if (why != "") { print k "不通過，" why; bad = 1; return }
        print k "通過（第一個 ACQBULK 在 0x" sprintf("%x", wait_at) "；每條沒有等待就走得到的路上，全域存取只有非同步權重複製，共 " npre " 個）"
    }
    BEGIN { n = split(kernels, a, " "); for (i = 1; i <= n; i++) want[a[i]] = 1; fn = "" }
    /Function : / {
        finish()
        fn = $NF; ni = 0
        next
    }
    fn == "" { next }
    /\/\*[0-9a-f]+\*\// {
        addr = $0; sub(/^[^\/]*\/\*/, "", addr); sub(/\*\/.*/, "", addr)
        ins = $0; sub(/^[^\/]*\/\*[0-9a-f]+\*\/[ \t]*/, "", ins); sub(/[ \t]*;.*/, "", ins)
        g = ""
        if (match(ins, /^@!?U?P[0-9T]+[ \t]+/)) {
            g = substr(ins, 1, RLENGTH); sub(/[ \t]+$/, "", g); ins = substr(ins, RLENGTH + 1)
        }
        op = ins; sub(/[ \t].*/, "", op); base = op; sub(/\..*/, "", base)
        ni++; A[ni] = hex(addr); G[ni] = g; O[ni] = op; B[ni] = base; T[ni] = -1; BC[ni] = 0
        if (match(ins, /0x[0-9a-f]+/)) T[ni] = hex(substr(ins, RSTART, RLENGTH))
        if (base == "BRA" && ins ~ /[ \t]!?U?P[0-9]+[ \t]*,/) BC[ni] = 1
    }
    END {
        finish()
        for (k in want) if (!(k in seen)) { print "  " k "：不通過，機器碼裡找不到這個核心"; bad = 1 }
        exit bad
    }' "$1"
}

# selftest：用手寫的小段機器碼確認檢查本身抓得到每一種違規（不需要 CUDA Toolkit）
selftest() {
    st_dir=$OUT/selftest
    mkdir -p "$st_dir" || { echo "無法建立輸出目錄 $st_dir" >&2; exit 1; }
    st_fail=0
    # st_case <名稱> <預期 0 或 1> <指令…>（每個參數一條指令，位址從 0 每次加 0x10）
    st_case() {
        st_name=$1; st_want=$2; shift 2
        {
            echo "		Function : x_q4k_mv"
            st_a=0
            for st_i in "$@"; do
                printf '        /*%04x*/                   %s ;  /* 0x0 */\n' "$st_a" "$st_i"
                st_a=$((st_a + 16))
            done
            echo "		Function : x_q6k_mv"
            echo "        /*0000*/                   ACQBULK ;  /* 0x0 */"
            echo "        /*0010*/                   EXIT ;  /* 0x0 */"
        } > "$st_dir/$st_name.sass"
        PDL_KERNELS="x_q4k_mv x_q6k_mv" check_sass "$st_dir/$st_name.sass" > "$st_dir/$st_name.out" 2>&1
        st_got=$?
        if [ "$st_got" -eq "$st_want" ]; then
            echo "  $st_name：符合預期（結束碼 $st_got）"
        else
            echo "  $st_name：不符合預期（結束碼 $st_got，預期 $st_want）"; sed 's/^/    /' "$st_dir/$st_name.out"
            st_fail=1
        fi
    }
    echo "PDL 機器碼檢查的自我測試"
    st_case ok_plain 0 "LDGSTS.E.BYPASS.128 [R1], desc[UR4][R2.64]" "ACQBULK" "LDG.E R3, desc[UR4][R2.64]" "EXIT"
    st_case ok_early_wait 0 "@P5 BRA 0x30" "ACQBULK" "EXIT" "LDGSTS.E [R1], desc[UR4][R2.64]" "ACQBULK" "STG.E desc[UR4][R2.64], R3" "EXIT"
    st_case ok_never 0 "@!PT EXIT" "ACQBULK" "EXIT"
    st_case ok_uncond_bra 0 "BRA 0x20" "STG.E desc[UR4][R2.64], R3" "ACQBULK" "EXIT"
    st_case ok_loop 0 "LDGSTS.E [R1], desc[UR4][R2.64]" "@P0 BRA 0x0" "ACQBULK" "EXIT"
    st_case bad_exit 1 "@!P5 EXIT" "ACQBULK" "EXIT"
    st_case bad_exit_plain 1 "@P5 BRA 0x20" "EXIT" "ACQBULK" "EXIT"
    st_case bad_ret 1 "@P0 RET.REL.NODEC R20 0x0" "ACQBULK" "EXIT"
    st_case bad_ldg 1 "@P0 LDG.E R3, desc[UR4][R2.64]" "ACQBULK" "EXIT"
    st_case bad_stg_side 1 "@P0 BRA 0x20" "ACQBULK" "STG.E desc[UR4][R2.64], R3" "ACQBULK" "EXIT"
    st_case bad_skip 1 "@P0 BRA 0x20" "ACQBULK" "STG.E desc[UR4][R2.64], R3" "EXIT"
    st_case bad_div 1 "BRA.DIV UR4, 0x20" "ACQBULK" "EXIT"
    st_case bad_bra_pred_operand 1 "BRA P2, 0x20" "ACQBULK" "EXIT"
    st_case bad_guarded_wait 1 "@P0 ACQBULK" "EXIT"
    st_case bad_no_wait 1 "LDGSTS.E [R1], desc[UR4][R2.64]" "EXIT"
    st_case bad_call 1 "CALL.REL.NOINC 0x20" "ACQBULK" "EXIT"
    st_case bad_fall_off 1 "@P0 BRA 0x10" "NOP"
    if [ "$st_fail" -eq 0 ]; then echo "結果：通過"; exit 0; fi
    echo "結果：不通過"; exit 1
}

if [ -n "$SELFTEST" ]; then
    selftest
fi

if [ -n "$PARSE" ]; then
    [ -r "$PARSE" ] || { echo "讀不到 $PARSE" >&2; exit 2; }
    echo "PDL 機器碼檢查（$PARSE）"
    if check_sass "$PARSE"; then echo "結果：通過"; exit 0; fi
    echo "結果：不通過"; exit 1
fi

CUOBJDUMP=${CUOBJDUMP:-}
if [ -z "$CUOBJDUMP" ]; then
    NV=$(command -v "$NVCC" 2>/dev/null || true)
    if [ -n "$NV" ] && [ -x "$(dirname "$NV")/cuobjdump" ]; then
        CUOBJDUMP=$(dirname "$NV")/cuobjdump
    else
        CUOBJDUMP=cuobjdump
    fi
fi
if ! command -v "$CUOBJDUMP" > /dev/null 2>&1; then
    echo "略過：找不到 cuobjdump（需要 CUDA Toolkit；不需要顯卡）"; exit 0
fi
mkdir -p "$OUT" || { echo "無法建立輸出目錄 $OUT" >&2; exit 1; }
: > "$OUT/all.sass"
if [ -n "$CUBIN" ]; then
    "$CUOBJDUMP" -sass "$CUBIN" > "$OUT/all.sass" 2> "$OUT/cuobjdump.log" \
        || { echo "cuobjdump 失敗，見 $OUT/cuobjdump.log" >&2; exit 1; }
else
    if ! command -v "$NVCC" > /dev/null 2>&1; then
        echo "略過：找不到 nvcc（需要 CUDA Toolkit；不需要顯卡）"; exit 0
    fi
    for k in $PDL_KERNELS; do
        [ -f "$XOPS/$k.cu" ] || { echo "找不到 $XOPS/$k.cu" >&2; exit 1; }
        $NVCC -arch="$CUDA_ARCH" -cubin -I"$XOPS" -o "$OUT/$k.cubin" "$XOPS/$k.cu" > "$OUT/$k.log" 2>&1 \
            || { echo "nvcc 編譯 $k.cu 失敗，見 $OUT/$k.log" >&2; exit 1; }
        "$CUOBJDUMP" -sass "$OUT/$k.cubin" >> "$OUT/all.sass" 2>> "$OUT/cuobjdump.log" \
            || { echo "cuobjdump 失敗，見 $OUT/cuobjdump.log" >&2; exit 1; }
    done
fi
echo "PDL 機器碼檢查（$CUDA_ARCH；$OUT/all.sass）"
if check_sass "$OUT/all.sass"; then echo "結果：通過"; exit 0; fi
echo "結果：不通過"; exit 1
