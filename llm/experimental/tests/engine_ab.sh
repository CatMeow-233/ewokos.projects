#!/bin/sh
# engine_ab.sh - 穩定版引擎與實驗版引擎（LLM_ENGINE=ext）的 A/B 檢查，全部在 CPU 模擬與假驅動上。
#
# 用法：sh llm/experimental/tests/engine_ab.sh <工作目錄>
#   <工作目錄> 必須是空目錄或不存在；建置與執行的東西都放在那裡（呼叫者負責刪掉）。
#   由 llm/experimental/tests/run.sh 呼叫（實驗層測試的「engine_ab」一列），也可以單獨執行。
#   需要主倉庫的 system/（EWOKOS_SYS，預設是 projects 旁邊的 system/；C7）與 python3（3.8 以上）。
#   缺少 python3 時伺服器與命令列文字生成的小項各印一行「略過 …」。
#
# 檢查的事（每一項一個「通過／失敗」）：
#   1. 建置：sh llm/scripts/host/build.sh sim llm（穩定版）、LLM_ENGINE=ext … sim all（llm 與
#      llm_server）、CUDA_MOCK=1 LLM_ENGINE=ext … cuda all（真顯卡設定，連結 B1 的假驅動），三個同時建置；
#   2. 實驗版 llm 的 --selftest（LLM_SIM_OPS=1）：「selftest: N passed, M failed」和穩定版相同。
#      穩定版的數字取自 llm/scripts/host/selftest_sim.baseline；不同時（或基準裡有已接受的中止）
#      改跑一次穩定版的 --selftest 來比；
#   3. 合成的量化模型（llm --synth，Q4_K／Q6_K）上的 --gen-ids：貪婪與五種取樣設定（固定 seed），
#      實驗版（不設 LLM_X5090）、實驗版加 LLM_EXT_SAMPLER=stable、實驗版加 LLM_X5090=1 的
#      token 都要和穩定版完全相同；每一種取樣設定都確認換成 seed + 1 結果會變（那一組確實在
#      取樣，不是只剩一個候選）；用 LLM_EXT_CENSUS=1 的取樣器呼叫統計確認預設真的由 x5090
#      執行、LLM_EXT_SAMPLER=stable 真的由穩定版執行（兩者 token 相同，比 token 看不出來）；
#      LLM_X5090=1 時載入那一行要列出取代的核心；
#   4. 有分詞器的小模型（engine_ab.py 寫出）：--raw 取樣生成（含 EOS 與 --stop）三種引擎的文字、
#      結束原因與 token 數相同；
#   5. 伺服器：穩定版 llm -s、實驗版 llm_server、實驗版 llm_server 加 LLM_X5090=1 回答同一串請求
#      （同一個 seed 連續三次、預設 seed 兩次、top-k、top-k＋top-p、貪婪、stop 字串、串流、高溫長回答），
#      三份結果逐字相同，每一份裡重複的請求結果也相同；
#   6. 假驅動版：實驗版 llm 加 LLM_X5090=1 找 ops_x.cubin 的順序（LLM_EXT_XMODULE、--cubin 同目錄、
#      kuda/cubin/<架構> 對應的 llm/build/cubin_<架構>），找不到時載入那一行說明拒絕的原因；
#   7. 取樣器轉接的編譯期檢查：把 llm.c 的副本改壞四種方式（改名、多一個參數、呼叫的第一個引數
#      加括號、回傳型別），實驗版引擎都必須編譯失敗；沒改的副本必須編譯成功。
#
# 數值的說明：不設 LLM_X5090 時實驗版和穩定版跑的是同樣的核心與同樣的取樣結果（快速取樣器
# 逐位元相同），所以比的是完全相同。LLM_X5090=1 時實驗核心的加總順序不同（x_q4k_mv、x_q6k_mv、
# x_attn_split 的結果在 xmv／xattn 測試的界限內，不逐位元相同；x_argmax 與取樣器逐位元相同），
# 這裡比的是這個固定合成模型上的 token，要求完全相同；換模型時 logits 很接近的位置可能不同。
#
# 最後一行：engine_ab: N passed, M failed（M 為 0 時結束碼 0）。

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$HERE/../../.." && pwd)
. "$PROJS/llm/scripts/host/targets.sh" || exit 2
BUILD=$HOST_LLM/scripts/host/build.sh
PY=$HERE/engine_ab.py
CUBIN_DIR=$HOST_KUDA/cubin

WD=${1:-}
if [ -z "$WD" ]; then
    echo "用法：sh $0 <工作目錄>" >&2
    exit 2
fi
if [ -e "$WD" ] && [ -n "$(ls -A "$WD" 2>/dev/null)" ]; then
    echo "工作目錄 $WD 不是空的" >&2
    exit 2
fi
mkdir -p "$WD" || exit 2
WD=$(cd "$WD" && pwd)

# The engines read these: a value left in the caller's environment must not
# change what is compared (LLM_SIM_OPS is set below on purpose).
for _v in $(env | sed -n 's/^\(LLM_[A-Za-z0-9_]*\)=.*/\1/p'); do
    unset "$_v"
done
unset KUDA_GEMV_WARPS MOCK_CUDA_ANY_KERNEL CUDA_HOME CUDA_INC CUDA_LINK KUDA_CUDA_IMPL CUDA_MOCK \
      OUT_DIR HOST_OPT
LLM_SIM_OPS=1
export LLM_SIM_OPS

PASS=0
FAIL=0
ok() { PASS=$((PASS + 1)); echo "通過  $1"; }
bad() { FAIL=$((FAIL + 1)); echo "失敗  $1"; }
skip() { echo "略過 $1"; }
TMO=
command -v timeout > /dev/null 2>&1 && TMO="timeout 900"

echo "== 引擎 A/B（工作目錄 $WD，編譯器 ${CC:-cc}）=="

# ---- 1. builds ---------------------------------------------------------------
B_ST=$WD/stable
B_X=$WD/ext
B_M=$WD/cmock
(OUT_DIR=$B_ST sh "$BUILD" sim llm > "$WD/build_stable.log" 2>&1; echo $? > "$WD/build_stable.rc") &
_p1=$!
(LLM_ENGINE=ext OUT_DIR=$B_X sh "$BUILD" sim all > "$WD/build_ext.log" 2>&1; echo $? > "$WD/build_ext.rc") &
_p2=$!
(CUDA_MOCK=1 LLM_ENGINE=ext OUT_DIR=$B_M sh "$BUILD" cuda all > "$WD/build_cmock.log" 2>&1
 echo $? > "$WD/build_cmock.rc") &
_p3=$!
wait $_p1 $_p2 $_p3
brc() { cat "$WD/build_$1.rc" 2>/dev/null || echo 1; }
if [ "$(brc stable)" = 0 ] && [ -x "$B_ST/llm" ]; then
    ok "建置穩定版 llm（sim）"
else
    bad "建置穩定版 llm（sim；記錄 $WD/build_stable.log）"
    tail -5 "$WD/build_stable.log" | sed 's/^/      /'
fi
if [ "$(brc ext)" = 0 ] && [ -x "$B_X/llm" ] && [ -x "$B_X/llm_server" ] &&
   grep -q '^== 引擎：ext' "$WD/build_ext.log"; then
    ok "建置實驗版 llm 與 llm_server（LLM_ENGINE=ext，sim）"
else
    bad "建置實驗版 llm 與 llm_server（LLM_ENGINE=ext，sim；記錄 $WD/build_ext.log）"
    tail -5 "$WD/build_ext.log" | sed 's/^/      /'
fi
if [ "$(brc cmock)" = 0 ] && [ -x "$B_M/llm" ] && [ -x "$B_M/llm_server" ]; then
    ok "實驗版 llm 與 llm_server 的真顯卡設定連結 B1 假驅動（CUDA_MOCK=1 LLM_ENGINE=ext … cuda）"
else
    bad "實驗版的真顯卡設定連結假驅動（記錄 $WD/build_cmock.log）"
    tail -5 "$WD/build_cmock.log" | sed 's/^/      /'
fi
if (LLM_ENGINE=bogus OUT_DIR=$WD/bogus sh "$BUILD" sim llm > "$WD/build_bogus.log" 2>&1); then
    bad "LLM_ENGINE=bogus 應該是用法錯誤"
else
    _rc=$?
    if [ "$_rc" = 2 ] && grep -q '不認得的 LLM_ENGINE' "$WD/build_bogus.log"; then
        ok "LLM_ENGINE=bogus → 結束碼 2 並說明"
    else
        bad "LLM_ENGINE=bogus：結束碼 $_rc（預期 2）"
    fi
fi

HAVE_ST=0; [ -x "$B_ST/llm" ] && HAVE_ST=1
HAVE_X=0; [ -x "$B_X/llm" ] && [ -x "$B_X/llm_server" ] && HAVE_X=1

# ---- 2. selftest (background, the longest part) -----------------------------
SELF_PID=
if [ "$HAVE_X" = 1 ]; then
    mkdir -p "$WD/st_ext"
    (cd "$WD/st_ext" && $TMO "$B_X/llm" --selftest "$CUBIN_DIR" > ../st_ext.log 2>&1; echo $? > ../st_ext.rc) &
    SELF_PID=$!
fi

R=$WD/run
mkdir -p "$R"
# ids <log>: the generated ids line
ids() { sed -n 's/^ids://p' "$1" | tail -1; }

# ---- 3. --gen-ids on the synthetic quantized model ---------------------------
if [ "$HAVE_ST" = 1 ] && [ "$HAVE_X" = 1 ]; then
    SYN=$R/syn.gguf
    if (cd "$R" && SYN_CTX=64 $TMO "$B_ST/llm" --synth "$SYN" > "$R/synth.log" 2>&1); then
        n=0
        # Every sampled setting must spread over more than one token on this
        # model (checked below with seed + 1): a lower temperature or a
        # tighter top_p keeps a single candidate here and gives the greedy ids
        # for any seed, which would compare nothing.
        for a in "--temp 0" "--temp 2 --top-k 20 --top-p 0.9 --seed 7" "--temp 2.5 --top-p 0.95 --seed 7" \
                 "--temp 3 --top-k 40 --seed 3" "--temp 4 --seed 11" "--temp 1.5 --top-k 8 --seed 5"; do
            n=$((n + 1))
            # shellcheck disable=SC2086
            (cd "$R" && $TMO "$B_ST/llm" --gen-ids "$SYN" 1,2,3,4,5 24 --cubin "$CUBIN_DIR" --ctx 64 $a) > "$R/g${n}_st.txt" 2>&1
            # shellcheck disable=SC2086
            (cd "$R" && $TMO "$B_X/llm" --gen-ids "$SYN" 1,2,3,4,5 24 --cubin "$CUBIN_DIR" --ctx 64 $a) > "$R/g${n}_x.txt" 2>&1
            # shellcheck disable=SC2086
            (cd "$R" && LLM_EXT_SAMPLER=stable $TMO "$B_X/llm" --gen-ids "$SYN" 1,2,3,4,5 24 --cubin "$CUBIN_DIR" \
                --ctx 64 $a) > "$R/g${n}_xs.txt" 2>&1
            # shellcheck disable=SC2086
            (cd "$R" && LLM_X5090=1 $TMO "$B_X/llm" --gen-ids "$SYN" 1,2,3,4,5 24 --cubin "$CUBIN_DIR" \
                --ctx 64 $a) > "$R/g${n}_x5.txt" 2>&1
            s=$(ids "$R/g${n}_st.txt")
            if [ -n "$s" ] && [ "$s" = "$(ids "$R/g${n}_x.txt")" ] && [ "$s" = "$(ids "$R/g${n}_xs.txt")" ]; then
                ok "--gen-ids $a：實驗版（預設與 LLM_EXT_SAMPLER=stable）的 24 個 token 和穩定版相同"
            else
                bad "--gen-ids $a：實驗版和穩定版不同（$R/g${n}_*.txt）"
            fi
            if [ -n "$s" ] && [ "$s" = "$(ids "$R/g${n}_x5.txt")" ]; then
                ok "--gen-ids $a：LLM_X5090=1 的 token 和穩定版相同"
            else
                bad "--gen-ids $a：LLM_X5090=1 和穩定版不同（$R/g${n}_x5.txt）"
            fi
            case $a in
                *--seed*)
                    _sd=${a##*--seed }
                    _a1="${a% --seed *} --seed $((_sd + 1))"
                    # shellcheck disable=SC2086
                    (cd "$R" && $TMO "$B_ST/llm" --gen-ids "$SYN" 1,2,3,4,5 24 --cubin "$CUBIN_DIR" --ctx 64 $_a1) \
                        > "$R/g${n}_seed.txt" 2>&1
                    if [ -n "$s" ] && [ "$s" != "$(ids "$R/g${n}_seed.txt")" ]; then
                        ok "--gen-ids $a：換成 seed $((_sd + 1)) 結果會變（這個設定確實在取樣）"
                    else
                        bad "--gen-ids $a：seed $_sd 與 $((_sd + 1)) 的結果相同，這一組比不到取樣器（$R/g${n}_seed.txt）"
                    fi
                    ;;
            esac
        done
        # Which sampler really ran: the census summary counts the calls of
        # each (llm_ext_sampler_calls); the token comparisons above cannot
        # tell, both samplers give the same tokens by design.
        for e in x xs; do
            case $e in
                x) _sv= ;;
                xs) _sv=stable ;;
            esac
            # shellcheck disable=SC2086
            (cd "$R" && LLM_EXT_SAMPLER=$_sv LLM_EXT_CENSUS=1 $TMO "$B_X/llm" --gen-ids "$SYN" 1,2,3,4,5 24 \
                --cubin "$CUBIN_DIR" --ctx 64 --temp 4 --seed 11) > "$R/g_calls_$e.txt" 2>&1
        done
        _cx=$(sed -n 's/^llm_ext：取樣器呼叫：x5090 \([0-9]*\) 次，穩定版 \([0-9]*\) 次$/\1 \2/p' "$R/g_calls_x.txt")
        _cs=$(sed -n 's/^llm_ext：取樣器呼叫：x5090 \([0-9]*\) 次，穩定版 \([0-9]*\) 次$/\1 \2/p' "$R/g_calls_xs.txt")
        case $_cx in
            0\ *|"") bad "實驗版預設沒有呼叫 x5090 取樣器（「${_cx:-沒有統計行}」，$R/g_calls_x.txt）" ;;
            *\ 0) ok "實驗版預設：引擎的取樣全部由 x5090 執行（x5090 ${_cx% *} 次，穩定版 0 次）" ;;
            *) bad "實驗版預設：有取樣交給了穩定版（$_cx，$R/g_calls_x.txt）" ;;
        esac
        case $_cs in
            0\ 0|"") bad "LLM_EXT_SAMPLER=stable：沒有取樣器呼叫的統計（$R/g_calls_xs.txt）" ;;
            0\ *) ok "LLM_EXT_SAMPLER=stable：引擎的取樣全部由穩定版執行（穩定版 ${_cs#* } 次，x5090 0 次）" ;;
            *) bad "LLM_EXT_SAMPLER=stable：仍有取樣交給 x5090（$_cs，$R/g_calls_xs.txt）" ;;
        esac
        if grep -q '^llm_ext：引擎 ext；LLM_X5090=0；設定檔 預設（和穩定版相同）；已登記的取代 無；' "$R/g2_x.txt" &&
           grep -q '取樣器 x5090（與穩定版逐位元相同）' "$R/g2_x.txt" &&
           ! grep -q '^llm_ext：' "$R/g2_st.txt"; then
            ok "不設 LLM_X5090：載入那一行說明預設設定檔、沒有取代、取樣器 x5090；穩定版沒有這一行"
        else
            bad "不設 LLM_X5090 時的載入訊息不符預期（$R/g2_x.txt）"
        fi
        if grep -q '^llm_ext：引擎 ext；LLM_X5090=1；設定檔 sm120（LLM_X5090=1；' "$R/g2_x5.txt" &&
           grep '^llm_ext：引擎 ext；' "$R/g2_x5.txt" | grep -q 'q4k_gemvr→x_q4k_mv' &&
           grep '^llm_ext：引擎 ext；' "$R/g2_x5.txt" | grep -q 'argmax_f32→x_argmax' &&
           grep '^llm_ext：引擎 ext；' "$R/g2_x5.txt" | grep -q '（ops_x：內建的模擬描述表）'; then
            ok "LLM_X5090=1：載入那一行列出設定檔 sm120 與取代的核心（ops_x 來自內建的模擬描述表）"
        else
            bad "LLM_X5090=1 的載入訊息不符預期（$R/g2_x5.txt）"
        fi
        (cd "$R" && LLM_X5090=1 LLM_EXT_PROFILE=0 LLM_EXT_X_MV=0 $TMO "$B_X/llm" --gen-ids "$SYN" 1,2,3 4 \
            --cubin "$CUBIN_DIR" --ctx 64) > "$R/g_parts.txt" 2>&1
        _l=$(grep '^llm_ext：引擎 ext；' "$R/g_parts.txt")
        case $_l in
            *"設定檔 預設（和穩定版相同）"*x_argmax*)
                case $_l in
                    *x_q4k_mv*) bad "LLM_EXT_X_MV=0 沒有蓋過 LLM_X5090=1（$R/g_parts.txt）" ;;
                    *) ok "LLM_X5090=1 加 LLM_EXT_PROFILE=0、LLM_EXT_X_MV=0：各部分自己的變數優先" ;;
                esac
                ;;
            *) bad "LLM_EXT_PROFILE=0 沒有蓋過 LLM_X5090=1（$R/g_parts.txt）" ;;
        esac
    else
        bad "llm --synth 寫不出合成模型（$R/synth.log）"
    fi
else
    bad "沒有建好的 llm，--gen-ids 的比較沒有執行"
fi

# ---- 4./5. tokenizer fixture: --raw and the server ---------------------------
if ! command -v python3 > /dev/null 2>&1 ||
   ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2> /dev/null; then
    skip "文字生成與伺服器的比較：需要 python3（3.8 以上）寫測試模型與當 HTTP 用戶端"
elif [ "$HAVE_ST" = 1 ] && [ "$HAVE_X" = 1 ]; then
    FX=$R/fx.gguf
    if PYTHONDONTWRITEBYTECODE=1 python3 -B "$PY" fixture "$FX" > "$R/fx.log" 2>&1; then
        # norm <file>: the text and the stats line without timings
        norm() {
            grep -v '^llm_ext：' "$1" | grep -v '^llm: ' |
                sed -e 's/prefill [0-9.]* ms/prefill <ms>/' -e 's/decode [0-9.]* ms ([0-9.]* tok\/s)/decode <ms>/'
        }
        n=0
        STOPS=
        for a in "--temp 0.9 --seed 21" "--temp 0.7 --top-p 0.9 --seed 4" "--temp 1.5 --seed 3" \
                 "--temp 1.1 --top-k 8 --seed 9" "--temp 0" stop; do
            n=$((n + 1))
            if [ "$a" = stop ]; then
                # a stop string from the middle of the first answer (two letters)
                _t=$(grep -v '^\[' "$R/raw1_st.norm" | head -1)
                STOPS=$(printf '%s\n' "$_t" | awk '{ n = length($0); if (n >= 8) print substr($0, int(n / 2), 2) }')
                [ -n "$STOPS" ] || STOPS=zz
                a="--temp 0.9 --seed 21 --stop $STOPS"
            fi
            for e in st x x5; do
                case $e in
                    st) _b=$B_ST/llm; _x= ;;
                    x) _b=$B_X/llm; _x= ;;
                    x5) _b=$B_X/llm; _x=1 ;;
                esac
                # shellcheck disable=SC2086
                (cd "$R" && LLM_X5090=$_x $TMO "$_b" --raw "$FX" --cubin "$CUBIN_DIR" --prompt "the " --tokens 48 $a) \
                    > "$R/raw${n}_$e.txt" 2>&1
                norm "$R/raw${n}_$e.txt" > "$R/raw${n}_$e.norm"
            done
            if [ -s "$R/raw${n}_st.norm" ] && grep -q 'finish=' "$R/raw${n}_st.norm" &&
               cmp -s "$R/raw${n}_st.norm" "$R/raw${n}_x.norm" && cmp -s "$R/raw${n}_st.norm" "$R/raw${n}_x5.norm"; then
                ok "--raw $a：文字、結束原因與 token 數三種引擎相同（$(sed -n 's/.*finish=\([a-z]*\).*/\1/p' "$R/raw${n}_st.norm")）"
            else
                bad "--raw $a：三種引擎不同（$R/raw${n}_*.txt）"
            fi
        done
        if grep -h 'finish=stop' "$R"/raw*_st.norm > /dev/null 2>&1; then
            ok "--raw 的比較裡有因 EOS 或 --stop 結束的生成"
        else
            bad "--raw 的比較裡沒有一次因 EOS 或 --stop 結束：停止條件沒有被比到"
        fi
        _t1=$(grep -v '^\[' "$R/raw1_st.norm" | head -1)
        _t6=$(grep -v '^\[' "$R/raw${n}_st.norm" | head -1)
        case $_t1 in
            "$_t6$STOPS"*)
                if grep -q 'finish=stop' "$R/raw${n}_st.norm"; then
                    ok "--stop $STOPS：文字停在第一次出現之前（finish=stop）"
                else
                    bad "--stop $STOPS：沒有回報 finish=stop（$R/raw${n}_st.txt）"
                fi
                ;;
            *) bad "--stop $STOPS：輸出不是原文到 stop 字串之前的部分（$R/raw1_st.txt、$R/raw${n}_st.txt）" ;;
        esac
        for e in st x x5; do
            case $e in
                st) set -- "$B_ST/llm" -s; _x= ;;
                x) set -- "$B_X/llm_server"; _x= ;;
                x5) set -- "$B_X/llm_server"; _x=1 ;;
            esac
            _p=$1
            shift
            (cd "$R" && LLM_X5090=$_x PYTHONDONTWRITEBYTECODE=1 $TMO python3 -B "$PY" server "$_p" "$FX" "$CUBIN_DIR" \
                "$R/srv_$e.json" "$@") > "$R/srv_$e.log" 2>&1
            echo $? > "$R/srv_$e.rc"
        done
        if [ "$(cat "$R/srv_st.rc")" = 0 ] && [ "$(cat "$R/srv_x.rc")" = 0 ] && [ "$(cat "$R/srv_x5.rc")" = 0 ] &&
           cmp -s "$R/srv_st.json" "$R/srv_x.json" && cmp -s "$R/srv_st.json" "$R/srv_x5.json"; then
            ok "伺服器：穩定版 llm -s、實驗版 llm_server、實驗版 llm_server 加 LLM_X5090=1 對 13 個請求的回答逐字相同，重複的請求結果也相同"
        else
            bad "伺服器的回答不同或測試失敗（$R/srv_*.log、$R/srv_*.json）"
            tail -2 "$R"/srv_*.log | sed 's/^/      /'
        fi
        if grep -q '"stop"' "$R/srv_st.json" 2>/dev/null; then
            ok "伺服器的比較裡有因 EOS 或 stop 字串結束的回答"
        else
            bad "伺服器的比較裡沒有因 EOS 或 stop 字串結束的回答"
        fi
    else
        bad "engine_ab.py 寫不出測試模型（$R/fx.log）"
    fi
fi

# ---- 6. mock driver: where ops_x.cubin is found --------------------------------
if [ -x "$B_M/llm" ] && [ -f "$CUBIN_DIR/ops.cubin" ] && [ -f "${SYN:-}" ]; then
    MK=$WD/mock
    mkdir -p "$MK/plain" "$MK/kuda/cubin/sm_120" "$MK/llm/build/cubin_sm_120" "$MK/env"
    cp "$CUBIN_DIR/ops.cubin" "$MK/plain/ops.cubin"
    cp "$CUBIN_DIR/ops.cubin" "$MK/kuda/cubin/sm_120/ops.cubin"
    # the mock only checks that a module file exists
    cp "$CUBIN_DIR/ops.cubin" "$MK/llm/build/cubin_sm_120/ops_x.cubin"
    cp "$CUBIN_DIR/ops.cubin" "$MK/env/ops_x.cubin"
    # mrun <name> <cubin> [env...]: load line of a mock run
    mrun() {
        _n=$1
        _c=$2
        shift 2
        (cd "$MK" && env LLM_X5090=1 MOCK_CUDA_ANY_KERNEL=1 "$@" $TMO "$B_M/llm" --gen-ids "$SYN" 1,2,3 2 --cubin "$_c" \
            --ctx 64) > "$MK/$_n.txt" 2>&1
        grep '^llm_ext：引擎 ext；' "$MK/$_n.txt"
    }
    _l=$(mrun plain "$MK/plain/ops.cubin")
    case $_l in
        *"已登記的取代 無"*"拒絕 實驗核心模組 ops_x（找不到 ops_x.cubin：找過 $MK/plain/ops_x.cubin）"*)
            ok "假驅動：找不到 ops_x.cubin 時全部照用穩定版，載入那一行說明找過哪裡" ;;
        *) bad "假驅動：找不到 ops_x.cubin 時的載入訊息不符預期（$MK/plain.txt）" ;;
    esac
    _l=$(mrun layout "$MK/kuda/cubin/sm_120")
    case $_l in
        *"x_q4k_mv"*"/llm/build/cubin_sm_120/ops_x.cubin）"*)
            ok "假驅動：--cubin 在 kuda/cubin/sm_120 時找到 llm/build/cubin_sm_120/ops_x.cubin" ;;
        *) bad "假驅動：沒有從 kuda/cubin/<架構> 找到 llm/build/cubin_<架構>/ops_x.cubin（$MK/layout.txt）" ;;
    esac
    cp "$CUBIN_DIR/ops.cubin" "$MK/kuda/cubin/sm_120/ops_x.cubin"
    _l=$(mrun next "$MK/kuda/cubin/sm_120/ops.cubin")
    case $_l in
        *"（ops_x：$MK/kuda/cubin/sm_120/ops_x.cubin）"*) ok "假驅動：--cubin 同目錄的 ops_x.cubin 優先" ;;
        *) bad "假驅動：--cubin 同目錄的 ops_x.cubin 沒有優先（$MK/next.txt）" ;;
    esac
    _l=$(mrun env "$MK/kuda/cubin/sm_120/ops.cubin" LLM_EXT_XMODULE="$MK/env/ops_x.cubin")
    case $_l in
        *"（ops_x：$MK/env/ops_x.cubin）"*) ok "假驅動：LLM_EXT_XMODULE 優先於預設位置" ;;
        *) bad "假驅動：LLM_EXT_XMODULE 沒有優先（$MK/env.txt）" ;;
    esac
else
    bad "假驅動版的 ops_x.cubin 搜尋沒有執行（缺少建好的程式或合成模型）"
fi

# ---- 7. compile-time checks of the sampler routing ---------------------------
host_select sim
MUT=$WD/mut
# mut <name> <sed expression>: a copy of the engine sources with llm.c edited
mut() {
    _d=$MUT/$1
    mkdir -p "$_d/llm/experimental/engine" "$_d/llm/experimental/include" "$_d/llm/libs/engine/src"
    cp "$HOST_LLM"/experimental/engine/* "$_d/llm/experimental/engine/"
    cp "$HOST_LLM"/experimental/include/llm_ext.h "$_d/llm/experimental/include/"
    sed "$2" "$SRC_ENGINE" > "$_d/llm/libs/engine/src/llm.c"
    # shellcheck disable=SC2086
    $CC -fsyntax-only $HOST_FLAGS $HOST_INCS $INC_X "$_d/llm/experimental/engine/llm_ext_unit.c" \
        > "$_d.log" 2>&1
}
CC=${CC:-cc}
if mut clean 's/^//'; then
    ok "編譯期檢查：沒改的 llm.c 副本，實驗版引擎編譯成功"
    # name|sed|what
    while IFS='|' read -r _n _s _w; do
        [ -n "$_n" ] || continue
        if mut "$_n" "$_s"; then
            bad "編譯期檢查：$_w，實驗版引擎卻編譯成功（$MUT/$_n.log）"
        else
            ok "編譯期檢查：$_w → 編譯失敗"
        fi
    done <<'EOF'
rename|s/sample_token/sample_logits/g|上游把 sample_token 改名
arity|s/^static int sample_token(float \*logits, int n, const llm_params \*p)$/static int sample_token(float *logits, int n, const llm_params *p, int k)/|上游的 sample_token 多一個參數
callarg|s/sample_token(logits, cfg->n_vocab, p)/sample_token((logits), cfg->n_vocab, p)/|上游改了呼叫的第一個引數
rettype|s/^static int sample_token(/static long sample_token(/|上游改了 sample_token 的回傳型別
EOF
else
    bad "編譯期檢查：沒改的 llm.c 副本編譯失敗（$MUT/clean.log）"
fi

# ---- 2. (collect) selftest -----------------------------------------------------
if [ -n "$SELF_PID" ]; then
    wait "$SELF_PID"
    # counts <log>: "N M" of the selftest summary line
    counts() { sed -n 's/^selftest: \([0-9][0-9]*\) passed, \([0-9][0-9]*\) failed$/\1 \2/p' "$1" | tail -1; }
    cx=$(counts "$WD/st_ext.log")
    BL=$HOST_LLM/scripts/host/selftest_sim.baseline
    cb=
    if [ -f "$BL" ] && ! grep -q '^abort ' "$BL"; then
        cb="$(sed -n 's/^passed //p' "$BL") $(sed -n 's/^failed //p' "$BL")"
    fi
    src="基準 selftest_sim.baseline"
    if [ -z "$cx" ] || [ "$cx" != "$cb" ]; then
        mkdir -p "$WD/st_stable"
        if [ "$HAVE_ST" = 1 ]; then
            (cd "$WD/st_stable" && $TMO "$B_ST/llm" --selftest "$CUBIN_DIR" > ../st_stable.log 2>&1)
            cb=$(counts "$WD/st_stable.log")
            src="這台主機上的穩定版"
        fi
    fi
    if [ -n "$cx" ] && [ "$cx" = "$cb" ] && ! grep -q 'load failed' "$WD/st_ext.log"; then
        ok "實驗版 llm --selftest：${cx% *} passed, ${cx#* } failed，和$src相同"
    else
        bad "實驗版 llm --selftest：「${cx:-沒有摘要行}」，$src是「${cb:-?}」（記錄 $WD/st_ext.log）"
    fi
fi

echo "engine_ab: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
