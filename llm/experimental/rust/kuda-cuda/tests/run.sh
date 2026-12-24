#!/bin/sh
# run.sh - kuda-cuda（Rust 版的 RTX 5090 驅動轉接層）的完整離線測試。
#
# 用法：sh llm/experimental/rust/kuda-cuda/tests/run.sh [projects 根目錄]
#   不給參數時，projects 根目錄由這支腳本的位置推得（llm/experimental/rust/kuda-cuda/tests 往上五層）。
#
# 不需要顯卡、nvcc 或 CUDA SDK。測試用的「會執行的假驅動」tests/fake/fake_cuda.c
# 把 KUDA 的 CPU 模擬器編進一個 libcuda.so.1 替身，真的執行核心；它刻意只做 CUDA
# 文件保證的事（非同步的工作拖到非做不可時才做、從鎖頁記憶體的非同步上傳在執行時才讀來源、
# 發射引數在呼叫時複製、目前 context 每條執行緒各一份），所以排序或同步寫錯的轉接層會算錯。
# 這裡的結果只證明轉接層在假驅動上前後一致；和真顯卡的一致性與速度一律「待 RTX 5090 實測」。
#
# 項目：
#   [1] cargo：建置靜態函式庫（release）、反向驗證用的版本（--features fault-inject）、clippy、單元測試
#   [2] 打包成只公開 ku* 符號的 libkuda_cuda_rs.a，檢查公開的符號正好是那 24 個
#   [3] 建置假驅動（只公開 cu* 符號）與空驅動（tests/fake/null_cuda.c）
#   [4] tests/c/test_layer.c：C 轉接層、Rust direct、direct＋暫存環、graph（驅動查詢引數大小、
#       只用 cubin、完全不知道大小）、第一次出現就建圖，全部要通過；graph 要真的重播、更新節點、繞環
#   [5] 反向驗證：故意弄壞順序、暫存環的等待、一個引數的大小、一次節點更新、執行緒綁定、
#       失敗後繼續送出、719 的轉換、釋放時丟掉 graph，對應的測試（或統計）都必須失敗（同一個版本不設故障時必須通過）
#   [6] 真的引擎（llm，以真顯卡設定 -DLLM_REAL_CUDA 編譯）：--selftest 與一個合成模型的
#       --gen-ids，經 C 轉接層與 Rust 的各種模式執行，標準輸出、每次讀回資料的雜湊、讀回時
#       全部裝置記憶體的雜湊（--gen-ids 每次讀回都算，自我測試每 256 次算一次）、執行的核心數都要完全相同；再故意跳過一次節點更新，雜湊必須不同。
#       另外印出每產生一個 token 的驅動呼叫數（假驅動計數）。需要主倉庫的 system/（C7）。
#       實驗版引擎（llm_ext_unit.c，LLM_ENGINE=ext 的那一份）經 Rust graph 跑同一個 --gen-ids 兩次：
#       開著發射統計（掛鉤看得到每一次發射）時 token 與雜湊都要和 C 轉接層的穩定版相同，
#       加 LLM_X5090=1（設定檔 sm120）時 token 相同；兩次的 graph 都要真的重播。
#   [7] 空驅動上量轉接層自己每次發射的主機時間（多次執行的最小值與最大值）
#
# 環境變數：
#   KUDA_CUDA_OUT   輸出目錄（預設 projects/llm/build/kuda_cuda，git 不追蹤）
#   CC              C 編譯器（預設 cc）
#   EWOKOS_SYS      主倉庫的 system 目錄（預設 projects 旁邊的 system/）
#   KUDA_CUDA_FULL  設成 1 時 [6] 的引擎自我測試另外跑三種設定（direct＋暫存環、不知道引數大小、第一次出現就建圖）；
#                   改 src/ 之後要跑一次。預設不跑：上游的自我測試一次就有二十多萬次讀回，六種設定全跑太久
#   JOBS            cargo 的平行工作數（預設 2）
#   CUDA_INC、CUDA_HOME  真的 cuda.h 在哪裡（有的話 [1] 用它比對 src/sys.rs 的宣告）
#   SYN_LAYERS 等   [6] 合成模型的形狀，見下方 SHAPE_* 的預設值
#   BENCH_RUNS      [7] 每種設定執行幾次（預設 5）
#
# 結束碼：0 全部通過（可能有略過的小項，會印出以「略過」開頭的行）；1 有失敗；
#         4 缺少前置條件（沒有 cargo、C 編譯器或 binutils），什麼都沒有檢查。
# 最後一行：kuda_cuda: N passed, M failed

set -u

HERE=$(cd "$(dirname "$0")" && pwd)
CRATE=$(dirname "$HERE")
WS=$(dirname "$CRATE")
if [ $# -ge 1 ]; then
    PROJS=$(cd "$1" 2>/dev/null && pwd) || { echo "找不到 projects 根目錄：$1" >&2; exit 2; }
else
    PROJS=$(cd "$CRATE/../../../.." && pwd)
fi
if [ ! -d "$PROJS/kuda" ] || [ ! -d "$PROJS/llm" ]; then
    echo "不是 projects 根目錄（要含 kuda/ 與 llm/）：$PROJS" >&2
    exit 2
fi
SYS=${EWOKOS_SYS:-$(dirname "$PROJS")/system}
case $SYS in
    /*) ;;
    *) if [ -d "$SYS" ]; then SYS=$(cd "$SYS" && pwd); else SYS="$(pwd)/$SYS"; fi ;;
esac
EWOKOS_SYS=$SYS
export EWOKOS_SYS
OUT=${KUDA_CUDA_OUT:-$PROJS/llm/build/kuda_cuda}
CC=${CC:-cc}
JOBS=${JOBS:-2}
BENCH_RUNS=${BENCH_RUNS:-5}
FULL=${KUDA_CUDA_FULL:-0}
CUBIN=$PROJS/kuda/cubin/ops.cubin
B1=$PROJS/kuda/backends/cuda_driver_b1

# The layer reads these; a value left in the caller's environment must not
# change what is tested.
unset KUDA_RS_MODE KUDA_RS_STAGING KUDA_RS_STAGING_BYTES KUDA_RS_STAGING_MAX \
      KUDA_RS_GRAPH_MIN_SEEN KUDA_RS_GRAPH_UPDATE_MAX KUDA_RS_GRAPH_MAX_OPS \
      KUDA_RS_GRAPH_CACHE KUDA_RS_PARAMS KUDA_RS_STATS KUDA_RS_STATS_TIMING \
      KUDA_RS_FAULT KUDA_RS_LIBCUDA FAKE_CUDA_REPORT FAKE_CUDA_STATE_DIGEST \
      FAKE_CUDA_NO_PARAMINFO FAKE_CUDA_NO_GRAPHS KUDA_SIM_FILL_TWINS
# ... and so does the experimental engine of [6]
for _v in $(env | sed -n -e 's/^\(LLM_X5090\)=.*/\1/p' -e 's/^\(LLM_EXT_[A-Za-z0-9_]*\)=.*/\1/p'); do
    unset "$_v"
done

PASS=0
FAIL=0
ok()   { PASS=$((PASS + 1)); echo "  通過  $1"; }
bad()  { FAIL=$((FAIL + 1)); echo "  失敗  $1"; }
skip() { echo "略過  $1"; }
summary() {
    echo
    echo "kuda-cuda 測試：$PASS 項通過，$FAIL 項失敗"
    echo "kuda_cuda: $PASS passed, $FAIL failed"
}

missing=
command -v cargo > /dev/null 2>&1 || missing="$missing cargo"
command -v "$CC" > /dev/null 2>&1 || missing="$missing $CC"
for t in ld objcopy nm ar; do
    command -v $t > /dev/null 2>&1 || missing="$missing $t"
done
if [ -n "$missing" ]; then
    echo "略過：缺少前置條件：$missing（Rust 工具鏈、C 編譯器與 binutils）"
    exit 4
fi

mkdir -p "$OUT" || { echo "無法建立輸出目錄 $OUT" >&2; exit 1; }
OUT=$(cd "$OUT" && pwd)
LOG=$OUT/logs
mkdir -p "$LOG"
echo "projects：$PROJS"
echo "輸出目錄：$OUT"
echo "$(rustc --version 2>/dev/null)；$(cargo --version 2>/dev/null)"

# run_log <log> <cmd...>: run quietly, keep the output
run_log() { _l=$1; shift; "$@" > "$_l" 2>&1; }

# ---- [1] cargo ----------------------------------------------------------------
echo "[1] cargo 建置與單元測試"
RSD=$OUT/rs
RSD_F=$OUT/rs_fault
TGT=$RSD/target
TGT_F=$RSD_F/target
RS_A=$RSD/libkuda_cuda_rs.a
RS_F=$RSD_F/libkuda_cuda_rs.a
# build_lib.sh is what build_linux_5090.sh is meant to call (cargo + pack).
if run_log "$LOG/build_lib.log" env JOBS="$JOBS" sh "$CRATE/build_lib.sh" "$RSD"; then
    if grep -q '^warning' "$LOG/build_lib.log"; then
        bad "release 建置有警告（$LOG/build_lib.log）"
        grep -A4 '^warning' "$LOG/build_lib.log" | head -20 | sed 's/^/        /'
    else
        ok "release 建置與打包（build_lib.sh，無警告）"
    fi
else
    bad "release 建置或打包失敗（$LOG/build_lib.log）"
    tail -20 "$LOG/build_lib.log" | sed 's/^/        /'
    summary
    exit 1
fi
if run_log "$LOG/build_lib_fault.log" env JOBS="$JOBS" sh "$CRATE/build_lib.sh" "$RSD_F" --features fault-inject; then
    ok "反向驗證用的版本（--features fault-inject）"
else
    bad "反向驗證用的版本建置失敗（$LOG/build_lib_fault.log）"
fi
if ! cargo clippy --version > /dev/null 2>&1; then
    skip "[1] clippy：這個工具鏈沒有 clippy"
elif run_log "$LOG/cargo_clippy.log" env CARGO_TARGET_DIR="$TGT_F" \
        cargo clippy --offline --release -j "$JOBS" -p kuda-cuda --features fault-inject \
        --manifest-path "$WS/Cargo.toml" -- -D warnings; then
    ok "clippy（含反向驗證的程式碼，警告視為錯誤）"
else
    bad "clippy（$LOG/cargo_clippy.log）"
    grep -A6 -E '^(warning|error)' "$LOG/cargo_clippy.log" | head -20 | sed 's/^/        /'
fi
if run_log "$LOG/cargo_test.log" env CARGO_TARGET_DIR="$TGT" KUDA_CUDA_TEST_CUBIN="$CUBIN" \
        cargo test --offline -j "$JOBS" -p kuda-cuda --lib --manifest-path "$WS/Cargo.toml"; then
    ok "單元測試：$(grep '^test result' "$LOG/cargo_test.log" | tail -1)"
else
    bad "單元測試（$LOG/cargo_test.log）"
    grep -E 'FAILED|panicked' "$LOG/cargo_test.log" | head -8 | sed 's/^/        /'
fi

# Hand-written declarations against NVIDIA's own header, when there is one.
REAL_INC=${CUDA_INC:-${CUDA_HOME:-/usr/local/cuda}/include}
if [ ! -f "$REAL_INC/cuda.h" ]; then
    echo "  說明  沒有真的 cuda.h（設 CUDA_INC 或 CUDA_HOME 就會拿它比對 src/sys.rs）"
elif run_log "$LOG/check_cuda_h.log" "$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
        -I"$REAL_INC" "$HERE/c/check_cuda_h.c"; then
    ok "src/sys.rs 和真的 cuda.h 一致（$REAL_INC）"
else
    bad "src/sys.rs 和 $REAL_INC/cuda.h 不一致（$LOG/check_cuda_h.log）"
    grep -E 'error' "$LOG/check_cuda_h.log" | head -8 | sed 's/^/        /'
fi

# ---- [2] pack -----------------------------------------------------------------
echo "[2] 打包結果（只公開 ku* 符號）"
EXPECT="kuCtxCreate_v2 kuCtxDestroy_v2 kuCtxSynchronize kuDeviceGet kuDeviceGetAttribute
kuDeviceGetCount kuDeviceGetName kuFuncGetAttribute kuGetErrorString kuInit kuLaunchKernel
kuMemAlloc_v2 kuMemFree_v2 kuMemcpyDtoD_v2 kuMemcpyDtoH_v2 kuMemcpyHtoD_v2 kuMemsetD32_v2
kuModuleGetFunction kuModuleLoad kuModuleUnload kuOccupancyMaxActiveBlocksPerMultiprocessor
kuStreamCreate kuStreamDestroy_v2 kuStreamSynchronize"
got=$(nm -g --defined-only "$RS_A" | awk 'NF == 3 { print $3 }' | sort | tr '\n' ' ')
want=$(printf '%s\n' $EXPECT | sort | tr '\n' ' ')
if [ "$got" = "$want" ]; then
    ok "公開符號正好是 24 個 ku* 函式"
else
    bad "公開符號不符：$got"
fi

# ---- [3] fake and null drivers -------------------------------------------------
echo "[3] 假驅動與空驅動"
# The engine and the C shim compile against the mock cuda.h of the B1 tests
# (types only: the fake driver supplies the symbols at link time).
CUDA_INC=$B1/tests/mock_cuda
CUDA_LINK=
unset CUDA_MOCK
# This script builds the C shim itself and links the Rust layer by hand.
KUDA_CUDA_IMPL=c
if ! . "$PROJS/llm/scripts/host/targets.sh"; then
    bad "無法讀入 llm/scripts/host/targets.sh"
    summary
    exit 1
fi
FAKE=$OUT/fake
NULLD=$OUT/null
mkdir -p "$FAKE/obj" "$NULLD"
SIMF="-std=gnu99 -O2 -fPIC -fvisibility=hidden -w -DKUDA_SIM -DLLM_HOST $INC_KUDA_SIM"
fake_build() {
    # shellcheck disable=SC2086
    host_compile_objs "$FAKE/obj" "$SIMF" $SRC_KUDA_SIM || return 1
    $CC -std=gnu99 -O2 -fPIC -fvisibility=hidden -Wall -Wextra -Werror -DKUDA_SIM $INC_KUDA_SIM \
        -c "$HERE/fake/fake_cuda.c" -o "$FAKE/obj/fake_cuda.o" || return 1
    # shellcheck disable=SC2086
    $CC -shared -Wl,-soname,libcuda.so.1 -o "$FAKE/libcuda.so.1" $HOST_OBJS "$FAKE/obj/fake_cuda.o" -lm -lpthread || return 1
    ln -sf libcuda.so.1 "$FAKE/libcuda.so"
    $CC -O2 -fPIC -fvisibility=hidden -Wall -Wextra -Werror -shared -Wl,-soname,libcuda.so.1 \
        "$HERE/fake/null_cuda.c" -o "$NULLD/libcuda.so.1" -lm || return 1
    ln -sf libcuda.so.1 "$NULLD/libcuda.so"
}
if fake_build > "$LOG/fake.log" 2>&1; then
    extra=$(nm -D --defined-only "$FAKE/libcuda.so.1" | awk 'NF == 3 && $3 !~ /^cu/ { print $3 }' | tr '\n' ' ')
    if [ -z "$extra" ]; then
        ok "假驅動（模擬器的 ku* 符號隱藏，只公開 cu*）"
    else
        bad "假驅動公開了 cu* 以外的符號：$extra"
    fi
else
    bad "假驅動建置失敗（$LOG/fake.log）"
    tail -12 "$LOG/fake.log" | sed 's/^/        /'
    summary
    exit 1
fi

# ---- [4] unit tests of the layers ----------------------------------------------
echo "[4] 轉接層單元測試（tests/c/test_layer.c，假驅動）"
TB=$OUT/bin
mkdir -p "$TB"
KINC="-I$PROJS/kuda/include"
LNK_FAKE="-L$FAKE -lcuda"
build_tests() {
    $CC -std=gnu99 -O2 -Wall -Wextra $KINC -I"$B1" -I"$B1/tests/mock_cuda" \
        "$HERE/c/test_layer.c" "$B1/kuda_cuda.c" "$B1/cuda_bridge.c" $LNK_FAKE -lpthread -o "$TB/test_cshim" || return 1
    $CC -std=gnu99 -O2 -Wall -Wextra $KINC "$HERE/c/test_layer.c" "$RS_A" -ldl -lpthread -o "$TB/test_rs" || return 1
    if [ -f "$RS_F" ]; then
        $CC -std=gnu99 -O2 -Wall -Wextra $KINC "$HERE/c/test_layer.c" "$RS_F" -ldl -lpthread -o "$TB/test_rs_fault" || return 1
    fi
}
if [ ! -f "$CUBIN" ]; then
    skip "[4]–[6]：沒有 kuda/cubin/ops.cubin（測試核心）"
elif ! build_tests > "$LOG/tests_build.log" 2>&1; then
    bad "測試程式建置失敗（$LOG/tests_build.log）"
    tail -12 "$LOG/tests_build.log" | sed 's/^/        /'
else
    # tl <name> <env...> -- <binary> [tests...]: test_layer must pass
    tl() {
        _n=$1; shift
        _e=
        while [ $# -gt 0 ] && [ "$1" != -- ]; do _e="$_e $1"; shift; done
        shift
        # shellcheck disable=SC2086
        if env $_e KUDA_RS_LIBCUDA="$FAKE/libcuda.so.1" LD_LIBRARY_PATH="$FAKE" \
                "$@" > "$LOG/tl_$_n.log" 2>&1; then
            ok "$_n：$(tail -1 "$LOG/tl_$_n.log")"
            return 0
        fi
        bad "$_n（$LOG/tl_$_n.log）"
        grep '失敗' "$LOG/tl_$_n.log" | head -6 | sed 's/^/        /'
        return 1
    }
    SMALL_RING="KUDA_RS_STAGING_BYTES=8192 KUDA_RS_STAGING_MAX=1024"
    tl cshim -- "$TB/test_cshim" "$CUBIN"
    tl rs_direct -- "$TB/test_rs" "$CUBIN"
    tl rs_direct_staging KUDA_RS_STAGING=1 $SMALL_RING KUDA_RS_STATS="$LOG/st_direct_staging.txt" \
        -- "$TB/test_rs" "$CUBIN"
    tl rs_graph KUDA_RS_MODE=graph KUDA_RS_GRAPH_UPDATE_MAX=100 $SMALL_RING \
        KUDA_RS_STATS="$LOG/st_graph.txt" -- "$TB/test_rs" "$CUBIN"
    tl rs_graph_cubin_params KUDA_RS_MODE=graph FAKE_CUDA_NO_PARAMINFO=1 \
        KUDA_RS_STATS="$LOG/st_graph_cubin.txt" -- "$TB/test_rs" "$CUBIN"
    tl rs_graph_unknown_params KUDA_RS_MODE=graph KUDA_RS_PARAMS=none \
        KUDA_RS_STATS="$LOG/st_graph_none.txt" -- "$TB/test_rs" "$CUBIN"
    tl rs_graph_build_first KUDA_RS_MODE=graph KUDA_RS_GRAPH_MIN_SEEN=1 KUDA_RS_GRAPH_UPDATE_MAX=100 \
        KUDA_RS_STATS="$LOG/st_graph_first.txt" -- "$TB/test_rs" "$CUBIN"
    tl rs_graph_no_graph_api KUDA_RS_MODE=graph FAKE_CUDA_NO_GRAPHS=1 -- "$TB/test_rs" "$CUBIN"

    if env KUDA_RS_LIBCUDA="$OUT/no_such_libcuda.so.1" "$TB/test_rs" "$CUBIN" errors > "$LOG/no_libcuda.log" 2>&1; then
        bad "找不到 libcuda 時應該失敗（$LOG/no_libcuda.log）"
    elif grep -q '無法載入 NVIDIA 驅動程式庫' "$LOG/no_libcuda.log"; then
        ok "找不到 libcuda 時 kuInit 失敗並印出說明"
    else
        bad "找不到 libcuda 時沒有說明（$LOG/no_libcuda.log）"
    fi
    # stat <file> <record...>: the value of one statistics record
    stv() { _f=$1; shift; awk -v k="$*" '{ r = $1; for (i = 2; i < NF; i++) r = r " " $i; if (r == k) { print $NF; exit } }' "$_f" 2>/dev/null; }
    statc() { awk -v k="$2" '$1 == "call" && $2 == k { print $3; exit }' "$1" 2>/dev/null; }
    gt0() { [ -n "$1" ] && [ "$1" -gt 0 ] 2>/dev/null; }
    S=$LOG/st_graph.txt
    if gt0 "$(stv "$S" graph replays)" && gt0 "$(stv "$S" graph nodes_updated_kernel)" &&
       gt0 "$(stv "$S" graph nodes_updated_memcpy)" && gt0 "$(stv "$S" staging wraps)" &&
       gt0 "$(stv "$S" staging waits)" && gt0 "$(statc "$S" cuGraphLaunch)"; then
        ok "graph 模式真的重播、更新了核心與複製節點、暫存環繞回並等待過"
    else
        bad "graph 模式的統計不符預期（$S）"
    fi
    # The fake refuses graph operations that a real card would run on freed
    # or mistyped memory; the layer falls back to issuing directly, so the
    # results stay right and only these counters show the layer bug.
    if [ "$(stv "$S" graph graph_build_failures)" = 0 ] && [ "$(stv "$S" graph update_failures)" = 0 ] &&
       [ "$(stv "$S" graph graph_launch_failures)" = 0 ]; then
        ok "graph 模式沒有任何建圖、節點更新或 graph 發射被驅動拒絕"
    else
        bad "graph 模式有被驅動拒絕的建圖、節點更新或 graph 發射（$S）"
    fi
    # KUDA_RS_GRAPH_MIN_SEEN=1: every new structure is built at its first
    # sighting (with the default 2 the first sighting is issued directly)
    S=$LOG/st_graph_first.txt
    _gf=$(stv "$S" graph sequences_first_seen)
    _gi=$(stv "$S" graph graphs_instantiated)
    _gb=$(stv "$S" graph graph_build_failures)
    if gt0 "$_gi" && [ "$(stv "$S" graph sequences_seen_not_built)" = 0 ] &&
       [ "$((_gi + ${_gb:-0}))" = "$_gf" ] && gt0 "$(stv "$S" graph replays)"; then
        ok "KUDA_RS_GRAPH_MIN_SEEN=1：每個新結構第一次出現就建圖（第一次看到 $_gf 次：建成 $_gi 個 graph，${_gb:-0} 次被假驅動拒絕、改成直接發射）"
    else
        bad "KUDA_RS_GRAPH_MIN_SEEN=1 沒有在第一次出現時建圖（$S）"
    fi
    S=$LOG/st_graph_cubin.txt
    if [ "$(statc "$S" cuFuncGetParamInfo)" != "" ] && gt0 "$(stv "$S" graph launches_recorded)" &&
       [ "$(stv "$S" graph functions_unknown_params)" = 0 ]; then
        ok "驅動不提供引數資訊時改用 cubin 的 KPARAM_INFO（所有測試核心都記錄得到）"
    else
        bad "cubin 引數表的統計不符預期（$S）"
    fi
    S=$LOG/st_graph_none.txt
    if [ "$(stv "$S" graph launches_recorded)" = 0 ] && gt0 "$(stv "$S" graph launches_not_deferred)"; then
        ok "不知道引數大小時不猜，一律直接發射"
    else
        bad "未知引數大小的統計不符預期（$S）"
    fi
    if gt0 "$(stv "$LOG/st_direct_staging.txt" staging waits)"; then
        ok "direct＋暫存環：小上傳走非同步複製，環繞回時有等待"
    else
        bad "direct＋暫存環的統計不符預期（$LOG/st_direct_staging.txt）"
    fi

    # ---- [5] reverse checks ----------------------------------------------------
    echo "[5] 反向驗證（故意弄壞一條規則，對應的測試必須失敗）"
    if [ ! -f "$TB/test_rs_fault" ]; then
        bad "沒有反向驗證用的測試程式"
    else
        # rv <fault> <test> <env...>: fails with the fault, passes without
        rv() {
            _f=$1; _t=$2; shift 2
            # shellcheck disable=SC2086
            env "$@" KUDA_RS_LIBCUDA="$FAKE/libcuda.so.1" "$TB/test_rs_fault" "$CUBIN" "$_t" \
                > "$LOG/rv_${_f}_clean.log" 2>&1
            _c=$?
            # shellcheck disable=SC2086
            env "$@" KUDA_RS_FAULT="$_f" KUDA_RS_LIBCUDA="$FAKE/libcuda.so.1" "$TB/test_rs_fault" "$CUBIN" "$_t" \
                > "$LOG/rv_$_f.log" 2>&1
            _b=$?
            if [ "$_c" -eq 0 ] && [ "$_b" -ne 0 ]; then
                ok "$_f：測試 $_t 失敗了（結束碼 $_b），不設故障時通過"
            else
                bad "$_f：測試 $_t 不設故障 $_c、設故障 $_b（應該是 0 與非 0）"
            fi
        }
        rv order order KUDA_RS_MODE=graph
        rv ring_wait ring KUDA_RS_MODE=graph KUDA_RS_STAGING_BYTES=8192 KUDA_RS_STAGING_MAX=1024
        rv arg_size basic KUDA_RS_MODE=graph
        rv node_update replay KUDA_RS_MODE=graph KUDA_RS_GRAPH_UPDATE_MAX=100
        rv bind thread KUDA_RS_MODE=direct
        rv bind thread KUDA_RS_MODE=graph
        rv stop_at_error err_continue KUDA_RS_MODE=graph
        rv raw_719 fault_719 KUDA_RS_MODE=direct
        rv raw_719 fault_719 KUDA_RS_MODE=graph
        # keep_copy_graphs: graphs survive kuMemFree; the fake then refuses
        # the update or the launch, which only the statistics show
        _kf=$LOG/rv_keep_copy_graphs
        # refused <stats file>: graph updates and graph launches the driver refused
        refused() { echo $(( $(stv "$1" graph update_failures || true) + $(stv "$1" graph graph_launch_failures || true) )); }
        env KUDA_RS_MODE=graph KUDA_RS_STATS="${_kf}_clean.txt" KUDA_RS_LIBCUDA="$FAKE/libcuda.so.1" \
            "$TB/test_rs_fault" "$CUBIN" free_replay > "${_kf}_clean.log" 2>&1
        _c=$?
        env KUDA_RS_MODE=graph KUDA_RS_FAULT=keep_copy_graphs KUDA_RS_STATS="${_kf}_fault.txt" \
            KUDA_RS_LIBCUDA="$FAKE/libcuda.so.1" "$TB/test_rs_fault" "$CUBIN" free_replay > "${_kf}_fault.log" 2>&1
        _nc=$(refused "${_kf}_clean.txt" 2>/dev/null) || _nc=x
        _nf=$(refused "${_kf}_fault.txt" 2>/dev/null) || _nf=x
        if [ "$_c" -eq 0 ] && [ "$_nc" = 0 ] && [ "$_nf" != x ] && [ "$_nf" -gt 0 ]; then
            ok "keep_copy_graphs：釋放後還留著的 graph 被驅動拒絕 $_nf 次，不設故障時 0 次"
        else
            bad "keep_copy_graphs：不設故障結束碼 $_c、被拒 $_nc 次；設故障被拒 $_nf 次（應該是 0、0、大於 0）"
        fi
    fi
fi

# ---- [6] the real engine --------------------------------------------------------
echo "[6] 真的引擎（llm，-DLLM_REAL_CUDA）經過各個轉接層"
SHAPE_L=${SYN_LAYERS:-16}
SHAPE_KV=${SYN_KVHEADS:-8}
SHAPE_HD=${SYN_HEADDIM:-64}
SHAPE_E=${SYN_EMBD:-512}
SHAPE_FF=${SYN_FFN:-1024}
SHAPE_V=${SYN_VOCAB:-2048}
SHAPE_CTX=${SYN_CTXLEN:-64}
TOK_A=${SYN_TOKENS_A:-4}
TOK_B=${SYN_TOKENS_B:-12}
ENG=$OUT/engine
if [ ! -f "$CUBIN" ] || [ ! -f "$RS_A" ]; then
    skip "[6]：前面的項目沒有產生需要的檔案"
elif ! host_have_sys; then
    skip "[6]：找不到主倉庫的 system 目錄（$SYS；可用 EWOKOS_SYS 指定）"
else
    host_select cuda
    mkdir -p "$ENG"
    eng_build() {
        # shellcheck disable=SC2086
        host_compile_objs "$ENG/obj" "$HOST_FLAGS $HOST_INCS" \
            $SRC_CLI $SRC_SERVER $SRC_ENGINE $SRC_TOK $SRC_GGUF $SRC_SYSDEPS || return 1
        _eo=$HOST_OBJS
        # shellcheck disable=SC2086
        host_compile_objs "$ENG/shim" "$HOST_FLAGS $HOST_INCS" $SRC_KUDA_CUDA || return 1
        # shellcheck disable=SC2086
        $CC $_eo $HOST_OBJS $LNK_FAKE -lm -lpthread -o "$ENG/llm_cshim" || return 1
        # shellcheck disable=SC2086
        $CC $_eo "$RS_A" -ldl -lm -lpthread -o "$ENG/llm_rs" || return 1
        if [ -f "$RS_F" ]; then
            # shellcheck disable=SC2086
            $CC $_eo "$RS_F" -ldl -lm -lpthread -o "$ENG/llm_rs_fault" || return 1
        fi
        # the experimental engine (LLM_ENGINE=ext: llm_ext_unit.c in place of
        # llm.c, the launch hook in front of every kuLaunchKernel)
        if [ -n "$SRC_X_ENGINE" ]; then
            # shellcheck disable=SC2086
            host_compile_objs "$ENG/xobj" "$HOST_FLAGS $HOST_INCS $INC_X" $SRC_X_ENGINE || return 1
            _xo=$HOST_OBJS
            _se=$ENG/obj/$(host_obj_name "$SRC_ENGINE")
            _eox=
            for _o in $_eo; do
                [ "$_o" = "$_se" ] || _eox="$_eox $_o"
            done
            # shellcheck disable=SC2086
            $CC $_eox $_xo "$RS_A" -ldl -lm -lpthread -o "$ENG/llm_rs_ext" || return 1
        fi
        # the ku* symbols the engine references are all provided
        nm -u $_eo | awk '$2 ~ /^ku/ { print $2 }' | sort -u > "$ENG/ku_used.txt"
    }
    if ! eng_build > "$LOG/engine_build.log" 2>&1; then
        bad "引擎建置失敗（$LOG/engine_build.log）"
        tail -12 "$LOG/engine_build.log" | sed 's/^/        /'
    else
        miss=
        while read -r s; do
            case " $(echo $EXPECT) " in *" $s "*) ;; *) miss="$miss $s" ;; esac
        done < "$ENG/ku_used.txt"
        if [ -z "$miss" ]; then
            ok "引擎用到的 $(wc -l < "$ENG/ku_used.txt" | tr -d ' ') 個 ku* 符號都由 Rust 層提供"
        else
            bad "Rust 層缺少引擎用到的符號：$miss"
        fi
        # The self test reads back about 265000 times: hashing all device memory each time takes
        # over ten minutes a run, so it is sampled there.  The readback digest covers every copy.
        STATE_EVERY=256
        # er <name> <binary> <env...> -- <args...>: run the engine in its own dir
        er() {
            _n=$1; _b=$2; shift 2
            _e=
            while [ $# -gt 0 ] && [ "$1" != -- ]; do _e="$_e $1"; shift; done
            shift
            rm -rf "$ENG/run_$_n"
            mkdir -p "$ENG/run_$_n"
            # shellcheck disable=SC2086
            (cd "$ENG/run_$_n" && env KUDA_SIM_FILL_TWINS=1 KUDA_SIM_DROP_UNTWINNED=1 FAKE_CUDA_STATE_DIGEST="$STATE_EVERY" \
                FAKE_CUDA_REPORT="$ENG/run_$_n/fake.txt" LD_LIBRARY_PATH="$FAKE" \
                KUDA_RS_LIBCUDA="$FAKE/libcuda.so.1" $_e "$_b" "$@" > out.txt 2> err.txt)
            echo $? > "$ENG/run_$_n/rc"
        }
        digest() { grep -E '^(d2h_digest|state_digest|state_snapshots|d2h_count|d2h_bytes|kernels_run|sticky_error) ' "$1"; }
        # same <ref> <name> <what>: identical output, exit status and digests
        same() {
            if cmp -s "$ENG/run_$1/out.txt" "$ENG/run_$2/out.txt" &&
               cmp -s "$ENG/run_$1/rc" "$ENG/run_$2/rc" &&
               [ "$(digest "$ENG/run_$1/fake.txt")" = "$(digest "$ENG/run_$2/fake.txt")" ] &&
               [ -n "$(digest "$ENG/run_$2/fake.txt")" ]; then
                ok "$3：輸出、結束碼與雜湊和 C 轉接層相同"
            else
                bad "$3：和 C 轉接層不同（$ENG/run_$1 與 $ENG/run_$2）"
                diff "$ENG/run_$1/out.txt" "$ENG/run_$2/out.txt" | head -6 | sed 's/^/        /'
            fi
        }
        G="KUDA_RS_MODE=graph"
        SEL="--selftest $CUBIN"
        er st_c "$ENG/llm_cshim" -- $SEL
        echo "    自我測試（C 轉接層）：$(grep -c '\[PASS\]' "$ENG/run_st_c/out.txt") 個 PASS、$(grep -c '\[FAIL\]' "$ENG/run_st_c/out.txt") 個 FAIL、結束碼 $(cat "$ENG/run_st_c/rc")；$(digest "$ENG/run_st_c/fake.txt" | tr '\n' ' ')"
        STST=$(grep -h 'fake_cuda：' "$ENG/run_st_c/err.txt" 2>/dev/null | head -1)
        [ -z "$STST" ] || echo "    注意：C 轉接層的自我測試在假驅動上停了：$STST（以下比較的是到停下為止的行為）"
        er st_d "$ENG/llm_rs" -- $SEL
        same st_c st_d "selftest，Rust direct"
        if [ "$FULL" = 1 ]; then
            er st_ds "$ENG/llm_rs" KUDA_RS_STAGING=1 -- $SEL
            same st_c st_ds "selftest，Rust direct＋暫存環"
        fi
        er st_g "$ENG/llm_rs" $G KUDA_RS_STATS="$ENG/st_selftest_graph.txt" -- $SEL
        same st_c st_g "selftest，Rust graph"
        er st_gc "$ENG/llm_rs" $G FAKE_CUDA_NO_PARAMINFO=1 KUDA_RS_STATS="$ENG/st_selftest_graph_cubin.txt" -- $SEL
        same st_c st_gc "selftest，Rust graph（引數大小只來自 cubin）"
        if [ "$FULL" = 1 ]; then
            er st_gn "$ENG/llm_rs" $G KUDA_RS_PARAMS=none -- $SEL
            same st_c st_gn "selftest，Rust graph（不知道引數大小）"
            er st_gu "$ENG/llm_rs" $G KUDA_RS_GRAPH_UPDATE_MAX=100 KUDA_RS_GRAPH_MIN_SEEN=1 -- $SEL
            same st_c st_gu "selftest，Rust graph（第一次出現就建圖、一律更新節點）"
        else
            echo "    引擎自我測試跑了 direct、graph、graph（引數大小只來自 cubin）；另外三種設定要 KUDA_CUDA_FULL=1（[4] 每次都測全部設定）"
        fi

        # synthetic model with the layer and head layout of a real model; every readback is a snapshot
        STATE_EVERY=1
        MODEL=$ENG/synth.gguf
        if (cd "$ENG" && env LD_LIBRARY_PATH="$FAKE" SYN_L="$SHAPE_L" SYN_KV="$SHAPE_KV" SYN_HD="$SHAPE_HD" SYN_E="$SHAPE_E" \
                SYN_FF="$SHAPE_FF" SYN_V="$SHAPE_V" SYN_CTX="$SHAPE_CTX" \
                "$ENG/llm_cshim" --synth "$MODEL" > "$LOG/synth.log" 2>&1); then
            echo "    合成模型：$(head -1 "$LOG/synth.log")"
            echo "    形狀：引擎合成模型的第一個架構族（--synth），$SHAPE_L 層、$((4 * SHAPE_KV)) 個查詢頭、$SHAPE_KV 個 KV 頭、頭維度 $SHAPE_HD（常見 1B 級模型的層數與注意力配置）；"
            echo "          嵌入 $SHAPE_E、FFN $SHAPE_FF、詞彙 $SHAPE_V 縮小過（CPU 模擬才跑得完），核心的選擇可能隨維度不同"
            IDS="1,2,3,4,5"
            for L in c d g; do
                case $L in
                    c) BIN=$ENG/llm_cshim; EV= ;;
                    d) BIN=$ENG/llm_rs; EV= ;;
                    g) BIN=$ENG/llm_rs; EV=$G ;;
                esac
                for T in "$TOK_A" "$TOK_B"; do
                    # shellcheck disable=SC2086
                    er "gen_${L}_$T" "$BIN" $EV KUDA_RS_STATS="$ENG/st_gen_${L}_$T.txt" -- \
                        --gen-ids "$MODEL" "$IDS" "$T" --cubin "$CUBIN" --ctx "$SHAPE_CTX"
                    grep '^ids:' "$ENG/run_gen_${L}_$T/out.txt" > "$ENG/run_gen_${L}_$T/ids.txt"
                    # times and rates differ between runs; everything else must not
                    sed -e 's/[0-9.]* ms/<ms>/g' -e 's/[0-9.]* tok\/s/<tok\/s>/g' -e 's/[0-9.]* MiB\/s/<MiB\/s>/g' \
                        "$ENG/run_gen_${L}_$T/out.txt" \
                        > "$ENG/run_gen_${L}_$T/norm.txt"
                done
            done
            # the reference run stopped inside the fake driver (a kernel without a C twin, ...)
            STOP=$(grep -h 'fake_cuda：' "$ENG/run_gen_c_$TOK_A/err.txt" "$ENG/run_gen_c_$TOK_B/err.txt" 2>/dev/null | head -1)
            for T in "$TOK_A" "$TOK_B"; do
                for L in d g; do
                    [ $L = d ] && lname=direct || lname=graph
                    if cmp -s "$ENG/run_gen_c_$T/norm.txt" "$ENG/run_gen_${L}_$T/norm.txt" &&
                       cmp -s "$ENG/run_gen_c_$T/rc" "$ENG/run_gen_${L}_$T/rc" &&
                       [ -n "$(digest "$ENG/run_gen_${L}_$T/fake.txt")" ] &&
                       [ "$(digest "$ENG/run_gen_c_$T/fake.txt")" = "$(digest "$ENG/run_gen_${L}_$T/fake.txt")" ]; then
                        ok "合成模型 --gen-ids $T 個 token，Rust $lname：token、輸出、結束碼與雜湊和 C 轉接層相同"
                    else
                        bad "合成模型 --gen-ids $T 個 token，Rust $lname：和 C 轉接層不同（$ENG/run_gen_${L}_$T）"
                        diff "$ENG/run_gen_c_$T/norm.txt" "$ENG/run_gen_${L}_$T/norm.txt" | head -6 | sed 's/^/        /'
                    fi
                done
            done
            if [ -n "$STOP" ] || [ ! -s "$ENG/run_gen_c_$TOK_B/ids.txt" ] || [ ! -s "$ENG/run_gen_c_$TOK_A/ids.txt" ]; then
                skip "[6] 每個 token 的計數與引擎的反向驗證：C 轉接層的參考執行沒有產生 token（${STOP:-$(tail -n 1 "$ENG/run_gen_c_$TOK_B/out.txt")}）"
            else
            echo "    產生的 token（$TOK_B 個）：$(sed 's/^ids: *//' "$ENG/run_gen_c_$TOK_B/ids.txt")"
            # per generated token, from the difference of the two lengths
            D=$((TOK_B - TOK_A))
            per() { # per <run-a> <run-b> <awk selector>: (b - a) / D
                _a=$(awk "$3" "$ENG/run_$1/fake.txt"); _b=$(awk "$3" "$ENG/run_$2/fake.txt")
                awk -v a="${_a:-0}" -v b="${_b:-0}" -v d="$D" 'BEGIN { printf "%.1f", (b - a) / d }'
            }
            ALL='$1 == "calls_total" { print $2 }'
            KER='$1 == "kernels_run" { print $2 }'
            c_of() { echo "\$1 == \"call\" && \$2 == \"$1\" { print \$3 }"; }
            echo "    每產生一個 token（($TOK_B − $TOK_A) 個 token 的差除以 $D；假驅動的計數）："
            echo "      執行的核心數：$(per gen_c_$TOK_A gen_c_$TOK_B "$KER")"
            for L in c d g; do
                case $L in c) nm_="C 轉接層" ;; d) nm_="Rust direct" ;; g) nm_="Rust graph" ;; esac
                printf '      %s：驅動呼叫 %s（cuLaunchKernel %s、cuMemcpyDtoD %s、cuMemcpyDtoH %s、cuMemcpyHtoD %s、cuMemcpyHtoDAsync %s、cuGraphLaunch %s、cuGraphExecKernelNodeSetParams %s、cuGraphExecMemcpyNodeSetParams %s、cuGraphAdd*Node %s）\n' \
                    "$nm_" "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B "$ALL")" \
                    "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B "$(c_of cuLaunchKernel)")" \
                    "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B "$(c_of cuMemcpyDtoD)")" \
                    "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B "$(c_of cuMemcpyDtoH)")" \
                    "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B "$(c_of cuMemcpyHtoD)")" \
                    "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B "$(c_of cuMemcpyHtoDAsync)")" \
                    "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B "$(c_of cuGraphLaunch)")" \
                    "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B "$(c_of cuGraphExecKernelNodeSetParams)")" \
                    "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B "$(c_of cuGraphExecMemcpyNodeSetParams)")" \
                    "$(per gen_${L}_$TOK_A gen_${L}_$TOK_B '$1 == "call" && $2 ~ /^cuGraphAdd/ { s += $3 } END { print s + 0 }')"
            done
            S=$ENG/st_gen_g_$TOK_B.txt
            echo "      Rust graph 的統計（$TOK_B 個 token 的整次執行）：$(grep -E '^graph (graphs_instantiated|replays|replay_nodes|replays_rejected_too_many_updates|sequences_first_seen|sequences_too_short|nodes_updated_kernel|nodes_updated_memcpy|update_pct_hist) ' "$S" | sed 's/^graph //' | tr '\n' ';')"
            echo "      同步點：$(grep '^flush ' "$S" | sed 's/^flush //' | tr '\n' ';')"
            # the experimental engine in graph mode: with the census the hook
            # sees every launch (its slow path) and must not change what the
            # driver runs; LLM_X5090=1 adds the sm120 profile (no ops_x.cubin
            # here, so no substitution: the load line says why)
            if [ -x "$ENG/llm_rs_ext" ]; then
                er gen_gx "$ENG/llm_rs_ext" $G LLM_EXT_CENSUS=1 KUDA_RS_STATS="$ENG/st_gen_gx.txt" -- \
                    --gen-ids "$MODEL" "$IDS" "$TOK_B" --cubin "$CUBIN" --ctx "$SHAPE_CTX"
                grep '^ids:' "$ENG/run_gen_gx/out.txt" > "$ENG/run_gen_gx/ids.txt"
                if cmp -s "$ENG/run_gen_c_$TOK_B/ids.txt" "$ENG/run_gen_gx/ids.txt" &&
                   cmp -s "$ENG/run_gen_c_$TOK_B/rc" "$ENG/run_gen_gx/rc" &&
                   [ "$(digest "$ENG/run_gen_c_$TOK_B/fake.txt")" = "$(digest "$ENG/run_gen_gx/fake.txt")" ] &&
                   grep -q '^llm_ext：發射統計' "$ENG/run_gen_gx/out.txt" &&
                   gt0 "$(stv "$ENG/st_gen_gx.txt" graph replays)"; then
                    ok "實驗版引擎（掛鉤＋發射統計）經 Rust graph：token、雜湊和 C 轉接層的穩定版相同，graph 照樣重播（$(stv "$ENG/st_gen_gx.txt" graph replays) 次）"
                else
                    bad "實驗版引擎經 Rust graph：和 C 轉接層的穩定版不同，或沒有重播（$ENG/run_gen_gx）"
                fi
                er gen_gx5 "$ENG/llm_rs_ext" $G LLM_X5090=1 KUDA_RS_STATS="$ENG/st_gen_gx5.txt" -- \
                    --gen-ids "$MODEL" "$IDS" "$TOK_B" --cubin "$CUBIN" --ctx "$SHAPE_CTX"
                grep '^ids:' "$ENG/run_gen_gx5/out.txt" > "$ENG/run_gen_gx5/ids.txt"
                if cmp -s "$ENG/run_gen_c_$TOK_B/ids.txt" "$ENG/run_gen_gx5/ids.txt" &&
                   grep -q '^llm_ext：引擎 ext；LLM_X5090=1；設定檔 sm120' "$ENG/run_gen_gx5/out.txt" &&
                   gt0 "$(stv "$ENG/st_gen_gx5.txt" graph replays)"; then
                    ok "實驗版引擎加 LLM_X5090=1（設定檔 sm120）經 Rust graph：token 和穩定版相同，graph 照樣重播（$(stv "$ENG/st_gen_gx5.txt" graph replays) 次）"
                else
                    bad "實驗版引擎加 LLM_X5090=1 經 Rust graph：token 不同或沒有重播（$ENG/run_gen_gx5）"
                fi
            else
                skip "[6] 實驗版引擎經 Rust graph：沒有 llm/experimental/engine/llm_ext_unit.c"
            fi
            # reverse check on the engine: one skipped node update must show
            if [ -f "$ENG/llm_rs_fault" ]; then
                er gen_rv "$ENG/llm_rs_fault" $G KUDA_RS_FAULT=node_update -- \
                    --gen-ids "$MODEL" "$IDS" "$TOK_B" --cubin "$CUBIN" --ctx "$SHAPE_CTX"
                if [ "$(digest "$ENG/run_gen_c_$TOK_B/fake.txt")" != "$(digest "$ENG/run_gen_rv/fake.txt")" ]; then
                    ok "反向驗證（引擎）：graph 模式跳過一次節點更新，裝置記憶體的雜湊就不同"
                else
                    bad "反向驗證（引擎）：跳過一次節點更新卻看不出差別（$ENG/run_gen_rv）"
                fi
            fi
            fi
        else
            bad "無法產生合成模型（$LOG/synth.log）"
        fi
    fi
fi

# ---- [7] host overhead with a null driver ------------------------------------------
echo "[7] 空驅動上的主機開銷（每次發射；主機同時有其他工作，數字只供參考）"
if [ -f "$RS_A" ] && [ -f "$NULLD/libcuda.so.1" ]; then
    bench_build() {
        $CC -std=gnu99 -O2 -Wall -Wextra $KINC -I"$B1" -I"$B1/tests/mock_cuda" "$HERE/c/bench_launch.c" \
            "$B1/kuda_cuda.c" "$B1/cuda_bridge.c" -L"$NULLD" -lcuda -lpthread -o "$TB/bench_cshim" &&
        $CC -std=gnu99 -O2 -Wall -Wextra $KINC "$HERE/c/bench_launch.c" "$RS_A" -ldl -lpthread -o "$TB/bench_rs"
    }
    if bench_build > "$LOG/bench_build.log" 2>&1; then
        # bench <label> <binary> <variant> <env...>: min and max over BENCH_RUNS runs
        bench() {
            _lb=$1; _bb=$2; _v=$3; shift 3
            _all=
            _i=0
            while [ $_i -lt "$BENCH_RUNS" ]; do
                # shellcheck disable=SC2086
                _r=$(env "$@" LD_LIBRARY_PATH="$NULLD" KUDA_RS_LIBCUDA="$NULLD/libcuda.so.1" "$_bb" "$_v" 2>&1) ||
                    { bad "bench $_lb（$_r）"; return; }
                _all="$_all $(echo "$_r" | sed -n 's/.*min=\([0-9.]*\) max=\([0-9.]*\).*/\1 \2/p')"
                _i=$((_i + 1))
            done
            echo "$_all" | awk -v l="$_lb" -v n="$BENCH_RUNS" '{ lo = 1e30; hi = 0; for (i = 1; i <= NF; i++) { if ($i < lo) lo = $i; if ($i > hi) hi = $i } printf "    %s：%.1f–%.1f ns／次發射（%d 次執行，每次執行 11 次計時取最小與最大，每次計時 400 回合，每回合 256 次發射＋1 次讀回）\n", l, lo, hi, n }'
        }
        bench "C 轉接層" "$TB/bench_cshim" same
        bench "Rust direct" "$TB/bench_rs" same
        bench "Rust graph（引數不變，重播）" "$TB/bench_rs" same KUDA_RS_MODE=graph
        # vary alternates the argument z between two values every round.  With
        # UPDATE_MAX=100 every round updates all nodes and replays; with the
        # default 50 a rejected replay leaves the graph as it is, so the
        # rounds alternate between an unchanged replay and a direct issue.
        bench "Rust graph（每輪全部節點都變，UPDATE_MAX=100：每輪更新全部節點再重播）" "$TB/bench_rs" vary \
            KUDA_RS_MODE=graph KUDA_RS_GRAPH_UPDATE_MAX=100
        bench "Rust graph（引數兩種輪流，預設門檻 50：一半原樣重播、一半直接發射）" "$TB/bench_rs" vary \
            KUDA_RS_MODE=graph
        ok "空驅動上的開銷量測跑完"
    else
        bad "量測程式建置失敗（$LOG/bench_build.log）"
    fi
fi

summary
[ "$FAIL" -eq 0 ]
