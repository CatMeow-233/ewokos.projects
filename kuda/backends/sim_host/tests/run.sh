#!/bin/sh
# run.sh - 主機模擬接合層 kuda/backends/sim_host/sim_image_host.c 的測試
# （嚴格模式、補齊模式 KUDA_SIM_FILL_TWINS=1、拿掉沒有 C 對應版本的核心
# KUDA_SIM_DROP_UNTWINNED=1、核心表已滿、壞核心檔、卸載再載入）。
#
# 用法：sh kuda/backends/sim_host/tests/run.sh
#   從這支腳本自己的位置找到 projects 目錄，不需要主倉庫的 system/ 目錄。
#   CC            編譯器（預設 cc）
#   CFLAGS_EXTRA  額外的編譯旗標，也用在連結（例如 -fsanitize=address,undefined）
#   HOST_OPT      最佳化旗標（預設 -O2，見 llm/scripts/host/targets.sh）
#   SIMIMG_OUT    工作目錄：建置結果與暫存檔都放這裡；腳本只在裡面寫檔，從不刪除它。
#                 沒有設定時用 mktemp 建一個，全部通過就刪掉，有失敗就留著並印出位置。
#
# 建置一律經過 llm/scripts/host/targets.sh（SRC_KUDA_SIM 與旗標），並固定用
# HOST_SIM_IMAGE=glue：要測的就是這個接合層。兩個測試程式：
#   real       連結真的 C 對應版本表（ops/sim_kernels.c）：kuda/cubin/ops.cubin 與
#              kuda/cubin/vectorAdd.sm_87.cubin（只有一個核心，表裡空位多，
#              補上的核心真的會被啟動）
#   synthetic  只連結核心與接合層，對應版本表由測試自己提供（填充排列、無效描述、
#              重複、比空位多的核心），用同樣兩份核心檔
# 兩個測試程式另外也載入 kuda/cubin 裡的容器檔 ops.fatbin、ops.kfatbin（存在才測）：
# 核心（module.c）會先依裝置的計算能力拆出 sm_87 那一份，接合層的裝置模型回報 sm_87。
#
# 最後一行固定是「sim_image: N passed, M failed」，M 為 0 時結束碼 0，否則 1。
# 缺少前置條件（核心檔、編譯器）時印出「略過」的原因並以結束碼 4 結束。

HERE=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$HERE/../../../.." && pwd)
CC=${CC:-cc}
IMG=$PROJS/kuda/cubin/ops.cubin
ROOM_IMG=$PROJS/kuda/cubin/vectorAdd.sm_87.cubin

skip() {
    echo "sim_image：略過：$1"
    exit 4
}

[ -f "$IMG" ] || skip "沒有預先建好的核心檔 kuda/cubin/ops.cubin"
[ -f "$ROOM_IMG" ] || skip "沒有預先建好的核心檔 kuda/cubin/vectorAdd.sm_87.cubin"
command -v "${CC%% *}" >/dev/null 2>&1 || skip "找不到編譯器 $CC"

# Containers the core unwraps before the glue (only those that exist).
CONTAINERS=
for f in "$PROJS/kuda/cubin/ops.fatbin" "$PROJS/kuda/cubin/ops.kfatbin"; do
    [ -f "$f" ] && CONTAINERS="$CONTAINERS $f"
done

OWN_WORK=0
if [ -n "${SIMIMG_OUT:-}" ]; then
    W=$SIMIMG_OUT
    mkdir -p "$W" || { echo "sim_image：無法建立工作目錄 $W"; echo "sim_image: 0 passed, 1 failed"; exit 1; }
else
    W=$(mktemp -d 2>/dev/null || mktemp -d -t sim_image) ||
        { echo "sim_image：mktemp 失敗"; echo "sim_image: 0 passed, 1 failed"; exit 1; }
    OWN_WORK=1
fi
W=$(cd "$W" && pwd)

HOST_SIM_IMAGE=glue
. "$PROJS/llm/scripts/host/targets.sh" || {
    echo "sim_image：無法載入 llm/scripts/host/targets.sh"
    echo "sim_image: 0 passed, 1 failed"
    exit 1
}

PASS=0
FAIL=0

# The summary is always the last line (check_host.sh reads it).
finish() {
    if [ "$FAIL" -eq 0 ]; then
        [ "$OWN_WORK" = 1 ] && rm -rf "$W"
        echo "sim_image: $PASS passed, $FAIL failed"
        exit 0
    fi
    echo "（工作目錄保留在 $W）"
    echo "sim_image: $PASS passed, $FAIL failed"
    exit 1
}

FLAGS="$HOST_CFLAGS $DEFS_SIM $INC_KUDA_SIM $CFLAGS_EXTRA"
echo "== 建置（$CC，HOST_SIM_IMAGE_KIND=$HOST_SIM_IMAGE_KIND）→ $W"
# shellcheck disable=SC2086
if ! host_compile_objs "$W/obj" "$FLAGS" $SRC_KUDA_SIM > "$W/build.log" 2>&1; then
    echo "失敗  建置 SRC_KUDA_SIM（記錄：$W/build.log）"
    grep -i "error" "$W/build.log" | head -8 | sed 's/^/    /'
    FAIL=$((FAIL + 1))
    finish
fi
ALL_OBJS=$HOST_OBJS
# The synthetic build provides its own kuda_sim_module_ops: the same list
# without the ops twins (sim_kernels.c defines that symbol).
CORE_OBJS=
for f in $SRC_KUDA_SIM; do
    case $f in
        "$HOST_KUDA"/libs/kuda/ops/*) ;;
        *) CORE_OBJS="$CORE_OBJS $W/obj/$(host_obj_name "$f")" ;;
    esac
done

build_test() {   # <name> <extra flags> <objs>
    # shellcheck disable=SC2086
    $CC $FLAGS $2 -c "$HERE/test_sim_image.c" -o "$W/test_$1.o" >> "$W/build.log" 2>&1 &&
        $CC $CFLAGS_EXTRA "$W/test_$1.o" $3 $HOST_LDLIBS -o "$W/test_$1" >> "$W/build.log" 2>&1
}

run_test() {   # <name>
    # shellcheck disable=SC2086
    "$W/test_$1" "$W" "$IMG" "$ROOM_IMG" $CONTAINERS > "$W/test_$1.log" 2>&1
    _rc=$?
    cat "$W/test_$1.log"
    _sum=$(grep "^test_sim_image($1): [0-9]* passed, [0-9]* failed\$" "$W/test_$1.log" | tail -1)
    if [ -z "$_sum" ]; then
        echo "失敗  test_$1 沒有摘要行（結束碼 $_rc）"
        FAIL=$((FAIL + 1))
        return
    fi
    _p=$(echo "$_sum" | sed 's/.*: \([0-9]*\) passed.*/\1/')
    _f=$(echo "$_sum" | sed 's/.*passed, \([0-9]*\) failed$/\1/')
    PASS=$((PASS + _p))
    FAIL=$((FAIL + _f))
    if [ "$_f" -eq 0 ] && [ "$_rc" -ne 0 ]; then
        echo "失敗  test_$1 的結束碼是 $_rc"
        FAIL=$((FAIL + 1))
    fi
}

for t in real synthetic; do
    if [ "$t" = real ]; then
        build_test real "" "$ALL_OBJS"
    else
        build_test synthetic -DSIMIMG_SYNTHETIC "$CORE_OBJS"
    fi
    if [ $? -ne 0 ]; then
        echo "失敗  建置 test_$t（記錄：$W/build.log）"
        grep -i "error\|undefined" "$W/build.log" | head -8 | sed 's/^/    /'
        FAIL=$((FAIL + 1))
        continue
    fi
    echo "== test_$t"
    run_test "$t"
done
finish
