#!/bin/sh
# build.sh - 建置實驗層的 llm_x（以及 CPU 模擬版的全部實驗測試程式）。
#
# 用法：sh llm/experimental/build.sh <sim|cuda> [--tests]
#   sim      CPU 模擬版：不需要顯卡；實驗核心模組一律用內建的 ops_x（C 對應版本）。
#   cuda     路線 B1 真顯卡版：ku* 轉接到 NVIDIA 官方 CUDA Driver API，連結官方的 libcuda；
#            ops_x.cubin 由 kuda/scripts/build_cubins_sm120.sh 產生。
#   --tests  （只限 sim）另外建置全部實驗測試程式：
#              test_xkernels（kuda/experimental/ops/tests）、test_ref、test_fold、
#              test_dev、test_ext、test_e2e，以及產生合成模型的小工具 mksyn。
#
# 產出：$OUT_DIR/llm_x（測試程式也在 $OUT_DIR）；中間檔在 $OUT_DIR/obj。
#   OUT_DIR 預設 projects/llm/build/x_sim、x_cuda，假驅動建置是 x_cuda_mock
#   （都在 git 不追蹤的 llm/build/ 底下）。
#
# 沒有 CUDA Toolkit 時（例如這個容器），cuda 版改用 B1 測試的假驅動，只檢查編譯與連結
# （包含「只能用轉接層提供的 21 個 ku* 函式」這條規則：用到別的函式會連結失敗）：
#   CUDA_MOCK=1 sh llm/experimental/build.sh cuda
#   MOCK_CUDA_ANY_KERNEL=1 llm/build/x_cuda_mock/llm_x selftest --module kuda/cubin/ops.cubin
# 假驅動的核心什麼都不做，所以結果沒有意義（selftest 會回報失敗），只確認程式能跑完、不會當掉。
#
# 可以用環境變數調整（細節見 llm/scripts/host/targets.sh 開頭）：
#   CC CFLAGS_EXTRA OUT_DIR HOST_OPT EWOKOS_SYS
#   cuda 專用：CUDA_HOME CUDA_INC CUDA_LINK（設成空字串＝不連結 libcuda）、CUDA_MOCK=1
#   LLMX_NO_WRAP=1  test_dev 不用 GNU ld 的 --wrap（不支援的連結器會自動改用這個方式）
#
# 實驗層的程式都不需要主倉庫的 system/ 目錄（不連結伺服器）。

X_DIR=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$X_DIR/../.." && pwd)
. "$PROJS/llm/scripts/host/targets.sh" || exit 2

usage() {
    echo "用法：sh $0 <sim|cuda> [--tests]" >&2
    exit 2
}

die() {
    echo "建置失敗：$*" >&2
    exit 1
}

FLAVOUR=
TESTS=0
for a in "$@"; do
    case $a in
        sim|cuda)
            [ -z "$FLAVOUR" ] || usage
            FLAVOUR=$a
            ;;
        --tests) TESTS=1 ;;
        -h|--help)
            sed -n '2,/^$/s/^# \{0,1\}//p' "$X_DIR/build.sh"
            exit 0
            ;;
        *)
            echo "不認得的參數：$a" >&2
            usage
            ;;
    esac
done
[ -n "$FLAVOUR" ] || usage
if [ "$FLAVOUR" = cuda ] && [ "$TESTS" = 1 ]; then
    echo "--tests 只適用於 sim（測試程式在 CPU 模擬上跑）" >&2
    exit 2
fi
host_select "$FLAVOUR" || exit 2

if [ -z "${OUT_DIR:-}" ]; then
    if [ "$FLAVOUR" = cuda ] && [ "${CUDA_MOCK:-}" = 1 ]; then
        OUT_DIR=$HOST_LLM/build/x_cuda_mock
    else
        OUT_DIR=$HOST_LLM/build/x_$FLAVOUR
    fi
fi

# ---- 事前檢查 ---------------------------------------------------------------
if [ "$FLAVOUR" = cuda ] && [ ! -f "$CUDA_INC/cuda.h" ]; then
    echo "找不到 $CUDA_INC/cuda.h。" >&2
    echo "請安裝 CUDA Toolkit，或用 CUDA_HOME／CUDA_INC 指定位置；" >&2
    echo "只想離線檢查編譯與連結時可以用假驅動：CUDA_MOCK=1 sh $0 cuda" >&2
    exit 1
fi
for f in $HOST_BACKEND $SRC_TOK $SRC_GGUF; do
    [ -f "$f" ] || die "缺少原始檔 $f"
done
[ -n "$SRC_X_ENGINE" ] || die "缺少 llm/experimental/engine/llm_ext_unit.c"
[ -n "$SRC_X_SPEED" ] || die "缺少 llm/experimental/speed/src/*.c"
[ -n "$SRC_X_CLI" ] || die "缺少 llm/experimental/bin/llm_x/llm_x.c"
if [ "$FLAVOUR" = sim ] && [ -z "$SRC_X_KERNELS_SIM" ]; then
    die "缺少 kuda/experimental/ops/x_*.cu 與 sim_xkernels.c"
fi

mkdir -p "$OUT_DIR" || die "無法建立 $OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd)
OBJ=$OUT_DIR/obj

XT=$HOST_LLM/experimental/tests
SPEED_SRC=$HOST_LLM/experimental/speed/src
FLAGS="$HOST_FLAGS $HOST_INCS $INC_X -I$SPEED_SRC"

# compile <srcs...>: compiles into $OBJ, appends to ALL_OBJS-style lists via HOST_OBJS
compile() {
    host_compile_objs "$OBJ" "$FLAGS" "$@" || die "編譯失敗（見上面的編譯器訊息）"
}

# objs <srcs...>: object paths of already compiled sources
objs() {
    _o=
    for _s in "$@"; do
        _o="${_o:+$_o }$OBJ/$(host_obj_name "$_s")"
    done
    printf '%s\n' "$_o"
}

# link <out> <objs/flags...>
link() {
    _out=$1
    shift
    # CFLAGS_EXTRA also goes to the link (e.g. -fsanitize=...), as in the
    # one-command builds of llm/scripts/host/build.sh
    # shellcheck disable=SC2086
    $CC $CFLAGS_EXTRA "$@" $HOST_LINK -o "$OUT_DIR/$_out" || die "連結 $_out 失敗"
    echo "  $OUT_DIR/$_out"
}

echo "== 建置實驗層（$FLAVOUR）：$OUT_DIR =="
# shellcheck disable=SC2086
compile $SRC_X_ENGINE $SRC_TOK $SRC_GGUF $HOST_BACKEND $SRC_X_SPEED $SRC_X_CLI
if [ "$FLAVOUR" = sim ]; then
    # shellcheck disable=SC2086
    compile $SRC_X_KERNELS_SIM
fi
X_KERN=
[ "$FLAVOUR" = sim ] && X_KERN=$SRC_X_KERNELS_SIM
# shellcheck disable=SC2086
O_ENGINE=$(objs $SRC_X_ENGINE)
# shellcheck disable=SC2086
O_LIBS=$(objs $SRC_TOK $SRC_GGUF)
# shellcheck disable=SC2086
O_BACKEND=$(objs $HOST_BACKEND $X_KERN)
# shellcheck disable=SC2086
O_SPEED=$(objs $SRC_X_SPEED)

echo "連結："
# shellcheck disable=SC2086
link llm_x $(objs $SRC_X_CLI) $O_SPEED $O_ENGINE $O_LIBS $O_BACKEND

if [ "$TESTS" = 1 ]; then
    T_XK=$HOST_KUDA/experimental/ops/tests/test_xkernels.c
    for f in "$T_XK" "$XT/test_ref.c" "$XT/test_fold.c" "$XT/test_dev.c" "$XT/test_ext.c" \
             "$XT/test_e2e.c" "$XT/mksyn.c" "$XT/cli_unit.c"; do
        [ -f "$f" ] || die "缺少測試原始檔 $f"
    done
    compile "$T_XK" "$XT/test_ref.c" "$XT/test_fold.c" "$XT/test_ext.c" "$XT/test_e2e.c" \
        "$XT/mksyn.c" "$XT/cli_unit.c"
    O_CLIU=$(objs "$XT/cli_unit.c")
    O_REF=$(objs "$SPEED_SRC/llmx_ref.c")
    O_FOLD=$(objs "$SPEED_SRC/llmx_fold.c")
    O_DEV=$(objs "$SPEED_SRC/llmx_dev.c")
    O_GGUF=$(objs "$HOST_LLM/libs/gguf/src/gguf.c")

    # shellcheck disable=SC2086
    link test_xkernels $(objs "$T_XK") $O_BACKEND
    # shellcheck disable=SC2086
    link test_ref $(objs "$XT/test_ref.c") $O_REF
    # shellcheck disable=SC2086
    link test_fold $(objs "$XT/test_fold.c") $O_FOLD $O_REF $O_GGUF
    # test_dev: device-memory accounting and fault injection need GNU ld --wrap
    WRAPS=kuMemAlloc_v2,--wrap=kuMemFree_v2,--wrap=kuMemsetD32_v2,--wrap=kuMemcpyHtoD_v2
    WRAPS=$WRAPS,--wrap=kuMemcpyDtoH_v2,--wrap=kuLaunchKernel,--wrap=kuStreamSynchronize
    WRAPPED=0
    if [ "${LLMX_NO_WRAP:-}" != 1 ]; then
        # shellcheck disable=SC2086
        if $CC -DLLMX_TEST_WRAP $FLAGS -c "$XT/test_dev.c" -o "$OBJ/test_dev_wrap.o" &&
            $CC $CFLAGS_EXTRA "$OBJ/test_dev_wrap.o" $O_DEV $O_REF $O_BACKEND -Wl,--wrap=$WRAPS $HOST_LINK \
                -o "$OUT_DIR/test_dev" 2>"$OBJ/test_dev_wrap.err"; then
            WRAPPED=1
            echo "  $OUT_DIR/test_dev（含 --wrap 記憶體帳與故障注入）"
        else
            echo "  注意：連結器不支援 --wrap，test_dev 改用不含記憶體帳的版本"
        fi
    fi
    if [ "$WRAPPED" = 0 ]; then
        # shellcheck disable=SC2086
        $CC $FLAGS -c "$XT/test_dev.c" -o "$OBJ/test_dev_plain.o" || die "編譯 test_dev.c 失敗"
        # shellcheck disable=SC2086
        link test_dev "$OBJ/test_dev_plain.o" $O_DEV $O_REF $O_BACKEND
    fi
    # shellcheck disable=SC2086
    link test_ext $(objs "$XT/test_ext.c") $O_CLIU $O_ENGINE $O_LIBS $O_BACKEND
    # shellcheck disable=SC2086
    link test_e2e $(objs "$XT/test_e2e.c") $O_CLIU $O_SPEED $O_ENGINE $O_LIBS $O_BACKEND
    # shellcheck disable=SC2086
    link mksyn $(objs "$XT/mksyn.c") $O_CLIU $O_ENGINE $O_LIBS $O_BACKEND
fi

echo
echo "完成。"
if [ "$FLAVOUR" = sim ]; then
    echo "下一步：$OUT_DIR/llm_x selftest"
    echo "        sh $HOST_LLM/experimental/tests/run.sh    （建置並執行全部實驗測試）"
elif [ "${CUDA_MOCK:-}" = 1 ]; then
    echo "這是假驅動版，只用來檢查連結；結果沒有意義："
    echo "  MOCK_CUDA_ANY_KERNEL=1 $OUT_DIR/llm_x selftest --module $HOST_KUDA/cubin/ops.cubin"
else
    echo "下一步（真顯卡，實驗核心模組用 build_cubins_sm120.sh 產生的那一份）："
    echo "  $OUT_DIR/llm_x selftest --module $HOST_LLM/build/cubin_sm_120/ops_x.cubin"
fi
exit 0
