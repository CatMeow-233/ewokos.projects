#!/bin/sh
# build.sh - 建置實驗層的 llm_x（以及 CPU 模擬版的全部實驗測試程式）。
#
# 用法：sh llm/experimental/build.sh <sim|cuda> [--tests]
#   sim      CPU 模擬版：不需要顯卡；實驗核心模組一律用內建的 ops_x（C 對應版本）。
#   cuda     路線 B1 真顯卡版：ku* 轉接到 NVIDIA 官方 CUDA Driver API，連結官方的 libcuda；
#            ops_x.cubin 由 kuda/scripts/build_cubins_sm120.sh 產生。
#   --tests  （只限 sim）另外建置全部實驗測試程式：
#              test_xkernels（kuda/experimental/ops/tests）、test_ref、test_fold、
#              test_dev、test_ext、test_e2e，以及產生合成模型的小工具 mksyn；
#              再加上每個模組的測試程式（見下面「實驗模組」）。
#
# 實驗模組（照慣例找到，不必改任何清單；見 llm/scripts/host/targets.sh 的 SRC_X_MODS）：
#   llm/experimental/<模組>/src/*.c       sim 與 cuda 兩種建置都用跟 speed 一樣的旗標編譯；
#                                         編不過＝建置失敗（結束碼 1）
#   llm/experimental/<模組>/include/      自動加進 include 路徑
#   llm/experimental/<模組>/tests/test_*.c --tests 時每個檔建成一個同名的測試程式
#                                         （speed/tests 也算），連結全部模組、speed、
#                                         實驗引擎、tok、gguf、實驗核心模組（sim）與 sim 後端；
#                                         不需要主倉庫的 system/ 目錄。
#   llm/experimental/<模組>/bin/*.c        每個檔是一個命令列工具，名稱＝檔名去掉 .c（speed/bin 也算）。
#                                         sim：建成 $OUT_DIR/<工具>，連結的東西跟模組測試程式相同
#                                         （不必加 --tests）；cuda：只編譯、不連結。
#                                         編譯或連結失敗印出「工具 <名稱>：建置失敗」，其他項目照常
#                                         建置，最後結束碼 1。
#   只有 bin/（沒有 src、tests）的目錄也算一個模組。
#   <模組> 不能叫 engine、bin、include、tests；測試程式不能跟上面的測試同名。工具不能跟另一個
#   工具、llm_x、mksyn、任何測試程式同名，也不能叫 obj 或 targets.status（建置目錄裡已有的
#   名稱）：同名是建置錯誤，訊息會列出兩邊的檔案，這個工具不會建置（sim 與 cuda 都一樣）。
#
# 產出：$OUT_DIR/llm_x（模組的工具與測試程式也在 $OUT_DIR）；中間檔在 $OUT_DIR/obj。
#   OUT_DIR 預設 projects/llm/build/x_sim、x_cuda，假驅動建置是 x_cuda_mock
#   （都在 git 不追蹤的 llm/build/ 底下）。
#
# 沒有 CUDA Toolkit 時（例如這個容器），cuda 版改用 B1 測試的假驅動，只檢查編譯與連結
# （包含「只能用轉接層提供的 24 個 ku* 函式」這條規則：用到別的函式會連結失敗）：
#   CUDA_MOCK=1 sh llm/experimental/build.sh cuda
#   MOCK_CUDA_ANY_KERNEL=1 llm/build/x_cuda_mock/llm_x selftest --module kuda/cubin/ops.cubin
# 假驅動的核心什麼都不做，所以結果沒有意義（selftest 會回報失敗），只確認程式能跑完、不會當掉。
#
# 可以用環境變數調整（細節見 llm/scripts/host/targets.sh 開頭）：
#   CC CFLAGS_EXTRA OUT_DIR HOST_OPT EWOKOS_SYS
#   cuda 專用：CUDA_HOME CUDA_INC CUDA_LINK（設成空字串＝不連結 libcuda）、CUDA_MOCK=1
#   LLMX_NO_WRAP=1  test_dev 不用 GNU ld 的 --wrap。不設時先用一個小程式試連結
#                   -Wl,--wrap：連結器不支援才自動改用不含記憶體帳的版本；支援時
#                   --wrap 版本編譯或連結失敗就是 test_dev 建置失敗（不會改用別的版本）。
#
# 主倉庫 system/ 目錄：llm_x 與不用合成模型的測試程式都不需要。test_ext、test_e2e、mksyn
# 用到穩定版 CLI（llm/bin/llm/llm.c）裡的合成模型產生器；fork 目前的 CLI 不需要 system/，
# 上游較新的 CLI 會引用 system/ 的標頭（<ewoksys/vfsc.h>）。這時沒有 system/ 的話，這三個
# 會列為「略過」（不算失敗），其他的照常建置。
# --tests 的每個測試程式各自建置：一個失敗不影響其他的；結果寫在 $OUT_DIR/targets.status
# （每行「名稱|ok|」、「名稱|fail|原因」或「名稱|skip|原因」），有失敗時結束碼 1。
# sim 建置（不論有沒有 --tests）每次都重寫 targets.status，工具的結果也記在裡面，
# 名稱寫成「tool:<工具>」（tests/run.sh 把失敗的工具列成一列「tool:<工具>」失敗）。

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

# ---- experimental modules (llm/experimental/<mod>/src, found by convention) ----
# Compiled for every flavour with the flags of the speed library, one module
# at a time: a module that does not compile is reported, the others are
# still compiled, and the build ends with exit 1.  O_MODS collects the
# objects of the modules that compiled (linked into the module tests).
MSTATUS=0
O_MODS=
MOD_BAD=
for m in $X_MOD_NAMES; do
    _ms=
    for _s in $SRC_X_MODS; do
        case $_s in "$HOST_LLM/experimental/$m/src/"*) _ms="${_ms:+$_ms }$_s" ;; esac
    done
    [ -n "$_ms" ] || continue
    # shellcheck disable=SC2086
    if host_compile_objs "$OBJ" "$FLAGS" $_ms > "$OBJ/mod_$m.cc.log" 2>&1; then
        echo "  模組 $m：$(echo $_ms | wc -w | tr -d ' ') 個原始檔編譯完成"
        # shellcheck disable=SC2086
        O_MODS="${O_MODS:+$O_MODS }$(objs $_ms)"
    else
        MSTATUS=1
        MOD_BAD="$MOD_BAD $m"
        echo "  失敗  模組 $m：編譯失敗（$FLAVOUR；記錄：$OBJ/mod_$m.cc.log）"
        sed 's/^/      /' "$OBJ/mod_$m.cc.log" | tail -20
    fi
done

# ---- module tools (llm/experimental/<mod>/bin/*.c, found by convention) ----
# One program per source, named after the file.  sim: linked like a module
# test (all module objects that compiled, speed, the experimental engine
# unit, tok, gguf, the sim backend with the experimental sim kernels);
# cuda: compiled only.  Each tool is built on its own; a failure is printed
# as "工具 <name>：建置失敗" and ends the build with exit 1.  For sim builds
# the result of every tool goes to $OUT_DIR/targets.status as
# "tool:<name>|ok|" or "tool:<name>|fail|<reason>" (read by tests/run.sh);
# the file is rewritten by every sim build, --tests or not.
STATUS=$OUT_DIR/targets.status
[ "$FLAVOUR" != sim ] || : > "$STATUS"
LSTATUS=0
TOOL_BAD=
# lst <name> <ok|fail> [reason]: records one tool result
lst() {
    [ "$FLAVOUR" != sim ] || printf 'tool:%s|%s|%s\n' "$1" "$2" "${3:-}" >> "$STATUS"
    if [ "$2" = fail ]; then
        LSTATUS=1
        case " $TOOL_BAD " in *" $1 "*) ;; *) TOOL_BAD="$TOOL_BAD $1" ;; esac
        echo "  工具 $1：建置失敗（$3）"
    fi
}
# rel <path>: path relative to the projects dir (for messages)
rel() {
    printf '%s\n' "${1#"$HOST_PROJS"/}"
}
# tool_clash <src> <name>: prints what else owns <name> in $OUT_DIR, if anything
tool_clash() {
    case $2 in
        llm_x) echo "實驗命令列工具 $(rel "$SRC_X_CLI")"; return ;;
        mksyn) echo "產生合成模型的小工具 llm/experimental/tests/mksyn.c"; return ;;
        test_xkernels) echo "測試程式 kuda/experimental/ops/tests/test_xkernels.c"; return ;;
        test_ref|test_fold|test_dev|test_ext|test_e2e)
            echo "測試程式 llm/experimental/tests/$2.c"; return ;;
        obj) echo "建置目錄裡的中間檔目錄 $OUT_DIR/obj"; return ;;
        targets.status) echo "建置結果檔 $OUT_DIR/targets.status"; return ;;
    esac
    for _cs in $X_MOD_TESTS; do
        _cn=${_cs##*/}
        if [ "${_cn%.c}" = "$2" ]; then
            echo "測試程式 $(rel "$_cs")"
            return
        fi
    done
    for _cs in $SRC_X_MOD_TOOLS; do
        [ "$_cs" != "$1" ] || continue
        _cn=${_cs##*/}
        if [ "${_cn%.c}" = "$2" ]; then
            echo "工具 $(rel "$_cs")"
            return
        fi
    done
}
NTOOL=0
for _ls in $SRC_X_MOD_TOOLS; do
    NTOOL=$((NTOOL + 1))
    _ln=${_ls##*/}
    _ln=${_ln%.c}
    _lm=${_ls#"$HOST_LLM/experimental/"}
    _lm=${_lm%%/*}
    _lc=$(tool_clash "$_ls" "$_ln")
    if [ -n "$_lc" ]; then
        lst "$_ln" fail "名稱重複：工具 $(rel "$_ls") 跟$_lc 同名（每個工具要有不同的檔名）"
        continue
    fi
    case " $MOD_BAD " in
        *" $_lm "*) lst "$_ln" fail "模組 $_lm 編譯失敗，記錄：$OBJ/mod_$_lm.cc.log"; continue ;;
    esac
    _ll=$OBJ/tool_$_ln.cc.log
    if ! host_compile_objs "$OBJ" "$FLAGS" "$_ls" > "$_ll" 2>&1; then
        sed 's/^/      /' "$_ll" | tail -20
        lst "$_ln" fail "編譯 $(rel "$_ls") 失敗，記錄：$_ll"
        continue
    fi
    if [ "$FLAVOUR" != sim ]; then
        echo "  工具 $_ln：編譯完成（$FLAVOUR 只編譯、不連結）"
        continue
    fi
    _ll=$OBJ/tool_$_ln.link.log
    # shellcheck disable=SC2086
    if $CC $CFLAGS_EXTRA "$(objs "$_ls")" $O_MODS $O_SPEED $O_ENGINE $O_LIBS $O_BACKEND $HOST_LINK \
            -o "$OUT_DIR/$_ln" > "$_ll" 2>&1; then
        echo "  $OUT_DIR/$_ln"
        lst "$_ln" ok
    else
        sed 's/^/      /' "$_ll" | tail -20
        rm -f "$OUT_DIR/$_ln"
        lst "$_ln" fail "連結失敗，記錄：$_ll"
    fi
done
if [ "$NTOOL" -gt 0 ]; then
    echo "工具：$NTOOL 個，失敗 $(echo $TOOL_BAD | wc -w | tr -d ' ') 個"
fi

TSTATUS=0
if [ "$TESTS" = 1 ]; then
    # Every test binary is built on its own: one that cannot be built is
    # recorded and the others still are.  $OUT_DIR/targets.status (started
    # above, after the tools) gets one line per target, "<name>|ok|",
    # "<name>|fail|<reason>" or "<name>|skip|<reason>" (read by tests/run.sh).
    st() {
        printf '%s|%s|%s\n' "$1" "$2" "${3:-}" >> "$STATUS"
        case $2 in
            fail) TSTATUS=1; echo "  失敗  $1：$3" ;;
            skip) echo "  略過  $1：$3" ;;
        esac
    }
    # tcompile <log> <srcs...>: compile without stopping the script
    tcompile() {
        _tl=$1
        shift
        host_compile_objs "$OBJ" "$FLAGS" "$@" > "$_tl" 2>&1
        _trc=$?
        [ "$_trc" -eq 0 ] || sed 's/^/      /' "$_tl" | tail -20
        return "$_trc"
    }
    # tlink <name> <objs/flags...>
    tlink() {
        _tn=$1
        shift
        # shellcheck disable=SC2086
        if $CC $CFLAGS_EXTRA "$@" $HOST_LINK -o "$OUT_DIR/$_tn" > "$OBJ/$_tn.link.log" 2>&1; then
            echo "  $OUT_DIR/$_tn"
            st "$_tn" ok
        else
            sed 's/^/      /' "$OBJ/$_tn.link.log" | tail -20
            st "$_tn" fail "連結失敗"
        fi
    }
    # tbuild <name> <main src> <other objs...>
    tbuild() {
        _bn=$1
        _bs=$2
        shift 2
        if [ ! -f "$_bs" ]; then
            st "$_bn" fail "缺少原始檔 $_bs"
        elif tcompile "$OBJ/$_bn.cc.log" "$_bs"; then
            tlink "$_bn" "$(objs "$_bs")" "$@"
        else
            st "$_bn" fail "編譯 $(basename "$_bs") 失敗"
        fi
    }

    T_XK=$HOST_KUDA/experimental/ops/tests/test_xkernels.c
    O_REF=$(objs "$SPEED_SRC/llmx_ref.c")
    O_FOLD=$(objs "$SPEED_SRC/llmx_fold.c")
    O_DEV=$(objs "$SPEED_SRC/llmx_dev.c")
    O_GGUF=$(objs "$HOST_LLM/libs/gguf/src/gguf.c")

    # ---- tests that do not use the stable CLI ----
    # shellcheck disable=SC2086
    tbuild test_xkernels "$T_XK" $O_BACKEND
    # shellcheck disable=SC2086
    tbuild test_ref "$XT/test_ref.c" $O_REF
    # shellcheck disable=SC2086
    tbuild test_fold "$XT/test_fold.c" $O_FOLD $O_REF $O_GGUF
    # test_dev: device-memory accounting and fault injection need GNU ld --wrap
    WRAPS=kuMemAlloc_v2,--wrap=kuMemFree_v2,--wrap=kuMemsetD32_v2,--wrap=kuMemcpyHtoD_v2
    WRAPS=$WRAPS,--wrap=kuMemcpyDtoH_v2,--wrap=kuLaunchKernel,--wrap=kuStreamSynchronize
    WRAPS=$WRAPS,--wrap=kuModuleGetFunction
    WRAPPED=0
    if [ ! -f "$XT/test_dev.c" ]; then
        st test_dev fail "缺少原始檔 $XT/test_dev.c"
        WRAPPED=2
    elif [ "${LLMX_NO_WRAP:-}" != 1 ]; then
        # Whether the linker supports --wrap is decided by a tiny probe link
        # (the call to llmx_wrap_probe resolves only through --wrap), never
        # by the real build: a compile or link error of the wrap variant is a
        # test_dev failure, not a reason to drop its checks.
        printf '%s\n' 'int llmx_wrap_probe(void); int __wrap_llmx_wrap_probe(void) { return 0; }' \
            'int main(void) { return llmx_wrap_probe(); }' > "$OBJ/wrap_probe.c"
        # shellcheck disable=SC2086
        if ! $CC $CFLAGS_EXTRA "$OBJ/wrap_probe.c" -Wl,--wrap=llmx_wrap_probe \
                -o "$OBJ/wrap_probe" > "$OBJ/wrap_probe.log" 2>&1; then
            echo "  注意：連結器不支援 --wrap（試連結失敗，記錄：$OBJ/wrap_probe.log），test_dev 改用不含記憶體帳的版本"
        else
            WRAPPED=2
            WLOG=$OBJ/test_dev_wrap.log
            # shellcheck disable=SC2086
            if ! $CC -DLLMX_TEST_WRAP $FLAGS -c "$XT/test_dev.c" -o "$OBJ/test_dev_wrap.o" > "$WLOG" 2>&1; then
                sed 's/^/      /' "$WLOG" | tail -20
                st test_dev fail "編譯 test_dev.c（-DLLMX_TEST_WRAP）失敗，記錄：$WLOG"
            elif $CC $CFLAGS_EXTRA "$OBJ/test_dev_wrap.o" $O_DEV $O_REF $O_BACKEND -Wl,--wrap=$WRAPS $HOST_LINK \
                    -o "$OUT_DIR/test_dev" > "$WLOG" 2>&1; then
                echo "  $OUT_DIR/test_dev（含 --wrap 記憶體帳與故障注入）"
                st test_dev ok
            else
                sed 's/^/      /' "$WLOG" | tail -20
                st test_dev fail "連結 test_dev（-Wl,--wrap）失敗，記錄：$WLOG"
            fi
        fi
    fi
    if [ "$WRAPPED" = 0 ]; then
        # shellcheck disable=SC2086
        if $CC $FLAGS -c "$XT/test_dev.c" -o "$OBJ/test_dev_plain.o"; then
            # shellcheck disable=SC2086
            tlink test_dev "$OBJ/test_dev_plain.o" $O_DEV $O_REF $O_BACKEND
        else
            st test_dev fail "編譯 test_dev.c 失敗"
        fi
    fi

    # ---- tests that use the synthetic models of the stable CLI ----
    # cli_unit.c includes bin/llm/llm.c (upstream-owned).  Upstream's newer
    # CLI includes system-dir headers (<ewoksys/vfsc.h>) and calls the
    # ewoksys vfs functions that SRC_HOST_SHIM stands in for on a host.  When
    # the system dir is missing and the CLI cannot compile without it, these
    # targets are skipped (not failed); everything else is still built.
    CLIU=ok
    CLIU_WHY=
    if [ ! -f "$XT/cli_unit.c" ] || [ ! -f "$SRC_CLI" ]; then
        CLIU=fail
        CLIU_WHY="缺少 $XT/cli_unit.c 或 $SRC_CLI"
    elif ! tcompile "$OBJ/cli_unit.cc.log" "$XT/cli_unit.c" $SRC_HOST_SHIM; then
        if ! host_have_sys && grep -Eq 'No such file|file not found' "$OBJ/cli_unit.cc.log"; then
            CLIU=skip
            CLIU_WHY="穩定版 CLI（llm/bin/llm/llm.c）需要 system 目錄的標頭才能編譯，找不到 $HOST_SYS（用 EWOKOS_SYS 指定）"
        else
            CLIU=fail
            CLIU_WHY="編譯 cli_unit.c（含穩定版 CLI）失敗"
        fi
    fi
    # shellcheck disable=SC2086
    O_CLIU="$(objs "$XT/cli_unit.c") $(objs $SRC_HOST_SHIM)"
    for t in test_ext test_e2e mksyn; do
        case $CLIU in
            ok)
                # shellcheck disable=SC2086
                case $t in
                    test_ext) tbuild test_ext "$XT/test_ext.c" $O_CLIU $O_ENGINE $O_LIBS $O_BACKEND ;;
                    test_e2e) tbuild test_e2e "$XT/test_e2e.c" $O_CLIU $O_SPEED $O_ENGINE $O_LIBS $O_BACKEND ;;
                    mksyn) tbuild mksyn "$XT/mksyn.c" $O_CLIU $O_ENGINE $O_LIBS $O_BACKEND ;;
                esac
                ;;
            skip) st "$t" skip "$CLIU_WHY" ;;
            *) st "$t" fail "$CLIU_WHY" ;;
        esac
    done

    # ---- module tests (llm/experimental/<mod>/tests/test_*.c) ----
    # One program per source, named after the file.  Link set: the test, all
    # module objects that compiled, speed, the experimental engine unit, tok,
    # gguf and the sim backend with the experimental sim kernels (the set of
    # test_e2e without the stable CLI, so no system dir is needed).
    TNAMES=" test_xkernels test_ref test_fold test_dev test_ext test_e2e mksyn llm_x "
    for _ts in $X_MOD_TESTS; do
        _tn=${_ts##*/}
        _tn=${_tn%.c}
        _tm=${_ts#"$HOST_LLM/experimental/"}
        _tm=${_tm%%/*}
        case $TNAMES in
            *" $_tn "*)
                st "$_tn" fail "名稱重複：$_ts 跟另一個測試程式同名（每個測試程式要有不同的檔名）"
                continue
                ;;
        esac
        TNAMES="$TNAMES$_tn "
        case " $MOD_BAD " in
            *" $_tm "*) st "$_tn" fail "模組 $_tm 編譯失敗（記錄：$OBJ/mod_$_tm.cc.log）"; continue ;;
        esac
        # shellcheck disable=SC2086
        tbuild "$_tn" "$_ts" $O_MODS $O_SPEED $O_ENGINE $O_LIBS $O_BACKEND
    done
    # A module with sources but no test program is compiled, never tested:
    # say so (tests/run.sh lists it as a 略過 row).
    for m in $X_MOD_NAMES; do
        case " $X_MOD_TESTS " in
            *" $HOST_LLM/experimental/$m/tests/"*) ;;
            *) echo "  注意  模組 $m 沒有測試程式（llm/experimental/$m/tests/test_*.c）" ;;
        esac
    done
    echo "測試程式：$(grep -v '^tool:' "$STATUS" | grep -c '|ok|') 個建好，$(grep -v '^tool:' "$STATUS" | grep -c '|skip|') 個略過，$(grep -v '^tool:' "$STATUS" | grep -c '|fail|') 個失敗（$STATUS）"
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
if [ "$MSTATUS" != 0 ]; then
    echo "有實驗模組編譯失敗：$(echo $MOD_BAD)（見上面的訊息）。" >&2
fi
if [ "$LSTATUS" != 0 ]; then
    echo "有工具建置失敗：$(echo $TOOL_BAD)（見上面的訊息）。" >&2
fi
if [ "$TSTATUS" != 0 ]; then
    echo "有測試程式建置失敗（見上面的訊息）。" >&2
fi
[ "$MSTATUS" = 0 ] && [ "$LSTATUS" = 0 ] && [ "$TSTATUS" = 0 ] || exit 1
exit 0
