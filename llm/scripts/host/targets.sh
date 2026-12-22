# targets.sh - the ONE list of host (macOS/Linux) build inputs for kuda + llm.
#
# Sourced, never executed:   PROJS=/path/to/projects; . "$PROJS/llm/scripts/host/targets.sh"
# POSIX sh.  Paths must not contain spaces (lists are plain space-separated
# words).  Sourcing has no side effects besides setting the variables and
# functions below: it does not cd, compile or write anything.
#
# ---------------------------------------------------------------------------
# INPUT variables (read at source time)
#   PROJS        required: absolute path of the projects checkout (the dir
#                holding kuda/ and llm/).  Sourcing fails (return 1) without it.
#   EWOKOS_SYS   optional: the main repo's system/ dir (tinyjson, mstr).
#                Default: $(dirname "$PROJS")/system.
#   CC           C compiler (default cc).
#   HOST_OPT     optimisation flag (default -O2).
#   CFLAGS_EXTRA extra compiler flags, appended last (default empty).
#   EXTRA_SRCS   extra sources linked into both binaries by build.sh (the B1
#                selfcheck links the mock driver this way).
#   CUDA_HOME    CUDA Toolkit dir (default /usr/local/cuda).
#   CUDA_INC     dir holding cuda.h (default $CUDA_HOME/include).
#   CUDA_LINK    link arguments for libcuda.  "-" default semantics: UNSET
#                means "-L$CUDA_HOME/lib64/stubs -L$CUDA_HOME/lib64 -lcuda",
#                SET TO EMPTY means "link nothing" (mock driver builds).
#   CUDA_MOCK    optional: 1 = build the cuda flavour offline against the
#                mock driver of the B1 tests: CUDA_INC defaults to the mock
#                dir, CUDA_LINK defaults to empty, and mock_cuda.c is added to
#                the backend sources.  Equivalent to the explicit form used by
#                kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh [6]:
#                  CUDA_INC=$B1/tests/mock_cuda CUDA_LINK= EXTRA_SRCS=$B1/tests/mock_cuda/mock_cuda.c
#   KUDA_CUDA_IMPL which B1 shim the cuda flavour links:
#                  c     (default; also when unset or empty) the C shim
#                        kuda/backends/cuda_driver_b1/{kuda_cuda.c,cuda_bridge.c}.
#                  rust  the Rust layer llm/experimental/rust/kuda-cuda, opt-in.
#                        build.sh packs it into $KUDA_CUDA_RS_LIB first
#                        (host_build_rust_shim).  It opens libcuda.so.1 at run
#                        time, so CUDA_LINK is not used; CUDA_MOCK=1 cannot be
#                        combined with it (the mock is linked, not dlopen'ed).
#                  Any other value: sourcing fails (return 1, reason on stderr).
#   HOST_SIM_IMAGE which binary image parser the sim links (SRC_KUDA_SIM):
#                  glue  (default; also when unset or empty) the gated host
#                        glue kuda/backends/sim_host/sim_image_host.c (fill
#                        mode KUDA_SIM_FILL_TWINS lives there only).
#                  bsp   the machine BSP's image.c (+ ga10b_model.c) from
#                        $HOST_ORIN_BSP/src, i.e. the main repo's hardwares
#                        submodule.  No gate builds this path.  Sourcing
#                        fails (return 1, reason on stderr) when
#                        $HOST_ORIN_BSP/src/image.c does not exist.
#                  Any other value: sourcing fails (return 1, reason on
#                  stderr).  A checked-out hardwares submodule alone never
#                  changes the parser.
#
# ---------------------------------------------------------------------------
# OUTPUT variables
#   Paths:  HOST_PROJS HOST_LLM HOST_KUDA HOST_B1 HOST_SYS HOST_MOCK_DIR
#           HOST_ORIN_BSP (dir of the upstream machine BSP, may not exist)
#   HOST_SIM_IMAGE_KIND  glue or bsp: the parser SRC_KUDA_SIM links
#                        (the value of HOST_SIM_IMAGE after its default)
#   Flags:  HOST_CFLAGS  = -std=gnu99 $HOST_OPT -ffp-contract=off -Wall -Wextra
#                          (-ffp-contract=off as in upstream
#                          llm/scripts/build_host_llm.sh: the bit-exact twin
#                          checks, e.g. iq*_row_dot_sim against host dequant
#                          plus a sequential F32 dot, need every multiply and
#                          add rounded separately; compilers that contract
#                          a*b+c into FMA by default, as arm64 -O2 does,
#                          fail them)
#           DEFS_SIM     = -DKUDA_SIM -DLLM_HOST   (llm.c derives
#                          LLM_HOST_UNIFIED_PTR: device pointers are host pointers)
#           DEFS_CUDA    = -DLLM_HOST -DLLM_REAL_CUDA
#           HOST_LDLIBS  = -lm -lpthread
#   Include flags (order matters, keep it):
#           INC_LLM      llm/tests/host/shim, llm/include
#           INC_KUDA_SIM kuda/include, kuda/libs/kuda/src, kuda/libs/kuda/ops
#                        (+ the machine BSP include dir with HOST_SIM_IMAGE=bsp)
#           INC_KUDA_CUDA kuda/include, kuda/libs/kuda/ops, the B1 shim dir
#           INC_SYS      tinyjson and ewoksys include dirs of the system dir
#           INC_CUDA     -I$CUDA_INC
#           INC_X        llm/experimental/include, llm/experimental/speed/include,
#                        kuda/experimental/ops
#   Source lists (absolute paths; .cu files are C twins, compile them with
#   '-x c' and -DKUDA_SIM - host_compile_objs does that by extension):
#           SRC_ENGINE   llm/libs/engine/src/llm.c
#           SRC_TOK      llm/libs/tok/src/tok.c
#           SRC_GGUF     llm/libs/gguf/src/*.c (gguf.c dequant.c quant.c
#                        iquant.c; the same wildcard as libs/gguf/Makefile)
#           SRC_CLI      llm/bin/llm/llm.c (references llm_server_main, so the
#                        CLI also needs SRC_SERVER and SRC_SYSDEPS)
#           SRC_SERVER   llm/bin/llm_server/llm_server.c (needs SRC_SYSDEPS;
#                        -DLLM_SERVER_STANDALONE for the stand-alone server)
#           SRC_HOST_SHIM llm/tests/host/vfs_shim.c: host stand-ins for the
#                        ewoksys vfs calls of the CLI and tinyjson (no system
#                        dir needed to compile it)
#           SRC_SYSDEPS  tinyjson.c mstr.c (system dir) + SRC_HOST_SHIM
#           SRC_KUDA_SIM libkuda core (src/*.c minus HOST_KUDA_CORE_SKIP, the
#                        pending Orin files that kuda/libs/kuda/Makefile keeps
#                        out through ORIN_PENDING; fallback list backend_ga10b.c
#                        backend_orin.c ga10b.c)
#                        + ops/*.cu minus HOST_KUDA_OPS_DEVICE_ONLY
#                        + sim_kernels.c + sim_perf.c + the image
#                        parser chosen by HOST_SIM_IMAGE: the host glue
#                        kuda/backends/sim_host/sim_image_host.c (glue,
#                        default) or the machine BSP's image.c
#                        (+ ga10b_model.c) (bsp).  Never both.
#           HOST_KUDA_OPS_DEVICE_ONLY ops/*.cu files left out of
#                        SRC_KUDA_SIM: board probes that call device
#                        primitives the C shim (ops/kuda_sim_shim.h) does not
#                        define (__threadfence, __syncthreads) and have no C
#                        twin in sim_kernels.c, so the sim never launches
#                        them.  Upstream build_host_llm.sh globs them in and
#                        then fails: gcc at link time (undefined
#                        __threadfence/__syncthreads), clang at compile time
#                        (implicit declaration).  Listed by hand below.
#           SRC_KUDA_CUDA kuda/backends/cuda_driver_b1/{kuda_cuda.c,cuda_bridge.c}
#                        (+ mock_cuda.c when CUDA_MOCK=1); empty with
#                        KUDA_CUDA_IMPL=rust
#           SRC_X_KERNELS_SIM kuda/experimental/ops/x_*.cu + sim_xkernels.c
#           SRC_X_ENGINE llm/experimental/engine/llm_ext_unit.c (replaces SRC_ENGINE)
#           SRC_X_SPEED  llm/experimental/speed/src/*.c
#           SRC_X_CLI    llm/experimental/bin/llm_x/llm_x.c
#           SRC_X_MODS   llm/experimental/<mod>/src/*.c of every OTHER module
#                        directory (any <mod> except speed, engine, bin,
#                        include, tests).  A new experimental algorithm is a
#                        new <mod> directory: it is found here by convention,
#                        no list has to be edited.
#           X_MOD_NAMES  the <mod> names behind SRC_X_MODS and X_MOD_TESTS
#           X_MOD_TESTS  llm/experimental/<mod>/tests/test_*.c of every module
#                        directory (speed included).  Each is one test program
#                        whose last line must read '<name>: N passed, M failed'.
#           SRC_X_MOD_TOOLS llm/experimental/<mod>/bin/*.c of every module
#                        directory (speed included).  Each is one command-line
#                        tool, named after the file; experimental/build.sh
#                        links it like a module test (sim) or only compiles
#                        it (cuda).
#           X_MOD_TOOL_NAMES the tool names (file name without .c), in the
#                        order of SRC_X_MOD_TOOLS (a duplicate name appears
#                        twice: build.sh reports it).
#           A directory with any of src/*.c, tests/test_*.c or bin/*.c is a
#           module (it is listed in X_MOD_NAMES unless it is speed).
#           INC_X also gains -I llm/experimental/<mod>/include for every
#           module directory that has one.
#           The experimental lists are computed with globs at source time and
#           are simply empty when the files do not exist.
#
# ---------------------------------------------------------------------------
# FUNCTIONS
#   host_have_sys            0 iff the system dir sources (tinyjson.c, mstr.c)
#                            exist.  Needed by SRC_SYSDEPS, i.e. by llm and
#                            llm_server; NOT needed by the engine/tok/gguf/
#                            kuda/experimental components.
#   host_require_sys         like host_have_sys, but prints the reason to stderr.
#   host_select <sim|cuda>   sets, for one flavour:
#                              HOST_FLAVOUR
#                              HOST_FLAGS   = $HOST_CFLAGS <defs> $CFLAGS_EXTRA
#                              HOST_INCS    = all include flags of the flavour
#                              HOST_BACKEND = SRC_KUDA_SIM or SRC_KUDA_CUDA
#                              HOST_LINK    = libs for the final link
#                                             (cuda: $CUDA_LINK -lm -lpthread)
#                            returns 1 on an unknown flavour.
#   host_build_rust_shim <dir>  only for KUDA_CUDA_IMPL=rust: checks the
#                            layer's declarations against $CUDA_INC/cuda.h
#                            (compile only), builds and packs it into <dir>,
#                            and appends the archive to HOST_LINK.  Call it
#                            after host_select.  Messages go to stderr.
#   host_obj_name <src>      prints the object file name used for <src>
#                            (path relative to PROJS / system dir, '/' -> '_',
#                            extension kept: unique per source).
#   host_compile_objs <outdir> "<flags>" <src>...
#                            compiles each source to <outdir>/<obj name>
#                            ($CC -c <flags> <src>; '.cu' adds '-x c' and
#                            -DKUDA_SIM if <flags> lack it) and sets HOST_OBJS
#                            to the object list.  Stops at the first failing
#                            compile and returns its status.
# ---------------------------------------------------------------------------

if [ -z "${PROJS:-}" ] || [ ! -d "$PROJS/llm" ] || [ ! -d "$PROJS/kuda" ]; then
    echo "targets.sh：PROJS 沒有設定，或不是 projects 目錄（要含 kuda/ 與 llm/）：${PROJS:-（未設定）}" >&2
    return 1 2>/dev/null || exit 1
fi

HOST_PROJS=$PROJS
HOST_LLM=$PROJS/llm
HOST_KUDA=$PROJS/kuda
HOST_B1=$HOST_KUDA/backends/cuda_driver_b1
HOST_MOCK_DIR=$HOST_B1/tests/mock_cuda
HOST_SYS=${EWOKOS_SYS:-$(dirname "$PROJS")/system}
HOST_ORIN_BSP=$(dirname "$PROJS")/hardwares/nvidia/orin.nano/system/libs/kuda
# The source lists below are space-separated words: refuse what would split.
for _host_p in "$PROJS" "$HOST_SYS"; do
    case $_host_p in
        *' '*|*'	'*)
            echo "targets.sh：路徑含空白，不支援：「$_host_p」（原始檔清單以空白分隔；請把檢出移到不含空白的路徑）" >&2
            return 1 2>/dev/null || exit 1
            ;;
    esac
done

CC=${CC:-cc}
HOST_OPT=${HOST_OPT:--O2}
CFLAGS_EXTRA=${CFLAGS_EXTRA:-}
EXTRA_SRCS=${EXTRA_SRCS:-}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
if [ "${CUDA_MOCK:-}" = 1 ]; then
    CUDA_INC=${CUDA_INC:-$HOST_MOCK_DIR}
    CUDA_LINK=${CUDA_LINK-}
else
    CUDA_INC=${CUDA_INC:-$CUDA_HOME/include}
    # "-" rather than ":-": an EMPTY CUDA_LINK is legal (mock driver link).
    CUDA_LINK=${CUDA_LINK--L$CUDA_HOME/lib64/stubs -L$CUDA_HOME/lib64 -lcuda}
fi

KUDA_CUDA_IMPL=${KUDA_CUDA_IMPL:-c}
case $KUDA_CUDA_IMPL in
    c) ;;
    rust)
        if [ "${CUDA_MOCK:-}" = 1 ]; then
            echo "targets.sh：KUDA_CUDA_IMPL=rust 不能和 CUDA_MOCK=1 一起用（Rust 版在執行時才載入 libcuda；離線測試用 llm/experimental/rust/kuda-cuda/tests/run.sh）" >&2
            return 1 2>/dev/null || exit 1
        fi
        ;;
    *)
        echo "targets.sh：不認得的 KUDA_CUDA_IMPL「$KUDA_CUDA_IMPL」（只有 c 或 rust；不設就是 c）" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

HOST_CFLAGS="-std=gnu99 $HOST_OPT -ffp-contract=off -Wall -Wextra"
DEFS_SIM="-DKUDA_SIM -DLLM_HOST"
DEFS_CUDA="-DLLM_HOST -DLLM_REAL_CUDA"
HOST_LDLIBS="-lm -lpthread"

# Prints the existing files among the arguments (unmatched globs drop out).
host_existing() {
    for _he_f in "$@"; do
        [ -f "$_he_f" ] && printf '%s\n' "$_he_f"
    done
    return 0
}

# Space-joined list of the existing files among the arguments.
host_list() {
    host_existing "$@" | tr '\n' ' ' | sed 's/ $//'
}

# ---- include flags --------------------------------------------------------
INC_LLM="-I$HOST_LLM/tests/host/shim -I$HOST_LLM/include"
INC_KUDA_SIM="-I$HOST_KUDA/include -I$HOST_KUDA/libs/kuda/src -I$HOST_KUDA/libs/kuda/ops"
INC_KUDA_CUDA="-I$HOST_KUDA/include -I$HOST_KUDA/libs/kuda/ops -I$HOST_B1"
INC_SYS="-I$HOST_SYS/basic/libs/tinyjson/include -I$HOST_SYS/basic/libc/libewoksys/ewoksys/include"
INC_CUDA="-I$CUDA_INC"
INC_X="-I$HOST_LLM/experimental/include -I$HOST_LLM/experimental/speed/include -I$HOST_KUDA/experimental/ops"

# ---- stable components ----------------------------------------------------
SRC_ENGINE="$HOST_LLM/libs/engine/src/llm.c"
SRC_TOK="$HOST_LLM/libs/tok/src/tok.c"
SRC_GGUF=$(host_list "$HOST_LLM"/libs/gguf/src/*.c)
SRC_CLI="$HOST_LLM/bin/llm/llm.c"
SRC_SERVER="$HOST_LLM/bin/llm_server/llm_server.c"
SRC_HOST_SHIM="$HOST_LLM/tests/host/vfs_shim.c"
SRC_SYSDEPS="$HOST_SYS/basic/libs/tinyjson/src/tinyjson.c $HOST_SYS/basic/libc/libewoksys/ewoksys/src/mstr.c $SRC_HOST_SHIM"

# libkuda core: every src/*.c except the pre-split Orin backend files that
# libs/kuda/Makefile keeps out of the library; they do not compile on a host.
# The list is read from the Makefile's ORIN_PENDING variable (object paths
# like $(ARCH)/src/ga10b.o, '=' or '+=', '\' continuations), so an upstream
# change of that list needs no edit here.  Fallback when the Makefile or the
# variable is missing: the list as of this writing.
HOST_KUDA_CORE_SKIP=
if [ -f "$HOST_KUDA/libs/kuda/Makefile" ]; then
    HOST_KUDA_CORE_SKIP=$(awk '
        !on && /^[ \t]*ORIN_PENDING[ \t]*[:+]?=/ { on = 1; sub(/^[^=]*=/, "") }
        on {
            line = $0
            cont = sub(/\\[ \t]*$/, "", line)
            n = split(line, w, /[ \t]+/)
            for (i = 1; i <= n; i++)
                if (w[i] ~ /\.o$/) { x = w[i]; sub(/^.*\//, "", x); sub(/\.o$/, ".c", x); print x }
            if (!cont) on = 0
        }' "$HOST_KUDA/libs/kuda/Makefile" | tr '\n' ' ' | sed 's/ $//')
fi
[ -n "$HOST_KUDA_CORE_SKIP" ] || HOST_KUDA_CORE_SKIP="backend_ga10b.c backend_orin.c ga10b.c"
_host_core=
for _host_f in "$HOST_KUDA"/libs/kuda/src/*.c; do
    [ -f "$_host_f" ] || continue
    case " $HOST_KUDA_CORE_SKIP " in
        *" ${_host_f##*/} "*) ;;
        *) _host_core="$_host_core $_host_f" ;;
    esac
done
# Binary image parser for the sim (both define kuda_sim_module_load_image):
# the gated host glue unless HOST_SIM_IMAGE=bsp asks for the machine BSP.
# Only an explicit choice switches: a checked-out hardwares submodule alone
# must not change what every gate has built.
case ${HOST_SIM_IMAGE:-glue} in
    glue)
        HOST_SIM_IMAGE_KIND=glue
        _host_image="$HOST_KUDA/backends/sim_host/sim_image_host.c"
        ;;
    bsp)
        if [ ! -f "$HOST_ORIN_BSP/src/image.c" ]; then
            echo "targets.sh：HOST_SIM_IMAGE=bsp，但找不到機器 BSP 的 $HOST_ORIN_BSP/src/image.c（主倉庫的 hardwares 子模組沒有檢出？）；不設 HOST_SIM_IMAGE 就用主機接合層 kuda/backends/sim_host/sim_image_host.c" >&2
            return 1 2>/dev/null || exit 1
        fi
        HOST_SIM_IMAGE_KIND=bsp
        _host_image=$(host_list "$HOST_ORIN_BSP/src/image.c" "$HOST_ORIN_BSP/src/ga10b_model.c")
        INC_KUDA_SIM="$INC_KUDA_SIM -I$HOST_ORIN_BSP/include"
        ;;
    *)
        echo "targets.sh：不認得的 HOST_SIM_IMAGE「$HOST_SIM_IMAGE」（只有 glue 或 bsp；不設就是 glue）" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac
# ops/*.cu that cannot be C twins (see HOST_KUDA_OPS_DEVICE_ONLY above).
# fence.cu: the fence_probe board probe of kuda/tests/opseq.  atomic_hist.cu
# is not listed: its body is under #ifdef __CUDACC__, an empty unit here.
# When upstream adds another such probe the sim link (gcc) or compile (clang)
# fails naming __threadfence/__syncthreads; add the file here after checking
# sim_kernels.c has no twin for it.
HOST_KUDA_OPS_DEVICE_ONLY="fence.cu"
_host_ops=
for _host_f in "$HOST_KUDA"/libs/kuda/ops/*.cu; do
    [ -f "$_host_f" ] || continue
    case " $HOST_KUDA_OPS_DEVICE_ONLY " in
        *" ${_host_f##*/} "*) ;;
        *) _host_ops="$_host_ops $_host_f" ;;
    esac
done
SRC_KUDA_SIM="${_host_core# } $_host_ops \
$HOST_KUDA/libs/kuda/ops/sim_kernels.c $HOST_KUDA/libs/kuda/ops/sim_perf.c $_host_image"
SRC_KUDA_SIM=$(echo $SRC_KUDA_SIM)

SRC_KUDA_CUDA="$HOST_B1/kuda_cuda.c $HOST_B1/cuda_bridge.c"
if [ "${CUDA_MOCK:-}" = 1 ]; then
    SRC_KUDA_CUDA="$SRC_KUDA_CUDA $HOST_MOCK_DIR/mock_cuda.c"
fi
[ "$KUDA_CUDA_IMPL" != rust ] || SRC_KUDA_CUDA=

# ---- experimental components (empty when absent) --------------------------
SRC_X_KERNELS_SIM=$(host_list "$HOST_KUDA"/experimental/ops/x_*.cu "$HOST_KUDA/experimental/ops/sim_xkernels.c")
SRC_X_ENGINE=$(host_list "$HOST_LLM/experimental/engine/llm_ext_unit.c")
SRC_X_SPEED=$(host_list "$HOST_LLM"/experimental/speed/src/*.c)
SRC_X_CLI=$(host_list "$HOST_LLM/experimental/bin/llm_x/llm_x.c")
# Further experimental modules, found by convention (see SRC_X_MODS above).
SRC_X_MODS=
X_MOD_NAMES=
X_MOD_TESTS=
SRC_X_MOD_TOOLS=
X_MOD_TOOL_NAMES=
for _host_f in "$HOST_LLM"/experimental/*/; do
    [ -d "$_host_f" ] || continue
    _host_m=${_host_f%/}
    _host_m=${_host_m##*/}
    case $_host_m in engine|bin|include|tests) continue ;; esac
    _host_t=$(host_list "$HOST_LLM/experimental/$_host_m"/tests/test_*.c)
    [ -z "$_host_t" ] || X_MOD_TESTS="$X_MOD_TESTS $_host_t"
    _host_b=$(host_list "$HOST_LLM/experimental/$_host_m"/bin/*.c)
    for _host_x in $_host_b; do
        SRC_X_MOD_TOOLS="$SRC_X_MOD_TOOLS $_host_x"
        _host_x=${_host_x##*/}
        X_MOD_TOOL_NAMES="$X_MOD_TOOL_NAMES ${_host_x%.c}"
    done
    [ "$_host_m" != speed ] || continue
    _host_s=$(host_list "$HOST_LLM/experimental/$_host_m"/src/*.c)
    [ -n "$_host_s$_host_t$_host_b" ] || continue
    X_MOD_NAMES="$X_MOD_NAMES $_host_m"
    [ -z "$_host_s" ] || SRC_X_MODS="$SRC_X_MODS $_host_s"
    [ ! -d "$HOST_LLM/experimental/$_host_m/include" ] ||
        INC_X="$INC_X -I$HOST_LLM/experimental/$_host_m/include"
done
SRC_X_MODS=${SRC_X_MODS# }
X_MOD_NAMES=${X_MOD_NAMES# }
X_MOD_TESTS=${X_MOD_TESTS# }
SRC_X_MOD_TOOLS=${SRC_X_MOD_TOOLS# }
X_MOD_TOOL_NAMES=${X_MOD_TOOL_NAMES# }

unset _host_b _host_core _host_image _host_f _host_m _host_ops _host_p _host_s _host_t _host_x

# ---- functions ------------------------------------------------------------
host_have_sys() {
    [ -f "$HOST_SYS/basic/libs/tinyjson/src/tinyjson.c" ] &&
        [ -f "$HOST_SYS/basic/libc/libewoksys/ewoksys/src/mstr.c" ]
}

host_require_sys() {
    for _hr_f in "$HOST_SYS/basic/libs/tinyjson/src/tinyjson.c" \
                 "$HOST_SYS/basic/libc/libewoksys/ewoksys/src/mstr.c"; do
        if [ ! -f "$_hr_f" ]; then
            echo "找不到 $_hr_f" >&2
            echo "這需要完整的 ewokos 檢出（主倉庫加上 projects 子模組），只有 projects 不夠；或用 EWOKOS_SYS 指定 system 目錄。" >&2
            return 1
        fi
    done
    return 0
}

host_select() {
    case ${1:-} in
        sim)
            HOST_FLAVOUR=sim
            HOST_FLAGS="$HOST_CFLAGS $DEFS_SIM $CFLAGS_EXTRA"
            HOST_INCS="$INC_LLM $INC_KUDA_SIM $INC_SYS"
            HOST_BACKEND=$SRC_KUDA_SIM
            HOST_LINK=$HOST_LDLIBS
            ;;
        cuda)
            HOST_FLAVOUR=cuda
            HOST_FLAGS="$HOST_CFLAGS $DEFS_CUDA $CFLAGS_EXTRA"
            HOST_INCS="$INC_LLM $INC_KUDA_CUDA $INC_SYS $INC_CUDA"
            HOST_BACKEND=$SRC_KUDA_CUDA
            HOST_LINK="$CUDA_LINK $HOST_LDLIBS"
            # The archive itself is added by host_build_rust_shim.
            [ "$KUDA_CUDA_IMPL" != rust ] || HOST_LINK="-ldl $HOST_LDLIBS"
            ;;
        *)
            echo "host_select：不認得的建置種類「${1:-}」（只有 sim 或 cuda）" >&2
            return 1
            ;;
    esac
    return 0
}

host_build_rust_shim() {
    _hr_dir=$1
    _hr_crate=$HOST_LLM/experimental/rust/kuda-cuda
    if [ ! -f "$_hr_crate/build_lib.sh" ]; then
        echo "KUDA_CUDA_IMPL=rust：找不到 $_hr_crate/build_lib.sh" >&2
        return 1
    fi
    if ! $CC -std=c11 -Wall -Werror -fsyntax-only "-I$CUDA_INC" "$_hr_crate/tests/c/check_cuda_h.c"; then
        echo "KUDA_CUDA_IMPL=rust：$CUDA_INC/cuda.h 和 Rust 版手寫的宣告（$_hr_crate/src/sys.rs）不一致，停止建置。" >&2
        echo "先用 C 轉接層（不設 KUDA_CUDA_IMPL），並把上面的錯誤訊息回報給維護者。" >&2
        return 1
    fi
    sh "$_hr_crate/build_lib.sh" "$_hr_dir" > "$_hr_dir.log" 2>&1
    _hr_rc=$?
    if [ "$_hr_rc" -ne 0 ]; then
        tail -20 "$_hr_dir.log" >&2
        [ "$_hr_rc" -ne 4 ] ||
            echo "KUDA_CUDA_IMPL=rust 需要 Rust 工具鏈（cargo）與 binutils；沒有時不設這個變數，用 C 轉接層。" >&2
        return 1
    fi
    HOST_LINK="$_hr_dir/libkuda_cuda_rs.a -Wl,--gc-sections $HOST_LINK"
    return 0
}

host_obj_name() {
    _ho_rel=$1
    case $_ho_rel in
        "$HOST_PROJS"/*) _ho_rel=${_ho_rel#"$HOST_PROJS"/} ;;
        "$HOST_SYS"/*) _ho_rel=sys/${_ho_rel#"$HOST_SYS"/} ;;
        /*) _ho_rel=${_ho_rel#/} ;;
    esac
    printf '%s.o\n' "$(printf '%s' "$_ho_rel" | tr '/' '_')"
}

host_compile_objs() {
    _hc_out=$1
    _hc_flags=$2
    shift 2
    HOST_OBJS=
    mkdir -p "$_hc_out" || return 1
    for _hc_src in "$@"; do
        _hc_obj=$_hc_out/$(host_obj_name "$_hc_src")
        case $_hc_src in
            *.cu)
                case " $_hc_flags " in
                    *" -DKUDA_SIM "*) _hc_x= ;;
                    *) _hc_x=-DKUDA_SIM ;;
                esac
                # shellcheck disable=SC2086
                $CC -x c $_hc_flags $_hc_x -c "$_hc_src" -o "$_hc_obj" || return $?
                ;;
            *)
                # shellcheck disable=SC2086
                $CC $_hc_flags -c "$_hc_src" -o "$_hc_obj" || return $?
                ;;
        esac
        HOST_OBJS="${HOST_OBJS:+$HOST_OBJS }$_hc_obj"
    done
    return 0
}
