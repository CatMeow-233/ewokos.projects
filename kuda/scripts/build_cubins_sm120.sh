#!/bin/sh
# build_cubins_sm120.sh - 用官方 nvcc 把 KUDA 的核心試編成 sm_120（RTX 50 系列）的 cubin。
#
# 這支腳本回答一個問題：ops/*.cu 裡的核心（尤其是用行內 PTX 寫的整數張量核心指令）
# 在 sm_120 上能不能編過。這是「llm 能不能直接在 RTX 5090 上跑」的第一道關卡，
# 拿到機器後先跑它，大約幾分鐘就有答案。
#
# 做五件事：
#   1. 檢查工具鏈認不認得目標架構（認不得是工具鏈太舊，不是核心的問題）。
#   2. 逐檔試編，依 kuda/scripts/kernels.manifest 的分組回報：
#        必備   llm 引擎少了就不能啟動的核心
#        加速   llm 有用到但缺了會自動退回較慢路徑的核心，以及只有某些模型架構
#               （例如 qwen35、gemma4）載入時才要的核心：編不過時那些架構無法載入
#        其他   ops_all.cu 裡 llm 用不到的核心
#      清單沒列到的核心檔（例如上游新加的）一律當「加速」處理，並標成「未分類」。
#      有些檔要先引入別的檔才編得過（清單裡寫在檔名後面的相依檔），
#      試編時會先引入它們；相依檔編不過時，回報「失敗（相依 <檔名> 失敗）」。
#   3. 另外試編 ops/gpu/ 底下的純 GPU 效能核心。llm 不需要它們，編不過不算數。
#   4. 產生 llm 要載入的單一檔案 ops.cubin（不含 ops/gpu/ 的檔）。
#      如果有「加速」或「其他」組的核心編不過，會把它們拿掉再合併一次。
#      純 GPU 核心也都編得過時，再多產生一份含全部核心的 ops_full.cubin。
#   5. 另外編實驗模組 kuda/experimental/ops/（依它自己的 manifest）成 ops_x.cubin，
#      放在 git 不追蹤的 llm/build/ 底下。實驗模組編不過不影響結束碼，另外回報。
#
# 可以用環境變數調整：
#   NVCC        nvcc 的指令（預設 nvcc；可以帶參數，例如 "ccache nvcc"）
#   CUDA_ARCH   目標架構（預設 sm_120）
#   OUT_DIR     輸出目錄（預設 projects/kuda/cubin/<架構>）
#   NVCC_FLAGS  額外傳給 nvcc 的參數
#   X_OUT_DIR   實驗模組的輸出目錄（預設 projects/llm/build/cubin_<架構>）
# 測試用（平常不必設定）：
#   KERNELS_MANIFEST  分組清單（預設本目錄的 kernels.manifest；找不到時改用腳本內建的分組並提醒）
#   OPS_DIR           核心原始檔目錄（預設 projects/kuda/libs/kuda/ops）
#   OPS_ALL           彙總順序檔（預設本目錄的 ops_all.cu）
#   X_OPS_DIR         實驗模組的原始檔目錄（預設 projects/kuda/experimental/ops）
#
# 結束碼：
#   0  ops.cubin 已產生，可以進行下一步
#   1  有必備核心編不過
#   2  工具鏈有問題：找不到 nvcc，或它不認得目標架構；或輸出目錄不能用（建不起來，或就是核心原始檔目錄）；
#      或找不到核心原始檔目錄、彙總順序檔 ops_all.cu
#   3  必備核心逐檔都過，但合併成單一檔時失敗
#
# 結束碼 1 或 3 時輸出目錄裡不會有 ops.cubin（上一次建好的也會先刪掉，以免被誤用）；
# 有純 GPU 核心編不過、或合併全部核心失敗時，同樣不會留下 ops_full.cubin。
#
# 不會改動既有的 cubin/ops.cubin（那是 sm_87 的版本）。
# 輸出目錄裡只有 ops.cubin 與 ops_full.cubin 值得提交；腳本會在那裡放一份 .gitignore 擋掉其餘產物。

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
KUDA=$(dirname "$SCRIPT_DIR")
PROJS=$(dirname "$KUDA")
OPS=${OPS_DIR:-$KUDA/libs/kuda/ops}
OPS_ALL=${OPS_ALL:-$SCRIPT_DIR/ops_all.cu}
MANIFEST=${KERNELS_MANIFEST:-$SCRIPT_DIR/kernels.manifest}
XOPS=${X_OPS_DIR:-$KUDA/experimental/ops}
NVCC=${NVCC:-nvcc}
CUDA_ARCH=${CUDA_ARCH:-sm_120}
OUT_DIR=${OUT_DIR:-$KUDA/cubin/$CUDA_ARCH}
X_OUT_DIR=${X_OUT_DIR:-$PROJS/llm/build/cubin_$CUDA_ARCH}
NVCC_FLAGS=${NVCC_FLAGS:-}
TAB=$(printf '\t')

# Built-in classification, used ONLY when the manifest file is missing.  It is
# today's kernels.manifest without comments; the B1 selfcheck ([7]) verifies
# that both give the same result.
FALLBACK_MANIFEST='required rmsnorm.cu
required gemv.cu
required silu.cu
required vec_add.cu
required vec_mul.cu
required rope_scaled.cu
required rope_neox_scaled.cu
required rope_neox.cu
required attention_decode_gqa.cu
required q4k_gemv.cu
required q6k_gemv.cu
required q4k_row.cu
required q6k_row.cu
required rms_add.cu
optional add_rmsnorm.cu
optional silu_mul.cu
optional rope_qk.cu
optional q46k_gemv.cu q4k_gemv.cu q6k_gemv.cu
optional gemv_an.cu q4k_gemv.cu q6k_gemv.cu
optional argmax_f32.cu
optional gelu.cu
optional q5k_row.cu
optional scale_f32.cu
optional rms_add_scale.cu
optional rms_add_scale_norm.cu
optional gelu_mul.cu
optional rms_rope_qk.cu
optional ssm_conv.cu
optional gated_delta.cu
optional rope_neox_part.cu
optional sigmoid_mul.cu
optional route_topk.cu
optional idx_pool.cu
optional idx_scores.cu
optional q5k_gemv.cu
optional q8_0_gemv.cu
optional q4_0_gemv.cu
optional iq2xxs_gemv.cu
optional iq2xs_gemv.cu
optional iq2s_gemv.cu
optional iq3xxs_gemv.cu
optional iq3s_gemv.cu
optional iq1s_gemv.cu
optional iq1m_gemv.cu
optional iq4xs_gemv.cu
optional iq4nl_gemv.cu
other gemm.cu
other layernorm.cu
other softmax.cu
other rope.cu
other attention_decode.cu
other fence.cu
other atomic_hist.cu
gpu gpu/tiled_gemm.cu
gpu gpu/wmma_gemm.cu
gpu gpu/tf32rate_gemm.cu'

# Without the kernel sources every count below would be 0 and the summary
# would blame the merge: say what is missing instead (e.g. the script was run
# through a symlink, so the paths derived from $0 point elsewhere).
if [ ! -d "$OPS" ] || [ ! -f "$OPS_ALL" ]; then
    [ -d "$OPS" ] || echo "找不到核心原始檔目錄 $OPS" >&2
    [ -f "$OPS_ALL" ] || echo "找不到彙總順序檔 $OPS_ALL" >&2
    echo "請在 projects/kuda/scripts/ 底下直接執行這支腳本（不要經過符號連結），或用 OPS_DIR／OPS_ALL 指定。" >&2
    exit 2
fi

# The output dirs must not be a kernel source dir: the generated ops_llm.cu
# (or a later glob) would be picked up as a kernel file on the next run.
same_dir() { [ -d "$1" ] && [ -d "$2" ] && [ "$(cd "$1" && pwd -P)" = "$(cd "$2" && pwd -P)" ]; }
for d in "$OPS" "$OPS/gpu" "$XOPS"; do
    for o in "$OUT_DIR" "$X_OUT_DIR"; do
        if same_dir "$o" "$d"; then
            echo "輸出目錄 $o 就是核心原始檔目錄，請用 OUT_DIR／X_OUT_DIR 指定別的目錄。" >&2
            exit 2
        fi
    done
done
mkdir -p "$OUT_DIR/logs" "$OUT_DIR/trial" || { echo "無法建立輸出目錄 $OUT_DIR" >&2; exit 2; }
# 輸出目錄預設在程式碼庫裡。只有 ops.cubin（與 ops_full.cubin）值得提交；
# 試編的中間產物、記錄，以及含本機絕對路徑的彙總檔都不該進版本庫。
if [ ! -f "$OUT_DIR/.gitignore" ]; then
    printf '%s\n' '# 由 build_cubins_sm120.sh 產生' 'logs/' 'trial/' 'ops_llm.cu' > "$OUT_DIR/.gitignore"
fi

echo "== KUDA 核心試編 =="
echo "   nvcc      : $NVCC"
echo "   目標架構  : $CUDA_ARCH"
echo "   輸出目錄  : $OUT_DIR"
echo

# ---- 1. 工具鏈 ----
if ! $NVCC --version > "$OUT_DIR/logs/nvcc_version.log" 2>&1 < /dev/null; then
    echo "找不到可用的 nvcc（執行「$NVCC --version」失敗）。" >&2
    echo "請安裝 CUDA Toolkit，或用環境變數 NVCC 指定路徑。" >&2
    exit 2
fi
echo "工具鏈版本：$(grep -i 'release\|version' "$OUT_DIR/logs/nvcc_version.log" | tail -1)"

# 用一個最小的核心確認工具鏈認得這個架構。
PROBE="$OUT_DIR/trial/_probe.cu"
cat > "$PROBE" <<'EOF'
extern "C" __global__ void kuda_probe(float *p) { p[0] = 1.0f; }
EOF
if ! $NVCC $NVCC_FLAGS -arch="$CUDA_ARCH" -cubin -o "$OUT_DIR/trial/_probe.cubin" "$PROBE" \
        > "$OUT_DIR/logs/_probe.log" 2>&1 < /dev/null; then
    echo
    echo "工具鏈不認得 ${CUDA_ARCH}，或無法產生 cubin。這是工具鏈的問題，不是核心的問題。" >&2
    echo "sm_120 需要 CUDA Toolkit 12.8 以上，建議 13.x。" >&2
    echo "如果訊息是 unsupported GNU version（主機的 gcc 太新），請用 NVCC_FLAGS=\"-ccbin <支援的 gcc>\" 指定。" >&2
    echo "nvcc 的訊息：" >&2
    sed 's/^/    /' "$OUT_DIR/logs/_probe.log" | tail -5 >&2
    exit 2
fi
echo "工具鏈認得 ${CUDA_ARCH}。"
echo

# ---- classification ----
# classify <manifest file> <file list> <default group for unlisted files>
#          <dir prefix whose unlisted files default to 'gpu', or "">
# Reads the manifest ('<group> <file> [deps...]') and the list of kernel files
# that exist (one relative path per line) and prints, in trial order
# (required, optional, other, gpu; manifest order inside a group, unlisted
# files last in their group):
#   E<TAB><group><TAB><file><TAB><deps closure or -><TAB><listed|unclassified>
#   W<TAB><warning text>
# The deps closure lists every (transitive) dependency once, dependencies of
# a file before the file itself.  Deps that do not exist and dependency
# cycles are dropped with a warning.
classify() {
    awk -v dflt="$3" -v gpudir="$4" '
    function warn(msg) { printf "W\t%s\n", msg }
    # Appends the closure of f (deps first) to the global string clo.
    function visit(f, stack,    n, i, d, parts) {
        if (f in onpath) { warn("相依關係有循環：" stack " -> " f "，忽略這一段"); return }
        if (f in added) return
        onpath[f] = 1
        n = split(deps[f], parts, " ")
        for (i = 1; i <= n; i++) {
            d = parts[i]
            if (!(d in exists)) {
                if (!((f, d) in warned)) { warn(f " 的相依檔 " d " 不存在，忽略"); warned[f, d] = 1 }
                continue
            }
            visit(d, stack " -> " f)
        }
        delete onpath[f]
        added[f] = 1
        if (f != root) clo = clo (clo == "" ? "" : " ") f
    }
    FILENAME == ARGV[1] {
        sub(/#.*/, "")
        if (NF == 0) next
        g = $1; f = $2
        if (g != "required" && g != "optional" && g != "other" && g != "gpu") {
            warn("清單第 " FNR " 行的分組「" g "」不認得（只有 required、optional、other、gpu），略過這一行")
            next
        }
        if (NF < 2 || f !~ /\.cu$/) {
            warn("清單第 " FNR " 行看不懂（格式：<分組> <檔名.cu> [相依檔...]），略過這一行")
            next
        }
        if (f in grp) { warn("清單第 " FNR " 行：" f " 重複列出，以第一次為準"); next }
        grp[f] = g
        d = ""
        for (i = 3; i <= NF; i++) {
            if ($i == f) continue
            if (index(" " d " ", " " $i " ")) continue
            d = d (d == "" ? "" : " ") $i
        }
        deps[f] = d
        order[++nm] = f
        next
    }
    {
        if ($0 == "" || ($0 in exists)) next
        exists[$0] = 1
        disc[++nd] = $0
    }
    END {
        for (i = 1; i <= nm; i++)
            if (!(order[i] in exists)) warn("清單列了 " order[i] "，但找不到這個檔，略過")
        nu = 0
        for (i = 1; i <= nd; i++) {
            f = disc[i]
            if (f in grp) continue
            g = (gpudir != "" && index(f, gpudir) == 1) ? "gpu" : dflt
            grp[f] = g; deps[f] = ""; unl[f] = 1
            uorder[++nu] = f
        }
        ng = split("required optional other gpu", groups, " ")
        for (k = 1; k <= ng; k++) {
            for (i = 1; i <= nm + nu; i++) {
                f = (i <= nm) ? order[i] : uorder[i - nm]
                if (!(f in exists) || grp[f] != groups[k]) continue
                split("", added); split("", onpath)
                root = f; clo = ""
                visit(f, f)
                printf "E\t%s\t%s\t%s\t%s\n", grp[f], f, (clo == "" ? "-" : clo), ((f in unl) ? "unclassified" : "listed")
            }
        }
    }' "$1" "$2"
}

# group_name <manifest group>: the group label used in messages and result.txt.
group_name() {
    case $1 in
        required) echo 必備 ;;
        optional) echo 加速 ;;
        other)    echo 其他 ;;
        *)        echo 純GPU ;;
    esac
}

# Kernel files that exist: top-level ops/*.cu, ops/gpu/*.cu, and the files
# included by ops_all.cu (one relative path per line, first occurrence wins).
{
    for f in "$OPS"/*.cu "$OPS"/gpu/*.cu; do
        [ -f "$f" ] && echo "${f#"$OPS"/}"
    done
    if [ -f "$OPS_ALL" ]; then
        sed -n 's|^[[:space:]]*#include[[:space:]]*"\.\./libs/kuda/ops/\([^"]*\)".*|\1|p' "$OPS_ALL" |
        while read -r rel; do
            if [ -f "$OPS/$rel" ]; then
                echo "$rel"
            else
                echo "注意：ops_all.cu 引入了不存在的檔 $rel" >&2
            fi
        done
    fi
} > "$OUT_DIR/logs/files.txt"

if [ -f "$MANIFEST" ]; then
    MANIFEST_USED=$MANIFEST
    echo "核心分組清單：$MANIFEST"
    if ! sed 's/#.*//' "$MANIFEST" | grep -q '[^[:space:]]'; then
        echo "注意：$MANIFEST 裡沒有任何一行分組，全部核心都會當成未分類。"
    fi
else
    MANIFEST_USED="$OUT_DIR/logs/fallback.manifest"
    printf '%s\n' "$FALLBACK_MANIFEST" > "$MANIFEST_USED"
    echo "注意：找不到核心分組清單 ${MANIFEST}，改用腳本內建的分組（和原本的 kernels.manifest 相同）。"
    echo "      上游新加、內建分組沒有的核心會當成「加速」處理並標成「未分類」。"
fi
classify "$MANIFEST_USED" "$OUT_DIR/logs/files.txt" optional "gpu/" > "$OUT_DIR/logs/classes.txt"
grep "^W$TAB" "$OUT_DIR/logs/classes.txt" | cut -f2- | sed 's/^/注意：/'
UNCLASSIFIED=$(awk -F'\t' '$1 == "E" && $5 == "unclassified" { printf "%s ", $3 }' "$OUT_DIR/logs/classes.txt")
if [ -n "$UNCLASSIFIED" ]; then
    echo "未分類的核心檔（清單沒有列；可能是上游新加的）：$UNCLASSIFIED"
    echo "  暫時當成「加速」（ops/gpu/ 底下的當成「純 GPU」）處理。"
    echo "  請在 $MANIFEST 為每個檔加一行「<分組> <檔名.cu> [相依檔.cu ...]」，"
    echo "  分組是 required、optional、other 或 gpu（說明在清單開頭），例如：optional gelu_mul.cu"
fi
echo

# ---- 2、3. 逐檔試編 ----
# try_one <group label> <path relative to the source dir, with .cu>
#         <deps closure, space separated, "-" for none>
#         <source dir> <trial dir> <log dir> <result file>
# Appends one line to the result file: group<TAB>file<TAB>通過|失敗[<TAB>相依 <dep>]
# The trial unit <trial dir>/<name>.cu #includes the deps by absolute path and
# then the file itself.  When a dep already failed, nvcc is not run and the
# file is recorded as 「失敗（相依 <dep> 失敗）」.
try_one() {
    group=$1
    rel=$2
    tdeps=$3
    tsrc=$4
    ttrial=$5
    tlogs=$6
    tres=$7
    name=$(basename "$rel" .cu)
    if [ "$tdeps" = - ]; then tdeps=; fi
    depfail=
    for d in $tdeps; do
        if awk -F'\t' -v f="$d" '$2 == f && $3 == "失敗" { found = 1 } END { exit !found }' "$tres"; then
            depfail=$d
            break
        fi
    done
    if [ -n "$depfail" ]; then
        echo "未試編：相依檔 $depfail 編不過。" > "$tlogs/$name.log"
        printf '%s\t%s\t%s\t%s\n' "$group" "$rel" 失敗 "相依 $depfail" >> "$tres"
        printf '  %s  [%s] %s\n' "失敗（相依 $depfail 失敗）" "$group" "$rel"
        return
    fi
    {
        echo "/* 由 build_cubins_sm120.sh 產生的試編檔。請勿手動編輯。 */"
        for d in $tdeps; do echo "#include \"$tsrc/$d\""; done
        echo "#include \"$tsrc/$rel\""
    } > "$ttrial/$name.cu"
    if $NVCC $NVCC_FLAGS -arch="$CUDA_ARCH" -cubin -I"$tsrc" \
            -o "$ttrial/$name.cubin" "$ttrial/$name.cu" \
            > "$tlogs/$name.log" 2>&1 < /dev/null; then
        status=通過
    else
        status=失敗
    fi
    printf '%s\t%s\t%s\n' "$group" "$rel" "$status" >> "$tres"
    printf '  %s  [%s] %s\n' "$status" "$group" "$rel"
}

# trial_all <classes file> <source dir> <trial dir> <log dir> <result file> [label]
# Trial-compiles every entry in order.  With [label], every entry is
# reported under that label instead of its manifest group (experimental module).  A dependency is compiled before its
# dependents even when its own group comes later (it is then printed where it
# is first needed and not again).
trial_all() {
    : > "$5"
    grep "^E$TAB" "$1" | while IFS="$TAB" read -r _e g rel tdeps _cls; do
        for d in $tdeps $rel; do
            [ "$d" = - ] && continue
            if awk -F'\t' -v f="$d" '$2 == f { found = 1 } END { exit !found }' "$5"; then
                continue
            fi
            if [ "$d" = "$rel" ]; then
                try_one "${6:-$(group_name "$g")}" "$rel" "$tdeps" "$2" "$3" "$4" "$5"
            else
                dline=$(awk -F'\t' -v f="$d" '$1 == "E" && $3 == f { print; exit }' "$1")
                dg=$(printf '%s\n' "$dline" | cut -f2)
                dd=$(printf '%s\n' "$dline" | cut -f4)
                try_one "${6:-$(group_name "$dg")}" "$d" "${dd:--}" "$2" "$3" "$4" "$5"
            fi
        done
    done
}

echo "逐檔試編："
trial_all "$OUT_DIR/logs/classes.txt" "$OPS" "$OUT_DIR/trial" "$OUT_DIR/logs" "$OUT_DIR/logs/result.txt"
echo

# 用 awk 以 TAB 分欄比對，避免在樣式裡寫死 TAB 字元。
count() { awk -F'\t' -v g="$1" -v s="$2" '$1 == g && $3 == s { n++ } END { print n + 0 }' "$OUT_DIR/logs/result.txt"; }
failed_list() { awk -F'\t' -v g="$1" '$1 == g && $3 == "失敗" { printf "%s ", $2 }' "$OUT_DIR/logs/result.txt"; }
dep_failed_list() { awk -F'\t' '$3 == "失敗" && $4 != "" { printf "%s（%s） ", $2, $4 }' "$OUT_DIR/logs/result.txt"; }

REQ_FAIL=$(count 必備 失敗)
GPU_FAIL=$(count 純GPU 失敗)
# Files of the gpu group (relative paths): never part of ops.cubin.
GPU_FILES=$(awk -F'\t' '$1 == "E" && $2 == "gpu" { printf "%s ", $3 }' "$OUT_DIR/logs/classes.txt" | sed 's/\.cu / /g')
# Unlisted files that ops_all.cu does not include are trial-compiled only.
NOT_IN_ALL=""
for f in $UNCLASSIFIED; do
    if ! grep -q "^[[:space:]]*#include[[:space:]]*\"\.\./libs/kuda/ops/$f\"" "$OPS_ALL" 2>/dev/null; then
        case "$f" in gpu/*) ;; *) NOT_IN_ALL="$NOT_IN_ALL$f " ;; esac
    fi
done

# ---- 4. 合併成 llm 要載入的單一檔案 ----
# nvcc -cubin 一次只吃一個輸入檔，llm 也只載入一個模組檔，
# 所以照 scripts/ops_all.cu 的順序產生一份彙總檔，但拿掉純 GPU 組的檔。
AGG="$OUT_DIR/ops_llm.cu"
# $OPS as a sed replacement text: escape the characters special there.
OPS_SED=$(printf '%s\n' "$OPS" | sed 's/[\\|&]/\\&/g')

# gen_agg <要排除的核心名稱，以空白分隔>：產生彙總檔。
# The preprocessor conditionals of ops_all.cu (#if/#ifdef/#ifndef/#elif/
# #else/#endif at the start of a line) are copied too, so a guarded include
# (e.g. q4_0_gemv.cu under KUDACC_PORTABLE, which nvcc does not define) stays
# guarded exactly as in upstream's own nvcc build of ops_all.cu.
gen_agg() {
    {
        echo "/* 由 build_cubins_sm120.sh 產生的彙總檔（不含純 GPU 效能核心）。請勿手動編輯。 */"
        grep -E '^[[:space:]]*#[[:space:]]*(include|if|ifdef|ifndef|elif|else|endif)([^A-Za-z0-9_]|$)' "$OPS_ALL" 2>/dev/null \
            | grep -v '/gpu/' | while read -r line; do
            case "$line" in
                '#include'*|'# include'*) ;;
                *) echo "$line"; continue ;;
            esac
            skip=0
            for x in $1 $GPU_FILES; do
                case "$line" in *"/$x.cu\""*) skip=1 ;; esac
            done
            [ "$skip" -eq 0 ] && echo "$line"
        done | sed "s|\"\.\./libs/kuda/ops/|\"$OPS_SED/|"
    } > "$AGG"
}

# Both images are built under a temporary name and moved into place only on
# success, and a previous run's images are removed first: a failed run must
# never leave an older ops.cubin / ops_full.cubin behind (the default output
# dir is reused on every bring-up run).
rm -f "$OUT_DIR/ops.cubin" "$OUT_DIR/ops.cubin.tmp" "$OUT_DIR/ops_full.cubin" "$OUT_DIR/ops_full.cubin.tmp"

build_agg() {
    if $NVCC $NVCC_FLAGS -arch="$CUDA_ARCH" -cubin -I"$OPS" -o "$OUT_DIR/ops.cubin.tmp" "$AGG" \
            > "$OUT_DIR/logs/ops_llm.log" 2>&1 < /dev/null \
            && mv -f "$OUT_DIR/ops.cubin.tmp" "$OUT_DIR/ops.cubin"; then
        return 0
    fi
    rm -f "$OUT_DIR/ops.cubin.tmp"
    return 1
}

AGG_OK=0
DROPPED=""
gen_agg ""
echo "合併成單一檔案（llm 用）：$(grep -c '^#include' "$AGG") 個核心檔"
if [ ! -f "$OPS_ALL" ] || ! grep -q '^#include' "$AGG"; then
    # Never produce an empty ops.cubin: without ops_all.cu there is no list.
    echo "  失敗  找不到彙總順序檔 $OPS_ALL，或裡面沒有任何核心檔" | tee "$OUT_DIR/logs/ops_llm.log"
elif build_agg; then
    AGG_OK=1
    echo "  通過  $OUT_DIR/ops.cubin"
else
    # 第一次合併失敗。如果單獨編不過的只有「加速」與「其他」組的核心，
    # 就把它們拿掉再試一次：llm 缺了這些核心仍然能跑，只是走較慢的路徑。
    DROPPED="$(failed_list 加速)$(failed_list 其他)"
    DROPPED=$(echo "$DROPPED" | sed 's/\.cu//g')
    if [ "$REQ_FAIL" -eq 0 ] && [ -n "$(echo "$DROPPED" | tr -d ' ')" ]; then
        echo "  第一次合併失敗；拿掉單獨編不過的非必備核心後重試：$DROPPED"
        gen_agg "$DROPPED"
        if build_agg; then
            AGG_OK=1
            echo "  通過  $OUT_DIR/ops.cubin（$(grep -c '^#include' "$AGG") 個核心檔）"
        else
            echo "  失敗  記錄在 $OUT_DIR/logs/ops_llm.log"
        fi
    else
        DROPPED=""
        echo "  失敗  記錄在 $OUT_DIR/logs/ops_llm.log"
    fi
fi

# 純 GPU 核心都過時，再產生含全部核心的版本（和原本的 ops_all.cu 內容相同）。
if [ "$GPU_FAIL" -eq 0 ]; then
    if $NVCC $NVCC_FLAGS -arch="$CUDA_ARCH" -cubin -I"$OPS" -o "$OUT_DIR/ops_full.cubin.tmp" \
            "$OPS_ALL" > "$OUT_DIR/logs/ops_full.log" 2>&1 < /dev/null \
            && mv -f "$OUT_DIR/ops_full.cubin.tmp" "$OUT_DIR/ops_full.cubin"; then
        echo "  通過  $OUT_DIR/ops_full.cubin（含 ops/gpu/ 的核心）"
    else
        rm -f "$OUT_DIR/ops_full.cubin.tmp"
        echo "  失敗  ops_full.cubin（不影響 llm），記錄在 $OUT_DIR/logs/ops_full.log"
    fi
fi
echo

# ---- 5. 實驗模組 ops_x（不影響結束碼） ----
# Trial-compile every file of kuda/experimental/ops/manifest, then build one
# generated aggregate ops_x_all.cu (absolute #include paths, so FAKE_NVCC_FAIL
# can inject failures) into ops_x.cubin.  If the aggregate does not compile
# there is NO ops_x.cubin (the experimental code needs the complete module)
# and nothing is dropped and retried.  A file that fails its own trial compile
# while the aggregate compiles does not remove ops_x.cubin; it is named in the
# summary.  Never changes the exit code.
X_STATE=略過
X_NOTE=""
echo "實驗模組 ops_x（編不過不影響結束碼）："
if [ ! -d "$XOPS" ]; then
    X_NOTE="沒有 $XOPS"
    echo "  略過  $X_NOTE"
else
    XL="$X_OUT_DIR/logs_x"
    XT="$X_OUT_DIR/trial_x"
    if ! mkdir -p "$XL" "$XT"; then
        X_STATE=失敗
        X_NOTE="無法建立輸出目錄 $X_OUT_DIR"
        echo "  失敗  $X_NOTE"
    else
        # Keep these out of git even when X_OUT_DIR points into the tree (the
        # default under llm/build/ is ignored anyway).
        for line in '# 由 build_cubins_sm120.sh 產生' logs_x/ trial_x/ ops_x_all.cu ops_x.cubin; do
            if [ ! -f "$X_OUT_DIR/.gitignore" ] || ! grep -qxF "$line" "$X_OUT_DIR/.gitignore"; then
                printf '%s\n' "$line" >> "$X_OUT_DIR/.gitignore"
            fi
        done
        rm -f "$X_OUT_DIR/ops_x.cubin"
        # Files whose name breaks the naming rule (x_a-b.cu) are not kernel
        # files of the module: dropped with a notice, like their manifest lines.
        for f in "$XOPS"/x_*.cu; do
            [ -f "$f" ] || continue
            if printf '%s\n' "${f##*/}" | grep -Eq '^x_[A-Za-z0-9_]+\.cu$'; then
                echo "${f#"$XOPS"/}"
            else
                echo "  注意：$f 不符合命名規則（實驗核心檔要叫 x_<名稱>.cu），不採用（不編進 ops_x.cubin）" >&2
            fi
        done 2>&1 > "$XL/files.txt"
        if [ -f "$XOPS/manifest" ]; then
            XMAN="$XOPS/manifest"
        else
            XMAN="$XL/empty.manifest"
            : > "$XMAN"
            echo "  注意：找不到 $XOPS/manifest，改用目錄裡全部的 x_*.cu。"
        fi
        # Naming rule of the experimental module: kernel files are x_<name>.cu.
        # Other entries are dropped here with a notice (abi_check.sh fails on
        # them); the kept lines go to a filtered copy of the manifest.
        awk -v bad="$XL/manifest.bad" '{
            line = $0; sub(/#.*/, "", line); n = split(line, w, " ")
            if (n >= 2 && w[2] !~ /^x_[A-Za-z0-9_]+\.cu$/) {
                printf "第 %d 行的 %s 不符合命名規則（實驗核心檔要叫 x_<名稱>.cu），不採用\n", FNR, w[2] > bad
                next
            }
            print
        }' "$XMAN" > "$XL/manifest.checked"
        if [ -s "$XL/manifest.bad" ]; then
            sed "s|^|  注意：$XMAN |" "$XL/manifest.bad"
        fi
        rm -f "$XL/manifest.bad"
        XMAN="$XL/manifest.checked"
        classify "$XMAN" "$XL/files.txt" optional "" > "$XL/classes.txt"
        grep "^W$TAB" "$XL/classes.txt" | cut -f2- | sed 's/^/  注意：/'
        XUN=$(awk -F'\t' '$1 == "E" && $5 == "unclassified" { printf "%s ", $3 }' "$XL/classes.txt")
        if [ -n "$XUN" ] && [ -f "$XOPS/manifest" ]; then
            echo "  注意：manifest 沒有列到、但照樣編進模組的檔：$XUN"
        fi
        if ! grep -q "^E$TAB" "$XL/classes.txt"; then
            X_NOTE="$XOPS 裡沒有核心檔"
            echo "  略過  $X_NOTE"
        else
            trial_all "$XL/classes.txt" "$XOPS" "$XT" "$XL" "$XL/result.txt" 實驗
            # Aggregate: every file once, its dependencies before it.
            XAGG="$X_OUT_DIR/ops_x_all.cu"
            {
                echo "/* 由 build_cubins_sm120.sh 產生的實驗模組彙總檔。請勿手動編輯。 */"
                grep "^E$TAB" "$XL/classes.txt" | cut -f3,4 | tr "$TAB" ' ' |
                    awk -v dir="$XOPS" '{
                        for (i = 2; i <= NF; i++) emit($i)
                        emit($1)
                    }
                    function emit(f) {
                        if (f == "-" || (f in seen)) return
                        seen[f] = 1
                        printf "#include \"%s/%s\"\n", dir, f
                    }'
            } > "$XAGG"
            XFAILED=$(awk -F'\t' '$3 == "失敗" { printf "%s ", $2 }' "$XL/result.txt")
            echo "  合併成 ops_x.cubin：$(grep -c '^#include' "$XAGG") 個核心檔"
            if $NVCC $NVCC_FLAGS -arch="$CUDA_ARCH" -cubin -I"$XOPS" -o "$X_OUT_DIR/ops_x.cubin.tmp" "$XAGG" \
                    > "$XL/ops_x.log" 2>&1 < /dev/null \
                    && mv -f "$X_OUT_DIR/ops_x.cubin.tmp" "$X_OUT_DIR/ops_x.cubin"; then
                X_STATE=通過
                echo "  通過  $X_OUT_DIR/ops_x.cubin"
            else
                rm -f "$X_OUT_DIR/ops_x.cubin.tmp"
                X_STATE=失敗
                X_NOTE="記錄在 $XL/"
                echo "  失敗  沒有產生 ops_x.cubin，記錄在 $XL/ops_x.log"
            fi
            if [ -n "$XFAILED" ]; then
                X_NOTE="單獨編不過的：${XFAILED}（記錄在 $XL/）"
            fi
        fi
    fi
fi
echo

# ---- 摘要 ----
echo "== 摘要 =="
echo "  必備核心：通過 $(count 必備 通過)、失敗 $REQ_FAIL"
echo "  加速核心：通過 $(count 加速 通過)、失敗 $(count 加速 失敗)"
echo "  其他核心：通過 $(count 其他 通過)、失敗 $(count 其他 失敗)"
echo "  純 GPU 核心（llm 不需要）：通過 $(count 純GPU 通過)、失敗 $GPU_FAIL"

if [ "$(count 加速 失敗)" -gt 0 ]; then
    echo "  加速核心編不過的：$(failed_list 加速)（llm 會退回較慢的路徑；若是某些模型架構才要的核心，"
    echo "    那些架構會無法載入，見 kernels.manifest 的註解）"
fi
if [ "$GPU_FAIL" -gt 0 ]; then
    echo "  純 GPU 核心編不過的：$(failed_list 純GPU)（不影響 llm）"
fi
DEP_FAILED=$(dep_failed_list)
if [ -n "$DEP_FAILED" ]; then
    echo "  因為相依檔編不過而沒有試編的：$DEP_FAILED"
fi
if [ -n "$UNCLASSIFIED" ]; then
    echo "  未分類（清單沒有列）的核心檔：${UNCLASSIFIED}（請補進 kernels.manifest）"
fi
if [ -n "$NOT_IN_ALL" ]; then
    echo "  只試編、沒有放進 ops.cubin 的檔（ops_all.cu 沒有引入）：$NOT_IN_ALL"
fi
case $X_STATE in
    通過)
        echo "  實驗模組 ops_x（不影響結束碼）：通過，$X_OUT_DIR/ops_x.cubin"
        # Where llm_x looks for it without --module (llm_x.c x_module_path):
        # next to the stable cubin, then llm/build/cubin_<arch>/ when the
        # stable cubin lies in kuda/cubin/<arch>/.  Directories are compared
        # resolved (same_dir), so a relative OUT_DIR or a trailing slash that
        # names the default place counts as the default place.
        if same_dir "$X_OUT_DIR" "$OUT_DIR" ||
           { same_dir "$X_OUT_DIR" "$PROJS/llm/build/cubin_$CUDA_ARCH" && same_dir "$OUT_DIR" "$KUDA/cubin/$CUDA_ARCH"; }; then
            echo "    llm_x ce 的 --cubin 指向 $OUT_DIR 時，不給 --module 也會在這裡找到它；"
        else
            echo "    它不在 llm_x 預設會找的位置（--cubin 的目錄、或 llm/build/cubin_<架構>/），llm_x ce 要用 --module 指定；"
        fi
        echo "    selftest 與 bench 一律要用 --module $X_OUT_DIR/ops_x.cubin 指定。"
        [ -z "$X_NOTE" ] || echo "    注意：合併編譯通過，但有核心檔$X_NOTE"
        ;;
    失敗) echo "  實驗模組 ops_x（不影響結束碼）：失敗，沒有產生 ops_x.cubin。$X_NOTE" ;;
    *)    echo "  實驗模組 ops_x（不影響結束碼）：略過（$X_NOTE）" ;;
esac

if [ "$AGG_OK" -eq 1 ]; then
    echo
    echo "結論：可以進行下一步。把這個檔交給 llm："
    echo "    $OUT_DIR/ops.cubin"
    if [ -n "$(echo "$DROPPED" | tr -d ' ')" ]; then
        echo "註：ops.cubin 不含這些編不過的非必備核心：${DROPPED}。llm 會退回較慢的路徑，速度會受影響。"
    fi
    if [ "$REQ_FAIL" -gt 0 ]; then
        # 單獨編不過但合併後編得過，代表那個檔依賴別的檔先被引入（清單少寫了相依檔）。
        echo "註：有 $REQ_FAIL 個必備核心單獨編不過（$(failed_list 必備)），但合併後編得過，以合併的結果為準。"
    fi
    exit 0
fi

echo
if [ "$REQ_FAIL" -gt 0 ]; then
    echo "結論：有必備核心在 $CUDA_ARCH 上編不過：$(failed_list 必備)" >&2
    echo "請看 $OUT_DIR/logs/ 底下同名的 .log。如果訊息指向行內 PTX（mma、cp.async 等指令），" >&2
    echo "代表這個架構不支援該指令，要改寫那個核心。" >&2
    exit 1
fi
echo "結論：必備核心逐檔都編得過，但合併成單一檔時失敗。請看 $OUT_DIR/logs/ops_llm.log。" >&2
exit 3
