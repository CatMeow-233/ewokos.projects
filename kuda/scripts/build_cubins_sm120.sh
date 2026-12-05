#!/bin/sh
# build_cubins_sm120.sh - 用官方 nvcc 把 KUDA 的核心試編成 sm_120（RTX 50 系列）的 cubin。
#
# 這支腳本回答一個問題：ops/*.cu 裡的核心（尤其是用行內 PTX 寫的整數張量核心指令）
# 在 sm_120 上能不能編過。這是「llm 能不能直接在 RTX 5090 上跑」的第一道關卡，
# 拿到機器後先跑它，大約幾分鐘就有答案。
#
# 做四件事：
#   1. 檢查工具鏈認不認得目標架構（認不得是工具鏈太舊，不是核心的問題）。
#   2. 逐檔試編，分三組回報：
#        必備   llm 引擎少了就不能啟動的核心
#        加速   llm 有用到但缺了會自動退回較慢路徑的核心
#        其他   ops_all.cu 裡 llm 用不到的核心
#   3. 另外試編 ops/gpu/ 底下三個純 GPU 效能核心。llm 不需要它們，編不過不算數。
#   4. 產生 llm 要載入的單一檔案 ops.cubin（不含 ops/gpu/ 的三個檔）。
#      如果有「加速」或「其他」組的核心編不過，會把它們拿掉再合併一次。
#      三個 gpu 檔也都編得過時，再多產生一份含全部核心的 ops_full.cubin。
#
# 可以用環境變數調整：
#   NVCC        nvcc 的指令（預設 nvcc；可以帶參數，例如 "ccache nvcc"）
#   CUDA_ARCH   目標架構（預設 sm_120）
#   OUT_DIR     輸出目錄（預設 projects/kuda/cubin/<架構>）
#   NVCC_FLAGS  額外傳給 nvcc 的參數
#
# 結束碼：
#   0  ops.cubin 已產生，可以進行下一步
#   1  有必備核心編不過
#   2  工具鏈有問題：找不到 nvcc，或它不認得目標架構
#   3  必備核心逐檔都過，但合併成單一檔時失敗
#
# 不會改動既有的 cubin/ops.cubin（那是 sm_87 的版本）。
# 輸出目錄裡只有 ops.cubin 與 ops_full.cubin 值得提交；腳本會在那裡放一份 .gitignore 擋掉其餘產物。

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
KUDA=$(dirname "$SCRIPT_DIR")
OPS="$KUDA/libs/kuda/ops"
NVCC=${NVCC:-nvcc}
CUDA_ARCH=${CUDA_ARCH:-sm_120}
OUT_DIR=${OUT_DIR:-$KUDA/cubin/$CUDA_ARCH}
NVCC_FLAGS=${NVCC_FLAGS:-}

# ---- 核心分組（依 projects/llm/libs/engine/src/llm.c 取得核心函式的方式） ----
# 必備：llm.c 用 CHECK(kuModuleGetFunction(...)) 取得，缺一個引擎就直接結束。
REQUIRED="rmsnorm gemv silu vec_add vec_mul rope_scaled rope_neox_scaled rope_neox attention_decode_gqa q4k_gemv q6k_gemv q4k_row q6k_row"
# 加速：llm.c 的可選核心表，缺了會設成 NULL 並退回分開的慢路徑。
OPTIONAL="add_rmsnorm silu_mul rope_qk q46k_gemv gemv_an argmax_f32 gelu"
# 其他：ops_all.cu 有、llm 沒用到。
OTHER="gemm layernorm softmax rope attention_decode"
# 純 GPU 效能核心：llm 不需要。
GPU_ONLY="tiled_gemm wmma_gemm tf32rate_gemm"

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
if ! $NVCC --version > "$OUT_DIR/logs/nvcc_version.log" 2>&1; then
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
        > "$OUT_DIR/logs/_probe.log" 2>&1; then
    echo
    echo "工具鏈不認得 ${CUDA_ARCH}，或無法產生 cubin。這是工具鏈的問題，不是核心的問題。" >&2
    echo "sm_120 需要 CUDA Toolkit 12.8 以上，建議 13.x。nvcc 的訊息：" >&2
    sed 's/^/    /' "$OUT_DIR/logs/_probe.log" | tail -5 >&2
    exit 2
fi
echo "工具鏈認得 ${CUDA_ARCH}。"
echo

# ---- 2、3. 逐檔試編 ----
# try_one <分組名稱> <相對於 ops/ 的路徑，不含 .cu>
# 結果記在 $OUT_DIR/logs/result.txt，每行：分組<TAB>檔名<TAB>通過或失敗
: > "$OUT_DIR/logs/result.txt"
try_one() {
    group=$1
    rel=$2
    name=$(basename "$rel")
    if $NVCC $NVCC_FLAGS -arch="$CUDA_ARCH" -cubin -I"$OPS" \
            -o "$OUT_DIR/trial/$name.cubin" "$OPS/$rel.cu" \
            > "$OUT_DIR/logs/$name.log" 2>&1; then
        status=通過
    else
        status=失敗
    fi
    printf '%s\t%s\t%s\n' "$group" "$rel.cu" "$status" >> "$OUT_DIR/logs/result.txt"
    printf '  %s  [%s] %s\n' "$status" "$group" "$rel.cu"
}

echo "逐檔試編："
for k in $REQUIRED; do try_one 必備 "$k"; done
for k in $OPTIONAL; do try_one 加速 "$k"; done
for k in $OTHER;    do try_one 其他 "$k"; done
for k in $GPU_ONLY; do try_one 純GPU "gpu/$k"; done
echo

# 用 awk 以 TAB 分欄比對，避免在樣式裡寫死 TAB 字元。
count() { awk -F'\t' -v g="$1" -v s="$2" '$1 == g && $3 == s { n++ } END { print n + 0 }' "$OUT_DIR/logs/result.txt"; }
failed_list() { awk -F'\t' -v g="$1" '$1 == g && $3 == "失敗" { printf "%s ", $2 }' "$OUT_DIR/logs/result.txt"; }

REQ_FAIL=$(count 必備 失敗)
GPU_FAIL=$(count 純GPU 失敗)

# ---- 4. 合併成 llm 要載入的單一檔案 ----
# nvcc -cubin 一次只吃一個輸入檔，llm 也只載入一個模組檔，
# 所以照 scripts/ops_all.cu 的順序產生一份彙總檔，但拿掉 ops/gpu/ 的三個檔。
AGG="$OUT_DIR/ops_llm.cu"

# gen_agg <要排除的核心名稱，以空白分隔>：產生彙總檔。
gen_agg() {
    {
        echo "/* 由 build_cubins_sm120.sh 產生的彙總檔（不含純 GPU 效能核心）。請勿手動編輯。 */"
        grep '^#include' "$SCRIPT_DIR/ops_all.cu" | grep -v '/gpu/' | while read -r line; do
            skip=0
            for x in $1; do
                case "$line" in *"/$x.cu\""*) skip=1 ;; esac
            done
            [ "$skip" -eq 0 ] && echo "$line"
        done | sed "s|\"\.\./libs/kuda/ops/|\"$OPS/|"
    } > "$AGG"
}

build_agg() {
    $NVCC $NVCC_FLAGS -arch="$CUDA_ARCH" -cubin -I"$OPS" -o "$OUT_DIR/ops.cubin" "$AGG" \
        > "$OUT_DIR/logs/ops_llm.log" 2>&1
}

AGG_OK=0
DROPPED=""
gen_agg ""
echo "合併成單一檔案（llm 用）：$(grep -c '^#include' "$AGG") 個核心檔"
if build_agg; then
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

# 三個 gpu 檔都過時，再產生含全部核心的版本（和原本的 ops_all.cu 內容相同）。
if [ "$GPU_FAIL" -eq 0 ]; then
    if $NVCC $NVCC_FLAGS -arch="$CUDA_ARCH" -cubin -I"$OPS" -o "$OUT_DIR/ops_full.cubin" \
            "$SCRIPT_DIR/ops_all.cu" > "$OUT_DIR/logs/ops_full.log" 2>&1; then
        echo "  通過  $OUT_DIR/ops_full.cubin（含 ops/gpu/ 的三個核心）"
    else
        echo "  失敗  ops_full.cubin（不影響 llm），記錄在 $OUT_DIR/logs/ops_full.log"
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
    echo "  加速核心編不過的：$(failed_list 加速)（llm 會自動退回較慢的路徑）"
fi
if [ "$GPU_FAIL" -gt 0 ]; then
    echo "  純 GPU 核心編不過的：$(failed_list 純GPU)（不影響 llm）"
fi

if [ "$AGG_OK" -eq 1 ]; then
    echo
    echo "結論：可以進行下一步。把這個檔交給 llm："
    echo "    $OUT_DIR/ops.cubin"
    if [ -n "$(echo "$DROPPED" | tr -d ' ')" ]; then
        echo "註：ops.cubin 不含這些編不過的非必備核心：${DROPPED}。llm 會退回較慢的路徑，速度會受影響。"
    fi
    if [ "$REQ_FAIL" -gt 0 ]; then
        # 單獨編不過但合併後編得過，代表那個檔依賴別的檔先被引入。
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
