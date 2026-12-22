#!/bin/sh
# build_lib.sh - 建置 kuda-cuda，並打包成連結 llm 用的 libkuda_cuda_rs.a。
#
# 用法：sh llm/experimental/rust/kuda-cuda/build_lib.sh <輸出目錄> [cargo 的其他參數...]
#   例：sh .../build_lib.sh llm/build/linux_5090/rust
#       sh .../build_lib.sh <目錄> --features fault-inject   （反向驗證用，正式建置不要加）
#
# 產出：<輸出目錄>/libkuda_cuda_rs.a，只有 24 個 ku* 是全域符號（Rust 標準函式庫的符號都改成區域符號，
#       所以可以和其他 Rust 靜態函式庫一起連結）。cargo 的中間產物在 <輸出目錄>/target。
# 連結：cc <引擎的目的檔> <輸出目錄>/libkuda_cuda_rs.a -ldl -lm -lpthread
#       （不需要 -lcuda：libcuda.so.1 在執行時載入，位置可用 KUDA_RS_LIBCUDA 指定）
#
# 環境變數：JOBS（cargo 的平行工作數，預設 2）
# 結束碼：0 成功；1 建置或打包失敗；2 用法錯誤；4 缺少 cargo 或 binutils（ld、objcopy、nm、ar）。

set -u
if [ $# -lt 1 ]; then
    echo "用法：sh $0 <輸出目錄> [cargo 的其他參數...]" >&2
    exit 2
fi
OUTD=$1
shift
CRATE=$(cd "$(dirname "$0")" && pwd)
WS=$(dirname "$CRATE")
JOBS=${JOBS:-2}

missing=
for t in cargo ld objcopy nm ar; do
    command -v $t > /dev/null 2>&1 || missing="$missing $t"
done
if [ -n "$missing" ]; then
    echo "略過：缺少$missing，無法建置 kuda-cuda" >&2
    exit 4
fi
mkdir -p "$OUTD" || { echo "無法建立 $OUTD" >&2; exit 1; }
OUTD=$(cd "$OUTD" && pwd)

if ! CARGO_TARGET_DIR="$OUTD/target" cargo build --offline --release -j "$JOBS" -p kuda-cuda \
        --manifest-path "$WS/Cargo.toml" "$@"; then
    echo "kuda-cuda 建置失敗" >&2
    exit 1
fi
IN=$OUTD/target/release/libkuda_cuda.a
T=$OUTD/pack
mkdir -p "$T"
rm -f "$T/all.o" "$T/keep.txt" "$T/kuda_cuda_rs.o"
# One relocatable object; then every global symbol except ku* becomes local.
if ! ld -r --whole-archive "$IN" -o "$T/all.o"; then
    echo "打包失敗（ld -r）" >&2
    exit 1
fi
nm -g --defined-only "$T/all.o" | awk '$3 ~ /^ku[A-Z]/ { print $3 }' | sort -u > "$T/keep.txt"
if [ "$(wc -l < "$T/keep.txt" | tr -d ' ')" -ne 24 ]; then
    echo "打包失敗：預期 24 個 ku* 符號，找到 $(wc -l < "$T/keep.txt" | tr -d ' ') 個" >&2
    exit 1
fi
if ! objcopy --keep-global-symbols="$T/keep.txt" "$T/all.o" "$T/kuda_cuda_rs.o"; then
    echo "打包失敗（objcopy）" >&2
    exit 1
fi
rm -f "$OUTD/libkuda_cuda_rs.a"
ar rcs "$OUTD/libkuda_cuda_rs.a" "$T/kuda_cuda_rs.o" || exit 1
rm -f "$T/all.o"
echo "$OUTD/libkuda_cuda_rs.a"
