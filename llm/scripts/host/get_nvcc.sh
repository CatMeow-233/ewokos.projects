#!/bin/sh
# get_nvcc.sh - 在你指定的目錄裡建一個獨立的 Python 環境，從 PyPI 安裝 NVIDIA 的 CUDA 編譯器套件，
#               讓沒有 CUDA Toolkit 的機器也能跑 sass_audit_sm120.sh 與 build_cubins_sm120.sh。
#
# 用法：
#   sh llm/scripts/host/get_nvcc.sh <目錄>       建立環境並安裝（目錄不存在或是空的，或是這支腳本之前建的）
#   sh llm/scripts/host/get_nvcc.sh --list       只列出會安裝的套件與版本，不下載
#   sh llm/scripts/host/get_nvcc.sh -h
#
# 請先知道：
#   - 這會從 PyPI 下載 NVIDIA 的軟體（約數百 MB），它們依 NVIDIA 自己的授權條款
#     （NVIDIA CUDA Toolkit EULA）發佈；使用前請自行閱讀並同意。安裝完的授權檔在
#     <目錄> 底下各套件的 *.dist-info 目錄裡。
#   - 只裝編譯工具（nvcc、ptxas、cuobjdump、nvdisasm 與它們需要的標頭），不裝驅動，
#     不需要顯卡，也不能用來執行 GPU 程式。
#   - 只寫進 <目錄>；拒絕位在 projects 檢出裡面的目錄（包括 llm/build/）。不會改你的 shell 設定，
#     最後印出要自己執行的那一行 export PATH=…。
#   - 只有你親自執行它時才會下載；其他腳本不會呼叫它。
#
# 版本固定為下面 PKGS 的版本（nvcc 13.5.79，這套版本確認過能把 KUDA 的 56 個核心檔編成 sm_120）。
# 要別的版本：改 PKGS 或用環境變數 GET_NVCC_PKGS（以空白分隔的「套件==版本」）。
# 需要：python3（3.8 以上，含 venv 模組）與能連到 PyPI 的網路（pip 會照 PIP_INDEX_URL 等設定）。
#
# 結束碼：0 安裝完成（或 --list）；1 安裝失敗；2 用法錯誤或目錄不能用。

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$SCRIPT_DIR/../../.." && pwd -P)
MARK=.get_nvcc

PKGS_DEFAULT='nvidia-cuda-nvcc==13.5.79.post1
nvidia-cuda-crt==13.5.79
nvidia-cuda-runtime==13.5.76
nvidia-nvvm==13.5.79
nvidia-cuda-cccl==13.3.5.0.6
nvidia-cuda-cuobjdump==13.5.76
nvidia-cuda-nvdisasm==13.5.76'
PKGS=${GET_NVCC_PKGS:-$PKGS_DEFAULT}

usage() {
    sed -n '2,/^$/s/^# \{0,1\}//p' "$SCRIPT_DIR/get_nvcc.sh"
}

case ${1:-} in
    -h|--help) usage; exit 0 ;;
    --list)
        echo "會安裝的套件（PyPI，NVIDIA 授權）："
        for p in $PKGS; do echo "  $p"; done
        exit 0 ;;
    ''|-*) echo "用法：sh $0 <目錄>（說明：sh $0 --help）" >&2; exit 2 ;;
esac
[ $# -eq 1 ] || { echo "只接受一個參數：安裝目錄（說明：sh $0 --help）" >&2; exit 2; }
DEST=$1

# ---- target directory ----------------------------------------------------------
# Resolve the target without creating anything: nearest existing ancestor
# (symlinks resolved) plus the part that does not exist yet.
case $DEST in
    /*) ABS=$DEST ;;
    *) ABS=$PWD/$DEST ;;
esac
P=$ABS
REST=
while [ ! -d "$P" ]; do
    case $(basename "$P") in
        ..|.) echo "目錄名稱裡不存在的部分不能有「.」或「..」：$DEST" >&2; exit 2 ;;
    esac
    REST=/$(basename "$P")$REST
    P=$(dirname "$P")
done
REAL=$(cd "$P" && pwd -P)$REST
REAL=${REAL%/}
case $REAL/ in
    "$PROJS"/*)
        echo "$REAL 在 projects 檢出（$PROJS）裡面；工具鏈不能放進檢出，請指定檢出以外的目錄。" >&2
        exit 2 ;;
esac
if [ -e "$REAL" ] && [ ! -d "$REAL" ]; then
    echo "$REAL 已經存在，而且不是目錄。" >&2
    exit 2
fi
if [ -d "$REAL" ] && [ ! -f "$REAL/$MARK" ] && [ -n "$(ls -A "$REAL" 2> /dev/null)" ]; then
    echo "$REAL 不是空目錄，也不是這支腳本之前建的環境；請指定新的或空的目錄。" >&2
    exit 2
fi
mkdir -p "$REAL" || { echo "無法建立 $REAL" >&2; exit 2; }
DEST=$REAL

echo "== 安裝 NVIDIA CUDA 編譯器（PyPI）=="
echo "   目錄：$DEST"
echo "   這會下載 NVIDIA 的軟體，依 NVIDIA 自己的授權條款（CUDA Toolkit EULA）使用；不需要顯卡。"
for p in $PKGS; do echo "     $p"; done

# ---- python ----------------------------------------------------------------------
PY=${PYTHON:-python3}
if ! command -v "$PY" > /dev/null 2>&1; then
    echo "找不到 $PY；需要 python3（3.8 以上，含 venv 模組）。" >&2
    exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2> /dev/null; then
    echo "$PY 太舊，需要 3.8 以上。" >&2
    exit 1
fi
if [ ! -x "$DEST/bin/python" ]; then
    if ! "$PY" -m venv "$DEST" > "$DEST/venv.log" 2>&1; then
        echo "建立 Python 環境失敗（$PY -m venv；Debian／Ubuntu 要另外裝 python3-venv）。訊息：" >&2
        tail -3 "$DEST/venv.log" >&2
        exit 1
    fi
fi
: > "$DEST/$MARK"
echo "pip 安裝中（記錄：$DEST/pip.log）…"
# shellcheck disable=SC2086
if ! "$DEST/bin/python" -m pip install --disable-pip-version-check --no-input $PKGS \
        > "$DEST/pip.log" 2>&1 < /dev/null; then
    echo "pip 安裝失敗。最後幾行：" >&2
    tail -5 "$DEST/pip.log" >&2
    exit 1
fi

# ---- locate and check ------------------------------------------------------------
NVCC=$(find "$DEST/lib" -path '*/site-packages/nvidia/*/bin/nvcc' -type f 2> /dev/null | head -1)
if [ -z "$NVCC" ]; then
    echo "安裝完成，卻找不到 nvcc（套件的目錄結構變了？）。請看 $DEST/pip.log。" >&2
    exit 1
fi
BIN=$(dirname "$NVCC")
for t in ptxas cuobjdump nvdisasm; do
    [ -x "$BIN/$t" ] || echo "注意：$BIN 裡沒有 $t。" >&2
done
if ! VER=$("$NVCC" --version 2>&1 | grep -i release); then
    echo "nvcc 裝好了，但執行「$NVCC --version」失敗。" >&2
    exit 1
fi
printf '%s\n' "$BIN" > "$DEST/$MARK"
echo
echo "完成：$VER"
echo "把 nvcc 加進 PATH（只影響目前的 shell）："
echo "    export PATH=\"$BIN:\$PATH\""
echo "然後就可以執行："
echo "    sh llm/scripts/host/sass_audit_sm120.sh"
echo "要移除，刪掉整個 $DEST 目錄即可。"
exit 0
