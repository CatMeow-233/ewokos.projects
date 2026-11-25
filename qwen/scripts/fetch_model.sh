#!/bin/sh
# Fetch Qwen3-4B-Instruct-2507 GGUF weights + config for Orin Nano testing.
# Weights live OUTSIDE the repo (never committed).  Resumable; sha256 verified
# against the HuggingFace LFS oid.
#
#   sh scripts/fetch_model.sh                 # Q4_K_M (~2.33 GiB)
#   QUANT=Q6_K sh scripts/fetch_model.sh      # other quant
#   MODEL_DIR=/path sh scripts/fetch_model.sh
set -eu

REPO=unsloth/Qwen3-4B-Instruct-2507-GGUF
QUANT="${QUANT:-Q4_K_M}"
MODEL_DIR="${MODEL_DIR:-$HOME/work/models/qwen3-4b-instruct-2507}"
FILE="Qwen3-4B-Instruct-2507-${QUANT}.gguf"
URL="https://huggingface.co/${REPO}/resolve/main/${FILE}"

mkdir -p "$MODEL_DIR"
echo "fetching $FILE -> $MODEL_DIR"
curl -L -C - --retry 5 --retry-delay 3 -o "$MODEL_DIR/$FILE" "$URL"

EXPECTED=$(curl -sL "https://huggingface.co/api/models/${REPO}/tree/main" | python3 -c "
import json, sys
for f in json.load(sys.stdin):
    if f['path'] == '$FILE':
        print(f['lfs']['oid'])
        break
")
if [ -z "$EXPECTED" ]; then
	echo "error: cannot get sha256 for $FILE from HF API" >&2
	exit 1
fi
if command -v sha256sum >/dev/null 2>&1; then
	ACTUAL=$(sha256sum "$MODEL_DIR/$FILE" | awk '{print $1}')
else
	ACTUAL=$(shasum -a 256 "$MODEL_DIR/$FILE" | awk '{print $1}')
fi
if [ "$EXPECTED" != "$ACTUAL" ]; then
	echo "sha256 MISMATCH: expected $EXPECTED got $ACTUAL" >&2
	exit 1
fi
echo "sha256 OK: $ACTUAL"

curl -sL --retry 3 -o "$MODEL_DIR/config.json" \
	"https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/main/config.json"
# tokenizer files for scripts/gen_bpe_fixtures.py (golden BPE fixtures)
curl -sL --retry 3 -o "$MODEL_DIR/tokenizer.json" \
	"https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/main/tokenizer.json"
curl -sL --retry 3 -o "$MODEL_DIR/tokenizer_config.json" \
	"https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/main/tokenizer_config.json"
echo "done: $MODEL_DIR/$FILE ($(wc -c < "$MODEL_DIR/$FILE") bytes)"