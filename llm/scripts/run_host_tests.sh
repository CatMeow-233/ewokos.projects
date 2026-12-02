#!/bin/sh
# Host tests for projects/llm: unified tokenizer vs the Llama-3 and Qwen3
# golden fixture sets (borrowed from projects/llama and projects/qwen), a
# synthetic SPM vocab test, and Gemma4 raw UTF-8 BPE against its real GGUF.
# No EwokOS toolchain needed.
set -e
cd "$(dirname "$0")/.."
LLM_ROOT=$(pwd)
PROJS=$(dirname "$LLM_ROOT")
CC=${CC:-cc}
CFLAGS="-std=c99 -Wall -Wextra -O2 -Iinclude"
TOK_SRC="libs/tok/src/tok.c libs/gguf/src/gguf.c libs/gguf/src/dequant.c"

$CC $CFLAGS -I"$PROJS/llama/tests/host" \
    -DTOK_STYLE=TOK_CHAT_LLAMA3 -DVOCAB_EXPECT=128256 \
    '-DMODEL_DEFAULT="/Users/tony/work/models/llama-3.2-1b-instruct/Llama-3.2-1B-Instruct-Q4_K_M.gguf"' \
    tests/host/test_tok.c $TOK_SRC -lm -o tests/host/test_tok_llama
tests/host/test_tok_llama "$@"

$CC $CFLAGS -I"$PROJS/qwen/tests/host" \
    -DTOK_STYLE=TOK_CHAT_CHATML -DVOCAB_EXPECT=151936 \
    '-DMODEL_DEFAULT="/Users/tony/work/models/qwen3-4b-instruct-2507/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"' \
    tests/host/test_tok.c $TOK_SRC -lm -o tests/host/test_tok_qwen
tests/host/test_tok_qwen

$CC $CFLAGS tests/host/test_tok_spm.c $TOK_SRC -lm -o tests/host/test_tok_spm
tests/host/test_tok_spm

$CC $CFLAGS tests/host/test_tok_gemma4.c $TOK_SRC -lm -o tests/host/test_tok_gemma4
tests/host/test_tok_gemma4 \
    "${GEMMA4_MODEL:-/Users/tony/work/nfs-orin/gemma-4-E4B-it-Q4_K_M.gguf}"