#!/bin/sh
# Host selftest for projects/vLLM: builds _torch (torch subset + KUDA CPU
# sim, the PyTorch run_host_selftest.sh idiom) and _vllm (llm's gguf/tok
# libs) as shared modules for the host python3, generates the tiny
# fixtures, then runs the engine/unit tests against the pure-Python vllm
# package.  No EwokOS toolchain needed.
#
# PYTHON overrides the interpreter (needs >= 3.10; the modules use the
# same C API surface as the 3.12 static port).
set -e
cd "$(dirname "$0")/.."
. scripts/build_host_modules.sh

"$PY" scripts/make_fixtures.py
exec "$PY" -m unittest discover -s tests -p "test_*.py" -v