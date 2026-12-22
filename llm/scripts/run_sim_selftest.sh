#!/bin/sh
# Host CPU simulation through real CUDA operator images or the C descriptor
# (LLM_SIM_OPS=1). With no arguments, test the staged cubin and fatbin.
set -eu
scripts=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
images="$scripts/../../kuda/cubin"
if [ "$#" -eq 0 ]; then
    set -- "$images/ops.cubin"
    if [ -z "${LLM_SIM_OPS:-}" ] && [ -f "$images/ops.fatbin" ]; then
        set -- "$@" "$images/ops.fatbin"
    fi
fi
if [ -z "${LLM_SIM_OPS:-}" ]; then
    for image do
        if [ ! -f "$image" ]; then
            echo "Missing operator image $image. Run kuda/scripts/build_cubins.sh first." >&2
            exit 2
        fi
    done
fi
# Resolve relative paths before moving synthetic GGUF generation to temp.
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
"$scripts/build_host_llm.sh" "$work/llm"
status=0
for image do
    case "$image" in /*) ;; *) image="$PWD/$image" ;; esac
    (cd "$work" && ./llm --selftest "$image") || status=$?
done
exit "$status"
