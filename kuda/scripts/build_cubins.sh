#!/bin/sh
# Build the sm_87 operator images with NVIDIA nvcc.
# Usage: NVCC=/path/to/nvcc build_cubins.sh [output-directory]
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out=${1:-"$root/cubin"}
nvcc=${NVCC:-nvcc}
mkdir -p "$out"
"$nvcc" -arch=sm_87 -cubin -o "$out/ops.cubin" "$root/scripts/ops_all.cu"
"$nvcc" -arch=sm_87 -fatbin -o "$out/ops.fatbin" "$root/scripts/ops_all.cu"

# Some checkouts include vectorAdd and parser fixtures.
vector="$root/bin/vectorAdd/vectorAdd.cu"
if [ -f "$vector" ]; then
    "$nvcc" -arch=sm_87 -cubin -o "$out/vectorAdd.sm_87.cubin" "$vector"
    "$nvcc" -arch=sm_87 -fatbin -o "$out/vectorAdd.fatbin" "$vector"
fi
if [ -d "$root/tests/fixtures" ]; then
    fixtures="${KUDA_FIXTURE_OUT:-"${1:+$out/fixtures}"}"
    fixtures=${fixtures:-"$root/tests/fixtures"}
    mkdir -p "$fixtures"
    "$nvcc" -arch=sm_87 -fatbin -Xfatbin -compress-all \
        -o "$fixtures/ops_compressed.fatbin" "$root/scripts/ops_all.cu"
    for name in abi_probe reloc_probe; do
        source="$root/tests/fixtures/$name.cu"
        if [ -f "$source" ]; then
            "$nvcc" -arch=sm_87 -cubin -o "$fixtures/$name.sm_87.cubin" "$source"
        fi
    done
fi
