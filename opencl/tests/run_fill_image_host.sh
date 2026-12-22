#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 /path/to/ewokos" >&2
    exit 2
fi

opencl_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
lib_src="$opencl_dir/libs/opencl/src"
ewoksys_headers="$1/system/basic/libc/libewoksys/ewoksys/include"
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT

# CPU source list from opencl/libs/opencl/Makefile.
"${CC:-cc}" -std=gnu99 -O2     -I"$opencl_dir/include" -I"$lib_src" -I"$lib_src/clc" -I"$ewoksys_headers"     "$lib_src"/api/*.c "$lib_src"/runtime/*.c "$lib_src"/clc/*.c "$lib_src"/cpu/*.c     "$opencl_dir/tests/host_clock.c" "$opencl_dir/tests/fill_image.c"     -lm -o "$build_dir/fill_image"
"$build_dir/fill_image"
