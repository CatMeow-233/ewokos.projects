#!/bin/sh
# Build and run the libkuda host unit tests with the host compiler (no EwokOS
# toolchain needed): cubin parser + parameter packing + QMD v3.0 bit packing,
# plus the cubin->QMD dry-run pipeline check when the nvcc-built sm_87 cubins
# are present (scripts/build_cubins.sh).
set -e
cd "$(dirname "$0")/.."
OUT=tests/host_test.bin
cc -std=c99 -Wall -Wextra -O2 \
   -Iinclude -Ilibs/kuda/src \
   tests/host_test.c libs/kuda/src/cubin.c libs/kuda/src/qmd.c \
   -o "$OUT"
"$OUT" tests/fixtures/kudatest.sm_75.cubin
if [ -f cubin/ops.cubin ]; then
    cc -std=c99 -Wall -Wextra -O2 \
       -Iinclude -Ilibs/kuda/src \
       tests/qmd_test.c libs/kuda/src/cubin.c libs/kuda/src/qmd.c \
       libs/kuda/src/ga10b.c \
       -o tests/qmd_test.bin
    tests/qmd_test.bin cubin/ops.cubin
else
    echo "qmd_test: SKIP (cubin/ops.cubin absent; run scripts/build_cubins.sh)"
fi
if [ -f cubin/ops.fatbin ]; then
    cc -std=c99 -Wall -Wextra -O2 \
       -Iinclude -Ilibs/kuda/src \
       tests/fatbin_test.c libs/kuda/src/cubin.c libs/kuda/src/fatbin.c \
       -o tests/fatbin_test.bin
    tests/fatbin_test.bin
else
    echo "fatbin_test: SKIP (cubin/ops.fatbin absent; run scripts/build_cubins.sh)"
fi