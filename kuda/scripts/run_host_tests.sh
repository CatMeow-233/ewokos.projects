#!/bin/sh
# Build and run the KUDA host tests on the CPU sim backend: the 46-API M0
# conformance suite plus the graph suite.  No EwokOS cross-toolchain or GPU
# hardware needed.
set -eu

cd "$(dirname "$0")/.."
CC="${CC:-cc}"
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/kuda-m0-host-XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT INT TERM

CFLAGS="-std=c11 -D_POSIX_C_SOURCE=200809L -O2 -Wall -Wextra -Iinclude -Ilibs/kuda/include -Ilibs/kuda/src"
# KUDA_SANITIZE=1 builds both suites with ASan+UBSan: the functional run
# passes on freed-but-still-readable memory, so a plain run cannot see a
# use-after-free in a teardown path.
LDFLAGS=""
if [ "${KUDA_SANITIZE:-0}" != "0" ]; then
    CFLAGS="$CFLAGS -g -fno-omit-frame-pointer -fsanitize=address,undefined"
    LDFLAGS="-fsanitize=address,undefined"
fi
UNITS="api module mem launch stream occupancy graph backend_sim bsp_default cubin fatbin kfatbin qmd"

OBJS=""
for unit in $UNITS; do
    obj="$BUILD_DIR/$unit.o"
    $CC $CFLAGS -c "libs/kuda/src/$unit.c" -o "$obj"
    OBJS="$OBJS $obj"
done

ar rcs "$BUILD_DIR/libkuda.a" $OBJS
$CC $CFLAGS tests/host/test_m0_conformance.c "$BUILD_DIR/libkuda.a" $LDFLAGS -lm -o "$BUILD_DIR/test_m0_conformance"
$CC $CFLAGS tests/host/test_graph.c "$BUILD_DIR/libkuda.a" $LDFLAGS -lm -o "$BUILD_DIR/test_graph"
"$BUILD_DIR/test_m0_conformance" --module cubin/vectorAdd.sm_87.cubin \
    --fatbin cubin/vectorAdd.fatbin --kfatbin cubin/ops.kfatbin "$@"
exec "$BUILD_DIR/test_graph"
