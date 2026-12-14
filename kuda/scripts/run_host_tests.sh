#!/bin/sh
# Build and run the 46-API KUDA M0 conformance tests on the host CPU sim backend.
# No EwokOS cross-toolchain or GPU hardware needed.
set -eu

cd "$(dirname "$0")/.."
CC="${CC:-cc}"
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/kuda-m0-host-XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT INT TERM

CFLAGS="-std=c11 -D_POSIX_C_SOURCE=200809L -O2 -Wall -Wextra -Iinclude -Ilibs/kuda/include -Ilibs/kuda/src"
UNITS="api module mem launch stream occupancy backend_sim bsp_default cubin fatbin kfatbin qmd"

OBJS=""
for unit in $UNITS; do
    obj="$BUILD_DIR/$unit.o"
    $CC $CFLAGS -c "libs/kuda/src/$unit.c" -o "$obj"
    OBJS="$OBJS $obj"
done

ar rcs "$BUILD_DIR/libkuda.a" $OBJS
$CC $CFLAGS tests/host/test_m0_conformance.c "$BUILD_DIR/libkuda.a" -lm -o "$BUILD_DIR/test_m0_conformance"
exec "$BUILD_DIR/test_m0_conformance" --module cubin/vectorAdd.sm_87.cubin "$@"
