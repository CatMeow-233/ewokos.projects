#!/bin/sh
# Build the sm_87 GPU images with NVIDIA nvcc running in the OrbStack debian
# VM (x86_64 nvcc under Rosetta; the aarch64 nvcc wheel ships ptxas only).
# One-time VM setup this relies on (PyPI wheels, all KUDA 13.5.37):
#   - nvidia-kuda-nvcc      -> ~/kuda-nvcc-full   (nvcc/kudafe++/ptxas/nvlink)
#   - nvidia-nvvm           -> ~/kuda-nvcc-full   (nvvm/bin/cicc, libdevice)
#   - nvidia-kuda-runtime   -> headers merged into ~/kuda-nvcc-full/.../include
#   - nvidia-kuda-crt       -> include/crt (real crt headers, separate wheel)
#   - nvidia-kuda-cccl      -> include/nv (nv/target etc., needed by kuda_fp16.h
#                              for the WMMA kernel; headers are arch-neutral)
#   - nvidia-kuda-cuobjdump + nvidia-kuda-nvdisasm -> SASS verification
#                              (cuobjdump -sass cubin/ops.cubin | grep HMMA)
#   - amd64 glibc/libstdc++/libgcc debs -> ~/amd64-libs, loader installed at
#     /lib64/ld-linux-x86-64.so.2 (Rosetta binfmt executes the x86_64 nvcc)
# Wheel binaries extracted via python zipfile lose the exec bit: chmod +x.
# Outputs are committed under projects/kuda/cubin so all local tests run
# without the VM: ops.cubin + vectorAdd.sm_87.cubin (-cubin), ops.fatbin +
# vectorAdd.fatbin (default -fatbin: uncompressed cubin + compressed PTX).
# The -compress-all negative fixture and the abi_probe/reloc_probe parser
# fixtures go to tests/fixtures (not shipped).
set -e
cd "$(dirname "$0")/.."
NVCC='LD_LIBRARY_PATH=$HOME/amd64-libs/usr/lib/x86_64-linux-gnu $HOME/kuda-nvcc-full/nvidia/cu13/bin/nvcc'
REPO=/mnt/mac/Users/tony/work/ewokos/projects/kuda
orb -m debian bash -c "$NVCC -arch=sm_87 -cubin -o $REPO/cubin/ops.cubin \
    $REPO/scripts/ops_all.cu"
orb -m debian bash -c "$NVCC -arch=sm_87 -cubin -o $REPO/cubin/vectorAdd.sm_87.cubin \
    $REPO/bin/vectorAdd/vectorAdd.cu"
orb -m debian bash -c "$NVCC -arch=sm_87 -fatbin -o $REPO/cubin/ops.fatbin \
    $REPO/scripts/ops_all.cu"
orb -m debian bash -c "$NVCC -arch=sm_87 -fatbin -o $REPO/cubin/vectorAdd.fatbin \
    $REPO/bin/vectorAdd/vectorAdd.cu"
orb -m debian bash -c "$NVCC -arch=sm_87 -fatbin -Xfatbin -compress-all \
    -o $REPO/tests/fixtures/ops_compressed.fatbin $REPO/scripts/ops_all.cu"
# Parser/loader fixtures: parameter ABI corner cases and device globals
for fx in abi_probe reloc_probe; do
    orb -m debian bash -c "$NVCC -arch=sm_87 -cubin \
        -o $REPO/tests/fixtures/$fx.sm_87.cubin $REPO/tests/fixtures/$fx.cu"
done
ls -l cubin/ tests/fixtures/