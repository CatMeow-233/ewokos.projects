# kuda — CUDA driver-API style GPU compute library

In-house GPU compute driver API library **libkuda** (named independently
of NVIDIA's CUDA trademark). Types, enums and function signatures follow
NVIDIA's driver API (`cu*` style, `_v2` aliases), so CUDA driver-API
sources compile against it largely unchanged.

## M0 scope

Implemented: init / device / context, **cubin module load**, function
query, memory management, kernel launch, streams and events; the cubin
loader, QMD builder and API dispatch are fully functional without a GPU.

Not implemented: PTX JIT (compile offline with `nvcc -cubin`),
arrays/textures, graphics interop, unified memory, IPC, graphs. Hardware
paths return `KUDA_ERROR_NOT_SUPPORTED` until the nvgpu GR driver (M1)
lands.

Deviations from NVIDIA: the current context is process-wide (not
per-thread) and the library is not thread-safe.

| Directory | Content |
|---|---|
| `libs/kuda` | The library (`include/kuda.h` + src + ops) |
| `cubin` | Sample cubin / fatbin files (ops, vectorAdd, sm_87) |
| `scripts` | `build_cubins.sh` (offline nvcc compilation of sample kernels) |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

With `HW=8gen3` only `libs` is built. Library and headers are staged into
the shared SDK tree.

## Consumers

`projects/llm`'s inference engine dispatches compute through KUDA to the
GA10B GPU (orin.nano via gpud). Background and handover details:
`projects/llm/docs/handover.md`.

## Host conformance tests

Run the standalone 46-API M0 contract suite against the host CPU simulation
backend (`backend_sim` + `bsp_default`) with no EwokOS cross-toolchain needed:

```bash
sh scripts/run_host_tests.sh
# Optional JSON receipt output:
sh scripts/run_host_tests.sh --json /tmp/kuda_m0_receipt.json
```

In the default CPU-sim build, 45 APIs pass and `kuModuleLoad` returns
`KUDA_ERROR_NOT_SUPPORTED` (`UNSUPPORTED`) because `bsp_default` does not parse
ELF/cubin file images (`0 FAIL`, `0 NOT_RUN`).
