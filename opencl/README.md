# opencl — OpenCL implementation (CPU + GPU backends)

EwokOS implementation of the OpenCL API: CPU device plus an optional GPU
compute backend.

| Directory | Content |
|---|---|
| `libs/opencl` | `libOpenCL.a`: API layer (context/device/program/kernel/queue/mem/event...), CPU device, GPU device (`clc_to_glsl` translates OpenCL C to GLSL for the compute pipeline), runtime |
| `libs/clclient` | User-space IPC client for g2dd compute offload (g2dclient dev_cntl transport) |
| `bin` | Command-line samples: `clinfo` (device info), `cltest` (selftest), `matmul`, `saxpy`, `vector_add`; installed to `rootfs/bin` |

## GPU backend

The Phase-2 GPU front end compiles kernels through the **pglcompiler**
staged by `projects/opengl`; the CPU-only Phase-1 build does not need it.
The top-level `projects/Makefile` already orders opencl after opengl.

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

The top-level Makefile orders `bin` after `libs` (apps link `libOpenCL.a`
and include `<CL/cl.h>`, both staged into the shared SDK tree by libs).