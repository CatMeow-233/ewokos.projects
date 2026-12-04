# vulkan — Vulkan implementation + tools and demos

EwokOS implementation of the Khronos Vulkan API: software device plus an
optional GPU compute backend.

| Directory | Content |
|---|---|
| `include` | Published Khronos `vulkan/*.h` headers (source tree, referenced directly by sibling projects) |
| `libs/vulkan` | `libvulkan.a`: API dispatch + SPIR-V front end + software device; GPU device and mesa compiler merged in on GPU targets |
| `libs/vkclient` | User-space IPC client for g2dd compute offload (structural twin of OpenCL's clclient, reusing the CL compute verbs) |
| `bin` | Command-line tools: `vkinfo` (device info), `vktest` (selftest); installed to `rootfs/bin` |
| `apps` | Graphics demos: `vkfonts` `vkmatrix` `vkolddisp` `vkteapot`; installed to `rootfs/apps/vulkan/<name>` |

## GPU backend gate

`src/gpu` is compiled in (registering the GPU device) only when
`PGL_G3D=yes` AND the machine has a real `bsp_cl` compute backend
(raspi5 / raspix V3D CSD, 8gen3 Adreno CS, orin.nano); otherwise the
device is pure software. Object dirs are keyed by `$(ARCH)/$(HW)`, so
switching machines always recompiles.

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

The top-level Makefile orders `bin` / `apps` after `libs`; the GPU path
uses the pglcompiler staged by `projects/opengl` (SPIR-V->GLSL).
`projects/imgui` builds `libimgui_vk.a` against this directory's
`include/` headers directly.