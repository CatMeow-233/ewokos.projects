# imgui — Dear ImGui with GLES2 and Vulkan backends

EwokOS port of [Dear ImGui](https://github.com/ocornut/imgui), split out
of `projects/opengl/libs`. Builds **two static libraries** with separate
object trees:

| Library | Backend | Object dir |
|---|---|---|
| `libimgui_gles.a` | `backends/imgui_impl_gles2.cpp` (GLES2 front end) | `$(ARCH)/gles` |
| `libimgui_vk.a` | `backends/imgui_impl_vulkan.cpp` (Vulkan front end) | `$(ARCH)/vk` |

Both variants compile against the Khronos headers in the **sibling source
trees** (`../opengl/libs/gles/include`, `../vulkan/include`), NOT the
staged SDK copies — so this project needs no upstream project to be built
first and the project graph stays cycle-free; if one Khronos subtree is
missing, only the other variant is built.

Headers are installed to `$(SDK_DIR)/include/imgui/` (incl. backends / misc).

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

## Consumers

- `projects/3dapps/opengl` (incl. `cube`) — link `libimgui_gles.a`
- `projects/3dapps/vulkan` — link `libimgui_vk.a`

Note: the Makefile prepends `-I.. -I.` with `:=` so compilation always
hits this directory's own source headers, never a stale staged SDK copy
(which would double-parse imgui.h and trigger redefinitions).