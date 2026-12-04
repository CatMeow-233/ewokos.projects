# cube — Rotating cube demo with an ImGui FPS overlay

Single-file C++ sample (`cube.cpp`): a cube with six differently coloured
faces spinning about two axes, lit per vertex on the CPU (36-vertex
non-indexed `glDrawArrays`, hitting the engine's gouraud fast path). A Dear
ImGui GLES2 overlay at the top of the window shows live FPS and the
renderer (GPU/CPU); ESC quits. Demonstrates the minimal "xwin window +
GLES2 + ImGui" integration on EwokOS.

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

Installed to `system/build_$(ARCH)/$(HW)/rootfs/apps/opengl/cube`.

## Dependencies

Built as part of `projects/opengl/apps` (the parent Makefile orders
`apps` after `libs`). Headers and static libraries come from the shared
SDK tree:

- `opengl/libs` — `libEGL.a` / `libGLESv2.a` (portablegl engine)
- `projects/imgui` — `libimgui_gles.a` (ordered before opengl by
  `projects/Makefile`)

Link order: `libimgui_gles -> libEGL -> libGLESv2`; the app never names
portablegl / pglcompiler directly (already merged into libGLESv2.a).