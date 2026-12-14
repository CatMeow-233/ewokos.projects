# opengl — EGL/GLES2 stack (portablegl)

Software-first GLES2 stack for EwokOS, with GPU hardware paths on
supported machines:

| Directory | Content |
|---|---|
| `libs/gles` | GLES2 implementation: **portablegl** software engine + `pglcompiler` (GLSL->ISA compiler, merged into `libGLESv2.a` on PGL_G3D targets) |
| `libs/egl` | EGL platform layer (`libEGL.a`) |
| `libs/glcommon` | Shared helper code for GL samples |
| `libs/demos` | In-library mini demos (balls / cubemap / grass / shadertoy / sphere) |

This project is libraries only and does not depend on `projects/imgui`.
The demo app collection (`3ddemo` `bricks` `colorglass` `cube` `Fireworks`
`grass` `imgui_demo` `macgl` `matrix` `ocean` `pixar` `rainwin` `teapot`
`tuner`) lives in `projects/3dapps/opengl`. Apps link only `libEGL.a` +
`libGLESv2.a` (+ optional `libimgui_gles.a`); they never name portablegl /
pglcompiler directly.

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

Libraries and headers are staged into the shared SDK tree
`system/build_$(ARCH)/$(HW)/`.

## Downstream

- `projects/imgui` uses the Khronos headers in `libs/gles/include`
- `projects/3dapps/opengl` builds the demo apps against the libraries staged
  here; they are installed to `rootfs/apps/opengl/<name>`
- the GPU front ends of `projects/opencl` / `projects/vulkan` reuse the
  `pglcompiler` staged here (ordering enforced by projects/Makefile)