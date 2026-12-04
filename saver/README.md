# saver — Physics-based bouncing-balls screensaver

Graphics screensaver built on the **ferox** 2D physics engine: several
balls bounce between walls inside a fullscreen window (tunable density /
restitution / friction materials), rendered with `graph_t` particle
sprites.

| Directory | Content |
|---|---|
| `libs/ferox` | Port of the [ferox](https://github.com/jdeokkim/ferox) 2D physics engine (`libferox.a`) |
| `libs/cglm` | [cglm](https://github.com/recp/cglm) math library (mostly headers) |
| `apps/saver` | Screensaver app (C++ / x++), installed to `rootfs/apps/saver` |

> Note: this project is currently **not** in the default build list
> (DIRS) of `projects/Makefile`; build it separately.

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

## Dependencies

SDK base libraries: `libewoksys` / `libx++` / `libx` / `libgraph` /
`libfont` etc.