# nx11 — Microwindows Nano-X server + Xlib (X11)

EwokOS port of [Microwindows](https://github.com/ghaerr/microwindows):
the Nano-X engine/server plus an Xlib-compatible client API, letting X11
programs run on top of EwokOS xwin.

**Every top-level nano-X window is an EwokOS xwin window**: the xserver
draws the frame and owns stacking/focus/cursor, while nano-X renders into
a screen-sized virtual framebuffer and mirrors dirty rectangles into each
window workspace with `graph_blt` (g2d). See `src/nanox/win_ewokos.c` and
`src/drivers/scr_ewokos.c`.

**HiDPI**: nano-X keeps laying out in logical pixels. When the xserver
reports a hidpi ratio (`x_hidpi_ratio()`), the virtual screen becomes the
desktop divided by it, xwin windows are opened at the frame rectangle
multiplied by it, the mirror scales the logical pixels up into the
workspace (graph library NEON scaler, pixel exact for whole-number
ratios) and input coordinates are divided back down. No app or demo
change is needed; turning hidpi off in the xserver config restores the
1:1 path.

| Directory | Content |
|---|---|
| `src` | Upstream sources: engine / drivers (EwokOS screen, mouse, keyboard backends) / builtin fonts / nanox / nx11 |
| `demos` | X11 sample apps: `nxdemo` `nxterm` `x11demo` `xcalc` `xclock` `xedit` `xeyes` `xfreecell` `xmag` `xmine` `xsunclock` `xtetris`, installed to `rootfs/apps/x11/<name>` |

Builds two static libraries into the SDK:

- `libnano-X.a` — engine + drivers + builtin fonts + nano-X
- `libNX11.a` — Xlib-compatible client API

Headers go to `include/nx11/` (both `<nano-X.h>` and `<X11/Xlib.h>`
resolve with a single `-I`); runtime data (fonts/fnt, rgb.txt) goes to
`rootfs/usr/nx11/` and **must be shipped with the deployment image**.

> Note: this project is currently **not** in the default build list
> (DIRS) of `projects/Makefile`; build it separately.

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

`all` = libs + headers + data + demos. All Microwindows configuration
knobs are injected through `MW_DEFS` in the Makefile (upstream
`mwconfig.h` is fully `#ifndef`-guarded); upstream headers stay untouched.