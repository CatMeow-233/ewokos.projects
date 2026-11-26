# oled_saver — full-screen OLED screensaver for EwokOS

A minimal, dependency-light screensaver app in the style of
`system/xwin/apps/xDemo` (plain C, `xwin_open` + `on_repaint` + `x_run`),
tuned for **OLED** panels: the screen is almost entirely **pure black**,
and the only content is one dim clock block that keeps jumping to new
random positions, so panel power draw and aging stay low.

## OLED optimizations

| rule | implementation |
|---|---|
| Large black areas | the entire canvas is cleared to `0xff000000` (every subpixel OFF); the only content is one small dim clock block |
| Dim colors only | clock `0xff131313`, date `0xff0d0d0d`, IP `0xff0e0e0e`; no white, no bright fills, no gradients |
| **No fixed content** | the clock block does **not** sit still: every 1.2–3.0 s it *re-appears* at a brand-new random position on the panel (random teleport, not a slide), and its seconds digits keep ticking → no burn-in |
| Low refresh | 10 fps animation; nothing blinks or flashes |

## Behavior

- Fullscreen, no decoration, always on top, cursor hidden.
- Dim digital clock (HH:MM) with a small seconds readout; below it a date
  line and the device's IPv4 (`IP x.x.x.x`, queried from `/dev/net0`,
  loopback skipped).
- If the RTC is unset, the clock falls back to uptime and the date line
  says so.
- **Any key** or **mouse press** exits (classic screensaver behavior).

## Debug self-check (optional)

`oled_saver --dump <path>` additionally writes a PNG snapshot of the
rendered frame every ~5 s (libpng, already in the link set). Normal runs
never take this path.

## Build & deploy

```sh
make HW=q8b -C projects/oled_saver   # target the q8b SDK
```

The binary lands in
`system/build_aarch64/q8b/rootfs/apps/oled_saver/oled_saver`. On a board:

```sh
scp <binary> root@<ip>:/apps/oled_saver/oled_saver   # if the path exists,
                                                   # rm the old binary first:
                                                   # this vfs refuses to
                                                   # overwrite it in place
ssh root@<ip> "chmod 755 /apps/oled_saver/oled_saver"
ssh root@<ip> "bgrun /apps/oled_saver/oled_saver"   # detached run
```

Verified on a q8b (Radxa Dragon, 2560×1600 OLED): about **1.8% lit
pixels**, max pixel brightness ≈ 46/255.

## Layout

```
projects/oled_saver/
├── Makefile          # xDemo-style C app link (EWOK_LIB_X/GRAPH/LIBC)
├── README.md
└── oled_saver.c      # the screensaver
```