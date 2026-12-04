# browser — Web browser built on the ewebview engine

Browser application for EwokOS, composed of libraries + front end:

| Directory | Content |
|---|---|
| `libs/ewebview` | Self-contained embedded web engine (HTML + CSS + JavaScript): litehtml + Gumbo layout, mario_js script VM, Canvas 2D, libtinyhttpsc networking, libplutovg / libwebp graphics. See its own [README](libs/ewebview/README.md) |
| `libs/widget++` | `WidgetWebview` front-end widget wrapping ewebview as a widget++ control |
| `apps/xBrowser` | Browser application (address bar, navigation, multi-window), installed to `rootfs/apps/xBrowser` |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

The top-level Makefile orders `apps` after `libs` (apps link ewebview +
WidgetWebview). Artifacts are installed into the shared SDK tree
`system/build_$(ARCH)/$(HW)/`.

## Dependencies

- SDK base libraries: `libewoksys` / `libx` / `libgraph` / `libfont` / `libwidget++` etc.
- Networking goes through libtinyhttpsc (also reused by `projects/git` for http(s) remotes)