# video — FFmpeg port + GUI video player

| Directory | Content |
|---|---|
| `libs/ffmpeg` | EwokOS port of FFmpeg (`lib/ewok.mk` builds the libraries, `bin/` the command-line tools) |
| `libs/widget++` | Video-related widget++ extension widgets |
| `apps/VideoPlayer` | GUI video player (C++ / widget++), installed to `rootfs/apps/VideoPlayer` |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

The top-level Makefile builds `libs` then `apps`; artifacts are installed
into the shared SDK tree `system/build_$(ARCH)/$(HW)/`.

## Dependencies

SDK base libraries: `libewoksys` / `libx` / `libgraph` / `libfont` /
`libwidget++` etc.; decoding comes from the FFmpeg libraries ported here.