# ereader — iBooks-style TXT/PDF reader with a shelf

C++ / widget++ reading app: bookshelf + immersive reader.

- **Shelf**: browses txt / pdf books under `/data/books`, import via file dialog;
- **Reader**: two-page landscape spreads, background page preloading;
- **Formats**: TXT (`src/txtbook.cc`) and PDF (`src/pdf.cc`).

| Directory/file | Content |
|---|---|
| `ereader.cc` | App entry and main window |
| `src` | book / txtbook / pdf / shelf / reader / ui / common modules |
| `res` | UI resources, installed with the app |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

Installed to `system/build_$(ARCH)/$(HW)/rootfs/apps/ereader`.

## Dependencies

SDK base libraries: `libewoksys` / `libx++` / `libx` / `libgraph` /
`libfont` / `libwidget++` / `libtinyjson` / `libcxx` etc.