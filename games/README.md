# games — Classic desktop games: solitaire, minesweeper

Collection of classic mini-games built on widget++ / x++, installed to
`rootfs/apps/games/<name>`:

| Directory | Game | Notes |
|---|---|---|
| `cards` | Solitaire | Classic Windows Solitaire style (green table), PNG card faces |
| `mine` | Minesweeper | Classic Minesweeper |

> The `doom/` and `sdl_tetris/` directories exist in the tree (with stale
> build artifacts) but are **not** in the top-level Makefile's default
> DIRS (`cards mine`); sdl_tetris links the full `projects/sdl2` stack
> and its product is named `tetris`.

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

## Dependencies

SDK base libraries: `libewoksys` / `libx++` / `libx` / `libgraph` (with
PNG decoding) / `libfont` / `libwidget++` etc.