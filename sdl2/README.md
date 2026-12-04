# sdl2 — SDL2 + image/mixer/gfx/ttf libraries

Cross-compiled [SDL2](https://www.libsdl.org/) stack for EwokOS, linked
by game / multimedia applications (e.g. `games/sdl_tetris`, doom-style
ports):

| Directory | Library |
|---|---|
| `SDL2` | SDL2 core (video / audio / input) |
| `SDL2_image` | Image loading (PNG / JPEG etc.) |
| `SDL2_mixer` | Audio mixing |
| `SDL2_gfx` | Primitive drawing / framerate control |
| `SDL2_ttf` | TrueType font rendering |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

Build order: SDL2 core first; the add-on libraries only need its headers.
After building, everything is installed into the shared SDK tree
`system/build_$(ARCH)/$(HW)/`:

- headers -> `include/SDL2/`
- static libraries -> `lib/libSDL2*.a`

Typical app link line: `-lSDL2_image -lSDL2_mixer -lSDL2_gfx -lSDL2_ttf
-lSDL2` (plus SDK libraries such as freetype / png / vorbis / ogg / z /
openlibm).