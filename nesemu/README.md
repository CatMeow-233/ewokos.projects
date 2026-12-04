# nesemu — InfoNES NES (Famicom) emulator

EwokOS port of [InfoNES](https://github.com/jay-kumogata/InfoNES):
6502 CPU core (`K6502.c`) + PPU / mappers (`InfoNES_Mapper.c`) + pAPU
audio (`InfoNES_pAPU.c`); the `main.cpp` front end renders through x++
windows and handles input.

| Directory | Content |
|---|---|
| `src` | InfoNES emulator core |
| `include` | Core headers |
| `main.cpp` | EwokOS front end (window, input, framebuffer blit) |
| `res` | Resources: `roms/` (.nes game ROMs), logo / icon; installed with the app |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

Installed to `system/build_$(ARCH)/$(HW)/rootfs/apps/nesemu`.

## Running

Put game ROMs in `res/roms` (at runtime under `/apps/nesemu/res/roms`).