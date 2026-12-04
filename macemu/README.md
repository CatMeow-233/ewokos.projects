# macemu — Basilisk II 68k Macintosh emulator

EwokOS port of [Basilisk II](https://basilisk.cebix.net/): emulates a 68k
Macintosh and runs classic Mac OS (System 7.x etc.). Display goes through
xwin (`src/ewok/video_xwin.c`), audio through PCM (`audio_pcm.c`),
networking through `ether_ewok.c`; the EwokOS platform layer lives in
`src/ewok/` (with the `ewok_compat.h` pre-include).

| Directory | Content |
|---|---|
| `src` | Basilisk II upstream sources + `src/ewok` platform layer + `src/uae_cpu` UAE 68k CPU core |
| `host` | **Host tools** (build68k / gencpu): generate the 68k interpreter `cpuemu.cpp` etc. on the build machine, then cross-compile it (split into 8 parts, `-O3` hot-path optimization) |
| `res` | Resources: `roms/` (Mac ROM), `disks/` (disk images), icon; installed with the app |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

Installed to `system/build_$(ARCH)/$(HW)/rootfs/apps/macemu` (`res/` is
clean-copied every time so stale images never survive). Host `cc`/`c++`
are required to generate the CPU core.

## Running

Requires a legal Macintosh ROM and system disk images (put them in
`res/roms`, `res/disks`; at runtime under `/apps/macemu/res`). Resource
notes: [README.txt](README.txt).