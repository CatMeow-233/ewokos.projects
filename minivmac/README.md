# minivmac — Mini vMac Macintosh Plus emulator

EwokOS port of [Mini vMac](https://www.gryphel.com/c/minivmac/): emulates
the Macintosh Plus (68000), lighter than Basilisk II (`projects/macemu`).
The 68K interpreter (`MINEM68K.c` / `M68KITAB.c`) is the emulation hot
path and is compiled with `-O3` separately.

| Directory | Content |
|---|---|
| `src` | Mini vMac upstream sources (GLOBGLUE / MYOSGLUE / device emulation: VIA, IWM, SCSI, SONY, SCC, RTC, screen, keyboard, mouse, sound) |
| `res` | Resources: `roms/` (Mac Plus ROM), `disks/` (disk images), icon; installed with the app |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

Installed to `system/build_$(ARCH)/$(HW)/rootfs/apps/minivmac`.

## Running

Requires a Macintosh Plus ROM image and a bootable disk image (put them
in `res/roms`, `res/disks`; at runtime under `/apps/minivmac/res`).