# wifispectrum — WiFi channel spectrum analyzer (WCN6855)

Plain C xwin app (same style as `projects/camera`): live view of WiFi
signal strength per channel in the surroundings.

- Drives the WCN6855 wlan scan path (`scan` / `scan-results` verbs of
  `/bin/devcmd`);
- Renders per-channel BSS signal strength as a live bar spectrum plus a
  scrolling waterfall.

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

Installed to `system/build_$(ARCH)/$(HW)/rootfs/apps/wifispectrum`.

## Dependencies

SDK base libraries: `libewoksys` / `libx` / `libgraph` / `libfont` etc.;
running requires the WCN6855 wlan driver (qcom 8gen3 platform).