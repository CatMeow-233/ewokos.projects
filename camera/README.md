# camera — UVC webcam preview (YUY2 / MJPEG)

Plain C xwin app (same style as `projects/oled_saver`): live preview of a
USB UVC webcam.

- Drives usbhostd's UVC claim on `/dev/usb0` (`ewoksys/usb_uvc.h`);
  `USB_UVC_CMD_START` starts the stream;
- Attaches the shm double buffer the driver publishes whole frames into;
- YUY2 -> ARGB conversion; MJPEG frames decoded with libjpeg;
- Aspect-fit blit into the window with an fps status bar;
- ESC or the close button stops the stream and exits.

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt, see projects/make.inc
make clean
```

Installed to `system/build_$(ARCH)/$(HW)/rootfs/apps/camera`.

## Dependencies

SDK base libraries: `libewoksys` / `libx` / `libgraph` (libjpeg comes in
through `EWOK_LIB_GRAPH` for the MJPEG path) / `libfont` etc. Running
requires usbhostd and a UVC webcam.