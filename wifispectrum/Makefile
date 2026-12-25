# WiFi channel-spectrum analyzer for EwokOS (projects/wifispectrum)
#
# Plain C xwin app modeled on projects/camera. Drives the WCN6855 wlan
# driver's scan path (/bin/devcmd verbs scan / scan-results) and renders
# per-channel BSS signal strength as a live bar spectrum plus a scrolling
# waterfall. Installs into rootfs/apps/wifispectrum.

PROJS_ROOT_DIR=..
include $(PROJS_ROOT_DIR)/make.inc

TASK_OBJS = $(ARCH)/wifispectrum.o

TASK = wifispectrum
TASK_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)/rootfs/apps/$(TASK)

all: $(TASK)

$(TASK): $(TASK_OBJS) \
		$(SDK_DIR)/lib/libewoksys.a \
		$(SDK_DIR)/lib/libx.a \
		$(SDK_DIR)/lib/libgraph.a \
		$(SDK_DIR)/lib/libfont.a \
		$(SDK_DIR)/lib/libewokstl.a \
		$(SDK_DIR)/lib/libopenlibm.a
	mkdir -p $(TASK_DIR)
	$(LD) -Ttext=100 $(TASK_OBJS) -o $(TASK_DIR)/$(TASK) $(LDFLAGS) $(EWOK_LIB_X) $(EWOK_LIB_GRAPH) $(EWOK_LIBC)

clean:
	rm -f $(TASK_OBJS)