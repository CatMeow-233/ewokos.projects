# UVC webcam preview for EwokOS (projects/camera)
#
# Plain C xwin app modeled on projects/oled_saver: links the standard
# xwin/graph/font stack (libjpeg comes in through EWOK_LIB_GRAPH for the
# MJPEG path) and installs into rootfs/apps/camera.

PROJS_ROOT_DIR=..
include $(PROJS_ROOT_DIR)/make.inc

TASK_OBJS = $(ARCH)/camera.o

TASK = camera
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