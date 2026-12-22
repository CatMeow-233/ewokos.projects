PROJS_ROOT_DIR=../..
include $(PROJS_ROOT_DIR)/make.inc

TASK = SndPlayer
TASK_OBJS = $(ARCH)/SndPlayer.o $(ARCH)/AudioPlayer.o

APP_DIR = $(SDK_DIR)/rootfs/apps/$(TASK)

all: $(TASK)

$(TASK): $(TASK_OBJS) \
		$(SDK_DIR)/lib/libewoksys.a \
		$(SDK_DIR)/lib/libx++.a \
		$(SDK_DIR)/lib/libx.a \
		$(SDK_DIR)/lib/libwidget++.a \
		$(SDK_DIR)/lib/libminimp3.a \
		$(SDK_DIR)/lib/libvorbis.a \
		$(SDK_DIR)/lib/libogg.a \
		$(SDK_DIR)/lib/libfont.a \
		$(SDK_DIR)/lib/libgraph.a \
		$(SDK_DIR)/lib/libcxx.a \
		$(SDK_DIR)/lib/libewokstl.a
	mkdir -p $(APP_DIR)
	$(LD) -Ttext=100 $(TASK_OBJS) -o $(APP_DIR)/$(TASK) $(LDFLAGS) $(EWOK_LIB_X) -lminimp3 -lvorbis -logg -lm $(EWOK_LIB_GRAPH) $(EWOK_LIBC) -lcxx
	mkdir -p $(APP_DIR)/res
	cp -r res/. $(APP_DIR)/res

clean:
	rm -f $(TASK_OBJS)