PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)
GLES_DIR = $(PROJS_ROOT_DIR)/opengl/libs/gles

TASK = jitprobe
TASK_DIR = $(BUILD_DIR)/rootfs/apps/opengl/$(TASK)
TASK_OBJS = $(ARCH)/$(TASK).$(HW).o

# CPU shader-JIT route only (same gate as gles/Makefile): the sjit_* contract
# exists in libGLESv2.a only when the SIMD backend is merged in.
ifneq ($(filter aarch64 x86,$(ARCH)),)
ifneq ($(PGL_G3D),yes)
JIT_ROUTE = yes
endif
endif

ifeq ($(JIT_ROUTE),yes)

CFLAGS += -I$(GLES_DIR)/shaderjit/include -I$(GLES_DIR)/pglcompiler/include
LDFLAGS += -L $(BUILD_DIR)/lib

all: $(TASK)

$(TASK): $(TASK_OBJS) $(BUILD_DIR)/lib/libGLESv2.a
	mkdir -p $(TASK_DIR)
	$(LD) -Ttext=100 $(TASK_OBJS) $(BUILD_DIR)/lib/libGLESv2.a -o $(TASK_DIR)/$(TASK) $(LDFLAGS) -lopenlibm -lewokstl $(EWOK_LIBC) -lcxx

$(ARCH)/$(TASK).$(HW).o: jitprobe.c
	@mkdir -p $(ARCH)
	$(CC) $(CFLAGS) -c $< -o $@

else

all:
	@echo "jitprobe: skipped (no CPU shader-JIT route on ARCH=$(ARCH) PGL_G3D=$(PGL_G3D))"

endif

clean:
	rm -rf $(ALL_ARCH_DIRS)

.PHONY: all clean