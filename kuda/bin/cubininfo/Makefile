PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

# cubin.h is libkuda's internal parser header; cubin_parse lives in libkuda.a
# (the linker extracts cubin.o).  No KUDA context is needed for inspection.
CFLAGS += -I $(BUILD_DIR)/include -I../../libs/kuda/src
LDFLAGS += -L $(BUILD_DIR)/lib

TASK = cubininfo
TASK_OBJS = $(ARCH)/$(TASK).o
TASK_DIR = $(BUILD_DIR)/rootfs/bin
KUDA_LIB = $(BUILD_DIR)/lib/libkuda.a

# orin: libkuda's GA10B backend lives in libga10b (+libbsp for BPMP);
# grouped with libkuda because both carry the cubin/QMD objects.
ifeq ($(HW),orin.nano)
GPU_LIBS = -lga10b -lbsp
endif

all: $(TASK)

$(TASK): $(TASK_OBJS) $(KUDA_LIB) $(SDK_DIR)/lib/libewoksys.a
	mkdir -p $(TASK_DIR)
	$(LD) -Ttext=100 $(TASK_OBJS) --start-group $(KUDA_LIB) $(GPU_LIBS) --end-group -o $(TASK_DIR)/$(TASK) $(LDFLAGS) $(EWOK_LIBC)

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f *.o

.PHONY: all clean