PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

CFLAGS += -I $(BUILD_DIR)/include
# fp16.h (f2h/h2f for the fp16 GEMM inputs) lives in the ops source tree
CFLAGS += -I../../libs/kuda/ops
LDFLAGS += -L $(BUILD_DIR)/lib

TASK = kudabench
TASK_OBJS = $(ARCH)/$(TASK).o
TASK_DIR = $(BUILD_DIR)/rootfs/bin
KUDA_LIB = $(BUILD_DIR)/lib/libkuda.a

# orin: libkuda's GA10B backend lives in libga10b (+libbsp for BPMP);
# grouped with libkuda because both carry the cubin/QMD objects.
ifeq ($(HW),orin.nano)
GPU_LIBS = -lga10b -lbsp
endif

all: $(TASK)

$(TASK): $(TASK_OBJS) $(KUDA_LIB) \
         $(SDK_DIR)/lib/libewoksys.a $(SDK_DIR)/lib/libopenlibm.a
	mkdir -p $(TASK_DIR)
	$(LD) -Ttext=100 $(TASK_OBJS) --start-group $(KUDA_LIB) $(GPU_LIBS) --end-group -o $(TASK_DIR)/$(TASK) $(LDFLAGS) -lopenlibm $(EWOK_LIBC)

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f *.o

.PHONY: all clean