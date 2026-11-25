PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

CFLAGS += -I $(BUILD_DIR)/include -I../../libs/kuda/ops
LDFLAGS += -L $(BUILD_DIR)/lib

TASK = qwen_llm
TASK_OBJS = $(ARCH)/$(TASK).o
TASK_DIR = $(BUILD_DIR)/rootfs/bin
KUDA_LIB = $(BUILD_DIR)/lib/libkuda.a
GGUF_LIB = $(BUILD_DIR)/lib/libgguf.a
BPE_LIB = $(BUILD_DIR)/lib/libbpe.a

# orin: libkuda's GA10B backend lives in libga10b (+libbsp for BPMP);
# grouped with libkuda because both carry the cubin/qmd objects.
ifeq ($(HW),orin.nano)
GPU_LIBS = -lga10b -lbsp
endif

all: $(TASK)

# libgguf/libbpe come from projects/qwen; build them first if absent.
$(GGUF_LIB) $(BPE_LIB):
	$(MAKE) -C $(PROJS_ROOT_DIR)/qwen/libs HW=$(HW) ARCH=$(ARCH)

$(TASK): $(TASK_OBJS) $(KUDA_LIB) $(GGUF_LIB) $(BPE_LIB) $(SDK_DIR)/lib/libewoksys.a
	mkdir -p $(TASK_DIR)
	$(LD) -Ttext=100 $(TASK_OBJS) --start-group $(KUDA_LIB) $(GGUF_LIB) $(BPE_LIB) $(GPU_LIBS) --end-group -o $(TASK_DIR)/$(TASK) $(LDFLAGS) -lopenlibm $(EWOK_LIBC)

$(ARCH)/$(TASK).o: $(TASK).c
	@mkdir -p $(ARCH)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f *.o

.PHONY: all clean