PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

CFLAGS += -I $(BUILD_DIR)/include
LDFLAGS += -L $(BUILD_DIR)/lib

TASK = llm_server
TASK_OBJS = $(ARCH)/$(TASK).o
TASK_DIR = $(BUILD_DIR)/rootfs/bin
KUDA_LIB = $(BUILD_DIR)/lib/libkuda.a
LLM_LIB = $(BUILD_DIR)/lib/libllm.a
TOK_LIB = $(BUILD_DIR)/lib/libllmtok.a
GGUF_LIB = $(BUILD_DIR)/lib/libllmgguf.a

ifeq ($(HW),orin.nano)
GPU_LIBS = -lga10br -lbsp
endif

all: $(TASK)

.PHONY: llm_libs
llm_libs:
	$(MAKE) -C $(PROJS_ROOT_DIR)/llm/libs HW=$(HW) ARCH=$(ARCH)

$(TASK): $(TASK_OBJS) $(KUDA_LIB) llm_libs $(SDK_DIR)/lib/libewoksys.a
	mkdir -p $(TASK_DIR)
	$(LD) -Ttext=100 $(TASK_OBJS) --start-group $(KUDA_LIB) $(LLM_LIB) $(TOK_LIB) $(GGUF_LIB) $(GPU_LIBS) --end-group -o $(TASK_DIR)/$(TASK) $(LDFLAGS) -lsocket -ltinyjson -lopenlibm $(EWOK_LIBC)

$(ARCH)/$(TASK).o: $(TASK).c
	@mkdir -p $(ARCH)
	$(CC) $(CFLAGS) -DLLM_SERVER_STANDALONE -c $< -o $@

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f *.o

.PHONY: all clean