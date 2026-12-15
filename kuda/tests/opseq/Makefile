PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

CFLAGS += -I $(BUILD_DIR)/include -I$(PROJS_ROOT_DIR)/kuda/libs/kuda/include
LDFLAGS += -L $(BUILD_DIR)/lib

TASK = opseq
OBJS = $(ARCH)/$(TASK).o
BIN = $(BUILD_DIR)/rootfs/bin/$(TASK)
KUDA_LIB = $(BUILD_DIR)/lib/libkuda.a
BSP_LIB = $(BUILD_DIR)/lib/libkudabsp.a

ifeq ($(HW),orin.nano)
GPU_LIBS = -lkudabsp -lga10br -lbsp
KUDA_SRC_DIR = $(EWOKOS_ROOT_DIR)/hardwares/nvidia/orin.nano/system/libs/kuda
endif
ifeq ($(HW),8gen3)
GPU_LIBS = -lkudabsp -lg2dclient
KUDA_SRC_DIR = $(EWOKOS_ROOT_DIR)/hardwares/qcom/8gen3/system/libs/kuda
endif

all: $(BIN)

.PHONY: $(KUDA_LIB) $(BSP_LIB)
$(KUDA_LIB) $(BSP_LIB):
	$(MAKE) -C $(KUDA_SRC_DIR) HW=$(HW) ARCH=$(ARCH)

$(BIN): $(OBJS) $(KUDA_LIB) $(BSP_LIB) $(SDK_DIR)/lib/libewoksys.a
	mkdir -p $(dir $(BIN))
	$(LD) -Ttext=100 $(OBJS) -u kuda_backend_bsp -u kuda_sim_module_ops \
		--start-group $(GPU_LIBS) $(KUDA_LIB) --end-group -o $(BIN) \
		$(LDFLAGS) -lsocket -lopenlibm $(EWOK_LIBC)

$(ARCH)/$(TASK).o: $(TASK).c
	@mkdir -p $(ARCH)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(ALL_ARCH_DIRS) $(BIN)

.PHONY: all clean