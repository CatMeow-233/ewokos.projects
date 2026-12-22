include ../../../make.inc
SYS_DIR = $(ewokos)/system

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)

# own headers first (prepend: the global CFLAGS already carries -I of the
# staged tree, whose torch.h may be stale), then the staged tree (kuda.h
# staged by projects/kuda)
CFLAGS := -I../../include -Isrc $(CFLAGS)

OBJS = $(patsubst src/%.c,$(ARCH)/src/%.o,$(wildcard src/*.c))

# The strong kuda_sim_module_ops descriptor (68 built-in kernels) lives in
# kuda's ops/ single-source set, which libkuda.a deliberately does not carry
# (BSP libs provide it on real hardware; libkuda.a only has the weak empty
# fallback).  Compile the C twins into libtorch.a with the same -x c
# -DKUDA_SIM idiom as scripts/run_host_selftest.sh so the sim backend can
# kuModuleLoadData the full ops table on virt.
KUDA_OPS = ../../../kuda/libs/kuda/ops
KUDA_CFLAGS = $(CFLAGS) -DKUDA_SIM -I$(KUDA_OPS)
KUDA_OBJS = $(patsubst $(KUDA_OPS)/%.cu,$(ARCH)/kudaops/%.o,$(wildcard $(KUDA_OPS)/*.cu)) \
	$(ARCH)/kudaops/sim_kernels.o $(ARCH)/kudaops/sim_perf.o

LIB = $(TARGET_DIR)/lib/libtorch.a

all: $(LIB)

$(LIB): $(OBJS) $(KUDA_OBJS)
	mkdir -p $(TARGET_DIR)/lib $(TARGET_DIR)/include
	rm -f $(LIB)
	$(AR) rcs $(LIB) $(OBJS) $(KUDA_OBJS)
	cp ../../include/torch.h $(TARGET_DIR)/include/

$(ARCH)/src/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(ARCH)/kudaops/%.o: $(KUDA_OPS)/%.cu
	@mkdir -p $(dir $@)
	$(CC) $(KUDA_CFLAGS) -x c -c $< -o $@

$(ARCH)/kudaops/%.o: $(KUDA_OPS)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(KUDA_CFLAGS) -c $< -o $@

clean:
	rm -rf $(ARCH)
	rm -f $(LIB)

.PHONY: all clean