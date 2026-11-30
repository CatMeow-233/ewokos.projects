PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

ifeq ($(HW),8gen3)
all:
	$(MAKE) -C $(EWOKOS_ROOT_DIR)/machines/qcom/8gen3/system/libs/kuda ARCH=$(ARCH) HW=$(HW)

clean:
	$(MAKE) -C $(EWOKOS_ROOT_DIR)/machines/qcom/8gen3/system/libs/kuda ARCH=$(ARCH) HW=$(HW) clean

.PHONY: all clean
else

# Object dir keyed by ARCH+HW (same idiom as libs/opencl): switching machines
# is always a fresh compile.
OBJDIR = $(ARCH)/$(HW)

# -I../../include : the public kuda.h this lib exports (source tree, so the
#                   lib compiles before the header is staged into BUILD_DIR)
# -Isrc           : internal.h / cubin.h / qmd.h
# -Iops           : kuda_sim_shim.h (dim3 harness globals) for backend_sim.c
CFLAGS += -I../../include -Isrc -Iops

SRCS = $(wildcard src/*.c)
ifeq ($(HW),orin.nano)
# GA10B hardware backend (libga10b) replaces the skeleton: both export
# kuda_backend_orin().  backend_ga10b.c is KUDA_ORIN_HW-guarded so host
# wildcard builds of src/*.c still compile it as an empty TU.
SRCS := $(filter-out src/backend_orin.c,$(SRCS))
CFLAGS += -DKUDA_ORIN_HW
endif
OBJS = $(patsubst %.c,$(OBJDIR)/%.o,$(SRCS))

# Single-source operator kernels: the same ops/*.cu files nvcc compiles to
# cubin for the GPU path are compiled here as plain C (-x c -DKUDA_SIM) into
# CPU twins for the simulation backend, plus the sim module descriptor table.
# ops/gpu/*.cu (shared-memory / WMMA kernels) are nvcc-only; their sequential
# twins live in ops/sim_perf.c.
OPS_CU = $(wildcard ops/*.cu)
OPS_OBJS = $(patsubst %.cu,$(OBJDIR)/%.o,$(OPS_CU)) \
           $(OBJDIR)/ops/sim_kernels.o $(OBJDIR)/ops/sim_perf.o
OBJS += $(OPS_OBJS)

KUDA_LIB = $(BUILD_DIR)/lib/libkuda.a

# Headers stage before the lib compiles: make.inc puts BUILD_DIR/include on
# the include path ahead of the source tree, so a stale staged kuda.h would
# otherwise shadow new declarations on incremental builds.
all: install_headers $(KUDA_LIB) install_cubin

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DKUDA_SIM -x c -c $< -o $@

$(KUDA_LIB): $(OBJS)
	@mkdir -p $(dir $(KUDA_LIB))
	rm -f $(KUDA_LIB)
	$(AR) rcs $(KUDA_LIB) $(OBJS)

install_headers:
	@mkdir -p $(BUILD_DIR)/include
	cp ../../include/kuda.h ../../include/kuda_sim.h $(BUILD_DIR)/include/

# nvcc-built sm_87 images (scripts/build_cubins.sh, committed under cubin/)
# go to /lib/cubin on the target; apps load them with kuModuleLoad exactly as
# they will on the GPU backend.  Both -cubin and default -fatbin outputs ship.
install_cubin:
	@mkdir -p $(BUILD_DIR)/rootfs/lib/cubin
	cp ../../cubin/*.cubin $(BUILD_DIR)/rootfs/lib/cubin/
	cp ../../cubin/*.fatbin $(BUILD_DIR)/rootfs/lib/cubin/

.PHONY: all clean install_headers install_cubin

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(KUDA_LIB)
endif