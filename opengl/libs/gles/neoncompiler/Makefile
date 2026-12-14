PROJS_ROOT_DIR=../../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)
# Private intermediate: gles/Makefile folds it into libGLESv2.a together with
# the mesa frontend archive, so apps never see it.
LIB       = $(BUILD_DIR)/lib/.gles_priv/libpglcompiler_neon.a

.PHONY: all clean

ifneq ($(PGL_NEON_JIT),yes)

# The NEON shader JIT is built only on CPU aarch64 targets (gles/Makefile
# exports PGL_NEON_JIT=yes when ARCH=aarch64 and the machine has no PGL_G3D GPU
# compiler).  Everywhere else it is a no-op and the engine keeps its scalar
# interpreter.
all:
	@echo "neoncompiler: skipped (PGL_NEON_JIT=$(PGL_NEON_JIT) != yes)"

clean:
	@true

else

# Shared mesa GLSL->NIR frontend (headers only here; the archive is built by
# pglcompiler/Makefile with PORT_DIR=neoncompiler/port on this route).
FE_DIR = ../pglcompiler

OBJDIR = $(ARCH)/$(HW)

# Same include order as the frontend build: port/ first (assert.h/syslog.h
# shims), then the frontend's contract + vendored mesa headers.  nir.h crosses
# the FE/BE boundary with C linkage, so this backend is pure C.
NEONC_INC = \
	-Iport \
	-Iinclude \
	-I$(FE_DIR)/include \
	-I$(FE_DIR)/mesa/include \
	-I$(FE_DIR)/mesa/src \
	-I$(FE_DIR)/mesa/src/compiler \
	-I$(FE_DIR)/mesa/src/compiler/glsl \
	-I$(FE_DIR)/mesa/src/compiler/nir \
	-I$(FE_DIR)/mesa/src/mesa

# -DNDEBUG: parity with the frontend archive (nir.h swaps validator entry
# points for no-op inlines under NDEBUG; a mismatch would leave undefined
# nir_validate_* refs).  -w: vendored-header noise.  gnu11 appended last to
# override make.rule's c99 (mesa statement-expressions/typeof).
CFLAGS := $(NEONC_INC) -include port/mesa_config.h $(CFLAGS) -w -DNDEBUG -std=gnu11

SRCS_C = neon_jit.c neon_math.c neon_emit.c neon_pglc.c
OBJS = $(SRCS_C:%.c=$(OBJDIR)/%.o)

INSTALLED_HDRS = $(BUILD_DIR)/include/neoncompiler.h \
	$(BUILD_DIR)/include/neon_abi.h

all: $(LIB) $(INSTALLED_HDRS)

-include $(OBJS:.o=.d)

$(LIB): $(OBJS)
	@mkdir -p $(dir $(LIB))
	$(AR) rcs $(LIB) $(OBJS)

$(BUILD_DIR)/include/%.h: include/%.h
	@mkdir -p $(dir $@)
	cp $< $@

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(LIB) $(INSTALLED_HDRS)

endif