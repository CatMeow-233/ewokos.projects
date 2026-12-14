# x86-64 SSE2 backend of the CPU shader JIT.  The arch-neutral contract
# headers, frontend driver and port/ shims live in ../shaderjit and are shared
# with the NEON backend (../neoncompiler); this directory holds only the x86
# ISA pieces: emitter, transcendental helpers, exec-memory loader.  The public
# symbols/ABI are identical (shaderjit.h / shaderjit_abi.h), so the engine hooks
# are arch-neutral.
PROJS_ROOT_DIR=../../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)
# Private intermediate: gles/Makefile folds it into libGLESv2.a together with
# the mesa frontend archive, so apps never see it.
LIB       = $(BUILD_DIR)/lib/.gles_priv/libpglcompiler_x86.a

.PHONY: all clean

ifneq ($(PGL_SHADER_JIT),yes)

# The shader JIT is built only on CPU targets (gles/Makefile exports
# PGL_SHADER_JIT=yes when the machine has no PGL_G3D GPU compiler and the
# arch has a backend here).  Everywhere else it is a no-op and the engine
# keeps its scalar interpreter.
all:
	@echo "x86compiler: skipped (PGL_SHADER_JIT=$(PGL_SHADER_JIT) != yes)"

clean:
	@true

else

# Shared mesa GLSL->NIR frontend (headers only here; the archive is built by
# pglcompiler/Makefile with PORT_DIR=shaderjit/port on this route).
FE_DIR = ../pglcompiler
SJ_DIR = ../shaderjit

OBJDIR = $(ARCH)/$(HW)

# Same include order as the frontend build: port/ first (assert.h/syslog.h
# shims), then the shared contract + frontend's vendored mesa headers.  nir.h
# crosses the FE/BE boundary with C linkage, so this backend is pure C.
X86C_INC = \
	-I$(SJ_DIR)/port \
	-I$(SJ_DIR)/include \
	-I$(SJ_DIR) \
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
CFLAGS := $(X86C_INC) -include $(SJ_DIR)/port/mesa_config.h $(CFLAGS) -w -DNDEBUG -std=gnu11

SRCS_C = x86_jit.c x86_math.c x86_emit.c shaderjit_pglc.c
# the shared frontend driver lives in ../shaderjit (same basename)
vpath shaderjit_pglc.c $(SJ_DIR)
OBJS = $(SRCS_C:%.c=$(OBJDIR)/%.o)

INSTALLED_HDRS = $(BUILD_DIR)/include/shaderjit.h \
	$(BUILD_DIR)/include/shaderjit_abi.h

all: $(LIB) $(INSTALLED_HDRS)

-include $(OBJS:.o=.d)

$(LIB): $(OBJS)
	@mkdir -p $(dir $(LIB))
	$(AR) rcs $(LIB) $(OBJS)

$(BUILD_DIR)/include/%.h: $(SJ_DIR)/include/%.h
	@mkdir -p $(dir $@)
	cp $< $@

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(LIB) $(INSTALLED_HDRS)

endif