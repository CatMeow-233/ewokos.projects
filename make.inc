ifeq ($(ewokos),)
# Default the EwokOS root to THIS repo, derived from make.inc's own location
# (projects/make.inc -> repo root) so it is always an absolute path.  The old
# "~/work/ewokos" default was handed to gcc verbatim - neither make nor gcc
# expands '~' - which broke every -I$(SDK_DIR)/... (e.g. FLTK's <X11/Xlib.h>
# under include/nx11) unless the caller exported ewokos= or passed
# ewokos=/abs/path explicitly.  ':=' (not '=') is required: it captures
# $(lastword $(MAKEFILE_LIST)) == make.inc at parse time, before the variable
# is re-expanded later from the including Makefile.
export ewokos := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
endif

ifeq ($(ARCH),)
export ARCH=aarch64
endif

ifeq ($(HW),)
export HW=virt
endif


EWOKOS_ROOT_DIR = $(ewokos)
EWOKOS_SYS_DIR = $(EWOKOS_ROOT_DIR)/system

# All arch output dirs, so that clean removes objects of every arch,
# not only the one selected by $(ARCH).
ALL_ARCH_DIRS = aarch64 arm x86 riscv

SDK_DIR= $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

include $(EWOKOS_SYS_DIR)/platform/$(ARCH)/make.rule

LDFLAGS = -L $(SDK_DIR)/lib
CFLAGS += -I include -I $(SDK_DIR)/include $(CFLAGS_EXTRA)
CXXFLAGS += -I include -I $(SDK_DIR)/include $(CXXFLAGS_EXTRA)

# Load the matching machine capability entry for direct project builds too.
# The machine projs target exports PGL_G3D/PGL_G3D_COMPILER_DIR/BSP_LFLAGS;
# without this `make -C projects/<dir> HW=<hw>` silently builds CPU-only GLES
# and apps even on GPU machines.
# Match ARCH as well as HW: several machines share HW=virt (qemu.riscv and the
# aarch64 porting.qemu virt).  Matching HW alone let qemu.riscv's
# `export ARCH=riscv` land AFTER platform/$(ARCH)/make.rule fixed the aarch64
# toolchain, flipping only the recursively-expanded SDK/obj paths to riscv and
# producing a mixed-arch link (aarch64 ld vs EM:243 archives).
MACHINE_MAKE_INC := $(shell for mk in $(EWOKOS_ROOT_DIR)/hardwares/*/system/make.inc $(EWOKOS_ROOT_DIR)/hardwares/*/*/system/make.inc; do [ -f "$$mk" ] || continue; hw=$$(sed -n 's/^export HW=//p' "$$mk" | head -1); ar=$$(sed -n 's/^export ARCH=//p' "$$mk" | head -1); if [ "$$hw" = "$(HW)" ] && [ "$$ar" = "$(ARCH)" ]; then echo "$$mk"; break; fi; done)
ifneq ($(MACHINE_MAKE_INC),)
include $(MACHINE_MAKE_INC)
endif
