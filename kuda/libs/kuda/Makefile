include ../../../make.inc
SYS_DIR = $(ewokos)/system

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)

# -Iinclude/-Isrc ahead of the staged tree: the lib compiles against its own
# current headers, not a stale staged copy.
CFLAGS += -Iinclude -Isrc -I $(TARGET_DIR)/include

# backend_ga10b/backend_orin/ga10b are the pre-split Orin backend, kept as
# source material until ported to the BSP contract (machines/.../libs/kuda);
# they do not compile against the split core.  cubin/qmd/fatbin stay: the
# Orin ga10b driver Makefile builds cubin.c/qmd.c from this directory.
ORIN_PENDING = $(ARCH)/src/backend_ga10b.o $(ARCH)/src/backend_orin.o $(ARCH)/src/ga10b.o
OBJS = $(filter-out $(ORIN_PENDING),$(patsubst src/%.c,$(ARCH)/src/%.o,$(wildcard src/*.c)))

LIB = $(TARGET_DIR)/lib/libkuda.a

all: $(LIB)

$(LIB): $(OBJS)
	mkdir -p $(TARGET_DIR)/lib $(TARGET_DIR)/include
	rm -f $(LIB)
	$(AR) rcs $(LIB) $(OBJS)
	cp include/kuda.h include/kuda_sim.h $(TARGET_DIR)/include/

$(ARCH)/src/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(ARCH)
	rm -f $(LIB)

.PHONY: all clean