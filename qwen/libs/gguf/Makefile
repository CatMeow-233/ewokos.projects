PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

# Object dir keyed by ARCH+HW (same idiom as libs/kuda): switching machines is
# always a fresh compile.
OBJDIR = $(ARCH)/$(HW)

CFLAGS += -I../../include

SRCS = $(wildcard src/*.c)
OBJS = $(patsubst %.c,$(OBJDIR)/%.o,$(SRCS))

GGUF_LIB = $(BUILD_DIR)/lib/libgguf.a

# Headers stage before the lib compiles: make.inc puts BUILD_DIR/include on
# the include path ahead of the source tree, so a stale staged header would
# otherwise shadow new declarations on incremental builds.
all: install_headers $(GGUF_LIB)

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(GGUF_LIB): $(OBJS)
	@mkdir -p $(dir $(GGUF_LIB))
	rm -f $(GGUF_LIB)
	$(AR) rcs $(GGUF_LIB) $(OBJS)

install_headers:
	@mkdir -p $(BUILD_DIR)/include
	cp ../../include/gguf.h ../../include/qwen.h $(BUILD_DIR)/include/

.PHONY: all clean install_headers

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(GGUF_LIB)