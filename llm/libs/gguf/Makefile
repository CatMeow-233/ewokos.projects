PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)

# Object dir keyed by ARCH+HW: switching machines is always a fresh compile.
OBJDIR = $(ARCH)/$(HW)

CFLAGS += -I../../include

# Wildcard picks up dequant.c, gguf.c, quant.c and iquant.c (i-quant deqs).
SRCS = $(wildcard src/*.c)
OBJS = $(patsubst %.c,$(OBJDIR)/%.o,$(SRCS))

# Distinct archive name: projects/qwen and projects/llama stage their own
# libgguf.a (with arch validators) into the same shared tree.
GGUF_LIB = $(BUILD_DIR)/lib/libllmgguf.a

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
	cp ../../include/gguf.h $(BUILD_DIR)/include/

.PHONY: all clean install_headers

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(GGUF_LIB)