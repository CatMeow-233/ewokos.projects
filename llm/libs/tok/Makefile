PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)
OBJDIR = $(ARCH)/$(HW)

CFLAGS += -I../../include -Isrc

SRCS = $(wildcard src/*.c)
OBJS = $(patsubst %.c,$(OBJDIR)/%.o,$(SRCS))

# Distinct archive/header names: qwen/llama stage libbpe.a + bpe.h with
# model-specific semantics into the same shared tree.
TOK_LIB = $(BUILD_DIR)/lib/libllmtok.a

all: install_headers $(TOK_LIB)

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(TOK_LIB): $(OBJS)
	@mkdir -p $(dir $(TOK_LIB))
	rm -f $(TOK_LIB)
	$(AR) rcs $(TOK_LIB) $(OBJS)

install_headers:
	@mkdir -p $(BUILD_DIR)/include
	cp ../../include/tok.h $(BUILD_DIR)/include/

.PHONY: all clean install_headers

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(TOK_LIB)