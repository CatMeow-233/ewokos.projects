PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)
OBJDIR = $(ARCH)/$(HW)

CFLAGS += -I../../include -I$(PROJS_ROOT_DIR)/kuda/include

SRCS = $(wildcard src/*.c)
OBJS = $(patsubst %.c,$(OBJDIR)/%.o,$(SRCS))

LLM_LIB = $(BUILD_DIR)/lib/libllm.a

all: install_headers $(LLM_LIB)

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(LLM_LIB): $(OBJS)
	@mkdir -p $(dir $(LLM_LIB))
	rm -f $(LLM_LIB)
	$(AR) rcs $(LLM_LIB) $(OBJS)

install_headers:
	@mkdir -p $(BUILD_DIR)/include
	cp ../../include/llm.h $(BUILD_DIR)/include/

.PHONY: all clean install_headers

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(LLM_LIB)