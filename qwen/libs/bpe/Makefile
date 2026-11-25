PROJS_ROOT_DIR=../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)
OBJDIR = $(ARCH)/$(HW)

CFLAGS += -I../../include -Isrc

SRCS = $(wildcard src/*.c)
OBJS = $(patsubst %.c,$(OBJDIR)/%.o,$(SRCS))

BPE_LIB = $(BUILD_DIR)/lib/libbpe.a

all: install_headers $(BPE_LIB)

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BPE_LIB): $(OBJS)
	@mkdir -p $(dir $(BPE_LIB))
	rm -f $(BPE_LIB)
	$(AR) rcs $(BPE_LIB) $(OBJS)

install_headers:
	@mkdir -p $(BUILD_DIR)/include
	cp ../../include/bpe.h $(BUILD_DIR)/include/

.PHONY: all clean install_headers

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(BPE_LIB)