# Native host build: parser + dequant + spec unit tests, no EwokOS toolchain.
CC ?= cc
CFLAGS = -O2 -g -Wall -Wextra -std=gnu11 -I../../include
SRCS = ../../libs/gguf/src/gguf.c ../../libs/gguf/src/dequant.c ../../libs/gguf/src/qwen.c
BPE_SRCS = ../../libs/bpe/src/bpe.c

all: test_gguf test_bpe

test_gguf: test_gguf.c $(SRCS)
	$(CC) $(CFLAGS) -o $@ test_gguf.c $(SRCS) -lm

test_bpe: test_bpe.c $(SRCS) $(BPE_SRCS)
	$(CC) $(CFLAGS) -I../../libs/bpe/src -o $@ test_bpe.c $(SRCS) $(BPE_SRCS) -lm

run: test_gguf test_bpe
	./test_gguf
	./test_bpe

clean:
	rm -f test_gguf test_bpe test_gguf_tmp.gguf

.PHONY: all run clean