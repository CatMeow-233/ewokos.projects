include ../make.inc
SYS_DIR = $(ewokos)/system

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)/rootfs

# Same site-packages ride-along as projects/PyTorch: the pure-Python vllm
# package installs under /lib/python3.12/site-packages.  The _vllm C bridge
# is driven from HERE (dependency direction: vLLM -> Python, never the
# reverse): after the gguf/tok archives are staged, invoke the python port's
# explicit vllm-ext target, which links _vllm.<SOABI>.so into the stdlib's
# lib-dynload.  projects/Makefile orders vLLM after Python and PyTorch.
# The OpenAI entrypoint is launched as a module (EwokOS execs only ELF, so
# there is no /bin/sh script wrapper): python3 -m vllm.entrypoints.openai.api_server
PY_SITE = $(TARGET_DIR)/lib/python3.12/site-packages

all: libs install-py install-ext

# libtorch.a comes from ../PyTorch (which itself auto-builds kuda); the GGUF
# and tokenizer archives come from projects/llm's libs (llm itself stays
# untouched, only its libraries are built/staged here).  Auto-build anything
# absent so a bare `make vLLM` works (PyTorch/Makefile idiom).
libs:
	@if [ ! -f $(BUILD_DIR)/lib/libtorch.a ]; then \
		$(MAKE) -C ../PyTorch ARCH=$(ARCH) HW=$(HW); \
	fi
	@$(MAKE) -C ../llm/libs/gguf ARCH=$(ARCH) HW=$(HW)
	@$(MAKE) -C ../llm/libs/tok ARCH=$(ARCH) HW=$(HW)

install-py: libs
	mkdir -p $(PY_SITE)/vllm/engine $(PY_SITE)/vllm/model_executor \
		$(PY_SITE)/vllm/examples \
		$(PY_SITE)/vllm/entrypoints/openai
	cp vllm/*.py $(PY_SITE)/vllm/
	cp vllm/engine/*.py $(PY_SITE)/vllm/engine/
	cp vllm/model_executor/*.py $(PY_SITE)/vllm/model_executor/
	cp vllm/entrypoints/*.py $(PY_SITE)/vllm/entrypoints/
	cp vllm/entrypoints/openai/*.py $(PY_SITE)/vllm/entrypoints/openai/
	cp examples/*.py $(PY_SITE)/vllm/examples/

install-ext: libs
	@$(MAKE) -C ../Python/3.12 vllm-ext ARCH=$(ARCH) HW=$(HW)

clean:
	rm -rf $(PY_SITE)/vllm
	rm -f $(TARGET_DIR)/lib/python3.12/lib-dynload/_vllm.*.so

.PHONY: all libs install-py install-ext clean