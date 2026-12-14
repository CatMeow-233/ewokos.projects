include ../make.inc
SYS_DIR = $(ewokos)/system

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)/rootfs

# python3.12 installs its stdlib under /lib/python3.12; the pure-Python torch
# package rides along in site-packages.  The _torch CPython extension is
# driven from HERE (dependency direction: PyTorch -> Python, never the
# reverse): after libtorch.a/libkuda.a are staged, invoke the python port's
# explicit torch-ext target, which links _torch.<SOABI>.so into the stdlib's
# lib-dynload.  projects/Makefile orders PyTorch after Python so the stdlib
# tree is already installed (install-lib's rsync never deletes lib-dynload).
PY_SITE = $(TARGET_DIR)/lib/python3.12/site-packages

all: libs install-py install-ext

# kuda is not in projects/Makefile DIRS; auto-build it when its staged lib
# is absent (same idiom as qt's build.sh auto-run).
libs:
	@if [ ! -f $(BUILD_DIR)/lib/libkuda.a ]; then \
		$(MAKE) -C ../kuda ARCH=$(ARCH) HW=$(HW); \
	fi
	@$(MAKE) -C libs/torch ARCH=$(ARCH) HW=$(HW)

install-py: libs
	mkdir -p $(PY_SITE)/torch/examples
	cp torch/*.py $(PY_SITE)/torch/
	cp examples/*.py $(PY_SITE)/torch/examples/

install-ext: libs
	@$(MAKE) -C ../Python/3.12 torch-ext ARCH=$(ARCH) HW=$(HW)

clean:
	@$(MAKE) -C libs/torch ARCH=$(ARCH) HW=$(HW) clean
	rm -rf $(PY_SITE)/torch
	rm -f $(TARGET_DIR)/lib/python3.12/lib-dynload/_torch.*.so

.PHONY: all libs install-py install-ext clean