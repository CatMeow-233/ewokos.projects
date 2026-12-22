SYS_DIR = ../../system
# This Makefile includes the platform make.rule directly (not via
# projects/make.inc), so a bare `make` here -- e.g. `make clean` from
# projects/ with no machine env -- had ARCH empty and died at parse time
# on '../../system/platform//make.rule'.  Default ARCH/HW exactly like
# projects/make.inc does.
ifeq ($(ARCH),)
ARCH=aarch64
endif
ifeq ($(HW),)
HW=virt
endif
include $(SYS_DIR)/platform/$(ARCH)/make.rule

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)/rootfs
UPSTREAM_DIR = upstream
PORT_DIR = port/ewokos
# upstream is a pristine submodule (git v2.47.1). The EwokOS deltas live in
# $(PORT_DIR): config.mak is copied in (upstream's own .gitignore covers it)
# and upstream.patch is applied before building; `make clean` reverts both,
# so the submodule goes back to zero diff.
UPSTREAM_PATCH = $(abspath $(PORT_DIR)/upstream.patch)
TINYHTTPSC_DIR = ../browser/libs/ewebview/libtinyhttpsc
# The EwokOS libc <regex.h> provides only POSIX regexec (REG_NOTBOL/REG_NOTEOL)
# and no REG_STARTEND, which git-compat-util.h hard-requires. NO_REGEX makes git
# compile its own compat/regex (which supports REG_STARTEND) instead.
UPSTREAM_MAKE = $(MAKE) -C $(UPSTREAM_DIR) SHELL=/bin/sh uname_S=EwokOS \
	NO_REGEX=NeedsStartEnd \
	ARCH="$(ARCH)" HW="$(HW)" BUILD_DIR="$(abspath $(BUILD_DIR))" \
	CC="$(CC)" AR="$(AR)" \
	CFLAGS="$(CFLAGS) -ffreestanding -Icompat/regex" \
	LDFLAGS="-nostdlib -Wl,-Ttext=100 -L$(abspath $(BUILD_DIR))/lib" \
	EWOK_LIBC="-Wl,--start-group -lewoksys -lc -lgloss -Wl,--end-group"

.PHONY: all clean upstream-git upstream-prepare
all: upstream-git

upstream-prepare:
	@if [ ! -f $(UPSTREAM_DIR)/Makefile ]; then \
		echo "git/upstream is empty: run 'git submodule update --init git/upstream' in projects/"; \
		exit 1; \
	fi
	@cd $(UPSTREAM_DIR) && \
		(git apply --reverse --check $(UPSTREAM_PATCH) 2>/dev/null || git apply $(UPSTREAM_PATCH))
	@cmp -s $(PORT_DIR)/config.mak $(UPSTREAM_DIR)/config.mak || \
		cp $(PORT_DIR)/config.mak $(UPSTREAM_DIR)/config.mak

upstream-git: upstream-prepare $(BUILD_DIR)/lib/libtinyhttpsc.a
	$(UPSTREAM_MAKE) git git-remote-http git-remote-https
	mkdir -p $(TARGET_DIR)/bin $(TARGET_DIR)/usr/libexec/git-core
	cp $(UPSTREAM_DIR)/git $(TARGET_DIR)/bin/git
	cp $(UPSTREAM_DIR)/git $(TARGET_DIR)/usr/libexec/git-core/git
	cp $(UPSTREAM_DIR)/git-remote-http $(TARGET_DIR)/usr/libexec/git-core/git-remote-http
	cp $(UPSTREAM_DIR)/git-remote-https $(TARGET_DIR)/usr/libexec/git-core/git-remote-https

$(BUILD_DIR)/lib/libtinyhttpsc.a:
	$(MAKE) -C $(TINYHTTPSC_DIR) OS_TYPE=ewokos ARCH="$(ARCH)" HW="$(HW)"

clean:
	@if [ -f $(UPSTREAM_DIR)/Makefile ]; then \
		$(UPSTREAM_MAKE) clean; \
		cd $(UPSTREAM_DIR) && \
		(git apply --reverse --check $(UPSTREAM_PATCH) 2>/dev/null && git apply --reverse $(UPSTREAM_PATCH) || true); \
	fi
	rm -f $(UPSTREAM_DIR)/config.mak
	rm -rf build_$(ARCH)
	rm -f $(TARGET_DIR)/bin/git $(TARGET_DIR)/usr/libexec/git-core/git
	rm -f $(TARGET_DIR)/usr/libexec/git-core/git-remote-http
	rm -f $(TARGET_DIR)/usr/libexec/git-core/git-remote-https
