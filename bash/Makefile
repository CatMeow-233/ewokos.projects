SYS_DIR = ../../system
# Default ARCH/HW exactly like projects/make.inc so a bare `make` here works
# without a machine env (same idiom as projects/git).
ifeq ($(ARCH),)
ARCH=aarch64
endif
ifeq ($(HW),)
HW=virt
endif
include $(SYS_DIR)/platform/$(ARCH)/make.rule

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)/rootfs
UPSTREAM = upstream
PORT = port/ewokos
# Build output lives under $(ARCH); the host generators sit under $(GEN) so
# that projects/.gitignore's `**/gen/*' covers them too.
GEN = $(ARCH)/gen
OBJ = $(ARCH)/obj
HOST = $(GEN)/host

# mkbuiltins and mksyntax are BUILD-host generators; they never run on the
# target, so compile them with the host compiler.
HOSTCC ?= cc

# Release of the upstream submodule (configure.ac); the patch level is read
# from upstream/patchlevel.h by mkversion.sh.
BASH_VERSION = 5.3
BASH_RELSTATUS = release

# configure never runs here: port/ewokos/config.h is the curated result of a
# one-off cross configure (see ewokos_port.h for what was changed and why).
# The object lists below mirror what that configuration selects in upstream's
# Makefile.in files (no job control, no NLS, libc malloc, bundled readline).
# bashline.c is compiled from a build-time copy, see its rule below.
TOP_NAMES = \
	shell eval y.tab general make_cmd print_cmd dispose_cmd execute_cmd \
	variables copy_cmd error expr flags nojobs subst hashcmd hashlib \
	mailcheck trap input unwind_prot pathexp sig test version alias array \
	arrayfunc assoc braces bracecomp bashhist list stringlib \
	locale findcmd redir pcomplete pcomplib xmalloc

# builtins: one generated .c per .def (reserved.def only contributes help
# text to builtins.c), plus the hand-written sources.
BUILTIN_DEFS = \
	alias bind break builtin caller cd colon command declare echo enable \
	eval getopts exec exit fc fg_bg hash help history jobs kill let read \
	return set setattr shift source suspend test times trap type ulimit \
	umask wait pushd shopt printf complete mapfile
BUILTIN_SRCS = common evalstring evalfile getopt bashgetopt

# lib/sh: OBJECTS plus configure's LIBOBJS.  Of the latter, mktime (a cross
# configure can only guess that libc's is broken) and getcwd (see
# GETCWD_BROKEN in ewokos_port.h) are left to libc.  netopen is only called
# under NETWORK_REDIRECTIONS, which is off.
SH_NAMES = \
	clktck clock getenv oslib setlinebuf strnlen itos zread zwrite shtty \
	shmatch eaccess netconn timeval makepath pathcanon pathphys \
	tmpfile stringlist stringvec spell shquote strtrans snprintf mailstat \
	fmtulong fmtullong fmtumax zcatfd zmapfd winsize wcsdup fpurge \
	zgetline mbscmp mbsncmp uconvert ufuncs casemod input_avail mbscasecmp \
	fnxform unicode shmbchar strvis strscpy anonfile compat utf8 random \
	gettimeofday timers wcsnwidth \
	strtoumax dprintf reallocarray mbschr wcswidth inet_aton strchrnul \
	strtoimax

GLOB_NAMES = glob strmatch smatch xmbsrtowcs gmisc

# lib/readline, history and tilde included (upstream's separate libhistory
# and libtilde are subsets of this archive).
RL_NAMES = \
	readline vi_mode funmap keymaps parens search rltty complete bind \
	isearch display signals util kill undo macro input callback terminal \
	text nls misc history histexpand histfile histsearch shell savestring \
	mbutil tilde colors parse-colors xmalloc xfree compat

TOP_OBJS = $(patsubst %,$(OBJ)/%.o,$(TOP_NAMES))
BUILTIN_GEN_C = $(patsubst %,$(GEN)/builtins/%.c,$(BUILTIN_DEFS))
BUILTIN_GEN_OBJS = $(patsubst %,$(OBJ)/builtins/%.o,$(BUILTIN_DEFS) builtins)
BUILTIN_SRC_OBJS = $(patsubst %,$(OBJ)/builtins/%.o,$(BUILTIN_SRCS))
SH_OBJS = $(patsubst %,$(OBJ)/lib/sh/%.o,$(SH_NAMES))
GLOB_OBJS = $(patsubst %,$(OBJ)/lib/glob/%.o,$(GLOB_NAMES))
RL_OBJS = $(patsubst %,$(OBJ)/lib/readline/%.o,$(RL_NAMES))

# Linked as objects: the shell proper, the generated syntax table, the signal
# name table and the EwokOS glue.
OBJS = $(TOP_OBJS) $(OBJ)/bashline.o $(OBJ)/syntax.o \
	$(OBJ)/port/signames.o $(OBJ)/port/compat.o

# Archives, in upstream's link order.  They have to stay archives: readline
# carries fallback copies (xmalloc.o, shell.o) of functions the shell
# defines, which must only be pulled in when nothing else provides them.
LIB_BUILTINS = $(OBJ)/libbuiltins.a
LIB_GLOB = $(OBJ)/libglob.a
LIB_SH = $(OBJ)/libsh.a
LIB_READLINE = $(OBJ)/libreadline.a
BASH_LIBS = $(LIB_BUILTINS) $(LIB_GLOB) $(LIB_SH) $(LIB_READLINE)

# Headers generated at build time; every object waits for them.
GEN_HDRS = $(GEN)/version.h $(GEN)/pathnames.h $(GEN)/stdckdint.h \
	$(GEN)/builtins/builtext.h

# bash is not written against -std=c99 -Wall -Wextra, and its K&R-era
# leftovers would bury real diagnostics.  An implicit declaration, on the
# other hand, means a libc function the port config wrongly assumes, with a
# truncated 64-bit return value at stake: make it an error.
CFLAGS := $(filter-out -std=c99 -Wall -Wextra -Wno-implicit-function-declaration,$(CFLAGS)) \
	-std=gnu17 -ffreestanding -Werror=implicit-function-declaration \
	-DHAVE_CONFIG_H -DSHELL \
	-DPROGRAM='"bash"' -DCONF_HOSTTYPE='"$(ARCH)"' -DCONF_OSTYPE='"ewokos"' \
	-DCONF_MACHTYPE='"$(ARCH)-none-ewokos"' -DCONF_VENDOR='"none"' \
	-DLOCALEDIR='"/usr/share/locale"' -DPACKAGE='"bash"'

# Include paths per directory, as in upstream.  $(PORT) and $(GEN) stand in
# for upstream's build directory and must precede the SDK, which carries its
# own config.h, glob.h and getopt.h.
INC_TOP = -I$(PORT) -I$(GEN) -I$(UPSTREAM) -I$(UPSTREAM)/include \
	-I$(UPSTREAM)/lib -I$(BUILD_DIR)/include
INC_BUILTINS = -I$(PORT) -I$(PORT)/builtins -I$(GEN) -I$(GEN)/builtins \
	-I$(UPSTREAM) -I$(UPSTREAM)/include -I$(UPSTREAM)/lib \
	-I$(UPSTREAM)/builtins -I$(BUILD_DIR)/include
INC_SH = -I$(PORT) -I$(GEN) -I$(UPSTREAM) -I$(UPSTREAM)/lib \
	-I$(UPSTREAM)/include -I$(UPSTREAM)/lib/sh -I$(BUILD_DIR)/include
INC_GLOB = -I$(PORT) -I$(GEN) -I$(UPSTREAM) -I$(UPSTREAM)/include \
	-I$(UPSTREAM)/lib -I$(BUILD_DIR)/include
INC_RL = -I$(PORT) -I$(GEN) -I$(UPSTREAM) -I$(UPSTREAM)/lib \
	-I$(UPSTREAM)/lib/readline -I$(BUILD_DIR)/include

HOST_CFLAGS = -O2 -DCROSS_COMPILING -DHAVE_CONFIG_H -DSHELL \
	-I$(PORT) -I$(UPSTREAM) -I$(UPSTREAM)/include -I$(UPSTREAM)/lib

LDFLAGS = -L $(BUILD_DIR)/lib
# libc calls adjusted in port/ewokos/compat.c.
WRAP_LDFLAGS = --wrap=execve --wrap=getcwd --wrap=kill --wrap=tcgetattr

TASK = $(TARGET_DIR)/bin/bash

.DEFAULT_GOAL := all
all: $(TASK)

# termcap comes from the SDK's libterminfo (compiled-in entries) instead of
# upstream's lib/termcap, which wants an /etc/termcap file.
$(TASK): $(OBJS) $(BASH_LIBS) $(BUILD_DIR)/lib/libterminfo.a \
		$(BUILD_DIR)/lib/libewoksys.a
	$(LD) -Ttext=100 $(OBJS) -o $(TASK) $(LDFLAGS) $(WRAP_LDFLAGS) \
		$(BASH_LIBS) -lterminfo $(EWOK_LIBC)
	chmod 755 $(TASK)

$(LIB_BUILTINS): $(BUILTIN_GEN_OBJS) $(BUILTIN_SRC_OBJS)
$(LIB_GLOB): $(GLOB_OBJS)
$(LIB_SH): $(SH_OBJS)
$(LIB_READLINE): $(RL_OBJS)
$(BASH_LIBS):
	rm -f $@
	$(AR) rcs $@ $^

# --- target objects ---
$(TOP_OBJS): $(OBJ)/%.o: $(UPSTREAM)/%.c | $(GEN_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC_TOP) -c -o $@ $<

$(OBJ)/syntax.o $(OBJ)/bashline.o: $(OBJ)/%.o: $(GEN)/%.c | $(GEN_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC_TOP) -c -o $@ $<

$(OBJ)/port/signames.o $(OBJ)/port/compat.o: $(OBJ)/port/%.o: $(PORT)/%.c | $(GEN_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC_TOP) -c -o $@ $<

$(BUILTIN_GEN_OBJS): $(OBJ)/builtins/%.o: $(GEN)/builtins/%.c | $(GEN_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC_BUILTINS) -c -o $@ $<

$(BUILTIN_SRC_OBJS): $(OBJ)/builtins/%.o: $(UPSTREAM)/builtins/%.c | $(GEN_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC_BUILTINS) -c -o $@ $<

$(SH_OBJS): $(OBJ)/lib/sh/%.o: $(UPSTREAM)/lib/sh/%.c | $(GEN_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC_SH) -c -o $@ $<

$(GLOB_OBJS): $(OBJ)/lib/glob/%.o: $(UPSTREAM)/lib/glob/%.c | $(GEN_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC_GLOB) -c -o $@ $<

$(RL_OBJS): $(OBJ)/lib/readline/%.o: $(UPSTREAM)/lib/readline/%.c | $(GEN_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC_RL) -c -o $@ $<

# As in upstream's lib/readline/Makefile.in.
$(OBJ)/lib/readline/tilde.o: CFLAGS += -DREADLINE_LIBRARY
# printf.def assigns to a variable it only declares under HANDLE_MULTIBYTE;
# see ewokos_fixups.h.
$(OBJ)/builtins/printf.o: CFLAGS += -Dmb_cur_max=ewokos_printf_mb_cur_max
# bash's main takes envp; port/ewokos/compat.c supplies the real main.
$(OBJ)/shell.o: CFLAGS += -Dmain=bash_main

# --- build-host generators ---
$(HOST)/mksyntax: $(UPSTREAM)/mksyntax.c $(UPSTREAM)/syntax.h $(PORT)/buildconf.h
	@mkdir -p $(HOST)
	$(HOSTCC) $(HOST_CFLAGS) -o $@ $<

$(HOST)/mkbuiltins: $(UPSTREAM)/builtins/mkbuiltins.c $(PORT)/buildconf.h
	@mkdir -p $(HOST)
	$(HOSTCC) $(HOST_CFLAGS) -o $@ $<

# --- generated sources (kept out of upstream/) ---
$(GEN)/syntax.c: $(HOST)/mksyntax
	@mkdir -p $(GEN)
	$(HOST)/mksyntax -o $@

# bash 5.3 has a typo (`rl_point++:') in the branch of bashline.c that is
# only compiled without HANDLE_MULTIBYTE.  Build from a corrected copy so
# that upstream stays unmodified.
$(GEN)/bashline.c: $(UPSTREAM)/bashline.c
	@mkdir -p $(GEN)
	{ echo '#line 1 "$<"'; sed -e 's/rl_point++:/rl_point++;/' $<; } > $@

# mkbuiltins writes its output into the current directory.
$(BUILTIN_GEN_C): $(GEN)/builtins/%.c: $(UPSTREAM)/builtins/%.def $(HOST)/mkbuiltins
	@mkdir -p $(GEN)/builtins
	cd $(GEN)/builtins && $(CURDIR)/$(HOST)/mkbuiltins \
		-D $(CURDIR)/$(UPSTREAM)/builtins $(CURDIR)/$<

# One run emits both files; builtins.c hangs off builtext.h.
BUILTIN_DEFSRC = $(patsubst %,$(UPSTREAM)/builtins/%.def,$(BUILTIN_DEFS) reserved)
$(GEN)/builtins/builtext.h: $(BUILTIN_DEFSRC) $(HOST)/mkbuiltins
	@mkdir -p $(GEN)/builtins
	cd $(GEN)/builtins && $(CURDIR)/$(HOST)/mkbuiltins \
		-externfile builtext.h -includefile builtext.h \
		-structfile builtins.c -noproduction \
		-D $(CURDIR)/$(UPSTREAM)/builtins \
		$(patsubst %,$(CURDIR)/%,$(BUILTIN_DEFSRC))
$(GEN)/builtins/builtins.c: $(GEN)/builtins/builtext.h ;

$(GEN)/version.h: $(UPSTREAM)/patchlevel.h $(UPSTREAM)/support/mkversion.sh
	@mkdir -p $(GEN)
	cd $(GEN) && sh $(CURDIR)/$(UPSTREAM)/support/mkversion.sh -b \
		-S $(CURDIR)/$(UPSTREAM) -s $(BASH_RELSTATUS) \
		-d $(BASH_VERSION) -o version.h

$(GEN)/pathnames.h: $(UPSTREAM)/pathnames.h.in
	@mkdir -p $(GEN)
	sed -e 's|@DEBUGGER_START_FILE@|/usr/share/bashdb/bashdb-main.inc|g' $< > $@

# The toolchain has no C23 <stdckdint.h>; upstream ships a replacement.
$(GEN)/stdckdint.h: $(UPSTREAM)/include/stdckdint.in.h
	@mkdir -p $(GEN)
	cp $< $@

clean:
	rm -rf $(ARCH)
	rm -f $(TASK)

.PHONY: all clean
