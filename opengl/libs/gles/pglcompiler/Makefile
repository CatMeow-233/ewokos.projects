PROJS_ROOT_DIR=../../../..
include $(PROJS_ROOT_DIR)/make.inc

BUILD_DIR = $(EWOKOS_SYS_DIR)/build_$(ARCH)/$(HW)
# Private intermediate: gles/Makefile folds it into libGLESv2.a together with
# the machine backend archive, so apps never see it.
LIB       = $(BUILD_DIR)/lib/.gles_priv/libpglcompiler_fe.a

.PHONY: all clean

# Build gate: the GPU route (PGL_G3D, machine GPU compiler backend supplies
# port/) or the CPU shader-JIT route (PGL_SHADER_JIT, exported by
# gles/Makefile on aarch64/x86 CPU targets; the port/ shims then come from
# shaderjit/, shared by the NEON and x86 SSE2 backends, which drive this same
# frontend).  Everywhere else the frontend is a no-op and portablegl keeps
# its CPU rasterizer.
ifeq ($(PGL_G3D),yes)
ifeq ($(PGL_G3D_COMPILER_DIR),)
$(error pglcompiler: PGL_G3D=yes but PGL_G3D_COMPILER_DIR is empty - the platform must export it from machines/<hw>/system/make.inc, pointing at the machine's GPU compiler backend dir (holding port/mesa_config.h))
endif
PORT_DIR = $(PGL_G3D_COMPILER_DIR)/port
else ifeq ($(PGL_SHADER_JIT),yes)
# relative to this Makefile's dir (pglcompiler/); shaderjit/ is a sibling
PORT_DIR = ../shaderjit/port
else
PGLC_SKIP = yes
endif

ifeq ($(PGLC_SKIP),yes)

all:
	@echo "pglcompiler: skipped (PGL_G3D=$(PGL_G3D) PGL_SHADER_JIT=$(PGL_SHADER_JIT); no compiler route)"

clean:
	@true

else

# Objects are keyed by $(HW), not just $(ARCH): every machine's port/ headers
# (mesa_config.h) and SDK include staging differ, so a shared $(ARCH)/ tree
# would let one machine reuse another's stale objects (see gles/Makefile).
OBJDIR = $(ARCH)/$(HW)

# === include order ==========================================================
# $(PORT_DIR) MUST come first: its assert.h shim uses #include_next to wrap
# the SDK <assert.h> (adding C11 static_assert) and its syslog.h shim shadows the
# absent system one. make.inc already appended "-I include -I $(SDK_DIR)/include",
# so prepend with ':=' to win the search. This order is the one validated against
# ast_to_hir.cpp / glsl_to_nir.cpp / ralloc.c (see VENDORED.txt).
# compiler/nir is on the path so the bare "nir_defines.h" (gl_nir_linker.h) and
# "nir.h"/"nir_search.h" includes resolve, exactly as mesa's inc_compiler_nir
# does for those targets. compiler/glsl is on the path for the same reason
# (mesa's inc_glsl = include_directories('glsl')): the frontend driver
# pglcompiler_frontend.cpp lives at the lib root, not inside compiler/glsl, so
# it cannot reach the frontend headers (glsl_parser_extras.h,
# standalone_scaffolding.h, gl_nir_linker.h, builtin_functions.h, linker_util.h)
# by sibling quote-include the way the vendored glsl/*.cpp do.
PGLC_INC = \
	-I$(PORT_DIR) \
	-Iinclude \
	-Imesa/include \
	-Imesa/src \
	-Imesa/src/compiler \
	-Imesa/src/compiler/glsl \
	-Imesa/src/compiler/nir \
	-Imesa/src/mesa
PGLC_FORCEINC = -include $(PORT_DIR)/mesa_config.h

# -w: mesa is vendored third-party code; the -Wall/-Wextra/-pedantic flood from
#     make.rule is pure noise here. -std=gnu11 / -std=gnu++17 are appended LAST
#     so they override make.rule's -std=c99 / -std=c++14 (GCC honours the last
#     -std). gnu11/gnu++17 give mesa the statement-expressions, typeof and C++17
#     features it relies on.
# -DNDEBUG: build the frontend mesa in its RELEASE configuration.  Without it the
#     debug-only NIR validator (nir_validate.c is guarded by #ifndef NDEBUG, and
#     nir.h swaps every nir_validate_*/nir_metadata_*_validation_flag entry for a
#     no-op inline under NDEBUG) is compiled in and run after EVERY NIR pass plus
#     the direct calls in gl_nir_linker.c/glsl_to_nir.cpp.  That validator is a
#     pure checker - it does not affect codegen - but it NULL-derefs (data-abort,
#     fault=0x0) while cloning a per-element table on large fullscreen effects
#     (city's ~51-function FS with big const arrays), crashing the app AFTER the
#     backend already compiled+uploaded a valid compute kernel.  Defining NDEBUG
#     here (all #else no-op inlines are present, so the link stays consistent)
#     removes that whole crash class and the per-pass validation overhead, with
#     byte-identical QPU output.  Scoped to this frontend archive only.
CFLAGS   := $(PGLC_INC) $(PGLC_FORCEINC) $(CFLAGS) -w -DNDEBUG -std=gnu11
CXXFLAGS := $(PGLC_INC) $(PGLC_FORCEINC) $(CXXFLAGS) -w -DNDEBUG -std=gnu++17

# x86 make.rule builds -ffreestanding (implies -fno-builtin), so mesa's alloca()
# (nir_vla.h -> c99_alloca.h -> stdlib.h, no alloca decl in the SDK) stays a real
# library call and the link fails; aarch64 has no -ffreestanding so GCC expands
# it inline. Force the builtin explicitly, scoped to this archive only.
ifeq ($(ARCH),x86)
CFLAGS   += -Dalloca=__builtin_alloca
CXXFLAGS += -Dalloca=__builtin_alloca
# The x86_64-elf toolchain emits NATIVE initial-exec TLS (%fs segment), but
# EwokOS x86 has no FS-base/TLS carry (the kernel only saves a TLS base on
# aarch64/riscv), so any %fs access faults with #GP. Demote mesa's TLS vars
# (u_call_once.c, u_debug.c, os_misc.c, ...) to ordinary static storage:
# process-shared, exactly the libgcc-emutls semantics documented in
# libewoksys/src/tls/emutls.c for arches without a kernel-carried TLS base.
# The frontend is single-threaded per process, so this is semantically safe.
# c11/threads.h guards its thread_local macro with #ifndef, so these win.
CFLAGS   += -Dthread_local= -D_Thread_local= -D__thread=
CXXFLAGS += -Dthread_local= -D_Thread_local= -D__thread=
endif

# === sources ================================================================
S = mesa/src

# util (C): exclude the disk-cache / DB / socket / dlopen / backtrace / x86-asm
# / XML / android / video / process-info files. All are Linux- or host-only and
# none is reachable from the GLSL->NIR path; any symbol they would have
# provided is stubbed at link time if still referenced.
UTIL_EXCL = \
	$(S)/util/build_id.c \
	$(S)/util/cache_ops_aarch64.c $(S)/util/cache_ops_null.c \
	$(S)/util/cache_ops_x86.c $(S)/util/cache_ops_x86_clflushopt.c \
	$(S)/util/disk_cache.c $(S)/util/disk_cache_os.c \
	$(S)/util/fossilize_db.c \
	$(S)/util/mesa_cache_db.c $(S)/util/mesa_cache_db_multipart.c \
	$(S)/util/os_file_notify.c $(S)/util/os_socket.c \
	$(S)/util/parson.c $(S)/util/streaming-load-memcpy.c \
	$(S)/util/thread_sched.c \
	$(S)/util/u_debug_stack.c $(S)/util/u_debug_symbol.c $(S)/util/u_dl.c \
	$(S)/util/u_process.c $(S)/util/u_shader_variant_cache.c \
	$(S)/util/u_sync_provider.c \
	$(S)/util/vl_zscan_data.c $(S)/util/xmlconfig.c
UTIL_C = $(filter-out $(UTIL_EXCL), $(wildcard $(S)/util/*.c))

# util (C++): none. u_qsort.cpp needs C++ <thread> (absent from EWOK_STL); its
# only exported symbol, util_tls_qsort_r (the util_qsort_r fallback in
# u_qsort.h), is provided TLS-based in pglcompiler_ewokos.c instead. The ASTC
# LUT/codec tables and the android backtrace symbolizer are host/codec-only.
UTIL_CXX =

# util/format codecs (u_format_table.c references their fetch/unpack fns).
# u_format_tests.c is a standalone test harness with its own main().
FORMAT_C = $(filter-out $(S)/util/format/u_format_tests.c, $(wildcard $(S)/util/format/*.c))

# blake3: portable + dispatch always; the NEON kernel only on aarch64 (it
# includes <arm_neon.h> unconditionally). On x86 the dispatcher references the
# SSE2/SSE41/AVX2/AVX512 kernels unless they are compiled out, so force the
# portable path with BLAKE3_NO_* (same flags the host oracle builds with).
BLAKE3_C = $(S)/util/blake3/blake3.c $(S)/util/blake3/blake3_dispatch.c \
	$(S)/util/blake3/blake3_portable.c
ifeq ($(ARCH),aarch64)
BLAKE3_C += $(S)/util/blake3/blake3_neon.c
endif
ifeq ($(ARCH),x86)
CFLAGS += -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX2 -DBLAKE3_NO_AVX512
endif

# compiler top level. builtin_types.c is the GENERATED builtin-name table; the
# real glsl/builtin_types.cpp defines the type instances (different symbols, so
# both are needed and do not collide).
COMPILER_C = $(S)/compiler/builtin_types.c $(S)/compiler/glsl_types.c \
	$(S)/compiler/shader_enums.c

# NIR: every pass. nir_opt_algebraic.c (~49 MB generated) is deliberately not
# vendored; its 6 entry points are no-op stubbed in pglcompiler_stubs.c
# (correctness is unaffected - algebraic rewriting is an optimisation only).
# nir_stub.c is Microsoft's empty no-op nir_print_shader() - an ALTERNATIVE to
# the real printer in nir_print.c. Both match the wildcard and both define
# nir_print_shader strongly, so the stub is dropped and nir_print.c wins (it also
# supplies nir_print_shader_annotated, which the stub lacks).
NIR_C = $(filter-out $(S)/compiler/nir/nir_stub.c, $(wildcard $(S)/compiler/nir/*.c))

# GLSL frontend (C++): exclude the standalone CLI driver (main.cpp/standalone.cpp
# have main()) and the shader disk-cache / serialize pair (host-only). Keeps
# ast_to_hir, glsl_to_nir, the bison/flex parser+lexer, the linker,
# builtin_functions and all ir_*/lower_*/opt_* passes.
# standalone_scaffolding.cpp IS built: it is mesa's own context-free stub set for
# running the GLSL compiler with no real GL context. It defines the
# _mesa_new_shader / _mesa_problem / _mesa_reference_shader_program_data /
# _mesa_shader_debug / _mesa_delete_shader / _mesa_delete_linked_shader and
# _mesa_program_state_{string,flags} stubs, plus the initialize_context_to_defaults
# / standalone_create_shader_program helpers pglcompiler_frontend.cpp reuses.
GLSL_EXCL = \
	$(S)/compiler/glsl/main.cpp $(S)/compiler/glsl/standalone.cpp \
	$(S)/compiler/glsl/shader_cache.cpp $(S)/compiler/glsl/serialize.cpp
GLSL_CXX = $(filter-out $(GLSL_EXCL), $(wildcard $(S)/compiler/glsl/*.cpp))

# GLSL NIR link/lower helpers (C).
GLSL_C = $(wildcard $(S)/compiler/glsl/*.c)

# glcpp preprocessor library. glcpp.c is the standalone driver (has main()) and
# pp_standalone_scaffolding.c is its support; libglcpp = lex + parse + pp.c.
GLCPP_C = $(S)/compiler/glsl/glcpp/glcpp-lex.c \
	$(S)/compiler/glsl/glcpp/glcpp-parse.c $(S)/compiler/glsl/glcpp/pp.c

# mesa/program: the symbol table (GLSL parser scopes) plus prog_parameter.c (the
# gl_program_parameter_list that gl_nir_link_uniforms.c fills). prog_parameter.c is
# the real upstream impl; its only external calls (_mesa_problem and
# _mesa_program_state_{string,flags}) are satisfied by standalone_scaffolding.cpp.
MESAPROG_C = $(S)/mesa/program/symbol_table.c $(S)/mesa/program/prog_parameter.c

# mesa/main: headers are vendored but the GL-context .c files are not, so the
# _mesa_* functions the compiler references are stubbed. The one exception is
# extensions_table.c: a dependency-free data table (the EXT(...) list in
# extensions_table.h) defining _mesa_extension_table for the parser's #extension
# handling.
MAINEXT_C = $(S)/mesa/main/extensions_table.c

# c11 compatibility layer: mesa's own portable implementations of the C11 threads
# API (thrd_*/cnd_*/mtx_*/tss_*/call_once) on top of pthreads, and of c23
# timespec_get on top of clock_gettime. Both are platform-independent (the EwokOS
# SDK provides pthread_* and clock_gettime), so they belong in the compiler rather
# than the platform glue. threads_win32.c is the Windows counterpart, not built.
C11_C = $(S)/c11/impl/threads_posix.c $(S)/c11/impl/time.c

# Portable vendoring stubs (the algebraic no-ops that are pure optimisations,
# _mesa_error_no_memory, the GLSL #include cursor trio). Platform-independent.
STUBS_C = pglcompiler_stubs.c

# EwokOS-only glue (util_get_process_name, util_tls_qsort_r, mkstemps,
# pthread_getcpuclockid, open_memstream): the SDK/libc gaps the archive needs,
# archived in so an app links the compiler self-contained. A glibc/macOS host
# supplies these symbols, so this is the only EwokOS-specific object.
EWOKOS_GLUE_C = pglcompiler_ewokos.c

# === frontend entry ==========================================================
#   pglcompiler_frontend.cpp (C++) - runs the GLSL frontend (preprocess/parse/
#                          HIR/NIR/link, all C++-linkage) plus the state-tracker
#                          lowering, and exports the linked NIR to the machine
#                          backend through pglcompiler_frontend.h.
#   pglcompiler_algebraic.c (C) - the focused nir_opt_algebraic() that lowers
#                          fdiv/fsqrt/fpow/fmod/frem/ffract/flrp/ffma (+ fsat
#                          under options->lower_fsat) into primitives every
#                          backend supports (the generated generic pass is not
#                          vendored).
# The GPU backend (NIR->ISA, device info, wire-blob serializer, texture layout)
# is NOT here: it is the machine library under PGL_G3D_COMPILER_DIR.
ENTRY_C   = pglcompiler_algebraic.c
ENTRY_CXX = pglcompiler_frontend.cpp

SRCS_C   = $(UTIL_C) $(FORMAT_C) $(BLAKE3_C) $(COMPILER_C) $(NIR_C) \
	$(GLSL_C) $(GLCPP_C) $(MESAPROG_C) \
	$(MAINEXT_C) $(C11_C) $(STUBS_C) $(EWOKOS_GLUE_C) $(ENTRY_C)
SRCS_CXX = $(UTIL_CXX) $(GLSL_CXX) $(ENTRY_CXX)

# Objects mirror the source tree under $(OBJDIR)/.
OBJS = $(SRCS_C:%.c=$(OBJDIR)/%.o) $(SRCS_CXX:%.cpp=$(OBJDIR)/%.o)

# Client contract headers installed into the SDK (see the install rule below).
# Defined BEFORE `all:` so the prerequisite list expands non-empty.
INSTALLED_HDRS = $(BUILD_DIR)/include/pglcompiler.h \
        $(BUILD_DIR)/include/geom_raster_cs.h

all: $(LIB) $(INSTALLED_HDRS)

# === pre-generated parser/lexer guard =======================================
# mesa's bison/flex outputs ship in-tree (glcpp-parse.c/.h, glcpp-lex.c,
# glsl_parser.cpp/.h, glsl_lexer.cpp). macOS /usr/bin/yacc is an xcrun shim
# that fails without full Xcode ("tool 'bison' requires Xcode"), and checkout
# mtimes can leave a .y newer than its shipped .c, firing make's built-in
# yacc rule. Prefer a real bison/flex (Homebrew keg paths first) when one
# works; otherwise keep the shipped files and settle their timestamps so the
# build neither fails nor retries regeneration on every invocation. These
# explicit rules also override the built-in %.h: %.y rule that -MMD deps hit.
# NOTE: kept AFTER `all:` - the first target in the file becomes make's
# default goal, and a guard rule placed earlier would steal it.
BISON_BIN := $(firstword $(shell for b in /opt/homebrew/opt/bison/bin/bison /usr/local/opt/bison/bin/bison; do test -x $$b && echo $$b && break; done; yacc --version >/dev/null 2>&1 && echo yacc))
FLEX_BIN := $(firstword $(shell for f in /opt/homebrew/opt/flex/bin/flex /usr/local/opt/flex/bin/flex; do test -x $$f && echo $$f && break; done; flex --version >/dev/null 2>&1 && echo flex))

define regen_parser
	@if [ -n "$(BISON_BIN)" ]; then \
		$(BISON_BIN) -p $(4) -d -o $(1) $(2); \
	elif [ -f $(1) ]; then \
		echo "note: keeping pre-generated $(1) (no working bison)"; \
		touch $(1) $(3); \
	else \
		echo "error: $(1) missing and no working bison (brew install bison)"; exit 1; \
	fi
endef

define regen_lexer
	@if [ -n "$(FLEX_BIN)" ]; then \
		$(FLEX_BIN) -o $(1) $(2); \
	elif [ -f $(1) ]; then \
		echo "note: keeping pre-generated $(1) (no working flex)"; \
		touch $(1); \
	else \
		echo "error: $(1) missing and no working flex (brew install flex)"; exit 1; \
	fi
endef

# The -p prefixes are part of the contract: glcpp.c declares
# glcpp_parser_debug and the glsl parser maps yydebug to _mesa_glsl_debug,
# so regenerating WITHOUT them silently renames the debug symbols.
$(S)/compiler/glsl/glcpp/glcpp-parse.c: $(S)/compiler/glsl/glcpp/glcpp-parse.y
	$(call regen_parser,$@,$<,$(@:.c=.h),glcpp_parser)
$(S)/compiler/glsl/glcpp/glcpp-parse.h: $(S)/compiler/glsl/glcpp/glcpp-parse.y
	$(call regen_parser,$(@:.h=.c),$<,$@,glcpp_parser)
$(S)/compiler/glsl/glcpp/glcpp-lex.c: $(S)/compiler/glsl/glcpp/glcpp-lex.l
	$(call regen_lexer,$@,$<)
$(S)/compiler/glsl/glsl_parser.cpp: $(S)/compiler/glsl/glsl_parser.yy
	$(call regen_parser,$@,$<,$(S)/compiler/glsl/glsl_parser.h,_mesa_glsl_)
$(S)/compiler/glsl/glsl_parser.h: $(S)/compiler/glsl/glsl_parser.yy
	$(call regen_parser,$(S)/compiler/glsl/glsl_parser.cpp,$<,$@,_mesa_glsl_)
$(S)/compiler/glsl/glsl_lexer.cpp: $(S)/compiler/glsl/glsl_lexer.ll
	$(call regen_lexer,$@,$<)

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Only the client contract header and the GLSL kernel text are installed; the
# frontend-internal header stays private to the backend build (which reaches
# it through PGLC_FE_DIR). The install is a REAL target, not a side effect of
# the archive rule: when $(LIB) is already up to date the recipe never runs,
# so a missing/stale SDK header (fresh SDK staging, header-only change) would
# never be reinstalled and downstream portablegl fails on <pglcompiler.h>.
$(LIB): $(OBJS)
	@mkdir -p $(dir $(LIB))
	$(AR) rcs $(LIB) $(OBJS)

$(BUILD_DIR)/include/%.h: include/%.h
	@mkdir -p $(dir $@)
	cp $< $@

clean:
	rm -rf $(ALL_ARCH_DIRS)
	rm -f $(LIB) $(BUILD_DIR)/include/pglcompiler.h $(BUILD_DIR)/include/geom_raster_cs.h $(BUILD_DIR)/include/v3dcompiler.h

endif
