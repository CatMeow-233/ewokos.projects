#!/bin/sh
#
# Build a PIC libstdc++ for dlopen'd C++ extensions.
#
#   usage: sh build_pic_stdcpp.sh GCC_SRC_DIR
#
# Why this exists: the Arm GNU toolchain's libstdc++.a is a NON-PIC bare-metal
# build (157 of 189 members carry R_AARCH64_ADR_PREL_PG_HI21 / CALL26 relocs),
# which the linker refuses to put into a -shared object and libdl could not
# relocate anyway. There is no PIC multilib, so the library is rebuilt from
# GCC sources with -fPIC.
#
# The source MUST match the toolchain's GCC version (13.3.x for 13.3.rel1).
# The releases/gcc-13 branch head is 13.5, whose headers dropped the
# "__cplusplus >= 201402L" guard around std::atomic's constexpr ctor body in
# favour of a -Wc++14-extensions pragma that the 13.3 compiler does not honour
# for that diagnostic - src/c++11 then fails to compile in its own gnu++11
# mode. Fetch the matching release tag instead:
#
#   git clone --depth 1 --branch releases/gcc-13.3.0 --single-branch \
#       https://github.com/gcc-mirror/gcc.git .tmp/gcc133
#   sh port/ewokos/build_pic_stdcpp.sh .tmp/gcc133
#
# (or, from an existing gcc clone:
#    git fetch --depth 1 origin tag releases/gcc-13.3.0
#    git worktree add --detach ../gcc133 releases/gcc-13.3.0)
#
# The result is staged as port/ewokos/prebuilt/libstdc++.a, which the Python
# Makefile links BY EXPLICIT PATH. It deliberately does NOT live in
# system/build_aarch64/virt/lib: a full system rebuild recreates that directory
# and drops the archive, after which -lstdc++ silently falls back to the
# toolchain's non-PIC copy and the .so link dies with "dangerous relocation".
# prebuilt/ is outside both $(ARCH) (wiped by make clean) and the system build
# tree, and *.a is gitignored, so the archive survives rebuilds but is never
# committed.  The archive is OPTIONAL: without it the Python build skips the
# _ewokcpp C++ demo (and its test suite skips on the guest); run this script
# once to opt the demo in.
#
# Runtime sharing: the merged libstdc++.a also contains the libsupc++ members
# (__cxa_*, typeinfo machinery, operator new/delete). Those are STRIPPED from
# the staged archive so a C++ .so's references to them stay undefined and
# resolve against the interpreter's published C++ ABI table - one unwinder,
# one set of base type_info across the dlopen boundary. The host keeps the
# toolchain's libsupc++ (non-PIC is fine for the ET_EXEC interpreter).

set -e

if [ $# -ne 1 ] || [ ! -d "$1/libstdc++-v3" ]; then
	echo "usage: sh build_pic_stdcpp.sh GCC_SRC_DIR (with libstdc++-v3/)" >&2
	exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../../../../.." && pwd)
SRC=$(cd "$1" && pwd)
# One build tree per source tree, so switching GCC versions never reuses
# objects compiled against another version's headers.
WORK="$ROOT/.tmp/$(basename "$SRC")-build"
STAGE="$SCRIPT_DIR/prebuilt"

mkdir -p "$WORK"

# The aarch64-none-elf toolchain ships newlib but NO libgloss/libnosys, so a
# plain "g++ conftest.cc -lm" cannot link (_exit/_read/_sbrk/... undefined).
# libstdc++'s configure then sets gcc_no_link=yes and later aborts on the
# first unguarded AC_CHECK_FUNCS. Supply throwaway syscall stubs so the link
# tests behave like the toolchain's own build did. These are CONFIGURE-ONLY:
# nothing here is compiled into libstdc++.a. Passed as an OBJECT, not an
# archive: gcc appends -lc after the user LIBS, so an archive listed here
# would be scanned before libc.a pulls in the syscall users and stay empty.
if [ ! -f "$WORK/confstub.o" ]; then
	cat > "$WORK/confstub.c" <<'EOF'
/* configure-time link stubs only - never linked into any product */
void  _exit(int c) { (void)c; for(;;); }
int   _close(int f) { (void)f; return -1; }
long  _lseek(int f, long o, int w) { (void)f;(void)o;(void)w; return -1; }
long  _read(int f, void* b, unsigned long n) { (void)f;(void)b;(void)n; return -1; }
long  _write(int f, const void* b, unsigned long n) { (void)f;(void)b; return (long)n; }
void* _sbrk(long n) { (void)n; return (void*)0; }
int   _fstat(int f, void* st) { (void)f;(void)st; return -1; }
int   _isatty(int f) { (void)f; return 0; }
int   _getpid(void) { return 1; }
int   _kill(int p, int s) { (void)p;(void)s; return -1; }
int   _open(const char* p, int f, int m) { (void)p;(void)f;(void)m; return -1; }
int   _unlink(const char* p) { (void)p; return -1; }
int   _stat(const char* p, void* st) { (void)p;(void)st; return -1; }
int   _link(const char* a, const char* b) { (void)a;(void)b; return -1; }
int   _rename(const char* a, const char* b) { (void)a;(void)b; return -1; }
int   _times(void* t) { (void)t; return -1; }
int   _gettimeofday(void* tv, void* tz) { (void)tv;(void)tz; return -1; }
int   _raise(int s) { (void)s; return -1; }
int   _system(const char* s) { (void)s; return -1; }
int   _chmod(const char* p, unsigned m) { (void)p;(void)m; return -1; }
int   _chown(const char* p, unsigned u, unsigned g) { (void)p;(void)u;(void)g; return -1; }
int   _utime(const char* p, const void* t) { (void)p;(void)t; return -1; }
int   _getentropy(void* b, unsigned long n) { (void)b;(void)n; return -1; }
int   _execve(const char* p, char* const* a, char* const* e) { (void)p;(void)a;(void)e; return -1; }
int   _fork(void) { return -1; }
int   _wait(int* s) { (void)s; return -1; }
EOF
	aarch64-none-elf-gcc -fno-builtin -c -o "$WORK/confstub.o" "$WORK/confstub.c"
fi

cd "$WORK"

# Standalone libstdc++ build against the existing cross toolchain + newlib.
# --enable-cxx-flags lands in CONFIG_CXXFLAGS, appended after each directory's
# own -std=gnu++NN, so it must NOT carry a dialect: src/c++98 needs gnu++98
# (dynamic exception specifications, operator void*) and src/c++11 gnu++11.
#   -fPIC                the whole point (toolchain archive is non-PIC)
#   -mno-outline-atomics no __aarch64_* helpers are exported by the host
CXX_FLAGS='-fPIC -mno-outline-atomics'
if [ ! -f Makefile ] || [ "x$(cat configure.flags 2>/dev/null)" != "x$CXX_FLAGS" ]; then
	if [ -f Makefile ]; then
		make clean >/dev/null 2>&1 || true
	fi
	"$SRC/libstdc++-v3/configure" \
		--host=aarch64-none-elf --target=aarch64-none-elf \
		--with-newlib \
		--disable-shared --enable-static \
		--disable-multilib --disable-nls --disable-libstdcxx-pch \
		--enable-cxx-flags="$CXX_FLAGS" \
		--prefix="$WORK/install" \
		LIBS="$WORK/confstub.o"
	printf '%s\n' "$CXX_FLAGS" > configure.flags
fi

# LIBS is baked into every generated Makefile, and libtool refuses to build a
# convenience library from a non-libtool object. The stub is only needed by
# configure's link tests - the product is a static archive and links nothing -
# so strip it back out before make. Idempotent, runs even if configure was
# skipped on a re-invocation.
find "$WORK" \( -name Makefile -o -name libtool \) -type f \
	-exec sed -i.bak "s|$WORK/confstub.o||g" {} +

make -j8

# Configuring libstdc++-v3 directly (not via the top-level gcc tree) puts the
# build straight into $WORK - there is no $host/libstdc++-v3 subdirectory.
LIB="$WORK/src/.libs/libstdc++.a"
SUP="$WORK/libsupc++/.libs/libsupc++.a"
[ -f "$LIB" ] || { echo "build produced no $LIB" >&2; exit 1; }
[ -f "$SUP" ] || { echo "build produced no $SUP" >&2; exit 1; }

PIC="$WORK/libstdc++-pic.a"
cp -f "$LIB" "$PIC"
# Drop every libsupc++ member: the host owns the C++ ABI runtime.
for m in $(aarch64-none-elf-ar t "$SUP"); do
	aarch64-none-elf-ar d "$PIC" "$m"
done
aarch64-none-elf-ranlib "$PIC"

mkdir -p "$STAGE"
cp -f "$PIC" "$STAGE/libstdc++.a"
echo "staged PIC libstdc++ (supc++ members stripped) -> $STAGE/libstdc++.a"