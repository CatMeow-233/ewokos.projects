/* EwokOS main for the CPython interpreter.
 *
 * Replaces upstream Programs/python.c (a one-line Py_BytesMain call) with the
 * same call plus one port-specific step: publishing the interpreter's C API
 * as a libdl host table BEFORE the interpreter starts.
 *
 * Why this is needed: EwokOS links every program statically, so the python
 * binary carries no .dynsym for a dlopen'd extension to resolve against (see
 * system/basic/libs/dl/include/dl/dl.h).  libdl's generated table covers the
 * EWOK_LIBC archives only; the ~1500 Py / _Py prefixed symbols an extension
 * references live in this executable.  gen_pyexport.sh nm's the interpreter
 * objects into a sorted dl_symbol_t array (pyexport.c), and
 * dl_host_publish_table() makes it the host ABI scope ahead of the libc
 * table - exactly where a Linux extension would find the main executable's
 * symbols.
 */

#include <dl/dl.h>
#include "Python.h"

extern const dl_symbol_t __python_dl_abi[];
extern const uint32_t    __python_dl_abi_count;

/* libm surface for extensions that call it directly (_statistics: log/sqrt);
 * openlibm is outside the EWOK_LIBC archives the libc table covers. */
extern const dl_symbol_t __python_dl_math[];
extern const uint32_t    __python_dl_math_count;

/* The interpreter's own exception frames. This executable carries the shared
 * C++ runtime (__cxa_throw, __gxx_personality_v0, _Unwind_*), so the first
 * frame any throw has to unwind is __cxa_throw's - which lives here, not in
 * the extension. libgcc only searches tables handed to __register_frame(),
 * and -nostdlib drops the crtbeginS.o that would normally do it, so without
 * this call _Unwind_RaiseException() finds no FDE, returns _URC_END_OF_STACK
 * and libstdc++ std::terminate()s the process: every C++ throw would kill
 * python silently. libdl registers each dlopen'd object's frames the same
 * way; this is the host side of that pair.
 *
 * The bounds come from eh_frame_begin.S / eh_frame_end.S, the two anchors on
 * the link line that replace crtbeginS.o/crtendS.o's __EH_FRAME_BEGIN__ and
 * terminating zero word. */
extern char __ewok_eh_frame_begin[];
extern void __register_frame(void*);

static void
register_host_eh_frames(void)
{
    /* An empty section starts with the terminator word; __register_frame()
     * ignores it, but skip the call so a python built with no C++ runtime at
     * all does not depend on the symbol being present. */
    if (*(const unsigned int*)__ewok_eh_frame_begin == 0)
        return;
    __register_frame(__ewok_eh_frame_begin);
}

int
main(int argc, char **argv)
{
    /* Refusal here is fatal-by-degradation, not a crash: without the table
     * every extension import fails with "undefined symbol", which is a far
     * worse diagnostic than this line on the console. */
    if (dl_host_publish_table(__python_dl_abi, __python_dl_abi_count) != 0) {
        fprintf(stderr, "python: cannot publish the C API export table; "
                        "extension (.so) imports will fail\n");
    }
    if (dl_host_publish_table(__python_dl_math, __python_dl_math_count) != 0) {
        fprintf(stderr, "python: cannot publish the libm export table; "
                        "extensions calling libm directly will fail\n");
    }
    register_host_eh_frames();
    return Py_BytesMain(argc, argv);
}