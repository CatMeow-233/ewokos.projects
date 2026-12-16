/* config.c - built-in module table for the EwokOS static CPython build.
 *
 * Hand-written replacement for the makesetup-generated Modules/config.c
 * (upstream config.c.in + Setup.stdlib.in).  Every extension listed here is
 * compiled into the interpreter by ../Makefile.  _json/_csv/array/binascii/
 * _bisect/_heapq/_statistics are deliberately NOT listed: ../Makefile builds
 * them as runtime .so plugins in lib-dynload (DYN_EXT_SRCS), loaded through
 * EwokOS libdl (HAVE_DYNAMIC_LOADING in pyconfig.h).
 *
 * The host-side _freeze_module tool compiles this same file with
 * -DEWOKOS_FREEZE_HOST so it links against the core only.
 */

#include "Python.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --- core (always present) --------------------------------------------- */
extern PyObject* PyMarshal_Init(void);
extern PyObject* PyInit__imp(void);
extern PyObject* PyInit_gc(void);
extern PyObject* PyInit__ast(void);
extern PyObject* PyInit__tokenize(void);
extern PyObject* _PyWarnings_Init(void);
extern PyObject* PyInit__string(void);

#ifndef EWOKOS_FREEZE_HOST
/* --- statically linked extension modules -------------------------------- */
extern PyObject* PyInit__abc(void);
extern PyObject* PyInit__asyncio(void);
extern PyObject* PyInit__blake2(void);
extern PyObject* PyInit__codecs(void);
extern PyObject* PyInit__codecs_cn(void);
extern PyObject* PyInit__codecs_hk(void);
extern PyObject* PyInit__codecs_iso2022(void);
extern PyObject* PyInit__codecs_jp(void);
extern PyObject* PyInit__codecs_kr(void);
extern PyObject* PyInit__codecs_tw(void);
extern PyObject* PyInit__collections(void);
extern PyObject* PyInit__contextvars(void);
extern PyObject* PyInit__datetime(void);
extern PyObject* PyInit__elementtree(void);
extern PyObject* PyInit__functools(void);
extern PyObject* PyInit__io(void);
extern PyObject* PyInit__locale(void);
extern PyObject* PyInit__lsprof(void);
extern PyObject* PyInit__md5(void);
extern PyObject* PyInit__multibytecodec(void);
extern PyObject* PyInit__opcode(void);
extern PyObject* PyInit__operator(void);
extern PyObject* PyInit__pickle(void);
extern PyObject* PyInit__posixsubprocess(void);
extern PyObject* PyInit__queue(void);
extern PyObject* PyInit__random(void);
extern PyObject* PyInit__sha1(void);
extern PyObject* PyInit__sha2(void);
extern PyObject* PyInit__sha3(void);
extern PyObject* PyInit__signal(void);
extern PyObject* PyInit__socket(void);
extern PyObject* PyInit__sre(void);
extern PyObject* PyInit__stat(void);
extern PyObject* PyInit__struct(void);
extern PyObject* PyInit__symtable(void);
extern PyObject* PyInit__thread(void);
extern PyObject* PyInit__tracemalloc(void);
extern PyObject* PyInit__typing(void);
extern PyObject* PyInit__weakref(void);
extern PyObject* PyInit__zoneinfo(void);
extern PyObject* PyInit_atexit(void);
extern PyObject* PyInit_cmath(void);
extern PyObject* PyInit_errno(void);
extern PyObject* PyInit_faulthandler(void);
extern PyObject* PyInit_fcntl(void);
extern PyObject* PyInit_grp(void);
extern PyObject* PyInit_itertools(void);
extern PyObject* PyInit_math(void);
extern PyObject* PyInit_mmap(void);
extern PyObject* PyInit_posix(void);
extern PyObject* PyInit_pwd(void);
extern PyObject* PyInit_pyexpat(void);
extern PyObject* PyInit_resource(void);
extern PyObject* PyInit_select(void);
extern PyObject* PyInit_termios(void);
extern PyObject* PyInit_time(void);
extern PyObject* PyInit_unicodedata(void);
extern PyObject* PyInit_zlib(void);
#endif /* !EWOKOS_FREEZE_HOST */

struct _inittab _PyImport_Inittab[] = {

    /* This module lives in marshal.c */
    {"marshal", PyMarshal_Init},

    /* This lives in import.c */
    {"_imp", PyInit__imp},

    /* This lives in Python/Python-ast.c */
    {"_ast", PyInit__ast},

    /* This lives in Python/Python-tokenize.c */
    {"_tokenize", PyInit__tokenize},

    /* These entries are here for sys.builtin_module_names */
    {"builtins", NULL},
    {"sys", NULL},

    /* This lives in gcmodule.c */
    {"gc", PyInit_gc},

    /* This lives in _warnings.c */
    {"_warnings", _PyWarnings_Init},

    /* This lives in Objects/unicodeobject.c */
    {"_string", PyInit__string},

#ifndef EWOKOS_FREEZE_HOST
    {"_abc", PyInit__abc},
    {"_asyncio", PyInit__asyncio},
    {"_blake2", PyInit__blake2},
    {"_codecs", PyInit__codecs},
    {"_codecs_cn", PyInit__codecs_cn},
    {"_codecs_hk", PyInit__codecs_hk},
    {"_codecs_iso2022", PyInit__codecs_iso2022},
    {"_codecs_jp", PyInit__codecs_jp},
    {"_codecs_kr", PyInit__codecs_kr},
    {"_codecs_tw", PyInit__codecs_tw},
    {"_collections", PyInit__collections},
    {"_contextvars", PyInit__contextvars},
    {"_datetime", PyInit__datetime},
    {"_elementtree", PyInit__elementtree},
    {"_functools", PyInit__functools},
    {"_io", PyInit__io},
    {"_locale", PyInit__locale},
    {"_lsprof", PyInit__lsprof},
    {"_md5", PyInit__md5},
    {"_multibytecodec", PyInit__multibytecodec},
    {"_opcode", PyInit__opcode},
    {"_operator", PyInit__operator},
    {"_pickle", PyInit__pickle},
    {"_posixsubprocess", PyInit__posixsubprocess},
    {"_queue", PyInit__queue},
    {"_random", PyInit__random},
    {"_sha1", PyInit__sha1},
    {"_sha2", PyInit__sha2},
    {"_sha3", PyInit__sha3},
    {"_signal", PyInit__signal},
    {"_socket", PyInit__socket},
    {"_sre", PyInit__sre},
    {"_stat", PyInit__stat},
    {"_struct", PyInit__struct},
    {"_symtable", PyInit__symtable},
    {"_thread", PyInit__thread},
    {"_tracemalloc", PyInit__tracemalloc},
    {"_typing", PyInit__typing},
    {"_weakref", PyInit__weakref},
    {"_zoneinfo", PyInit__zoneinfo},
    {"atexit", PyInit_atexit},
    {"cmath", PyInit_cmath},
    {"errno", PyInit_errno},
    {"faulthandler", PyInit_faulthandler},
    {"fcntl", PyInit_fcntl},
    {"grp", PyInit_grp},
    {"itertools", PyInit_itertools},
    {"math", PyInit_math},
    {"mmap", PyInit_mmap},
    {"posix", PyInit_posix},
    {"pwd", PyInit_pwd},
    {"pyexpat", PyInit_pyexpat},
    {"resource", PyInit_resource},
    {"select", PyInit_select},
    {"termios", PyInit_termios},
    {"time", PyInit_time},
    {"unicodedata", PyInit_unicodedata},
    {"zlib", PyInit_zlib},
#endif /* !EWOKOS_FREEZE_HOST */

    /* Sentinel */
    {0, 0}
};

#ifdef __cplusplus
}
#endif