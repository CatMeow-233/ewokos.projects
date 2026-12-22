"""Native (C) extension coverage for the EwokOS build.

Every extension in projects/python/3.12/Makefile's EXT_SRCS is linked into
the interpreter, so each must appear in sys.builtin_module_names.
_json/_csv/array/binascii/_bisect/_heapq/_statistics are the exception: they
are shipped as runtime .so plugins (see test_stdlib_dynload.py); the
functional tests below still exercise them, now through the dlopen path.
The POSIX-facing modules (fcntl/mmap/pwd/grp/resource/termios/signal) run
against EwokOS libc.
"""
import array
import io
import os
import sys
import tempfile
import unittest

# Mirrors EXT_SRCS + cjkcodecs + _sre/_io; core builtins (sys/gc/marshal)
# are always present and not listed.  The DYN_EXT_SRCS modules (_json, _csv,
# array, binascii, _bisect, _heapq, _statistics) are runtime .so plugins and
# are covered by test_stdlib_dynload.py instead.
NATIVE_MODULES = (
    "_abc", "_asyncio", "_blake2", "_codecs",
    "_codecs_cn", "_codecs_hk", "_codecs_iso2022", "_codecs_jp",
    "_codecs_kr", "_codecs_tw", "_collections", "_contextvars",
    "_datetime", "_elementtree", "_functools", "_io",
    "_locale", "_lsprof", "_md5", "_multibytecodec", "_opcode", "_operator",
    "_pickle", "_posixsubprocess", "_queue", "_random", "_sha1", "_sha2",
    "_sha3", "_socket", "_sre", "_stat", "_struct",
    "_symtable", "_thread", "_tracemalloc", "_typing", "_weakref",
    "_zoneinfo", "atexit", "cmath", "errno",
    "faulthandler", "fcntl", "grp", "itertools", "math", "mmap", "posix",
    "pwd", "pyexpat", "resource", "select", "_signal", "termios", "time",
    "unicodedata", "zlib",
)

# EwokOS guest reports an unknown platform; dev hosts are skipped for the
# platform-honest negative tests (hosts DO support file mmap / file locks).
ON_HOST = sys.platform in ("darwin", "linux", "win32")


class TestBuiltinRegistry(unittest.TestCase):
    @unittest.skipIf(ON_HOST, "static EwokOS build only; host links extensions dynamically")
    def test_all_native_extensions_are_builtin(self):
        missing = [n for n in NATIVE_MODULES
                   if n not in sys.builtin_module_names]
        self.assertEqual(missing, [])

    @unittest.skipIf(ON_HOST, "_sha2 module name is 3.12-specific")
    def test_hash_backends_importable(self):
        import _md5, _sha1, _sha2, _sha3, _blake2
        self.assertEqual(_md5.md5(b"").digest_size, 16)
        self.assertEqual(_sha1.sha1(b"").digest_size, 20)
        self.assertEqual(_sha3.sha3_256(b"").digest_size, 32)
        self.assertEqual(_blake2.blake2b(b"").digest_size, 64)


class TestAccelerators(unittest.TestCase):
    """The stdlib wrappers must actually bind their C accelerators."""

    def test_json_c_encoder(self):
        import json.encoder
        self.assertIsNotNone(json.encoder.c_make_encoder)

    def test_datetime_c_type(self):
        import _datetime
        self.assertEqual(_datetime.datetime(2026, 12, 10).year, 2026)
        self.assertEqual(_datetime.timedelta(days=1).total_seconds(), 86400)

    def test_pickle_c_pickler(self):
        import _pickle
        buf = io.BytesIO()
        _pickle.Pickler(buf, 5).dump({"a": [1, 2, 3]})
        buf.seek(0)
        self.assertEqual(_pickle.Unpickler(buf).load(), {"a": [1, 2, 3]})

    def test_heapq_bisect(self):
        import heapq
        import bisect
        self.assertEqual(heapq.nlargest(2, [5, 1, 4, 2]), [5, 4])
        self.assertEqual(heapq.nsmallest(2, [5, 1, 4, 2]), [1, 2])
        self.assertEqual(bisect.bisect_left([1, 3, 5], 3), 1)
        self.assertEqual(bisect.bisect_right([1, 3, 5], 3), 2)
        a = [1, 5]
        bisect.insort(a, 3)
        self.assertEqual(a, [1, 3, 5])

    def test_csv(self):
        import csv
        out = io.StringIO()
        w = csv.writer(out, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["a", "b,c", 'd"e'])
        out.seek(0)
        rows = list(csv.reader(out))
        self.assertEqual(rows, [["a", "b,c", 'd"e']])

    def test_operator_functools(self):
        import operator
        import functools
        self.assertEqual(operator.itemgetter(1)([9, 8, 7]), 8)
        self.assertEqual(operator.attrgetter("real")(3 + 4j), 3.0)
        K = functools.cmp_to_key(lambda a, b: a - b)
        self.assertTrue(K(1) < K(2))

    def test_itertools(self):
        import itertools
        self.assertEqual(list(itertools.product([1, 2], "ab")),
                         [(1, "a"), (1, "b"), (2, "a"), (2, "b")])
        a, b = itertools.tee([1, 2, 3])
        self.assertEqual(list(a), [1, 2, 3])
        self.assertEqual(list(b), [1, 2, 3])
        self.assertEqual(len(list(itertools.permutations([1, 2, 3]))), 6)

    def test_collections_count_elements(self):
        import _collections
        d = {}
        _collections._count_elements(d, "aab")
        self.assertEqual(d, {"a": 2, "b": 1})

    def test_opcode_dis(self):
        import dis
        instrs = list(dis.get_instructions(lambda x: x + 1))
        self.assertTrue(instrs)
        self.assertTrue(any(i.opname == "RETURN_VALUE" for i in instrs))

    def test_symtable(self):
        import symtable
        st = symtable.symtable("x = 1\n", "<test>", "exec")
        self.assertIn("x", [s.get_name() for s in st.get_symbols()])

    def test_typing(self):
        import typing
        def f(a: int) -> str:
            return str(a)
        self.assertEqual(typing.get_type_hints(f),
                         {"a": int, "return": str})

    def test_contextvars(self):
        import contextvars
        var = contextvars.ContextVar("var", default=0)
        tok = var.set(7)
        self.assertEqual(var.get(), 7)
        ctx = contextvars.copy_context()
        var.reset(tok)
        self.assertEqual(ctx.run(var.get), 7)
        self.assertEqual(var.get(), 0)

    def test_queue_simple(self):
        import _queue
        q = _queue.SimpleQueue()
        q.put(1)
        self.assertEqual(q.get(), 1)
        with self.assertRaises(_queue.Empty):
            q.get_nowait()

    def test_lsprof_cprofile(self):
        import cProfile
        p = cProfile.Profile()
        p.enable()
        sum(range(100))
        p.disable()
        self.assertTrue(p.getstats())

    def test_tracemalloc(self):
        import tracemalloc
        tracemalloc.start()
        try:
            data = bytes(1024)  # noqa: F841
            snap = tracemalloc.take_snapshot()
            self.assertTrue(snap.statistics("filename"))
        finally:
            tracemalloc.stop()

    def test_locale_c(self):
        import locale
        locale.setlocale(locale.LC_ALL, "C")
        conv = locale.localeconv()
        self.assertEqual(conv["decimal_point"], ".")

    def test_abc(self):
        import abc
        class Base(abc.ABC):
            @abc.abstractmethod
            def f(self):
                ...
        with self.assertRaises(TypeError):
            Base()

    def test_array(self):
        a = array.array("i", [1, 2, 3])
        a.append(4)
        self.assertEqual(a.tolist(), [1, 2, 3, 4])
        raw = a.tobytes()
        b = array.array("i")
        b.frombytes(raw)
        self.assertEqual(a, b)
        b.byteswap()
        b.byteswap()
        self.assertEqual(a, b)
        d = array.array("d", [1.5, 2.5])
        self.assertEqual(d[1], 2.5)
        u = array.array("u", "中文")
        self.assertEqual(u.tounicode(), "中文")

    def test_stat(self):
        import stat
        fd, path = tempfile.mkstemp(prefix="pyt_")
        os.close(fd)
        try:
            mode = os.stat(path).st_mode
            self.assertTrue(stat.S_ISREG(mode))
            self.assertTrue(stat.filemode(mode).startswith("-"))
        finally:
            os.unlink(path)

    def test_time_clock(self):
        import time
        a = time.clock_gettime(time.CLOCK_MONOTONIC)
        b = time.clock_gettime(time.CLOCK_MONOTONIC)
        self.assertGreaterEqual(b, a)
        self.assertEqual(time.strptime("2026-12-10", "%Y-%m-%d").tm_year, 2026)


class TestPosixModules(unittest.TestCase):
    """POSIX-facing C modules against EwokOS libc/libgloss."""

    def test_fcntl_getfl_setfl(self):
        import fcntl
        fd, path = tempfile.mkstemp(prefix="pyt_")
        try:
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            self.assertIsInstance(flags, int)
            fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_APPEND)
            self.assertTrue(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_APPEND)
        finally:
            os.close(fd)
            os.unlink(path)

    @unittest.skipIf(ON_HOST, "host kernels implement file locking")
    def test_fcntl_lock_honest_enosys(self):
        import fcntl
        import errno
        fd, path = tempfile.mkstemp(prefix="pyt_")
        try:
            with self.assertRaises(OSError) as cm:
                fcntl.lockf(fd, fcntl.LOCK_EX)  # F_SETLK under the hood
            self.assertEqual(cm.exception.errno, errno.ENOSYS)
        finally:
            os.close(fd)
            os.unlink(path)

    def test_mmap_anonymous(self):
        import mmap
        m = mmap.mmap(-1, 4096)
        try:
            m[0:4] = b"test"
            m.seek(0)
            self.assertEqual(m.read(4), b"test")
            self.assertEqual(len(m), 4096)
        finally:
            m.close()

    @unittest.skipIf(ON_HOST, "host kernels support file-backed mmap")
    def test_mmap_file_backed_unsupported(self):
        import mmap
        fd, path = tempfile.mkstemp(prefix="pyt_")
        try:
            os.write(fd, b"data")
            with self.assertRaises(OSError):
                mmap.mmap(fd, 4)
        finally:
            os.close(fd)
            os.unlink(path)

    def test_pwd_grp(self):
        import pwd
        import grp
        ent = pwd.getpwuid(0)
        self.assertTrue(ent.pw_name)
        self.assertEqual(ent.pw_uid, 0)
        self.assertTrue(pwd.getpwall())
        gent = grp.getgrgid(0)
        self.assertTrue(gent.gr_name)
        self.assertTrue(grp.getgrall())

    def test_resource(self):
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        self.assertIsInstance(soft, int)
        self.assertIsInstance(hard, int)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        self.assertGreaterEqual(usage.ru_maxrss, 0)
        self.assertGreater(resource.getpagesize(), 0)

    def test_termios(self):
        import termios
        self.assertTrue(hasattr(termios, "TCSANOW"))
        fd, path = tempfile.mkstemp(prefix="pyt_")
        try:
            with self.assertRaises(termios.error):
                termios.tcgetattr(fd)  # regular file is not a tty
        finally:
            os.close(fd)
            os.unlink(path)

    def test_signal(self):
        import signal
        # SIGINT gets CPython's default_int_handler at startup.
        self.assertIsNotNone(signal.getsignal(signal.SIGINT))
        self.assertTrue(hasattr(signal, "SIGKILL"))
        self.assertTrue(hasattr(signal, "SIGSTOP"))
        # Inert POSIX numbers: registration succeeds (libc records the
        # handler) even though the kernel never delivers them.
        def handler(signum, frame):
            pass
        old = signal.signal(signal.SIGUSR1, handler)
        try:
            self.assertIs(signal.getsignal(signal.SIGUSR1), handler)
        finally:
            signal.signal(signal.SIGUSR1, old)

    def test_atexit(self):
        import atexit
        def noop():
            pass
        atexit.register(noop)
        atexit.unregister(noop)

    def test_faulthandler(self):
        import faulthandler
        self.assertFalse(faulthandler.is_enabled())
        faulthandler.enable()
        try:
            self.assertTrue(faulthandler.is_enabled())
        finally:
            faulthandler.disable()


if __name__ == "__main__":
    unittest.main()