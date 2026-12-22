"""Dynamic .so extension loading on EwokOS (libdl-backed dlopen).

The interpreter is a static ET_EXEC; port/ewokos/main.c publishes the CPython
C API as a libdl host table so a dlopen'd extension's undefined Py* symbols
resolve against it.  Two demo extensions built by projects/Python/3.12's
Makefile live in /lib/python3.12/lib-dynload:

  _ewokdemo    - multi-phase init (PyModuleDef_Init / Py_mod_exec)
  _ewoklegacy  - single-phase init (PyModule_Create, m_size = -1)

Everything here is guest-only: the demo .so files are EwokOS aarch64 objects
and the host CPython links its extensions differently.
"""
import importlib
import importlib.machinery
import importlib.util
import os
import sys
import sysconfig
import tempfile
import unittest

ON_HOST = sys.platform in ("darwin", "linux", "win32")

DEMO = "_ewokdemo"
LEGACY = "_ewoklegacy"


class TestExtensionMachinery(unittest.TestCase):
    """The import machinery must expose the dynamic-extension surface."""

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_extension_suffixes_nonempty(self):
        import _imp
        suffixes = _imp.extension_suffixes()
        self.assertTrue(suffixes)
        self.assertIn(".so", suffixes)
        # the SOABI-tagged suffix comes first and names this port
        self.assertTrue(suffixes[0].startswith(".cpython-312-"))
        self.assertIn("ewokos", suffixes[0])

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_machinery_and_sysconfig_agree(self):
        import _imp
        self.assertEqual(list(importlib.machinery.EXTENSION_SUFFIXES),
                         list(_imp.extension_suffixes()))
        self.assertEqual(sysconfig.get_config_var("EXT_SUFFIX"),
                         _imp.extension_suffixes()[0])

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_lib_dynload_on_sys_path(self):
        self.assertTrue(any(p.endswith("lib-dynload") for p in sys.path),
                        sys.path)

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_dlopenflags_roundtrip(self):
        old = sys.getdlopenflags()
        # EwokOS libdl binds eagerly; the port defaults to RTLD_NOW.
        self.assertEqual(old, os.RTLD_NOW)
        try:
            sys.setdlopenflags(os.RTLD_NOW | os.RTLD_GLOBAL)
            self.assertEqual(sys.getdlopenflags(),
                             os.RTLD_NOW | os.RTLD_GLOBAL)
        finally:
            sys.setdlopenflags(old)

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_demo_modules_not_builtin(self):
        self.assertNotIn(DEMO, sys.builtin_module_names)
        self.assertNotIn(LEGACY, sys.builtin_module_names)
        # builtins stay builtin even though dynamic loading is enabled
        self.assertIn("math", sys.builtin_module_names)


class TestMultiPhaseExtension(unittest.TestCase):
    """_ewokdemo: PyModuleDef_Init path plus the C API surfaces it uses."""

    @classmethod
    def setUpClass(cls):
        if ON_HOST:
            raise unittest.SkipTest("EwokOS guest only")
        cls.mod = importlib.import_module(DEMO)

    def test_loaded_from_so(self):
        self.assertTrue(self.mod.__file__.endswith(".so"), self.mod.__file__)
        self.assertIn("lib-dynload", self.mod.__file__)
        spec = importlib.util.find_spec(DEMO)
        self.assertIsInstance(spec.loader,
                              importlib.machinery.ExtensionFileLoader)
        self.assertEqual(spec.origin, self.mod.__file__)

    def test_constants(self):
        self.assertEqual(self.mod.ANSWER, 42)
        self.assertEqual(self.mod.TAG, "ewokos")

    def test_arg_parsing_and_longs(self):
        self.assertEqual(self.mod.add(19, 23), 42)
        self.assertEqual(self.mod.add(-5, 5), 0)
        self.assertEqual(self.mod.fib(0), 0)
        self.assertEqual(self.mod.fib(10), 55)
        self.assertEqual(self.mod.fib(50), 12586269025)
        with self.assertRaises(TypeError):
            self.mod.add("a", 1)
        with self.assertRaises(ValueError):
            self.mod.fib(-1)

    def test_unicode_format(self):
        self.assertEqual(self.mod.greet("EwokOS"),
                         "hello, EwokOS, from EwokOS")

    def test_sequence_protocol(self):
        self.assertEqual(self.mod.sumseq([1, 2, 3]), 6)
        self.assertEqual(self.mod.sumseq((10, -4)), 6)
        self.assertEqual(self.mod.sumseq(range(101)), 5050)
        with self.assertRaises(TypeError):
            self.mod.sumseq([1, "x"])

    def test_error_propagation(self):
        for kind, exc in (("value", ValueError),
                          ("type", TypeError),
                          ("runtime", RuntimeError)):
            with self.assertRaises(exc):
                self.mod.fail(kind)
        with self.assertRaises(LookupError):
            self.mod.fail("bogus")

    def test_capsule_roundtrip(self):
        cap = self.mod.capsule_new()
        self.assertEqual(self.mod.capsule_get(cap), 20261211)
        with self.assertRaises(ValueError):
            self.mod.capsule_get(object())

    def test_buffer_protocol(self):
        data = bytes(range(8))
        out = self.mod.bytes_xor(data, 0xFF)
        self.assertEqual(bytes(b ^ 0xFF for b in data), out)
        # bytearray goes through the same y* buffer path
        self.assertEqual(self.mod.bytes_xor(bytearray(b"abc"), 0), b"abc")

    def test_load_by_explicit_path(self):
        # the init symbol is derived from the spec name, so an extension can
        # only be loaded under its own name - but a fresh module object from
        # an explicit path must work (multi-phase init supports that)
        origin = importlib.util.find_spec(DEMO).origin
        spec = importlib.util.spec_from_file_location(DEMO, origin)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.add(1, 2), 3)
        self.assertEqual(mod.ANSWER, 42)


class TestSinglePhaseExtension(unittest.TestCase):
    """_ewoklegacy: PyModule_Create path, second resident .so object."""

    @classmethod
    def setUpClass(cls):
        if ON_HOST:
            raise unittest.SkipTest("EwokOS guest only")
        cls.mod = importlib.import_module(LEGACY)

    def test_loaded_from_so(self):
        self.assertTrue(self.mod.__file__.endswith(".so"), self.mod.__file__)

    def test_functions_and_constant(self):
        self.assertEqual(self.mod.ping(), "pong")
        self.assertEqual(self.mod.double(21), 42)
        self.assertEqual(self.mod.LEGACY, 1)

    def test_both_extensions_resident(self):
        # importing the second .so must not evict or corrupt the first
        demo = importlib.import_module(DEMO)
        self.assertEqual(demo.add(40, 2), 42)
        self.assertEqual(self.mod.ping(), "pong")

    def test_reload_reruns_init(self):
        mod = importlib.reload(self.mod)
        self.assertEqual(mod.ping(), "pong")
        self.assertEqual(mod.LEGACY, 1)


class TestFailurePaths(unittest.TestCase):
    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_missing_module(self):
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("_no_such_ext_ewokos")

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_garbage_so_rejected(self):
        fd, path = tempfile.mkstemp(suffix=".so", prefix="pyt_bogus_")
        try:
            os.write(fd, b"this is not an ELF object" * 8)
            os.close(fd)
            spec = importlib.util.spec_from_file_location("_pyt_bogus", path)
            # ExtensionFileLoader rejects the bad ELF in create_module
            with self.assertRaises(ImportError):
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
        finally:
            os.unlink(path)

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_missing_file_rejected(self):
        spec = importlib.util.spec_from_file_location(
            "_pyt_absent", "/tmp/_pyt_absent_does_not_exist.so")
        with self.assertRaises(ImportError):
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)


if __name__ == "__main__":
    unittest.main()