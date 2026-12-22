"""C++ dynamic loading on EwokOS: exceptions, RTTI, STL, thread_local, pthreads.

_ewokcpp is built through the project-local toolchain exemption in
projects/Python/3.12/Makefile (CXX_EXT_CFLAGS drops -fno-exceptions/-fno-rtti/
-nostdinc++ for this one target).  It links ONLY a PIC libstdc++: every
__cxa_ / _Unwind_ / operator-new / typeinfo reference stays undefined and
resolves against the C++ ABI symbols the interpreter publishes, so there is
one unwinder and one set of base type_info across the dlopen boundary.

Two platform mechanisms are what make that work, and both are asserted here
indirectly rather than by inspecting ELF:

  * libdl parses PT_GNU_EH_FRAME and calls the host's __register_frame BEFORE
    the object's constructors run - without it, a throw inside this .so has
    no FDEs and std::terminate would kill the process instead of unwinding.
  * thread_local compiles to emulated TLS (__emutls_get_address, no PT_TLS),
    served by the host's multi-task libewoksys implementation.

Everything is guest-only: the .so is an EwokOS aarch64 object and the host
CPython has no _ewokcpp at all.  The demo is an opt-in build (it needs the
one-off PIC libstdc++ from port/ewokos/build_pic_stdcpp.sh); when it was not
staged the whole suite skips instead of failing.
"""
import importlib
import importlib.machinery
import importlib.util
import sys
import threading
import time
import unittest

ON_HOST = sys.platform in ("darwin", "linux", "win32")

CPP = "_ewokcpp"

# find_spec locates the .so without importing it; None means the optional
# demo was not built into this image.
CPP_AVAILABLE = not ON_HOST and importlib.util.find_spec(CPP) is not None
NEED_CPP = unittest.skipUnless(
    CPP_AVAILABLE, "_ewokcpp not built (PIC libstdc++ not staged)")


def cppmod():
    return importlib.import_module(CPP)


@unittest.skipIf(ON_HOST, "EwokOS guest only")
@NEED_CPP
class TestCppSoLoading(unittest.TestCase):
    """The C++ extension must arrive through the same libdl chain as the C ones."""

    def test_not_builtin(self):
        self.assertNotIn(CPP, sys.builtin_module_names)

    def test_loaded_from_so_in_lib_dynload(self):
        mod = cppmod()
        self.assertTrue(mod.__file__.endswith(".so"), mod.__file__)
        self.assertIn("lib-dynload", mod.__file__)
        self.assertIn("cpython-312-", mod.__file__)
        spec = importlib.util.find_spec(CPP)
        self.assertIsInstance(spec.loader,
                              importlib.machinery.ExtensionFileLoader)

    def test_coexists_with_c_extensions(self):
        # A C++ .so resident alongside the C demos and an upstream stdlib
        # accelerator: three distinct origins, all still callable.
        cpp = cppmod()
        demo = importlib.import_module("_ewokdemo")
        legacy = importlib.import_module("_ewoklegacy")
        js = importlib.import_module("_json")
        origins = {m.__file__ for m in (cpp, demo, legacy, js)}
        self.assertEqual(len(origins), 4)
        self.assertEqual(demo.add(40, 2), 42)
        self.assertEqual(legacy.ping(), "pong")
        self.assertIsNotNone(js.make_scanner)
        self.assertEqual(cpp.downcast_ok(0), True)

    def test_reload_reruns_init(self):
        mod = cppmod()
        reloaded = importlib.reload(mod)
        self.assertEqual(reloaded.stl_roundtrip([3, 1, 2])[0], [1, 2, 3])


@unittest.skipIf(ON_HOST, "EwokOS guest only")
@NEED_CPP
class TestCppExceptions(unittest.TestCase):
    """Throwing inside the .so must unwind, not terminate."""

    def test_throw_std_maps_to_python_error(self):
        mod = cppmod()
        for kind, what in ((0, "runtime failure"),
                           (1, "logic failure"),
                           (2, "custom C++ failure")):
            with self.assertRaises(RuntimeError) as cm:
                mod.throw_std(kind)
            self.assertEqual(str(cm.exception), what, kind)

    def test_throw_std_rejects_bad_kind(self):
        with self.assertRaises(ValueError):
            cppmod().throw_std(7)

    def test_unwind_through_stl_frames(self):
        # The throw happens below std::vector/std::string activity, so the
        # unwinder has to walk STL frames in this .so to reach the catch.
        self.assertEqual(cppmod().throw_through_stl(),
                         "thrown through STL frames")

    def test_unwind_runs_every_destructor(self):
        mod = cppmod()
        for n in (1, 4, 16, 64):
            self.assertEqual(mod.unwind_dtors(n), n, n)
        # repeated calls must not leak Track objects (the extension raises if
        # the live count differs from its entry value)
        for _ in range(3):
            self.assertEqual(mod.unwind_dtors(8), 8)

    def test_exception_after_exception(self):
        # __cxa_eh_globals state must survive many throw/catch cycles.
        mod = cppmod()
        for i in range(20):
            with self.assertRaises(RuntimeError):
                mod.throw_std(i % 3)
            self.assertEqual(mod.unwind_dtors(2), 2)


@unittest.skipIf(ON_HOST, "EwokOS guest only")
@NEED_CPP
class TestCppRtti(unittest.TestCase):
    def test_typeid_reports_dynamic_type(self):
        mod = cppmod()
        derived = mod.rtti_name(0)
        other = mod.rtti_name(1)
        self.assertIsInstance(derived, str)
        self.assertTrue(derived)
        self.assertNotEqual(derived, other)
        # Itanium mangling keeps the class name readable inside the mangled
        # string; the point is that it is NOT Base for either object.
        self.assertIn("Derived", derived)
        self.assertIn("Other", other)
        self.assertNotIn("Base", derived)

    def test_dynamic_cast_both_paths(self):
        mod = cppmod()
        self.assertIs(mod.downcast_ok(0), True)
        self.assertIs(mod.downcast_ok(1), False)

    def test_rtti_rejects_bad_selector(self):
        with self.assertRaises(ValueError):
            cppmod().rtti_name(9)


@unittest.skipIf(ON_HOST, "EwokOS guest only")
@NEED_CPP
class TestCppStl(unittest.TestCase):
    def test_roundtrip_sorts_joins_and_maps(self):
        sorted_list, joined, map_size = cppmod().stl_roundtrip([5, -2, 9, 0, 3])
        self.assertEqual(sorted_list, [-2, 0, 3, 5, 9])
        self.assertEqual(joined, "-2,0,3,5,9")
        self.assertEqual(map_size, 5)

    def test_roundtrip_dedups_map_keys(self):
        sorted_list, joined, map_size = cppmod().stl_roundtrip([4, 4, 1, 1, 1])
        self.assertEqual(sorted_list, [1, 1, 1, 4, 4])
        self.assertEqual(joined, "1,1,1,4,4")
        self.assertEqual(map_size, 2)

    def test_roundtrip_empty(self):
        self.assertEqual(cppmod().stl_roundtrip([]), ([], "", 0))

    def test_roundtrip_accepts_any_sequence(self):
        self.assertEqual(cppmod().stl_roundtrip((7, 2))[0], [2, 7])
        self.assertEqual(cppmod().stl_roundtrip(range(4))[0], [0, 1, 2, 3])
        with self.assertRaises(TypeError):
            cppmod().stl_roundtrip([1, "x"])


@unittest.skipIf(ON_HOST, "EwokOS guest only")
@NEED_CPP
class TestCppThreadLocal(unittest.TestCase):
    """thread_local must be per-task, both from C++ pthreads and Python threads."""

    def test_tls_thread_probe_isolates_each_pthread(self):
        mod = cppmod()
        # worker i (1-based) writes i*100+7 and reads its own slot back
        self.assertEqual(mod.tls_thread_probe(4), [107, 207, 307, 407])
        self.assertEqual(mod.tls_thread_probe(1), [107])
        # the probe leaves its main-thread sentinel behind, untouched
        self.assertEqual(mod.tls_get(), 424242)

    def test_tls_isolated_across_python_threads(self):
        mod = cppmod()
        mod.tls_set(111)
        seen = {}
        errors = []

        def worker(tag):
            try:
                mod.tls_set(tag)
                time.sleep(0.02)      # let the other workers run
                seen[tag] = mod.tls_get()
            except BaseException as exc:   # noqa: BLE001 - reported below
                errors.append(exc)

        ts = [threading.Thread(target=worker, args=(t,))
              for t in (222, 333, 444)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(10.0)
        self.assertEqual(errors, [])
        self.assertEqual(seen, {222: 222, 333: 333, 444: 444})
        # the calling thread's slot survived three other tasks writing theirs
        self.assertEqual(mod.tls_get(), 111)

    def test_tls_probe_rejects_bad_count(self):
        with self.assertRaises(ValueError):
            cppmod().tls_thread_probe(0)


@unittest.skipIf(ON_HOST, "EwokOS guest only")
@NEED_CPP
class TestCppMutex(unittest.TestCase):
    def test_counter_is_exact(self):
        mod = cppmod()
        self.assertEqual(mod.race_count(4, 1000), 4000)
        self.assertEqual(mod.race_count(1, 1), 1)
        self.assertEqual(mod.race_count(8, 250), 2000)

    def test_counter_rejects_bad_args(self):
        mod = cppmod()
        with self.assertRaises(ValueError):
            mod.race_count(0, 10)
        with self.assertRaises(ValueError):
            mod.race_count(2, 0)


if __name__ == "__main__":
    unittest.main()