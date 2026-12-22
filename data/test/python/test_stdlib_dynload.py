"""Genuine stdlib extensions shipped as runtime .so plugins on EwokOS.

projects/Python/3.12's Makefile builds DYN_EXT_SRCS (_json, _csv, array,
binascii, _bisect, _heapq, _statistics) as ET_DYN objects installed into
/lib/python3.12/lib-dynload instead of linking them into the interpreter.
Unlike the hand-written demos in test_dynload.py, these are unmodified
upstream C sources, so importing them exercises the real-world dlopen chain:
ExtensionFileLoader -> _PyImport_FindSharedFuncptr -> libdl dlopen/dlsym
against the published __python_dl_abi table.

The functional tests double as regression coverage: the pure-Python stdlib
wrappers (json/csv/heapq/bisect/statistics) must bind these C accelerators
transparently, exactly as they did when the modules were builtin.
"""
import importlib
import importlib.machinery
import importlib.util
import sys
import unittest

ON_HOST = sys.platform in ("darwin", "linux", "win32")

# Keep in sync with DYN_EXT_SRCS in projects/Python/3.12/Makefile.
DYN_MODULES = ("_json", "_csv", "array", "binascii",
               "_bisect", "_heapq", "_statistics")


class TestStdlibSoLoading(unittest.TestCase):
    """Every DYN_EXT module must arrive via dlopen, not the builtin table."""

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_not_builtin(self):
        for name in DYN_MODULES:
            self.assertNotIn(name, sys.builtin_module_names, name)

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_loaded_from_so_in_lib_dynload(self):
        for name in DYN_MODULES:
            mod = importlib.import_module(name)
            self.assertTrue(mod.__file__.endswith(".so"),
                            (name, mod.__file__))
            self.assertIn("lib-dynload", mod.__file__, name)
            self.assertIn("cpython-312-", mod.__file__, name)
            spec = importlib.util.find_spec(name)
            self.assertIsInstance(spec.loader,
                                  importlib.machinery.ExtensionFileLoader,
                                  name)

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_all_seven_resident_together(self):
        mods = [importlib.import_module(n) for n in DYN_MODULES]
        origins = {m.__file__ for m in mods}
        self.assertEqual(len(origins), len(DYN_MODULES))
        # spot-check each is still callable after all seven are resident
        self.assertEqual(mods[3].crc32(b"123456789"), 0xCBF43926)
        self.assertEqual(mods[0].make_scanner is not None, True)

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_reload_reruns_init(self):
        mod = importlib.import_module("_bisect")
        reloaded = importlib.reload(mod)
        self.assertEqual(reloaded.bisect_left([1, 3, 5], 3), 1)


class TestJsonAccelerator(unittest.TestCase):
    def test_c_encoder_bound(self):
        import json.encoder
        self.assertIsNotNone(json.encoder.c_make_encoder)

    def test_roundtrip(self):
        import json
        obj = {"name": "EwokOS", "n": 42, "pi": 3.5,
               "list": [1, "two", None, True], "nested": {"k": "v"}}
        text = json.dumps(obj, sort_keys=True)
        self.assertEqual(json.loads(text), obj)

    def test_scanner_errors(self):
        import json
        with self.assertRaises(json.JSONDecodeError):
            json.loads("{bad json}")
        self.assertEqual(json.loads('"\u4e2d\u6587"'), "中文")

    def test_make_encoder_direct(self):
        import _json
        import json.encoder
        # 3.12 signature: markers, default, encoder, indent,
        # key_separator, item_separator, sort_keys, skipkeys, allow_nan
        enc = _json.make_encoder({}, None, json.encoder.encode_basestring_ascii,
                                 None, ": ", ", ", False, False, True)
        # encoder_call returns a 1-tuple of the encoded text
        self.assertEqual(enc({"a": 1}, 0), ('{"a": 1}',))


class TestCsvAccelerator(unittest.TestCase):
    def test_reader_writer_roundtrip(self):
        import csv
        import io
        out = io.StringIO()
        w = csv.writer(out, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["a", "b,c", 'd"e', "中文"])
        out.seek(0)
        self.assertEqual(list(csv.reader(out)),
                         [["a", "b,c", 'd"e', "中文"]])

    def test_dialect_and_sniffer_constants(self):
        import _csv
        self.assertEqual(_csv.QUOTE_MINIMAL, 0)
        self.assertEqual(_csv.QUOTE_ALL, 1)
        self.assertTrue(hasattr(_csv, "Error"))

    def test_dictreader(self):
        import csv
        import io
        rows = list(csv.DictReader(io.StringIO("a,b\n1,2\n3,4\n")))
        self.assertEqual(rows, [{"a": "1", "b": "2"}, {"a": "3", "b": "4"}])


class TestArrayModule(unittest.TestCase):
    def test_int_array_and_bytes(self):
        import array
        a = array.array("i", [1, 2, 3])
        a.append(4)
        self.assertEqual(a.tolist(), [1, 2, 3, 4])
        b = array.array("i")
        b.frombytes(a.tobytes())
        self.assertEqual(a, b)
        b.byteswap()
        b.byteswap()
        self.assertEqual(a, b)

    def test_float_and_unicode(self):
        import array
        d = array.array("d", [1.5, 2.5])
        self.assertEqual(d[1], 2.5)
        u = array.array("u", "中文")
        self.assertEqual(u.tounicode(), "中文")

    def test_typecode_error(self):
        import array
        with self.assertRaises(ValueError):
            array.array("Z", [])


class TestBinascii(unittest.TestCase):
    def test_hex_and_base64(self):
        import binascii
        data = bytes(range(16))
        self.assertEqual(binascii.unhexlify(binascii.hexlify(data)), data)
        self.assertEqual(binascii.a2b_base64(binascii.b2a_base64(data)),
                         data)

    def test_crc32_known_vector(self):
        import binascii
        # the port uses binascii's own crc32 (no USE_ZLIB_CRC32); the
        # check value must match zlib.crc32 exactly
        self.assertEqual(binascii.crc32(b"123456789"), 0xCBF43926)
        self.assertEqual(binascii.crc32(b""), 0)
        import zlib
        self.assertEqual(binascii.crc32(b"ewokos"), zlib.crc32(b"ewokos"))

    def test_error_paths(self):
        import binascii
        with self.assertRaises(binascii.Error):
            binascii.unhexlify(b"zz")
        # non-strict a2b_base64 silently skips invalid chars (3.11+);
        # strict_mode must reject them
        self.assertEqual(binascii.a2b_base64(b"!!!!"), b"")
        with self.assertRaises(binascii.Error):
            binascii.a2b_base64(b"!!!!", strict_mode=True)


class TestBisectHeapq(unittest.TestCase):
    def test_bisect(self):
        import bisect
        self.assertEqual(bisect.bisect_left([1, 3, 5], 3), 1)
        self.assertEqual(bisect.bisect_right([1, 3, 5], 3), 2)
        a = [1, 5]
        bisect.insort(a, 3)
        self.assertEqual(a, [1, 3, 5])
        # Lib/bisect.py does 'from _bisect import *': the C function must
        # have replaced the pure-Python fallback
        self.assertEqual(bisect.bisect_left.__module__, "_bisect")

    def test_heapq(self):
        import heapq
        h = [5, 1, 4, 2]
        heapq.heapify(h)
        self.assertEqual([heapq.heappop(h) for _ in range(4)],
                         [1, 2, 4, 5])
        self.assertEqual(heapq.nlargest(2, [5, 1, 4, 2]), [5, 4])
        self.assertEqual(heapq.nsmallest(2, [5, 1, 4, 2]), [1, 2])
        self.assertEqual(heapq.heappush.__module__, "_heapq")


class TestStatistics(unittest.TestCase):
    def test_mean_median(self):
        import statistics
        self.assertEqual(statistics.mean([1, 2, 3, 4]), 2.5)
        self.assertEqual(statistics.median([1, 3, 2]), 2)
        self.assertEqual(statistics.mean([1, 2, 3]), 2)

    def test_variance_stdev(self):
        import statistics
        self.assertEqual(statistics.pvariance([1, 2, 3, 4]), 1.25)
        self.assertAlmostEqual(statistics.stdev([2, 4, 4, 4, 5, 5, 7, 9]),
                               2.1380899353, places=6)

    def test_c_accelerator_bound(self):
        # 3.12's _statistics exports only _normal_dist_inv_cdf; Lib does
        # 'from _statistics import _normal_dist_inv_cdf' at module level
        # (pure-Python fallback otherwise)
        import _statistics
        import statistics
        self.assertTrue(hasattr(_statistics, "_normal_dist_inv_cdf"))
        self.assertIs(statistics._normal_dist_inv_cdf,
                      _statistics._normal_dist_inv_cdf)
        nd = statistics.NormalDist(0, 1)
        self.assertAlmostEqual(nd.inv_cdf(0.5), 0.0, places=9)
        self.assertAlmostEqual(nd.cdf(0.0), 0.5, places=9)


if __name__ == "__main__":
    unittest.main()