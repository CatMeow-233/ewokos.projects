"""Core stdlib: json/pickle/re/struct/collections/itertools/functools/
datetime and friends - pure interpreter + builtin exercise."""
import calendar
import collections
import copy
import datetime
import enum
import functools
import heapq
import itertools
import json
import pickle
import re
import struct
import time
import unittest
import weakref
from dataclasses import dataclass


class TestJsonPickle(unittest.TestCase):
    def test_json_roundtrip(self):
        obj = {"n": 1, "f": 2.5, "s": "中文", "l": [1, None, True],
               "nested": {"a": [1, 2]}}
        self.assertEqual(json.loads(json.dumps(obj)), obj)
        self.assertEqual(json.dumps(obj, sort_keys=True, ensure_ascii=False)
                         .count("中文"), 1)

    def test_pickle_protocols(self):
        obj = {"k": [1, 2.0, "x", (3, 4)], "set": {1, 2}}
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            self.assertEqual(pickle.loads(pickle.dumps(obj, proto)), obj)


class TestReStruct(unittest.TestCase):
    def test_re(self):
        m = re.match(r"(\w+)@(\w+)", "user@host")
        self.assertEqual(m.groups(), ("user", "host"))
        self.assertEqual(re.findall(r"\d+", "a1b22c333"), ["1", "22", "333"])
        self.assertEqual(re.sub(r"\s+", "-", "a b  c"), "a-b-c")

    def test_struct(self):
        self.assertEqual(struct.calcsize(">IHd"), 14)
        data = struct.pack(">IHd", 0x1234, 7, 2.5)
        self.assertEqual(struct.unpack(">IHd", data), (0x1234, 7, 2.5))
        self.assertEqual(struct.pack("<i", -2), b"\xfe\xff\xff\xff")


class TestCollections(unittest.TestCase):
    def test_deque_counter(self):
        d = collections.deque([1, 2, 3], maxlen=3)
        d.appendleft(0)
        self.assertEqual(list(d), [0, 1, 2])
        c = collections.Counter("abracadabra")
        self.assertEqual(c["a"], 5)

    def test_ordered_default_dict(self):
        od = collections.OrderedDict([("b", 2), ("a", 1)])
        self.assertEqual(list(od), ["b", "a"])
        dd = collections.defaultdict(list)
        dd["x"].append(1)
        self.assertEqual(dd["x"], [1])

    def test_itertools_functools(self):
        self.assertEqual(list(itertools.islice(itertools.count(10), 3)),
                         [10, 11, 12])
        self.assertEqual(list(itertools.chain([1], [2, 3])), [1, 2, 3])
        self.assertEqual(functools.reduce(lambda a, b: a + b, range(5)), 10)
        @functools.lru_cache(maxsize=8)
        def fib(n):
            return n if n < 2 else fib(n - 1) + fib(n - 2)
        self.assertEqual(fib(30), 832040)

    def test_heapq_copy_weakref(self):
        h = [5, 1, 3]
        heapq.heapify(h)
        self.assertEqual(heapq.heappop(h), 1)
        obj = {"a": [1]}
        self.assertEqual(copy.deepcopy(obj), obj)
        class C:
            pass
        c = C()
        r = weakref.ref(c)
        self.assertIs(r(), c)
        del c
        self.assertIsNone(r())


class TestDatetime(unittest.TestCase):
    def test_datetime_arithmetic(self):
        dt = datetime.datetime(2026, 12, 10, 12, 0, 0)
        self.assertEqual((dt + datetime.timedelta(days=1)).day, 11)
        self.assertEqual(dt.strftime("%Y-%m-%d"), "2026-12-10")
        self.assertEqual(datetime.datetime.fromisoformat("2026-12-10T12:00:00"), dt)

    def test_calendar(self):
        self.assertEqual(calendar.monthrange(2024, 2), (3, 29))  # leap
        self.assertTrue(calendar.isleap(2024))
        self.assertFalse(calendar.isleap(2026))

    def test_time_monotonic(self):
        a = time.monotonic()
        time.sleep(0.02)
        b = time.monotonic()
        self.assertGreater(b, a)


class TestLanguage(unittest.TestCase):
    def test_enum_dataclass(self):
        class Color(enum.Enum):
            RED = 1
            GREEN = 2
        self.assertEqual(Color(1), Color.RED)
        @dataclass
        class P:
            x: int
            y: int = 0
        self.assertEqual(P(1), P(1, 0))
        self.assertNotEqual(P(1), P(2))

    def test_bigint(self):
        self.assertEqual(
            2**256,
            115792089237316195423570985008687907853269984665640564039457584007913129639936)
        self.assertEqual(len(str(10**1000)), 1001)

    def test_generator_context(self):
        def gen():
            yield from range(3)
        self.assertEqual(list(gen()), [0, 1, 2])
        with self.assertRaises(ZeroDivisionError):
            1 / 0


if __name__ == "__main__":
    unittest.main()