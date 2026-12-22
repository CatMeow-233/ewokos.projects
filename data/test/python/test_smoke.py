"""Port smoke: interpreter identity and the libc interfaces added for it."""
import sys
import unittest


class TestPortSmoke(unittest.TestCase):
    def test_version(self):
        self.assertEqual(sys.version_info[:2], (3, 12))
        self.assertIn("3.12", sys.version)

    def test_builtin_extensions_importable(self):
        for name in ("math", "zlib", "hashlib", "json", "socket", "select",
                     "struct", "binascii", "datetime", "unicodedata",
                     "pyexpat", "_multibytecodec", "_asyncio", "_thread",
                     "_pickle", "_random", "_socket", "_statistics"):
            __import__(name)

    def test_errno_constants(self):
        # errno.h E* names must be macros for errnomodule's #ifdef probes.
        import errno
        for name in ("ECHILD", "EPIPE", "EINTR", "EAGAIN", "ENOENT",
                     "ECONNREFUSED", "ENOTSOCK", "ECONNRESET"):
            self.assertIsInstance(getattr(errno, name), int, name)

    def test_urandom(self):
        import os
        a, b = os.urandom(64), os.urandom(64)
        self.assertEqual(len(a), 64)
        self.assertNotEqual(a, b)

    def test_float_env(self):
        self.assertEqual(float("inf") > 1e308, True)
        self.assertTrue((0.1 + 0.2) != 0.3)  # IEEE round-to-nearest intact


if __name__ == "__main__":
    unittest.main()