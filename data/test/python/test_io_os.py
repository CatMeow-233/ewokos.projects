"""File IO, os helpers, tempfile, glob, shutil on the EwokOS vfs."""
import glob
import os
import shutil
import tempfile
import unittest


class TestFileIO(unittest.TestCase):
    def test_binary_roundtrip(self):
        fd, path = tempfile.mkstemp(prefix="pyt_")
        os.close(fd)
        try:
            data = bytes(range(256)) * 64
            with open(path, "wb") as f:
                f.write(data)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), data)
                f.seek(100)
                self.assertEqual(f.read(4), data[100:104])
            self.assertEqual(os.path.getsize(path), len(data))
        finally:
            os.unlink(path)

    def test_text_utf8(self):
        fd, path = tempfile.mkstemp(prefix="pyt_")
        os.close(fd)
        try:
            text = "你好，EwokOS\nsecond line\n"
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), text)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.readlines()[0], "你好，EwokOS\n")
        finally:
            os.unlink(path)

    def test_truncate(self):
        fd, path = tempfile.mkstemp(prefix="pyt_")
        os.close(fd)
        try:
            with open(path, "wb") as f:
                f.write(b"0123456789")
                f.truncate(4)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"0123")
        finally:
            os.unlink(path)


class TestOsHelpers(unittest.TestCase):
    def test_urandom(self):
        self.assertEqual(len(os.urandom(1024)), 1024)

    def test_path(self):
        self.assertEqual(os.path.join("/data", "test", "python"),
                         "/data/test/python")
        self.assertEqual(os.path.basename("/bin/python3"), "python3")
        self.assertEqual(os.path.splitext("a.tar.gz"), ("a.tar", ".gz"))

    def test_mkdir_glob_rmtree(self):
        base = tempfile.mkdtemp(prefix="pyt_")
        try:
            sub = os.path.join(base, "sub")
            os.mkdir(sub)
            for name in ("x1.txt", "x2.txt", "y.bin"):
                with open(os.path.join(sub, name), "wb") as f:
                    f.write(b"z")
            hits = glob.glob(os.path.join(sub, "x*.txt"))
            self.assertEqual(len(hits), 2)
            shutil.copy(os.path.join(sub, "x1.txt"),
                        os.path.join(base, "copy.txt"))
            self.assertTrue(os.path.exists(os.path.join(base, "copy.txt")))
        finally:
            shutil.rmtree(base)
        self.assertFalse(os.path.exists(base))

    def test_environ_cwd(self):
        self.assertTrue(os.path.isabs(os.getcwd()))
        os.environ["PYT_MARK"] = "1"
        self.assertEqual(os.environ["PYT_MARK"], "1")
        del os.environ["PYT_MARK"]


if __name__ == "__main__":
    unittest.main()