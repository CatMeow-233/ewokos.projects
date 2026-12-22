"""zlib/gzip/zipfile - the vendored zlib and pure-Python archive layers."""
import gzip
import io
import unittest
import zipfile
import zlib

DATA = b"EwokOS python port test data. " * 200


class TestZlib(unittest.TestCase):
    def test_roundtrip_levels(self):
        for level in (0, 1, 6, 9):
            c = zlib.compress(DATA, level)
            self.assertEqual(zlib.decompress(c), DATA)

    def test_checksums(self):
        self.assertEqual(zlib.crc32(b"123456789"), 0xCBF43926)
        self.assertEqual(zlib.adler32(b"Wikipedia"), 0x11E60398)

    def test_streaming(self):
        co = zlib.compressobj()
        chunks = [co.compress(DATA[i:i + 97]) for i in range(0, len(DATA), 97)]
        chunks.append(co.flush())
        self.assertEqual(zlib.decompress(b"".join(chunks)), DATA)


class TestGzip(unittest.TestCase):
    def test_compress_decompress(self):
        self.assertEqual(gzip.decompress(gzip.compress(DATA)), DATA)

    def test_fileobj(self):
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as f:
            f.write(DATA)
        buf.seek(0)
        with gzip.GzipFile(fileobj=buf, mode="rb") as f:
            self.assertEqual(f.read(), DATA)


class TestZipfile(unittest.TestCase):
    def test_deflated_roundtrip(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("a.txt", DATA)
            z.writestr("dir/b.txt", "hello")
        buf.seek(0)
        with zipfile.ZipFile(buf) as z:
            self.assertEqual(z.namelist(), ["a.txt", "dir/b.txt"])
            self.assertEqual(z.read("a.txt"), DATA)
            self.assertEqual(z.read("dir/b.txt"), b"hello")
            self.assertIsNone(z.testzip())


if __name__ == "__main__":
    unittest.main()