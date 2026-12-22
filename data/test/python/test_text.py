"""codecs (cjkcodecs builtin), unicodedata, text helpers."""
import codecs
import string
import textwrap
import unicodedata
import unittest


class TestCodecs(unittest.TestCase):
    def test_utf8(self):
        s = "你好，EwokOS — αβγ"
        self.assertEqual(s.encode("utf-8").decode("utf-8"), s)

    def test_gbk_known_bytes(self):
        self.assertEqual("你好".encode("gbk"), b"\xc4\xe3\xba\xc3")
        self.assertEqual(b"\xc4\xe3\xba\xc3".decode("gbk"), "你好")

    def test_cjk_roundtrips(self):
        # "中文" exists in every CJK codec's repertoire (simplified-only
        # characters would fail big5/shift_jis/euc_kr).
        s = "中文"
        for enc in ("gbk", "gb18030", "big5", "shift_jis", "euc_jp", "euc_kr"):
            self.assertEqual(s.encode(enc).decode(enc), s, enc)

    def test_utf16_utf32(self):
        s = "mixed 中文 text"
        for enc in ("utf-16", "utf-16-le", "utf-16-be", "utf-32"):
            self.assertEqual(s.encode(enc).decode(enc), s, enc)

    def test_error_handlers(self):
        self.assertEqual("abc".encode("ascii", "ignore"), b"abc")
        self.assertEqual("é".encode("ascii", "replace"), b"?")
        self.assertEqual(b"\xff".decode("utf-8", "replace"), "\ufffd")

    def test_bom(self):
        self.assertEqual(codecs.BOM_UTF8, b"\xef\xbb\xbf")
        self.assertEqual("x".encode("utf-8-sig"), b"\xef\xbb\xbfx")


class TestUnicode(unittest.TestCase):
    def test_unicodedata(self):
        self.assertEqual(unicodedata.name("A"), "LATIN CAPITAL LETTER A")
        self.assertEqual(unicodedata.category("1"), "Nd")
        self.assertEqual(unicodedata.normalize("NFC", "e\u0301"), "\xe9")

    def test_str_methods(self):
        self.assertEqual("ß".upper(), "SS")
        self.assertEqual("ABC".casefold(), "abc")
        self.assertTrue("１２３".isdigit())


class TestTextHelpers(unittest.TestCase):
    def test_textwrap(self):
        self.assertEqual(textwrap.fill("aaa bbb ccc", width=7),
                         "aaa bbb\nccc")

    def test_template(self):
        t = string.Template("$a + $b")
        self.assertEqual(t.substitute(a=1, b=2), "1 + 2")


if __name__ == "__main__":
    unittest.main()