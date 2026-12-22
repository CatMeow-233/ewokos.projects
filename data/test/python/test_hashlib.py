"""hashlib (HACL* builtin path), hmac, binascii, base64 - known vectors."""
import base64
import binascii
import hashlib
import hmac
import unittest

ABC = b"abc"


class TestHashVectors(unittest.TestCase):
    def test_md5(self):
        self.assertEqual(hashlib.md5(ABC).hexdigest(),
                         "900150983cd24fb0d6963f7d28e17f72")

    def test_sha1(self):
        self.assertEqual(hashlib.sha1(ABC).hexdigest(),
                         "a9993e364706816aba3e25717850c26c9cd0d89d")

    def test_sha256(self):
        self.assertEqual(hashlib.sha256(ABC).hexdigest(),
                         "ba7816bf8f01cfea414140de5dae2223"
                         "b00361a396177a9cb410ff61f20015ad")

    def test_sha512(self):
        self.assertEqual(hashlib.sha512(ABC).hexdigest(),
                         "ddaf35a193617abacc417349ae204131"
                         "12e6fa4e89a97ea20a9eeee64b55d39a"
                         "2192992a274fc1a836ba3c23a3feebbd"
                         "454d4423643ce80e2a9ac94fa54ca49f")

    def test_sha3_256(self):
        self.assertEqual(hashlib.sha3_256(ABC).hexdigest(),
                         "3a985da74fe225b2045c172d6bd390bd"
                         "855f086e3e9d525b46bfe24511431532")

    def test_blake2b(self):
        self.assertEqual(hashlib.blake2b(ABC).hexdigest(),
                         "ba80a53f981c4d0d6a2797b69f12f6e9"
                         "4c212f14685ac4b74b12bb6fdbffa2d1"
                         "7d87c5392aab792dc252d5de4533cc95"
                         "18d38aa8dbf1925ab92386edd4009923")

    def test_blake2s(self):
        self.assertEqual(hashlib.blake2s(ABC).hexdigest(),
                         "508c5e8c327c14e2e1a72ba34eeb452f"
                         "37458b209ed63a294d999b4c86675982")

    def test_incremental_update(self):
        h = hashlib.sha256()
        for ch in ABC:
            h.update(bytes([ch]))
        self.assertEqual(h.hexdigest(), hashlib.sha256(ABC).hexdigest())
        self.assertEqual(h.copy().hexdigest(), h.hexdigest())


class TestHmacChecksums(unittest.TestCase):
    def test_hmac_sha256_rfc4231_style(self):
        self.assertEqual(
            hmac.new(b"key", b"The quick brown fox jumps over the lazy dog",
                     hashlib.sha256).hexdigest(),
            "f7bc83f430538424b13298e6aa6fb143"
            "ef4d59a14946175997479dbc2d1a3cd8")

    def test_crc32(self):
        self.assertEqual(binascii.crc32(b"123456789"), 0xCBF43926)

    def test_hexlify(self):
        self.assertEqual(binascii.hexlify(b"\x00\xff"), b"00ff")
        self.assertEqual(binascii.unhexlify("00ff"), b"\x00\xff")

    def test_base64(self):
        data = bytes(range(256))
        self.assertEqual(base64.b64decode(base64.b64encode(data)), data)
        self.assertEqual(base64.b64encode(b"foobar"), b"Zm9vYmFy")


if __name__ == "__main__":
    unittest.main()