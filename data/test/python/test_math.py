"""math/cmath/decimal/statistics/fractions/random - exercises the libc
tgamma/expm1/log1p/erf family added for the port."""
import math
import cmath
import decimal
import fractions
import random
import statistics
import unittest


class TestMath(unittest.TestCase):
    def test_gamma(self):
        self.assertEqual(math.gamma(5), 24.0)
        self.assertAlmostEqual(math.gamma(0.5), math.sqrt(math.pi), places=12)
        self.assertAlmostEqual(math.gamma(1.5), 0.5 * math.sqrt(math.pi), places=12)
        with self.assertRaises(ValueError):
            math.gamma(0)  # pole

    def test_lgamma_erf(self):
        self.assertAlmostEqual(math.lgamma(5), math.log(24.0), places=12)
        self.assertEqual(math.erf(0.0), 0.0)
        self.assertAlmostEqual(math.erfc(0.0), 1.0, places=12)

    def test_expm1_log1p_precision(self):
        self.assertAlmostEqual(math.expm1(1e-10), 1e-10, places=20)
        self.assertAlmostEqual(math.log1p(1e-10), 1e-10, places=20)

    def test_nextafter_ulp(self):
        self.assertEqual(math.nextafter(1.0, 2.0), 1.0 + 2**-52)
        self.assertEqual(math.ulp(1.0), 2**-52)

    def test_fsum_hypot(self):
        self.assertEqual(math.fsum([0.1] * 10), 1.0)
        self.assertEqual(math.hypot(3, 4), 5.0)

    def test_special_values(self):
        self.assertTrue(math.isnan(math.nan))
        self.assertTrue(math.isinf(math.inf))
        self.assertEqual(math.copysign(1.0, -0.0), -1.0)
        self.assertEqual(math.trunc(-3.7), -3)

    def test_cmath(self):
        self.assertAlmostEqual(abs(cmath.exp(1j * math.pi) + 1), 0.0, places=12)
        self.assertAlmostEqual(cmath.sqrt(-1), 1j, places=12)


class TestDecimal(unittest.TestCase):
    def test_exact_arithmetic(self):
        D = decimal.Decimal
        self.assertEqual(D("0.1") + D("0.2"), D("0.3"))
        self.assertEqual(D("1") / D("7") * D("7"), D("1.000000000000000000000000000"))

    def test_sqrt_precision(self):
        with decimal.localcontext() as ctx:
            ctx.prec = 50
            r = decimal.Decimal(2).sqrt()
            self.assertTrue(abs(r * r - 2) < decimal.Decimal("1e-48"))


class TestStatsFractionsRandom(unittest.TestCase):
    def test_statistics(self):
        self.assertEqual(statistics.mean([1, 2, 3, 4]), 2.5)
        self.assertEqual(statistics.median([3, 1, 2]), 2)
        self.assertAlmostEqual(statistics.pstdev([1, 2, 3, 4]), 1.118033988749895, places=12)

    def test_fractions(self):
        self.assertEqual(fractions.Fraction(1, 3) + fractions.Fraction(1, 6), fractions.Fraction(1, 2))

    def test_random_deterministic(self):
        r = random.Random(42)
        seq = [r.random() for _ in range(5)]
        r2 = random.Random(42)
        self.assertEqual(seq, [r2.random() for _ in range(5)])
        self.assertEqual(random.Random(1).randint(0, 10), random.Random(1).randint(0, 10))


if __name__ == "__main__":
    unittest.main()