"""_torch shipped as a runtime .so plugin on EwokOS (projects/PyTorch).

projects/PyTorch's Makefile drives the python3.12 port's torch-ext target,
which builds torchmodule.c as _torch.<SOABI>.so into
/lib/python3.12/lib-dynload, linking the PIC libtorch.a/
libkuda.a archives; libc/libm/Py* references stay undefined and resolve
against the host export tables at load time, exactly like the stdlib
extensions.  The sim kernels call libm (cos/expf/sinf/tanhf/...) published
via mathexport.c, so the unary/softmax tests below double as regression
coverage for that math export table.

Skipped wholesale when _torch is not installed (host runs, or a python
build without the PyTorch project built).
"""
import importlib
import importlib.machinery
import importlib.util
import math
import sys
import unittest

ON_HOST = sys.platform in ("darwin", "linux", "win32")

try:
    import _torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "_torch extension not installed")
class TestTorchSoLoading(unittest.TestCase):
    """_torch must arrive via dlopen, not the builtin table."""

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_not_builtin(self):
        self.assertNotIn("_torch", sys.builtin_module_names)

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_loaded_from_so_in_lib_dynload(self):
        self.assertTrue(_torch.__file__.endswith(".so"), _torch.__file__)
        self.assertIn("lib-dynload", _torch.__file__)
        self.assertIn("cpython-312-", _torch.__file__)
        spec = importlib.util.find_spec("_torch")
        self.assertIsInstance(spec.loader,
                              importlib.machinery.ExtensionFileLoader)

    @unittest.skipIf(ON_HOST, "EwokOS guest only")
    def test_reload_reruns_init(self):
        reloaded = importlib.reload(_torch)
        t = reloaded._from_flat([1.0, 2.0], (2,))
        self.assertEqual(t.tolist(), [1.0, 2.0])

    def test_package_binds_so(self):
        # the pure-Python torch package must bind this same .so module
        try:
            import torch
        except ImportError:
            self.skipTest("torch package not installed")
        self.assertIs(torch.Tensor, _torch.Tensor)


@unittest.skipUnless(HAVE_TORCH, "_torch extension not installed")
class TestTorchOps(unittest.TestCase):
    """Functional ops through the .so; unary/softmax hit the libm table."""

    def test_from_flat_roundtrip(self):
        t = _torch._from_flat([1.0, 2.0, 3.0, 4.0], (2, 2))
        self.assertEqual(t.shape, (2, 2))
        self.assertEqual(t.tolist(), [[1.0, 2.0], [3.0, 4.0]])

    def test_matmul_known_values(self):
        a = _torch._from_flat([1.0, 2.0, 3.0, 4.0], (2, 2))
        b = _torch._from_flat([5.0, 6.0, 7.0, 8.0], (2, 2))
        self.assertEqual(_torch.matmul(a, b).tolist(),
                         [[19.0, 22.0], [43.0, 50.0]])

    def test_add_elementwise(self):
        a = _torch._from_flat([1.0, 2.0], (2,))
        b = _torch._from_flat([10.0, 20.0], (2,))
        self.assertEqual(_torch.add(a, b).tolist(), [11.0, 22.0])

    def test_scalar_item(self):
        self.assertEqual(_torch.scalar(3.5).item(), 3.5)

    def test_arange(self):
        self.assertEqual(_torch.arange(5.0).tolist(),
                         [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_exp_hits_libm(self):
        t = _torch._from_flat([0.0, 1.0], (2,))
        out = t.exp().tolist()
        self.assertAlmostEqual(out[0], 1.0, places=6)
        self.assertAlmostEqual(out[1], math.e, places=5)

    def test_tanh_hits_libm(self):
        t = _torch._from_flat([0.0, 1.0], (2,))
        out = t.tanh().tolist()
        self.assertAlmostEqual(out[0], 0.0, places=6)
        self.assertAlmostEqual(out[1], math.tanh(1.0), places=5)

    def test_sqrt_hits_libm(self):
        t = _torch._from_flat([4.0, 9.0], (2,))
        out = t.sqrt().tolist()
        self.assertAlmostEqual(out[0], 2.0, places=6)
        self.assertAlmostEqual(out[1], 3.0, places=6)

    def test_softmax_rows_sum_to_one(self):
        t = _torch._from_flat([1.0, 1.0, 2.0, 2.0], (2, 2))
        out = t.softmax().tolist()
        for row in out:
            self.assertAlmostEqual(sum(row), 1.0, places=5)
        self.assertAlmostEqual(out[0][0], 0.5, places=5)

    def test_relu(self):
        t = _torch._from_flat([-1.0, 2.0], (2,))
        self.assertEqual(t.relu().tolist(), [0.0, 2.0])


if __name__ == "__main__":
    unittest.main()