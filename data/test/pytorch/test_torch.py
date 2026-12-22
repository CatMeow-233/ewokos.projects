"""torch subset coverage (projects/PyTorch).

Guest: /bin/python3 /data/test/pytorch/run_all.py

Skipped wholesale when torch is not installed (e.g. host runs without
the _torch shim or a python build without libtorch.a staged).  On the
guest the KUDA CPU-sim backend is always present, so the cpu<->kuda
equivalence tests run there too.
"""
import math
import os
import tempfile
import unittest

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch subset not installed")
class TestTensorBasics(unittest.TestCase):
    def test_factories_shape_dtype(self):
        t = torch.tensor([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(t.shape, (2, 3))
        self.assertEqual(t.ndim, 2)
        self.assertEqual(t.numel(), 6)
        self.assertEqual(t.dtype, torch.float32)
        self.assertEqual(t.tolist(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.assertEqual(torch.zeros(2, 3).tolist(),
                         [[0.0] * 3, [0.0] * 3])
        self.assertEqual(torch.ones((3,)).tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(torch.full((2, 2), 7.5).tolist(),
                         [[7.5, 7.5], [7.5, 7.5]])
        self.assertEqual(torch.arange(5).tolist(),
                         [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual(torch.arange(2, 10, 2).tolist(),
                         [2.0, 4.0, 6.0, 8.0])
        self.assertEqual(torch.tensor(3.5).item(), 3.5)
        self.assertEqual(torch.zeros(()).shape, ())

    def test_int64(self):
        t = torch.tensor([1, 2, 3], dtype=torch.int64)
        self.assertEqual(t.dtype, torch.int64)
        self.assertEqual(t.tolist(), [1, 2, 3])
        self.assertIsInstance(t.item() if t.numel() == 1 else t[0].item(),
                              int)
        self.assertTrue(bool((t == t).min().item()))

    def test_elementwise_and_scalar(self):
        a = torch.tensor([[1, 2, 3], [4, 5, 6]])
        b = torch.tensor([10, 20, 30])
        self.assertEqual((a + b).tolist(),
                         [[11, 22, 33], [14, 25, 36]])
        self.assertEqual((a * 2).tolist(),
                         [[2, 4, 6], [8, 10, 12]])
        self.assertEqual((a - b)[0].tolist(), [-9, -18, -27])
        self.assertEqual((a / 2)[0].tolist(), [0.5, 1.0, 1.5])
        self.assertEqual((a > 3).tolist(),
                         [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        self.assertEqual((-a)[0].tolist(), [-1, -2, -3])
        self.assertEqual(abs(torch.tensor([-2.0, 3.0])).tolist(),
                         [2.0, 3.0])

    def test_matmul_known_values(self):
        a = torch.tensor([[1, 2, 3], [4, 5, 6]])
        b = torch.tensor([[7, 8], [9, 10], [11, 12]])
        self.assertEqual(torch.matmul(a, b).tolist(),
                         [[58.0, 64.0], [139.0, 154.0]])
        self.assertEqual((a @ b).tolist(),
                         [[58.0, 64.0], [139.0, 154.0]])
        v = torch.tensor([1, 2, 3])
        self.assertEqual((a @ v).tolist(), [14.0, 32.0])
        self.assertEqual(torch.dot(v, v).item(), 14.0)

    def test_reductions_argmax(self):
        t = torch.tensor([[1, 5, 3], [4, 2, 6]])
        self.assertEqual(t.sum().item(), 21.0)
        self.assertEqual(t.mean(dim=1).tolist(), [3.0, 4.0])
        self.assertEqual(t.max(dim=0).tolist(), [4.0, 5.0, 6.0])
        self.assertEqual(t.min().item(), 1.0)
        am = t.argmax()
        self.assertEqual(am.dtype, torch.int64)
        self.assertEqual(am.item(), 5)
        self.assertEqual(t.argmax(dim=1).tolist(), [1, 2])
        # ties keep the lowest index
        self.assertEqual(torch.tensor([2, 2, 1]).argmax().item(), 0)

    def test_reshape_transpose_cat_index(self):
        t = torch.tensor([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(t.reshape(3, 2).tolist(),
                         [[1, 2], [3, 4], [5, 6]])
        self.assertEqual(t.reshape(3, -1).shape, (3, 2))
        self.assertEqual(t.t().tolist(), [[1, 4], [2, 5], [3, 6]])
        self.assertEqual(t.transpose(0, 1).shape, (3, 2))
        self.assertEqual(t.flatten().tolist(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(torch.cat([t, t], dim=0).shape, (4, 3))
        self.assertEqual(torch.cat([t, t], dim=1).shape, (2, 6))
        self.assertEqual(t[1].tolist(), [4, 5, 6])
        self.assertEqual(t[0, 2].item(), 3.0)
        self.assertEqual(t[:, 1:].tolist(), [[2, 3], [5, 6]])
        self.assertEqual(t[-1].tolist(), [4, 5, 6])
        self.assertEqual(len(t), 2)

    def test_unary(self):
        t = torch.tensor([-1.0, 0.0, 1.0])
        self.assertEqual(t.relu().tolist(), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(t.exp()[2].item(), math.e, places=5)
        self.assertAlmostEqual(t.sigmoid()[1].item(), 0.5, places=6)
        self.assertEqual(t.sqrt().tolist()[2], 1.0)
        self.assertAlmostEqual(t.tanh()[0].item(), math.tanh(-1.0),
                               places=6)

    def test_manual_seed_reproducible(self):
        torch.manual_seed(42)
        a = torch.randn(8)
        torch.manual_seed(42)
        b = torch.randn(8)
        self.assertEqual(a.tolist(), b.tolist())

    def test_no_autograd(self):
        t = torch.tensor([1.0])
        t.requires_grad = True
        self.assertTrue(t.requires_grad)
        self.assertIsNone(t.grad)
        with self.assertRaises(RuntimeError):
            t.backward()
        with torch.no_grad():
            self.assertFalse(torch.is_grad_enabled())

    def test_threads_single(self):
        torch.set_num_threads(4)
        self.assertEqual(torch.get_num_threads(), 1)


@unittest.skipUnless(HAVE_TORCH, "torch subset not installed")
class TestNN(unittest.TestCase):
    def test_linear_forward(self):
        lin = nn.Linear(3, 2)
        lin.weight = torch.tensor([[1, 0, 0], [0, 1, 0]])
        lin.bias = torch.tensor([1.0, -1.0])
        x = torch.tensor([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(lin(x).tolist(), [[2.0, 1.0], [5.0, 4.0]])

    def test_sequential_state_dict(self):
        model = nn.Sequential(nn.LayerNorm(3), nn.Linear(3, 4),
                              nn.ReLU(), nn.Linear(4, 2))
        model.eval()
        self.assertFalse(model.training)
        sd = model.state_dict()
        self.assertIn("0.weight", sd)
        self.assertIn("3.bias", sd)
        x = torch.tensor([[1, 2, 3], [4, 5, 6]])
        y1 = model(x)
        clone = nn.Sequential(nn.LayerNorm(3), nn.Linear(3, 4),
                              nn.ReLU(), nn.Linear(4, 2))
        clone.load_state_dict(sd)
        self.assertEqual(clone(x).tolist(), y1.tolist())
        self.assertEqual(y1.shape, (2, 2))

    def test_softmax_rows_sum_to_one(self):
        t = torch.tensor([[1, 2, 3], [1, 1, 1]])
        sm = torch.softmax(t, dim=-1)
        for row in sm.tolist():
            self.assertAlmostEqual(sum(row), 1.0, places=5)
        self.assertAlmostEqual(sm[1][0].item(), 1.0 / 3, places=5)

    def test_layer_norm_mean_var(self):
        t = torch.tensor([[1, 2, 3], [4, 5, 6]])
        ln = nn.LayerNorm(3)(t).tolist()
        for row in ln:
            mean = sum(row) / 3
            var = sum((v - mean) ** 2 for v in row) / 3
            self.assertAlmostEqual(mean, 0.0, places=5)
            self.assertAlmostEqual(var, 1.0, places=4)

    def test_rms_norm(self):
        t = torch.tensor([1, 2, 3, 4])
        y = nn.RMSNorm(4)(t)
        ms = math.sqrt((1 + 4 + 9 + 16) / 4.0)
        self.assertAlmostEqual(y[0].item(), 1.0 / ms, places=5)
        self.assertAlmostEqual(y[3].item(), 4.0 / ms, places=5)

    def test_activations(self):
        t = torch.tensor([-1.0, 0.0, 2.0])
        self.assertEqual(nn.ReLU()(t).tolist(), [0.0, 0.0, 2.0])
        g = nn.GELU()(t)
        self.assertAlmostEqual(g[1].item(), 0.0, places=6)
        self.assertGreater(g[2].item(), 1.9)
        s = nn.SiLU()(t)
        self.assertAlmostEqual(s[1].item(), 0.0, places=6)
        f = nn.Flatten()(torch.zeros(2, 3, 4))
        self.assertEqual(f.shape, (2, 12))


@unittest.skipUnless(HAVE_TORCH, "torch subset not installed")
class TestSaveLoad(unittest.TestCase):
    def test_npz_roundtrip_dict(self):
        sd = {"w": torch.tensor([[1.5, -2.5], [3.0, 4.0]]),
              "idx": torch.tensor([1, 2], dtype=torch.int64)}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sd.npz")
            torch.save(sd, path)
            back = torch.load(path)
        self.assertEqual(back["w"].tolist(), sd["w"].tolist())
        self.assertEqual(back["w"].shape, (2, 2))
        self.assertEqual(back["idx"].dtype, torch.int64)
        self.assertEqual(back["idx"].tolist(), [1, 2])

    def test_npz_roundtrip_bare(self):
        t = torch.arange(6).reshape(2, 3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.npz")
            torch.save(t, path)
            back = torch.load(path)
        self.assertTrue(torch.is_tensor(back))
        self.assertEqual(back.tolist(), t.tolist())

    def test_frombuffer(self):
        # little-endian f32 1.0 and 2.0
        t = torch.frombuffer(b"\x00\x00\x80\x3f\x00\x00\x00\x40")
        self.assertEqual(t.tolist(), [1.0, 2.0])


@unittest.skipUnless(HAVE_TORCH, "torch subset not installed")
@unittest.skipUnless(HAVE_TORCH and torch.cuda.is_available(),
                     "KUDA backend unavailable")
class TestKuda(unittest.TestCase):
    def _close(self, a, b, tol=1e-4):
        fa, fb = a.flatten().tolist(), b.flatten().tolist()
        self.assertEqual(len(fa), len(fb))
        for x, y in zip(fa, fb):
            self.assertLessEqual(abs(x - y), tol * max(1.0, abs(y)))

    def test_roundtrip(self):
        t = torch.tensor([[1, 2, 3], [4, 5, 6]])
        k = t.to("kuda")
        self.assertEqual(k.device, torch.device("kuda"))
        self.assertEqual(k.cpu().tolist(), t.tolist())
        # "cuda" is an alias for kuda
        self.assertEqual(t.to("cuda").device, torch.device("kuda"))

    def test_dispatch_equivalence(self):
        a = torch.tensor([[1, 2, 3], [4, 5, 6]])
        b = torch.tensor([[7, 8], [9, 10], [11, 12]])
        v = torch.tensor([1, 2, 3])
        ka, kb, kv = a.to("kuda"), b.to("kuda"), v.to("kuda")
        self._close(torch.matmul(a, b), torch.matmul(ka, kb))
        self._close(a @ v, ka @ kv)
        self._close(a + a, ka + ka)
        self._close(a * a, ka * ka)
        self._close(torch.softmax(a), torch.softmax(ka))
        self._close(a.gelu(), ka.gelu())
        self._close(a.silu(), ka.silu())
        g = torch.ones(3)
        beta = torch.zeros(3)
        self._close(torch.nn.functional.layer_norm(a, 3, g, beta),
                    torch.nn.functional.layer_norm(ka, 3, g.to("kuda"),
                                                   beta.to("kuda")))
        self._close(torch.nn.functional.rms_norm(a, 3, g),
                    torch.nn.functional.rms_norm(ka, 3, g.to("kuda")))
        self.assertEqual(a.argmax().item(), ka.argmax().item())
        # result device follows the operands
        self.assertEqual(torch.matmul(ka, kb).device, torch.device("kuda"))

    def test_linear_on_kuda(self):
        lin = nn.Linear(3, 2)
        lin.weight = torch.tensor([[1, 0, 0], [0, 1, 0]])
        lin.bias = torch.tensor([1.0, -1.0])
        x = torch.tensor([[1, 2, 3], [4, 5, 6]])
        want = lin(x)
        lin.to("kuda")
        got = lin(x.to("kuda"))
        self.assertEqual(got.device, torch.device("kuda"))
        self._close(want, got.cpu())

    def test_cpu_fallback_ops(self):
        # reductions/exp/log run on CPU even for kuda-tagged tensors
        k = torch.tensor([[1, 2, 3], [4, 5, 6]]).to("kuda")
        self.assertEqual(k.sum().item(), 21.0)
        self.assertAlmostEqual(k.exp()[0, 0].item(), math.e, places=5)


if __name__ == "__main__":
    unittest.main()