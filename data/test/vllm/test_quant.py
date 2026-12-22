"""Weights-only Q4_K / Q6_K quantization (phase 3).

Q4_K blocks come from _vllm.quantize_q4_k (the board-verified ggml
quantizer); Q6_K blocks are hand-packed here (ggml has no q6_K
quantizer).  Checks: storage/dtype/shape, dequantize values, linear
equivalence against the dequantized fp32 reference on cpu AND kuda
(the q4k_gemv / q6k_gemv kernels), .to(float32) expansion, and that
elementwise/reduction ops reject the opaque quantized blobs.

The tiny fixture model (embd 64) cannot be quantized - the gemv kernels
need K % 256 == 0 - so these tests use standalone [N, 256] weights.
"""

import os
import struct
import unittest

import torch
from torch import functional as F

import _vllm

import helpers
from vllm.model_executor.loader import load_gguf

N, K, M = 3, 256, 2


def _pack_f32(vals):
    return struct.pack("<%df" % len(vals), *vals)


def _weights():
    # deterministic smooth values in [-1, 1]
    return [((r * K + c) % 97) / 48.0 - 1.0 for r in range(N) for c in range(K)]


def _q6_block(qs, scales, d):
    """Pack one Q6_K super-block: 256 int6 values in [-32, 31], 16 int8
    scales, f16 d.  Mirrors the ggml layout read by deq_q6_k."""
    ql = bytearray(128)
    qh = bytearray(64)
    for n in range(2):                      # two 128-element halves
        base = n * 128
        for l in range(32):
            q1 = qs[base + l] + 32
            q2 = qs[base + l + 32] + 32
            q3 = qs[base + l + 64] + 32
            q4 = qs[base + l + 96] + 32
            ql[n * 64 + l] = (q1 & 0xF) | ((q3 & 0xF) << 4)
            ql[n * 64 + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4)
            qh[n * 32 + l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) \
                | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6)
    sc = bytes(s & 0xFF for s in scales)
    return bytes(ql) + bytes(qh) + sc + struct.pack("<e", d)


def _q6_expected(qs, scales, d):
    out = []
    for n in range(2):
        for l in range(32):
            is_ = l // 16
            out.append(d * scales[is_] * qs[n * 128 + l])
            out.append(d * scales[is_ + 2] * qs[n * 128 + l + 32])
            out.append(d * scales[is_ + 4] * qs[n * 128 + l + 64])
            out.append(d * scales[is_ + 6] * qs[n * 128 + l + 96])
    # reorder: the loop above emits y[l], y[l+32], y[l+64], y[l+96]
    fixed = [0.0] * 256
    i = 0
    for n in range(2):
        for l in range(32):
            for off in (0, 32, 64, 96):
                fixed[n * 128 + l + off] = out[i]
                i += 1
    return fixed


class TestQuantized(unittest.TestCase):

    def _x(self, device):
        return torch.tensor([[((i % 7) - 3) * 0.1 for i in range(K)]
                             for _ in range(M)], device=device)

    def _check_linear(self, wq, device):
        x = self._x(device)
        ref = F.linear(x, wq.dequantize())
        got = F.linear(x, wq)
        self.assertEqual(tuple(got.shape), (M, N))
        for a, b in zip([v for row in got.tolist() for v in row],
                        [v for row in ref.tolist() for v in row]):
            self.assertAlmostEqual(a, b, places=3)
        # bias path
        bias = torch.tensor([0.5, -0.25, 1.0], device=device)
        gb = F.linear(x, wq, bias)
        rb = F.linear(x, wq.dequantize(), bias)
        for a, b in zip([v for row in gb.tolist() for v in row],
                        [v for row in rb.tolist() for v in row]):
            self.assertAlmostEqual(a, b, places=3)

    def test_q4_k_roundtrip(self):
        vals = _weights()
        raw = _vllm.quantize_q4_k(_pack_f32(vals))
        self.assertEqual(len(raw), N * 144)
        wq = torch.frombuffer(raw, dtype=torch.q4_k).reshape(N, K)
        self.assertEqual(wq.dtype, torch.q4_k)
        self.assertEqual(tuple(wq.shape), (N, K))
        self.assertEqual(len(wq._bytes()), N * 144)
        # dequantize stays close to the fp32 source (4-bit + super-block
        # scales: allow a generous absolute band)
        deq = wq.dequantize()
        self.assertEqual(deq.dtype, torch.float32)
        for a, b in zip(deq.reshape(-1).tolist(), vals):
            self.assertLess(abs(a - b), 0.1)
        # .to(float32) is the same expansion
        for a, b in zip(wq.to(torch.float32).reshape(-1).tolist(),
                        deq.reshape(-1).tolist()):
            self.assertEqual(a, b)
        for device in ("cpu", "kuda"):
            self._check_linear(wq.to(device), device)

    def test_q6_k_known_values(self):
        qs = [(i % 64) - 32 for i in range(256)]
        scales = [1, 2, -1, 3, 2, -2, 1, 4] * 2
        d = 0.5
        raw = _q6_block(qs, scales, d) * N
        wq = torch.frombuffer(raw, dtype=torch.q6_k).reshape(N, K)
        self.assertEqual(wq.dtype, torch.q6_k)
        self.assertEqual(len(wq._bytes()), N * 210)
        want = _q6_expected(qs, scales, d)
        got = wq.dequantize().reshape(-1).tolist()
        for r in range(N):
            for a, b in zip(got[r * K:(r + 1) * K], want):
                self.assertAlmostEqual(a, b, places=6)
        for device in ("cpu", "kuda"):
            self._check_linear(wq.to(device), device)

    def test_quant_rejects_elementwise(self):
        raw = _vllm.quantize_q4_k(_pack_f32(_weights()))
        wq = torch.frombuffer(raw, dtype=torch.q4_k).reshape(N, K)
        with self.assertRaises(RuntimeError):
            torch.add(wq, wq)
        with self.assertRaises(RuntimeError):
            wq.sum()
        with self.assertRaises(RuntimeError):
            wq.tolist()
        with self.assertRaises(RuntimeError):
            wq.item()
        with self.assertRaises(ValueError):
            _vllm.quantize_q4_k(_pack_f32([0.0] * 255))

    def test_frombuffer_block_accounting(self):
        # 2 blocks + 100 trailing bytes -> exactly 512 elements
        raw = _vllm.quantize_q4_k(_pack_f32(_weights()[:512])) + b"\x00" * 100
        t = torch.frombuffer(raw, dtype=torch.q4_k)
        self.assertEqual(tuple(t.shape), (512,))


def _gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key, typ, payload):
    return _gstr(key) + struct.pack("<I", typ) + payload


def _write_quant_gguf(path):
    """Minimal llama GGUF (embd 256) whose attn_q is Q4_K and ffn_gate is
    Q6_K - both K % 256 == 0, so load_gguf must keep them as raw blocks.
    token_embd stays F32 (and its K is not 256-divisible anyway)."""
    vals = _weights()                       # 3 x 256 fp32 source
    q4 = _vllm.quantize_q4_k(_pack_f32(vals))
    q6 = _q6_block([(i % 64) - 32 for i in range(256)], [1] * 16, 0.5) * N
    emb = _pack_f32([0.01] * (4 * 256))     # vocab 4, embd 256
    kvs = [
        _kv("general.architecture", 8, _gstr("llama")),
        _kv("llama.block_count", 4, struct.pack("<I", 1)),
        _kv("llama.embedding_length", 4, struct.pack("<I", 256)),
        _kv("llama.attention.head_count", 4, struct.pack("<I", 4)),
        _kv("llama.feed_forward_length", 4, struct.pack("<I", 256)),
        _kv("llama.context_length", 4, struct.pack("<I", 32)),
    ]
    kv = b"".join(kvs)
    tensors = [
        ("token_embd.weight", (256, 4), 0, emb),
        ("blk.0.attn_q.weight", (256, 3), 12, q4),
        ("blk.0.ffn_gate.weight", (256, 3), 14, q6),
    ]
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs)) + kv
    directory = b""
    offset = 0
    for name, dims, typ, raw in tensors:
        directory += _gstr(name)
        directory += struct.pack("<I", len(dims))
        directory += struct.pack("<%dQ" % len(dims), *dims)
        directory += struct.pack("<I", typ)
        directory += struct.pack("<Q", offset)
        offset += (len(raw) + 31) & ~31
    pos = len(header) + len(directory)
    data_offset = (pos + 31) & ~31
    with open(path, "wb") as f:
        f.write(header)
        f.write(directory)
        f.write(b"\x00" * (data_offset - pos))
        for _, _, _, raw in tensors:
            f.write(raw)
            f.write(b"\x00" * (((len(raw) + 31) & ~31) - len(raw)))
    return vals


class TestQuantizedLoader(unittest.TestCase):

    def test_gguf_keeps_quantized_projections(self):
        path = os.path.join(helpers.FIXTURES, "gguf", "quant-probe.gguf")
        vals = _write_quant_gguf(path)
        try:
            cfg, weights = load_gguf(path)
            self.assertEqual(cfg.n_embd, 256)
            wq = weights["layers.0.self_attn.q_proj.weight"]
            self.assertEqual(wq.dtype, torch.q4_k)
            self.assertEqual(tuple(wq.shape), (3, 256))
            for a, b in zip(wq.dequantize().reshape(-1).tolist(), vals):
                self.assertLess(abs(a - b), 0.1)
            wg = weights["layers.0.mlp.gate_proj.weight"]
            self.assertEqual(wg.dtype, torch.q6_k)
            self.assertEqual(tuple(wg.shape), (3, 256))
            # non-projection tensors expand to fp32
            self.assertEqual(weights["embed_tokens.weight"].dtype,
                             torch.float32)
            # the kept blocks run through linear on both devices
            for device in ("cpu", "kuda"):
                x = torch.tensor([[0.1] * 256], device=device)
                got = F.linear(x, wq.to(device))
                ref = F.linear(x, wq.to(device).dequantize())
                for a, b in zip(got.reshape(-1).tolist(),
                                ref.reshape(-1).tolist()):
                    self.assertAlmostEqual(a, b, places=3)
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()