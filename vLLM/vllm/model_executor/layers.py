"""Layer primitives composed from the torch subset's covered ops.

Everything here is plain torch-subset composition (no new KUDA kernels):
embedding = select+cat, RoPE = table gather + mul/add/cat, attention =
gemv/gemm + last-dim softmax.  KUDA dispatch happens inside the torch ops
where the subset covers them; the rest runs on the CPU twin.
"""

import math
import struct

import torch


def gather_rows(weight, ids):
    """Embedding lookup: [V, E] weight + int ids -> [len(ids), E]."""
    rows = [weight.select(0, int(i)).reshape(1, weight.shape[1])
            for i in ids]
    if len(rows) == 1:
        return rows[0]
    return torch.cat(rows, 0)


def rope_tables(max_pos, head_dim, theta, device):
    """cos/sin tables [max_pos, head_dim//2], built once with math."""
    half = head_dim // 2
    inv = [1.0 / (theta ** (2.0 * i / head_dim)) for i in range(half)]
    cb = bytearray()
    sb = bytearray()
    for p in range(max_pos):
        for f in inv:
            cb += struct.pack("<f", math.cos(p * f))
            sb += struct.pack("<f", math.sin(p * f))
    cos = torch.frombuffer(bytes(cb), torch.float32).reshape(max_pos, half)
    sin = torch.frombuffer(bytes(sb), torch.float32).reshape(max_pos, half)
    return cos.to(device), sin.to(device)


def apply_rope(x, positions, cos, sin, style):
    """x [T, H, D]; positions: absolute position per token row.

    style "neox": half-split rotation (HF llama / qwen).
    style "pair": interleaved-pair rotation (GGUF llama / mistral).
    """
    T, H, D = x.shape
    half = D // 2
    c = gather_rows(cos, positions).reshape(T, 1, half)
    s = gather_rows(sin, positions).reshape(T, 1, half)
    if style == "neox":
        x1 = x[:, :, :half]
        x2 = x[:, :, half:]
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], 2)
    xe = x[:, :, 0:D:2]
    xo = x[:, :, 1:D:2]
    a = xe * c - xo * s
    b = xe * s + xo * c
    # interleave [a0..a_{h-1}, b0..b_{h-1}] -> [a0, b0, a1, b1, ...]
    return torch.cat([a, b], 2).reshape(T, H, 2, half) \
        .permute(0, 1, 3, 2).reshape(T, H, D)


def attend_decode(q, k, v, n_head_kv, group, scale):
    """One-token attention. q [1,H,D]; k/v [S,KVH,D] -> [1, H*D].

    Per query head: scores = K_h @ q_h (2D x 1D gemv), softmax, then
    probs [1,S] @ V_h (2D gemm) — both on the torch subset's KUDA path.
    """
    outs = []
    for kvh in range(n_head_kv):
        kh = k.select(1, kvh)           # [S, D]
        vh = v.select(1, kvh)
        for g in range(group):
            qh = q.select(0, 0).select(0, kvh * group + g)   # [D]
            scores = torch.matmul(kh, qh) * scale            # [S]
            probs = torch.softmax(scores.reshape(1, scores.shape[0]), -1)
            outs.append(torch.matmul(probs, vh))             # [1, D]
    return torch.cat(outs, 1)


def attend_prefill(q, k, v, positions, n_head_kv, group, scale, mask_base):
    """Chunked-prefill attention. q [T,H,D]; k/v [S,KVH,D] -> [T, H*D].

    mask_base is a prebuilt [1, S_max] arange row; the causal mask is
    (key_pos > query_pos) * -1e30, broadcast-added before the softmax.
    """
    T, H, D = q.shape
    S = k.shape[0]
    kpos = mask_base[:, :S]                                # [1, S]
    qpos = torch.tensor([float(p) for p in positions]).reshape(T, 1)
    mask = (kpos > qpos) * (-1e30)                         # [T, S]
    outs = []
    for kvh in range(n_head_kv):
        kh = k.select(1, kvh)           # [S, D]
        kht = kh.t()                    # [D, S]
        vh = v.select(1, kvh)
        for g in range(group):
            qh = q.select(1, kvh * group + g)              # [T, D]
            scores = torch.matmul(qh, kht) * scale + mask  # [T, S]
            probs = torch.softmax(scores, -1)
            outs.append(torch.matmul(probs, vh).reshape(T, 1, D))
    return torch.cat(outs, 1).reshape(T, H * D)