"""Shared test helpers: fixture paths + a pure-Python reference forward.

The reference recomputes the tiny fixture's logits with plain Python
math (no torch), so test_engine can check the torch-subset model runner
against known values instead of against itself.
"""

import math
import os
import sys
import tempfile

TESTS = os.path.dirname(os.path.abspath(__file__))
# guest: the suite dir lives on the (possibly read-only) data image, so
# generate fixtures into a writable temp dir instead of next to the tests
FIXTURES = os.path.join(tempfile.gettempdir(), "vllm_guest_fixtures")
NPZ = os.path.join(FIXTURES, "npz", "tiny.npz")
HF = os.path.join(FIXTURES, "hf")
GGUF = os.path.join(FIXTURES, "gguf", "tiny.gguf")

sys.path.insert(0, TESTS)
import make_fixtures  # noqa: E402


def ensure_fixtures():
    # deterministic + cheap: always regenerate so a stale fixture from an
    # older generator can never poison a test run
    make_fixtures.main(FIXTURES)


def _rms(x, w, eps):
    ms = sum(v * v for v in x) / len(x)
    s = 1.0 / math.sqrt(ms + eps)
    return [x[i] * s * w[i] for i in range(len(x))]


def _lin(x, w, n_out, n_in):
    return [sum(w[r * n_in + c] * x[c] for c in range(n_in))
            for r in range(n_out)]


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))


def _softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    t = sum(e)
    return [v / t for v in e]


def _rope(vec, pos, theta, style):
    d = len(vec)
    half = d // 2
    out = [0.0] * d
    for i in range(half):
        f = 1.0 / (theta ** (2.0 * i / d))
        c, s = math.cos(pos * f), math.sin(pos * f)
        if style == "pair":     # GGUF llama/mistral: interleaved pairs
            a, b = vec[2 * i], vec[2 * i + 1]
            out[2 * i] = a * c - b * s
            out[2 * i + 1] = a * s + b * c
        else:                   # neox: half-split (HF llama / qwen)
            a, b = vec[i], vec[i + half]
            out[i] = a * c - b * s
            out[i + half] = a * s + b * c
    return out


def ref_logits(ids, weights=None, rope_style="pair"):
    """Full causal forward over ids; returns the LAST token's logits.

    Mirrors the fixture arch: llama, GQA group = n_head/n_kv.  rope_style
    "pair" matches the GGUF fixture, "neox" the HF/npz loader path.
    """
    w = weights if weights is not None else make_fixtures.make_weights()
    c = make_fixtures.CFG
    E, H, KVH, D = c["n_embd"], c["n_head"], c["n_head_kv"], c["head_dim"]
    F, V = c["n_ff"], c["n_vocab"]
    eps, theta = c["rms_eps"], c["rope_theta"]
    group = H // KVH
    scale = D ** -0.5

    def g(name):
        return w[name][1]

    T = len(ids)
    emb = g("embed_tokens.weight")
    h = [[emb[i * E + j] for j in range(E)] for i in ids]
    for l in range(c["n_layers"]):
        p = "layers.%d." % l
        an = g(p + "input_layernorm.weight")
        fn = g(p + "post_attention_layernorm.weight")
        Wq = g(p + "self_attn.q_proj.weight")
        Wk = g(p + "self_attn.k_proj.weight")
        Wv = g(p + "self_attn.v_proj.weight")
        Wo = g(p + "self_attn.o_proj.weight")
        Wg = g(p + "mlp.gate_proj.weight")
        Wu = g(p + "mlp.up_proj.weight")
        Wd = g(p + "mlp.down_proj.weight")
        qs, ks, vs = [], [], []
        for t in range(T):
            x = _rms(h[t], an, eps)
            q = _lin(x, Wq, H * D, E)
            k = _lin(x, Wk, KVH * D, E)
            v = _lin(x, Wv, KVH * D, E)
            qs.append([_rope(q[i * D:(i + 1) * D], t, theta, rope_style)
                       for i in range(H)])
            ks.append([_rope(k[i * D:(i + 1) * D], t, theta, rope_style)
                       for i in range(KVH)])
            vs.append([v[i * D:(i + 1) * D] for i in range(KVH)])
        for t in range(T):
            attn = []
            for hh in range(H):
                kvh = hh // group
                scores = [_dot(qs[t][hh], ks[s][kvh]) * scale
                          for s in range(t + 1)]
                probs = _softmax(scores)
                for d in range(D):
                    attn.append(sum(probs[s] * vs[s][kvh][d]
                                    for s in range(t + 1)))
            o = _lin(attn, Wo, E, H * D)
            h[t] = [h[t][i] + o[i] for i in range(E)]
            x = _rms(h[t], fn, eps)
            gate = _lin(x, Wg, F, E)
            up = _lin(x, Wu, F, E)
            act = [gate[i] / (1.0 + math.exp(-gate[i])) * up[i]
                   for i in range(F)]
            dn = _lin(act, Wd, E, F)
            h[t] = [h[t][i] + dn[i] for i in range(E)]
    last = _rms(h[-1], g("norm.weight"), eps)
    return _lin(last, g("lm_head.weight"), V, E)