"""Tiny-fixture generator for the vLLM subset tests (pure stdlib).

Writes one seeded random-weight Llama-family model (2 layers, embd 64,
4 heads / 2 kv heads, head_dim 16, ff 128, vocab 256, ctx 128) in all
three supported formats under tests/fixtures/:

  npz/tiny.npz + npz/config.json     torch-subset npz + HF-style sidecar
  hf/config.json + model.safetensors + tokenizer.json
  gguf/tiny.gguf                     F32 GGUF + gpt2 byte-level tokenizer

The tokenizer in every format is the 256-token GPT-2 byte alphabet with
no merges and no BOS/EOS, so encode/decode is an exact byte round-trip
and all ids stay inside the 256-entry embedding.  No torch/_vllm needed:
the npz members are written in the same .npy v1.0 layout torch._io reads.
"""

import json
import os
import random
import struct
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(os.path.dirname(HERE), "tests", "fixtures")

CFG = {
    "n_layers": 2, "n_embd": 64, "n_head": 4, "n_head_kv": 2,
    "head_dim": 16, "n_ff": 128, "n_vocab": 256, "ctx_len": 128,
    "rope_theta": 10000.0, "rms_eps": 1e-5,
}


def make_weights():
    """Canonical HF-style names -> (shape, flat fp32 list)."""
    rng = random.Random(42)
    c = CFG
    E, H, KV, D, F, V = (c["n_embd"], c["n_head"], c["n_head_kv"],
                         c["head_dim"], c["n_ff"], c["n_vocab"])

    def mat(rows, cols, scale=0.08):
        return [rng.uniform(-scale, scale) for _ in range(rows * cols)]

    def norm(n):
        return [1.0 + rng.uniform(-0.05, 0.05) for _ in range(n)]

    w = {
        "embed_tokens.weight": ((V, E), mat(V, E)),
        "norm.weight": ((E,), norm(E)),
        "lm_head.weight": ((V, E), mat(V, E)),
    }
    for l in range(c["n_layers"]):
        p = "layers.%d." % l
        w[p + "input_layernorm.weight"] = ((E,), norm(E))
        w[p + "post_attention_layernorm.weight"] = ((E,), norm(E))
        a = p + "self_attn."
        w[a + "q_proj.weight"] = ((H * D, E), mat(H * D, E))
        w[a + "k_proj.weight"] = ((KV * D, E), mat(KV * D, E))
        w[a + "v_proj.weight"] = ((KV * D, E), mat(KV * D, E))
        w[a + "o_proj.weight"] = ((E, H * D), mat(E, H * D))
        m = p + "mlp."
        w[m + "gate_proj.weight"] = ((F, E), mat(F, E))
        w[m + "up_proj.weight"] = ((F, E), mat(F, E))
        w[m + "down_proj.weight"] = ((E, F), mat(E, F))
    return w


def hf_config():
    c = CFG
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": c["n_embd"],
        "num_attention_heads": c["n_head"],
        "num_key_value_heads": c["n_head_kv"],
        "head_dim": c["head_dim"],
        "num_hidden_layers": c["n_layers"],
        "intermediate_size": c["n_ff"],
        "vocab_size": c["n_vocab"],
        "max_position_embeddings": c["ctx_len"],
        "rope_theta": c["rope_theta"],
        "rms_norm_eps": c["rms_eps"],
        "tie_word_embeddings": False,
    }


def bytes_to_unicode():
    """The standard GPT-2 byte <-> unicode table (same as vllm.tokenizer).
    Returns a 256-entry list INDEXED BY BYTE VALUE."""
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("\xa1"), ord("\xac") + 1)) +
          list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    enc = dict(zip(bs, [chr(c) for c in cs]))
    return [enc[b] for b in range(256)]


def f32_bytes(vals):
    return struct.pack("<%df" % len(vals), *vals)


# -- npz ---------------------------------------------------------------------

def npy_bytes(shape, vals):
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': %s, }" % (
        repr(tuple(shape)),)
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * pad + "\n"
    return (b"\x93NUMPY" + bytes((1, 0)) + struct.pack("<H", len(header))
            + header.encode("latin1") + f32_bytes(vals))


def write_npz(weights, outdir):
    os.makedirs(outdir, exist_ok=True)
    with zipfile.ZipFile(os.path.join(outdir, "tiny.npz"), "w",
                         zipfile.ZIP_STORED) as z:
        for name, (shape, vals) in weights.items():
            z.writestr(name + ".npy", npy_bytes(shape, vals))
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(hf_config(), f, indent=1)


# -- safetensors ---------------------------------------------------------------

def write_hf(weights, outdir):
    os.makedirs(outdir, exist_ok=True)
    header = {}
    blob = bytearray()
    for name, (shape, vals) in weights.items():
        raw = f32_bytes(vals)
        header[name] = {"dtype": "F32", "shape": list(shape),
                        "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    hj = json.dumps(header).encode("utf-8")
    with open(os.path.join(outdir, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(blob)
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(hf_config(), f, indent=1)
    alphabet = bytes_to_unicode()
    tj = {
        "version": "1.0",
        "added_tokens": [],
        "model": {
            "type": "BPE",
            "vocab": {ch: i for i, ch in enumerate(alphabet)},
            "merges": [],
        },
    }
    with open(os.path.join(outdir, "tokenizer.json"), "w") as f:
        json.dump(tj, f)


# -- GGUF ----------------------------------------------------------------------

_GGUF_NAMES = {
    "embed_tokens.weight": "token_embd.weight",
    "norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}


def gguf_name(canon):
    if canon in _GGUF_NAMES:
        return _GGUF_NAMES[canon]
    parts = canon.split(".")
    l = parts[1]
    tail = ".".join(parts[2:])
    table = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_o.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }
    return "blk.%s.%s" % (l, table[tail])


def _gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key, typ, payload):
    return _gstr(key) + struct.pack("<I", typ) + payload


def write_gguf(weights, path):
    c = CFG
    kvs = []
    kvs.append(_kv("general.architecture", 8, _gstr("llama")))
    kvs.append(_kv("general.name", 8, _gstr("vllm-tiny-fixture")))
    u32 = lambda v: struct.pack("<I", v)
    f32 = lambda v: struct.pack("<f", v)
    kvs.append(_kv("llama.block_count", 4, u32(c["n_layers"])))
    kvs.append(_kv("llama.embedding_length", 4, u32(c["n_embd"])))
    kvs.append(_kv("llama.attention.head_count", 4, u32(c["n_head"])))
    kvs.append(_kv("llama.attention.head_count_kv", 4, u32(c["n_head_kv"])))
    kvs.append(_kv("llama.attention.key_length", 4, u32(c["head_dim"])))
    kvs.append(_kv("llama.feed_forward_length", 4, u32(c["n_ff"])))
    kvs.append(_kv("llama.context_length", 4, u32(c["ctx_len"])))
    kvs.append(_kv("llama.rope.freq_base", 6, f32(c["rope_theta"])))
    kvs.append(_kv("llama.attention.layer_norm_rms_epsilon", 6,
                   f32(c["rms_eps"])))
    # gpt2 byte-level tokenizer: 256 byte-alphabet tokens, no merges, no
    # BOS/EOS (ids would exceed the 256-entry embedding otherwise).
    kvs.append(_kv("tokenizer.ggml.model", 8, _gstr("gpt2")))
    alphabet = bytes_to_unicode()
    arr = struct.pack("<I", 8) + struct.pack("<Q", len(alphabet))
    for ch in alphabet:
        arr += _gstr(ch)
    kvs.append(_kv("tokenizer.ggml.tokens", 9, arr))
    arr = struct.pack("<I", 5) + struct.pack("<Q", len(alphabet))
    arr += struct.pack("<%di" % len(alphabet), *([1] * len(alphabet)))
    kvs.append(_kv("tokenizer.ggml.token_type", 9, arr))
    kvs.append(_kv("tokenizer.ggml.merges", 9,
                   struct.pack("<I", 8) + struct.pack("<Q", 0)))
    kv = b"".join(kvs)
    n_kv = len(kvs)

    # tensor directory: ggml ne order (dims reversed from torch shapes)
    tensors = []
    for canon, (shape, vals) in weights.items():
        tensors.append((gguf_name(canon), tuple(reversed(shape)), vals))
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), n_kv) + kv
    directory = b""
    offset = 0
    payloads = []
    for name, dims, vals in tensors:
        directory += _gstr(name)
        directory += struct.pack("<I", len(dims))
        directory += struct.pack("<%dQ" % len(dims), *dims)
        directory += struct.pack("<I", 0)          # GGML_TYPE_F32
        directory += struct.pack("<Q", offset)
        raw = f32_bytes(vals)
        payloads.append(raw)
        offset += (len(raw) + 31) & ~31            # 32-byte alignment
    pos = len(header) + len(directory)
    data_offset = (pos + 31) & ~31
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(directory)
        f.write(b"\x00" * (data_offset - pos))
        for raw in payloads:
            f.write(raw)
            f.write(b"\x00" * (((len(raw) + 31) & ~31) - len(raw)))


def main(outdir=None):
    outdir = outdir or FIXTURES
    weights = make_weights()
    write_npz(weights, os.path.join(outdir, "npz"))
    write_hf(weights, os.path.join(outdir, "hf"))
    write_gguf(weights, os.path.join(outdir, "gguf", "tiny.gguf"))
    print("fixtures written to %s" % outdir)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)