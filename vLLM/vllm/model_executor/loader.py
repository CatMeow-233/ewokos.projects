"""Model loaders: GGUF, HuggingFace safetensors + config.json, npz.

GGUF parsing/dequantization/tokenization reuse the board-verified
projects/llm C libraries through the _vllm extension.  HF
safetensors and config.json/tokenizer.json are read in pure Python
(F32/F16/BF16 -> fp32; the torch subset computes in fp32 only).

Canonical weight names are HF-style (layers.N.self_attn.q_proj.weight,
...); GGUF names are mapped on load.  GGUF dims are ggml ne order
(dims[0] = row length) and get reversed into torch row-major shapes.
"""

import array
import json
import os
import struct

import torch

from ..config import ModelConfig

# arch -> (rope_style, qkv_bias, qk_norm), mirroring projects/llm's table
_ARCH_TRAITS = {
    "llama": ("pair", False, False),
    "mistral": ("pair", False, False),
    "qwen2": ("neox", True, False),
    "qwen3": ("neox", False, True),
}

_HF_ARCH = {
    "LlamaForCausalLM": "llama",
    "MistralForCausalLM": "mistral",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
}


def detect_format(path):
    if os.path.isdir(path):
        if os.path.exists(os.path.join(path, "config.json")):
            return "hf"
        raise ValueError("no config.json in model directory %r" % path)
    if path.endswith(".gguf"):
        return "gguf"
    if path.endswith(".npz"):
        return "npz"
    raise ValueError("unrecognized model format: %r" % path)


# -- GGUF ------------------------------------------------------------------

def _gguf_name_map(name):
    """GGUF tensor name -> canonical HF-style name (None = skip)."""
    if name == "token_embd.weight":
        return "embed_tokens.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "output_norm.weight":
        return "norm.weight"
    if not name.startswith("blk."):
        return None
    parts = name.split(".")
    if len(parts) < 4:
        return None
    l = parts[1]
    tail = ".".join(parts[2:])
    pre = "layers.%s." % l
    table = {
        "attn_norm.weight": pre + "input_layernorm.weight",
        "ffn_norm.weight": pre + "post_attention_layernorm.weight",
        "attn_q.weight": pre + "self_attn.q_proj.weight",
        "attn_k.weight": pre + "self_attn.k_proj.weight",
        "attn_v.weight": pre + "self_attn.v_proj.weight",
        "attn_o.weight": pre + "self_attn.o_proj.weight",
        "attn_q.bias": pre + "self_attn.q_proj.bias",
        "attn_k.bias": pre + "self_attn.k_proj.bias",
        "attn_v.bias": pre + "self_attn.v_proj.bias",
        "attn_q_norm.weight": pre + "self_attn.q_norm.weight",
        "attn_k_norm.weight": pre + "self_attn.k_norm.weight",
        "ffn_gate.weight": pre + "mlp.gate_proj.weight",
        "ffn_up.weight": pre + "mlp.up_proj.weight",
        "ffn_down.weight": pre + "mlp.down_proj.weight",
    }
    return table.get(tail)


# ggml quantized type ids the torch subset can keep as raw blocks
_GGML_Q4_K = 12
_GGML_Q6_K = 14
_QUANT_DTYPE = {_GGML_Q4_K: "q4_k", _GGML_Q6_K: "q6_k"}


def _keep_quantized(canon, shape, ttype):
    """Quantized convergence: layer projection weights whose row length is
    a multiple of 256 stay as raw Q4_K/Q6_K blocks (linear dispatches to the
    q4k/q6k gemv kernels).  Norms, embeddings and lm_head expand to fp32."""
    if ttype not in _QUANT_DTYPE:
        return False
    return (canon.startswith("layers.") and canon.endswith(".weight")
            and len(shape) == 2 and shape[1] % 256 == 0)


def load_gguf(path):
    import _vllm
    g = _vllm.gguf_open(path)
    meta = _vllm.gguf_meta(g)
    arch = meta.get("general.architecture")
    if arch not in _ARCH_TRAITS:
        raise ValueError("unsupported GGUF architecture %r (subset covers "
                         "llama/mistral/qwen2/qwen3)" % arch)
    p = arch + "."

    def m(key, default=None):
        return meta.get(p + key, default)

    n_embd = int(m("embedding_length"))
    n_head = int(m("attention.head_count"))
    head_dim = int(m("attention.key_length", n_embd // n_head))
    style, bias, qk = _ARCH_TRAITS[arch]
    tensors = _vllm.gguf_tensors(g)
    shapes = {t["name"]: tuple(reversed(t["dims"])) for t in tensors}
    n_vocab = shapes["token_embd.weight"][0]
    cfg = ModelConfig(
        arch=arch,
        n_layers=int(m("block_count")),
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=int(m("attention.head_count_kv", n_head)),
        head_dim=head_dim,
        n_ff=int(m("feed_forward_length")),
        n_vocab=n_vocab,
        ctx_len=int(m("context_length", 2048)),
        rope_theta=float(m("rope.freq_base", 10000.0)),
        rms_eps=float(m("attention.layer_norm_rms_epsilon", 1e-5)),
        rope_style=style, qkv_bias=bias, qk_norm=qk,
        tie_embeddings="output.weight" not in shapes,
        model_path=path)
    weights = {}
    for t in tensors:
        canon = _gguf_name_map(t["name"])
        if canon is None:
            continue
        shape = shapes[t["name"]]
        if _keep_quantized(canon, shape, t["type"]):
            raw = _vllm.gguf_read_raw(g, t["name"])
            dt = getattr(torch, _QUANT_DTYPE[t["type"]])
            weights[canon] = torch.frombuffer(raw, dt).reshape(shape)
        else:
            data = _vllm.gguf_read_f32(g, t["name"])
            weights[canon] = torch.frombuffer(data, torch.float32) \
                .reshape(shape)
    return cfg, weights


# -- HuggingFace safetensors ------------------------------------------------

def _st_to_f32(dtype, raw):
    if dtype == "F32":
        return raw
    if dtype == "F16":
        return array.array("f", (v for (v,) in
                                 struct.iter_unpack("<e", raw))).tobytes()
    if dtype == "BF16":
        out = array.array("f")
        for (h,) in struct.iter_unpack("<H", raw):
            out.append(struct.unpack("<f", struct.pack("<I", h << 16))[0])
        return out.tobytes()
    raise ValueError("unsupported safetensors dtype %r (F32/F16/BF16)"
                     % dtype)


def load_safetensors(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data = f.read()
    weights = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = _st_to_f32(info["dtype"], data[start:end])
        weights[name] = torch.frombuffer(raw, torch.float32) \
            .reshape(tuple(info["shape"]))
    return weights


def _hf_config(j, path):
    archs = j.get("architectures") or []
    arch = _HF_ARCH.get(archs[0] if archs else "")
    if arch is None:
        raise ValueError("unsupported HF architecture %r" % archs)
    n_embd = j["hidden_size"]
    n_head = j["num_attention_heads"]
    style, bias, qk = _ARCH_TRAITS[arch]
    if arch == "qwen2":
        bias = True
    return ModelConfig(
        arch=arch,
        n_layers=j["num_hidden_layers"],
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=j.get("num_key_value_heads", n_head),
        head_dim=j.get("head_dim", n_embd // n_head),
        n_ff=j["intermediate_size"],
        n_vocab=j["vocab_size"],
        ctx_len=j.get("max_position_embeddings", 2048),
        rope_theta=j.get("rope_theta", 10000.0),
        rms_eps=j.get("rms_norm_eps", 1e-5),
        rope_style="neox", qkv_bias=bias, qk_norm=qk,
        tie_embeddings=j.get("tie_word_embeddings", False),
        model_path=path)


def load_hf(path):
    with open(os.path.join(path, "config.json")) as f:
        j = json.load(f)
    cfg = _hf_config(j, path)
    st = os.path.join(path, "model.safetensors")
    if not os.path.exists(st):
        raise ValueError("expected model.safetensors in %r" % path)
    weights = load_safetensors(st)
    return cfg, weights


# -- npz fixture format -------------------------------------------------------

def load_npz(path):
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                            "config.json")
    with open(cfg_path) as f:
        j = json.load(f)
    cfg = _hf_config(j, path)
    weights = torch.load(path)
    return cfg, weights


def load_model(path):
    fmt = detect_format(path)
    if fmt == "gguf":
        return load_gguf(path)
    if fmt == "hf":
        return load_hf(path)
    return load_npz(path)