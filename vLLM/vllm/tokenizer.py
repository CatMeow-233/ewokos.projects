"""Tokenizers: GGUF families via _vllm (projects/llm's libllmtok),
HuggingFace tokenizer.json byte-level BPE in pure Python, and a raw-byte
fallback for npz fixtures without a tokenizer file.

Deviations: the HF pre-tokenizer is a regex approximation of the GPT-2
split rule (Python re has no \\p{L}); SPM/unigram models must go through
the GGUF path; HF chat rendering falls back to ChatML.
"""

import json
import os
import re

# GGUF arch -> tok_chat style (enum tok_chat_style in projects/llm/tok.h)
_CHAT_STYLE = {"llama": 1, "mistral": 2, "qwen2": 0, "qwen3": 0}


def _bytes_to_unicode():
    """The standard GPT-2 byte <-> unicode table."""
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
    return dict(zip(bs, [chr(c) for c in cs]))


class GGUFTokenizer:
    """Wraps the C tokenizer (gpt2 BPE / llama SPM / gemma4 families)."""

    def __init__(self, path, arch):
        import _vllm
        self._vllm = _vllm
        self._g = _vllm.gguf_open(path)
        self._t = _vllm.tok_load(self._g)
        info = _vllm.tok_info(self._t)
        self.n_vocab = info["n_vocab"]
        self.bos_id = info["bos"] if info["bos"] >= 0 else None
        self.eos_id = info["eos"] if info["eos"] >= 0 else None
        self._style = _CHAT_STYLE.get(arch, 0)

    def encode(self, text, add_bos=False):
        ids = self._vllm.tok_encode(self._t, text)
        if add_bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        return ids

    def decode(self, ids):
        return self._vllm.tok_decode(self._t, list(ids))

    def chat(self, messages, add_generation_prompt=True):
        return self._vllm.tok_chat(self._t, self._style, messages,
                                   1 if add_generation_prompt else 0)


class HFTokenizer:
    """tokenizer.json byte-level BPE (model.type == "BPE")."""

    _PRETOK = re.compile(
        r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+",
        re.UNICODE)

    def __init__(self, path):
        with open(path) as f:
            j = json.load(f)
        model = j.get("model", {})
        if model.get("type") != "BPE":
            raise ValueError("unsupported tokenizer model type %r "
                             "(only byte-level BPE)" % model.get("type"))
        self.vocab = dict(model.get("vocab", {}))
        self.inv_vocab = {i: t for t, i in self.vocab.items()}
        self.merges = {}
        for rank, m in enumerate(model.get("merges", [])):
            pair = tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
            self.merges[pair] = rank
        self.added = {}
        self.bos_id = None
        self.eos_id = None
        for a in j.get("added_tokens", []):
            self.added[a["content"]] = a["id"]
            self.inv_vocab[a["id"]] = a["content"]
            c = a["content"]
            if c in ("<s>", "<|begin_of_text|>", "<bos>"):
                self.bos_id = a["id"]
            if c in ("</s>", "<|end_of_text|>", "<eos>", "<|endoftext|>"):
                self.eos_id = a["id"]
        self.n_vocab = len(self.inv_vocab)
        self._enc = _bytes_to_unicode()
        self._dec = {v: k for k, v in self._enc.items()}

    def _bpe(self, chunk):
        word = tuple(self._enc[b] for b in chunk.encode("utf-8"))
        if len(word) < 2:
            return list(word)
        while True:
            best = None
            best_rank = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.merges.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best = pair
                    best_rank = r
            if best is None:
                break
            merged = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
            if len(word) < 2:
                break
        return list(word)

    def encode(self, text, add_bos=False):
        ids = [self.bos_id] if add_bos and self.bos_id is not None else []
        # added tokens match atomically, longest first
        pieces = []
        specials = sorted(self.added, key=len, reverse=True)
        i = 0
        while i < len(text):
            hit = None
            for s in specials:
                if s and text.startswith(s, i):
                    hit = s
                    break
            if hit is not None:
                pieces.append(("special", hit))
                i += len(hit)
            else:
                j = i + 1
                while j < len(text) and not any(
                        text.startswith(s, j) for s in specials if s):
                    j += 1
                pieces.append(("text", text[i:j]))
                i = j
        for kind, piece in pieces:
            if kind == "special":
                ids.append(self.added[piece])
                continue
            for chunk in self._PRETOK.findall(piece):
                for tok in self._bpe(chunk):
                    if tok not in self.vocab:
                        raise ValueError("token %r not in vocab" % tok)
                    ids.append(self.vocab[tok])
        return ids

    def decode(self, ids):
        data = bytearray()
        for i in ids:
            tok = self.inv_vocab.get(int(i))
            if tok is None:
                continue
            for ch in tok:
                if ch in self._dec:
                    data.append(self._dec[ch])
        return data.decode("utf-8", errors="replace")

    def chat(self, messages, add_generation_prompt=True):
        out = []
        for m in messages:
            out.append("<|im_start|>%s\n%s<|im_end|>\n"
                       % (m["role"], m["content"]))
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)


class ByteTokenizer:
    """Raw-byte fallback (npz fixtures without tokenizer.json)."""

    def __init__(self):
        self.n_vocab = 256
        self.bos_id = None
        self.eos_id = None

    def encode(self, text, add_bos=False):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8",
                                                        errors="replace")

    def chat(self, messages, add_generation_prompt=True):
        out = []
        for m in messages:
            out.append("%s: %s\n" % (m["role"], m["content"]))
        if add_generation_prompt:
            out.append("assistant: ")
        return "".join(out)


def get_tokenizer(path, arch):
    if path.endswith(".gguf"):
        return GGUFTokenizer(path, arch)
    directory = path if os.path.isdir(path) else os.path.dirname(
        os.path.abspath(path))
    tj = os.path.join(directory, "tokenizer.json")
    if os.path.exists(tj):
        return HFTokenizer(tj)
    return ByteTokenizer()