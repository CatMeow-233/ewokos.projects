"""Check Qwen3.5 mark boundaries offline and against pinned HF tokenizer data.

From the repository root:
    cc -std=c99 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -O2 -Illm/include \
        llm/tests/host/tok_ids.c llm/libs/tok/src/tok.c \
        llm/libs/gguf/src/gguf.c llm/libs/gguf/src/dequant.c -lm -o /tmp/tok_ids
    python3 llm/tests/host/test_tok_qwen35.py /tmp/tok_ids

Pass tokenizer.json as a second argument for the official comparison.
It requires tokenizers==0.22.2 and Qwen/Qwen3.5-2B at revision
15852e8c16360a2fea060d615a32b45270f8a8fc.
"""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
GGUF_INT32, GGUF_STRING, GGUF_ARRAY = 5, 8, 9


def gguf_string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def write_gguf(path, pre, tokens, merges, types):
    # Legacy GGUFs without a pre-tokenizer ID select Llama-3 via the arch.
    mode_key, mode = ("general.architecture", "llama") if pre is None else ("tokenizer.ggml.pre", pre)
    fields = [
        ("tokenizer.ggml.model", GGUF_STRING, gguf_string("gpt2")),
        (mode_key, GGUF_STRING, gguf_string(mode)),
        ("tokenizer.ggml.tokens", GGUF_ARRAY,
         struct.pack("<IQ", GGUF_STRING, len(tokens)) + b"".join(map(gguf_string, tokens))),
        ("tokenizer.ggml.merges", GGUF_ARRAY,
         struct.pack("<IQ", GGUF_STRING, len(merges)) + b"".join(map(gguf_string, merges))),
        ("tokenizer.ggml.token_type", GGUF_ARRAY,
         struct.pack("<IQ", GGUF_INT32, len(types)) + struct.pack(f"<{len(types)}i", *types)),
    ]
    with path.open("wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(fields)))
        for key, kind, value in fields:
            f.write(gguf_string(key) + struct.pack("<I", kind) + value)
        f.write(bytes(-f.tell() % 32))


def encode(probe, path, inputs):
    result = subprocess.run([probe, str(path), *inputs], check=True, stdout=subprocess.PIPE)
    ids = [json.loads(line) for line in result.stdout.splitlines()]
    if len(ids) != len(inputs):
        raise RuntimeError(f"expected {len(inputs)} ID arrays, got {len(ids)}")
    return ids


def check_ids(label, inputs, actual, expected, normalized=None):
    failed = 0
    for i, (text, got, want) in enumerate(zip(inputs, actual, expected)):
        ok = got == want
        failed += not ok
        line = f"{'PASS' if ok else 'FAIL'} {label} {ascii(text)}: {got} expected {want}"
        if normalized is not None:
            line += f" HF with NFC {normalized[i]}"
        print(line)
    return failed


def check_offline(probe, workdir):
    # Build a tiny byte-level BPE vocab. Some merges deliberately straddle
    # legal chunk boundaries so a bad split changes an observable token ID.
    acute, ha, vowel, circle = (char.encode("utf-8") for char in ("\u0301", "ह", "ि", "\u20dd"))
    # Gurung Khema letter A, anusvara, and zero were added in Unicode 16.
    letter, mark, digit = (char.encode("utf-8") for char in ("\U00016100", "\U0001612d", "\U00016130"))
    syllable = letter + mark
    merges = [(piece[:i], piece[i:i + 1]) for piece in (acute, ha, vowel, circle, letter, mark, digit)
              for i in range(1, len(piece))]
    merges += [
        (b"e", acute), (acute, acute), (acute * 2, b"a"),
        (b"!", b"?"), (b"!?", acute), (b" ", b"!?"),
        (acute, b"!"), (b" ", acute), (b"\t", acute),
        (ha, vowel), (b"a", circle),
        (letter, mark), (b"a", syllable), (b"!", syllable),
        (b"!", digit), (digit, digit), (digit, mark),
        (b"1", b"2"), (b"12", b"3"), (b"123", b"4"), (b"1", acute),
        (b"\r", b"\n"), (b"!?", b"\r\n"), (b"\r", acute), (b"\n", acute),
    ]
    merges = list(dict.fromkeys(merges))
    pieces = [bytes([b]) for b in range(256)] + [left + right for left, right in merges]
    ids = {piece: i for i, piece in enumerate(pieces)}

    # GGUF stores the GPT-2 byte alphabet, with extra characters for control
    # bytes, space, and a few Latin-1 byte values.
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    alphabet = {b: chr(b) for b in direct}
    alphabet.update({b: chr(256 + i) for i, b in enumerate(sorted(set(range(256)) - direct))})

    def byte_symbols(piece):
        return "".join(alphabet[b] for b in piece)

    tokens = [byte_symbols(piece) for piece in pieces]
    rules = [f"{byte_symbols(left)} {byte_symbols(right)}" for left, right in merges]
    legacy_unicode = [
        ("e\u0301", (b"e", acute)),
        ("!\U00016100\U0001612d", (b"!" + syllable,)),
        ("!\U00016130", (b"!" + digit,)),
    ]
    digits = ("1234", (b"1", b"2", b"3", b"4"))
    llama_digits = ("1234", (b"123", b"4"))
    cases = {
        "qwen35": [
            ("e\u0301", (b"e" + acute,)),
            ("\u0301\u0301a", (acute * 2 + b"a",)),
            ("\u0301!", (acute, b"!")),
            (" \u0301", (b" " + acute,)),
            ("\t\u0301", (b"\t" + acute,)),
            ("!?\u0301", (b"!?", acute)),
            (" !?\u0301", (b" !?", acute)),
            ("हि", (ha + vowel,)),
            ("a\u20dd", (b"a" + circle,)),
            ("a\U00016100\U0001612d", (b"a" + syllable,)),
            ("!\U00016100\U0001612d", (b"!" + syllable,)),
            ("!\U00016130\U00016130\U0001612d", (b"!", digit, digit, mark)),
            digits,
            ("1\u0301", (b"1", acute)),
            ("!?\r\n\u0301", (b"!?\r\n", acute)),
            ("\r\u0301", (b"\r", acute)),
            ("\n\u0301", (b"\n", acute)),
        ],
        "qwen2": legacy_unicode + [digits],
        "llama3": legacy_unicode + [llama_digits],
        "llama-bpe": [llama_digits],
        None: [llama_digits],
    }
    failed = 0
    for pre, checks in cases.items():
        label = pre or "llama (no pre)"
        path = workdir / f"{pre or 'llama-arch'}-small.gguf"
        write_gguf(path, pre, tokens, rules, [1] * len(tokens))
        inputs = [text for text, _ in checks]
        expected = [[ids[piece] for piece in want] for _, want in checks]
        failed += check_ids(label, inputs, encode(probe, path, inputs), expected)
    print(f"offline: {sum(map(len, cases.values())) - failed} passed, {failed} failed")
    return failed


def write_official_gguf(tokenizer_json, output):
    data = tokenizer_json.read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("expected pinned Qwen3.5-2B tokenizer.json with SHA256 " + TOKENIZER_SHA256)
    config = json.loads(data)
    model = config["model"]
    vocab = {i: (text, 1) for text, i in model["vocab"].items()}
    for added in config["added_tokens"]:
        vocab[added["id"]] = (added["content"], 3 if added["special"] else 4)
    tokens, types = zip(*(vocab[i] for i in range(len(vocab))))
    write_gguf(output, "qwen35", tokens, model["merges"], types)


def check_official(probe, workdir, tokenizer_json):
    from tokenizers import Tokenizer

    path = workdir / "qwen35-official.gguf"
    write_official_gguf(tokenizer_json, path)
    inputs = [
        "cafe\u0301", "café", " !?\u0301!", "السَّلَامُ", "a\U0001612d",
        "!?\r\n\u0301", "हिन्दी 1234!\r\nहिन्दी",
    ]
    reference = Tokenizer.from_file(str(tokenizer_json))
    normalized = [enc.ids for enc in reference.encode_batch(inputs, add_special_tokens=False)]
    # GGUF gpt2 exports carry the pre-tokenizer ID and BPE data. Compare
    # the same raw input to the HF pre-tokenizer and BPE with NFC disabled.
    reference.normalizer = None
    expected = [enc.ids for enc in reference.encode_batch(inputs, add_special_tokens=False)]
    failed = check_ids("qwen35 official", inputs, encode(probe, path, inputs), expected, normalized)
    print(f"official: {len(inputs) - failed} passed, {failed} failed")
    return failed


def main():
    if len(sys.argv) not in (2, 3):
        print(f"usage: {sys.argv[0]} tok_ids [tokenizer.json]", file=sys.stderr)
        return 2
    probe = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        failed = check_offline(probe, workdir)
        if len(sys.argv) == 3:
            failed += check_official(probe, workdir, Path(sys.argv[2]))
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
