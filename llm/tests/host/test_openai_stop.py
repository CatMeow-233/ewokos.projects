"""Exercise cross-token stop handling through a freshly built host server."""
import json
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


MODEL = "stop-fixture"


def gguf_string(text):
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def write_fixture(path):
    # GPT-2 byte vocabulary with no merges. Each generated 'a' is one token.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    vocab = [chr(byte) for byte in visible]
    vocab += [chr(256 + i) for i in range(256 - len(vocab))]
    metadata = {
        "general.architecture": (8, gguf_string("llama")),
        "general.name": (8, gguf_string(MODEL)),
        "tokenizer.ggml.model": (8, gguf_string("gpt2")),
        "tokenizer.ggml.tokens": (
            9, struct.pack("<IQ", 8, len(vocab)) + b"".join(map(gguf_string, vocab)),
        ),
        "tokenizer.ggml.merges": (9, struct.pack("<IQ", 8, 0)),
        "tokenizer.ggml.add_bos_token": (7, b"\x00"),
    }
    dim, head_dim = 256, 64
    for key, value in {
        "block_count": 1, "embedding_length": dim, "feed_forward_length": dim,
        "context_length": 32, "attention.head_count": 4, "attention.head_count_kv": 1,
    }.items():
        metadata["llama." + key] = (4, struct.pack("<I", value))

    # Zero projections make the block an identity. The tied LM head selects
    # 'a' greedily because only its embedding row is nonzero.
    embedding = bytearray(4 * dim * len(vocab))
    struct.pack_into("<f", embedding, 4 * dim * vocab.index("a"), 1.0)
    norm = struct.pack("<f", 1.0) * dim
    tensors = [
        ("token_embd.weight", (dim, len(vocab)), embedding),
        ("output_norm.weight", (dim,), norm),
        ("blk.0.attn_norm.weight", (dim,), norm),
        ("blk.0.ffn_norm.weight", (dim,), norm),
    ]
    for name, rows in (
        ("attn_q", dim), ("attn_k", head_dim), ("attn_v", head_dim),
        ("attn_output", dim), ("ffn_gate", dim), ("ffn_up", dim), ("ffn_down", dim),
    ):
        tensors.append((f"blk.0.{name}.weight", (dim, rows), bytes(4 * dim * rows)))

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, (kind, value) in metadata.items():
        header += gguf_string(key) + struct.pack("<I", kind) + value
    weights = bytearray()
    for name, dims, values in tensors:
        header += gguf_string(name)
        header += struct.pack("<I" + "Q" * len(dims) + "IQ", len(dims), *dims, 0, len(weights))
        weights += values  # F32 tensors above all end on a 32-byte boundary.
    path.write_bytes(header + bytes(-len(header) % 32) + weights)


def post(base, body):
    request = urllib.request.Request(
        base + "/v1/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=5)


def completion(base, body):
    with post(base, body) as response:
        full = json.load(response)
    choice = full["choices"][0]
    return choice["text"], choice["finish_reason"], full["usage"]["completion_tokens"]


def stream(base, body):
    pieces, finish = [], None
    with post(base, {**body, "stream": True}) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                return pieces, finish
            choice = json.loads(payload)["choices"][0]
            if choice["text"]:
                pieces.append(choice["text"])
            finish = choice["finish_reason"] or finish
    raise AssertionError("SSE stream ended without [DONE]")


def check_stop(base):
    request = {"prompt": "a", "temperature": 0, "max_tokens": 2}
    control = completion(base, request)
    if control != ("aa", "length", 2):
        raise AssertionError(f"expected two separate 'a' tokens, got {control!r}")

    request.update(max_tokens=8, stop="aa")
    actual = (completion(base, request), stream(base, request))
    expected = (("", "stop", 2), ([], "stop"))
    if actual != expected:
        raise AssertionError(f"cross-token stop expected {expected!r}, got {actual!r}")


def main(server):
    cubin = Path(__file__).resolve().parents[3] / "kuda/cubin/ops.cubin"
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "stop.gguf"
        write_fixture(fixture)
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        log_path = Path(tmp) / "server.log"
        with log_path.open("wb") as log, subprocess.Popen(
            [server, fixture, cubin, "--port", str(port)], stdout=log, stderr=subprocess.STDOUT,
        ) as process:
            try:
                deadline = time.monotonic() + 10
                while process.poll() is None and time.monotonic() < deadline:
                    try:
                        with urllib.request.urlopen(base + "/v1/models", timeout=1) as response:
                            models = json.load(response)
                    except urllib.error.URLError:
                        time.sleep(0.05)
                        continue
                    if models["data"][0]["id"] != MODEL:
                        raise AssertionError("unexpected model on the stop fixture port")
                    break
                else:
                    raise RuntimeError("stop fixture server did not become ready")
                check_stop(base)
            except Exception:
                print(log_path.read_text(errors="replace"), file=sys.stderr, end="")
                raise
            finally:
                process.terminate()
    print("OpenAI completions cross-token stop passed (JSON and SSE)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: test_openai_stop.py /path/to/built/llm_server")
    main(Path(sys.argv[1]).resolve())
