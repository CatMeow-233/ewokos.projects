"""engine_ab.py - helper of llm/experimental/tests/engine_ab.sh (run with python3 -B).

  python3 -B engine_ab.py fixture <out.gguf>
      Writes a small F32 llama model with a GPT-2 byte vocabulary (256 tokens,
      one per byte), so the CLI and the server can tokenize prompts.  The
      blocks are identities (zero projections); the embedding and the
      separate output head are fixed pseudo-random matrices, so sampled
      generation spreads over the letters a-z and the space (no ties in
      practice).  Token "~" is the end-of-sequence token: sampling reaches
      it now and then, which exercises the EOS stop.

  python3 -B engine_ab.py server <program> <model.gguf> <cubin> <out.json> [args...]
      Starts <program> <model> <cubin> --port <free port> [args...] (llm_server,
      or llm with -s as the first extra argument: then the call is
      llm <model> -s --cubin <cubin> --port N), sends a fixed sequence of
      /v1/completions requests (sampled with a fixed seed three times in a
      row, the default seed twice, top-k, greedy, a stop string, streaming)
      and writes every answer (text, finish_reason, completion_tokens) to
      <out.json>.  The sequence also checks inside one run that a repeated
      request gives the same answer (the engine reseeds per request).

Messages are Traditional Chinese; the last line is "engine_ab_py: ok" or an
error with exit status 1.
"""
import json
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

MODEL = "engine-ab-fixture"


def gguf_string(text):
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def byte_vocab():
    # GPT-2 byte-to-unicode table: every byte is one token.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {b: chr(b) for b in visible}
    n = 0
    for b in range(256):
        if b not in table:
            table[b] = chr(256 + n)
            n += 1
    return [table[b] for b in range(256)]


def write_fixture(path):
    vocab = byte_vocab()
    eos = vocab.index("~")
    metadata = {
        "general.architecture": (8, gguf_string("llama")),
        "general.name": (8, gguf_string(MODEL)),
        "tokenizer.ggml.model": (8, gguf_string("gpt2")),
        "tokenizer.ggml.tokens": (
            9, struct.pack("<IQ", 8, len(vocab)) + b"".join(map(gguf_string, vocab)),
        ),
        "tokenizer.ggml.merges": (9, struct.pack("<IQ", 8, 0)),
        "tokenizer.ggml.add_bos_token": (7, b"\x00"),
        "tokenizer.ggml.eos_token_id": (4, struct.pack("<I", eos)),
    }
    dim, head_dim = 256, 64
    for key, value in {
        "block_count": 1, "embedding_length": dim, "feed_forward_length": dim,
        "context_length": 128, "attention.head_count": 4, "attention.head_count_kv": 1,
    }.items():
        metadata["llama." + key] = (4, struct.pack("<I", value))

    # Fixed pseudo-random weights (64-bit LCG).  Every embedding row has 1.0
    # in column 0 plus small noise; the separate output head has +1 in
    # column 0 for the allowed tokens (a-z and space; 0.8 for the EOS token
    # "~", so it is rare) and -1 for every other byte, plus noise of
    # amplitude 1 in the other columns.  After the final norm the allowed
    # tokens sit about 31 logits above the rest and spread with a standard
    # deviation near 1.6 among themselves: the text stays printable ASCII and
    # sampling sees no ties.
    state = [0x243F6A8885A308D3]

    def unit():
        state[0] = (state[0] * 6364136223846793005 + 1442695040888963407) & (2**64 - 1)
        return ((state[0] >> 11) / float(1 << 53)) * 2.0 - 1.0

    allowed = set("abcdefghijklmnopqrstuvwxyz ")
    embedding = bytearray(4 * dim * len(vocab))
    head = bytearray(4 * dim * len(vocab))
    for t in range(len(vocab)):
        for k in range(dim):
            struct.pack_into("<f", embedding, 4 * (t * dim + k), 1.0 if k == 0 else 0.02 * unit())
        lead = 1.0 if vocab[t] in allowed else (0.8 if t == eos else -1.0)
        for k in range(dim):
            struct.pack_into("<f", head, 4 * (t * dim + k), lead if k == 0 else unit())
    norm = struct.pack("<f", 1.0) * dim
    tensors = [
        ("token_embd.weight", (dim, len(vocab)), embedding),
        ("output.weight", (dim, len(vocab)), head),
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
        weights += values  # every tensor ends on a 32-byte boundary
    with open(path, "wb") as f:
        f.write(header + bytes(-len(header) % 32) + weights)


def post(base, body):
    request = urllib.request.Request(
        base + "/v1/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=120)


def completion(base, body):
    with post(base, body) as response:
        full = json.load(response)
    choice = full["choices"][0]
    return [choice["text"], choice["finish_reason"], full["usage"]["completion_tokens"]]


def stream(base, body):
    pieces, finish = [], None
    with post(base, {**body, "stream": True}) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                return ["".join(pieces), finish]
            choice = json.loads(payload)["choices"][0]
            if choice["text"]:
                pieces.append(choice["text"])
            finish = choice["finish_reason"] or finish
    raise AssertionError("SSE 串流沒有 [DONE] 就結束了")


def run_requests(base):
    out = {}
    sampled = {"prompt": "the ", "temperature": 0.7, "top_p": 0.9, "seed": 1234,
               "max_tokens": 32}
    out["sampled"] = [completion(base, sampled) for _ in range(3)]
    if out["sampled"][0] != out["sampled"][1] or out["sampled"][1] != out["sampled"][2]:
        raise AssertionError(f"同一個請求（同一個 seed）連續三次結果不同：{out['sampled']!r}")
    default_seed = {"prompt": "ab", "temperature": 1.0, "max_tokens": 24}
    out["default_seed"] = [completion(base, default_seed) for _ in range(2)]
    if out["default_seed"][0] != out["default_seed"][1]:
        raise AssertionError("預設 seed 的請求連續兩次結果不同")
    out["top_k"] = completion(base, {"prompt": "xyz", "temperature": 1.3, "top_k": 12,
                                     "seed": 77, "max_tokens": 32})
    out["top_k_top_p"] = completion(base, {"prompt": "q", "temperature": 0.9, "top_k": 40,
                                           "top_p": 0.8, "seed": 5, "max_tokens": 32})
    out["greedy"] = completion(base, {"prompt": "hello", "temperature": 0, "max_tokens": 16})
    # a stop string taken from the middle of the sampled answer
    text = out["sampled"][0][0]
    stop = text[len(text) // 2:len(text) // 2 + 2] if len(text) >= 4 else "zz"
    out["stop_string"] = stop
    out["stop"] = completion(base, {**sampled, "stop": stop})
    if out["stop"][0] != text.split(stop)[0] or (len(text) >= 4 and out["stop"][1] != "stop"):
        raise AssertionError(f"stop 字串 {stop!r}：得到 {out['stop']!r}，原文 {text!r}")
    out["stream"] = stream(base, sampled)
    if out["stream"][0] != text:
        raise AssertionError(f"串流與非串流的結果不同：{out['stream']!r} 與 {text!r}")
    out["long"] = [completion(base, {"prompt": "z", "temperature": 2.0, "seed": s,
                                     "max_tokens": 64}) for s in (1, 2, 3)]
    return out


def server(program, model, cubin, out_json, extra):
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    if extra and extra[0] == "-s":
        argv = [program, model, "-s", "--cubin", cubin, "--port", str(port), *extra[1:]]
    else:
        argv = [program, model, cubin, "--port", str(port), *extra]
    log_path = out_json + ".server.log"
    with open(log_path, "wb") as log, subprocess.Popen(
        argv, stdout=log, stderr=subprocess.STDOUT,
    ) as process:
        try:
            deadline = time.monotonic() + 60
            while True:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"伺服器沒有啟動（記錄：{log_path}）")
                try:
                    with urllib.request.urlopen(base + "/v1/models", timeout=1) as response:
                        models = json.load(response)
                    if models["data"][0]["id"] != MODEL:
                        raise AssertionError("這個埠上的模型不是測試用的模型")
                    break
                except urllib.error.URLError:
                    time.sleep(0.05)
                except ConnectionError:
                    time.sleep(0.05)
            result = run_requests(base)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")


def main(argv):
    if len(argv) == 2 and argv[0] == "fixture":
        write_fixture(argv[1])
    elif len(argv) >= 5 and argv[0] == "server":
        server(argv[1], argv[2], argv[3], argv[4], argv[5:])
    else:
        print("用法：python3 -B engine_ab.py fixture <out.gguf>\n"
              "      python3 -B engine_ab.py server <程式> <模型> <核心檔> <輸出.json> [參數...]")
        return 2
    print("engine_ab_py: ok")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:  # reported to the shell script
        print(f"engine_ab_py: 錯誤：{exc}")
        sys.exit(1)
