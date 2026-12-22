#!/bin/sh
# End-to-end OpenAI protocol tests against the host vLLM api_server (CPU
# sim).  Uses the tiny random-weight fixture, so assertions are structural
# (schema / streaming / usage / stop / errors / concurrency), not semantic.
# Usage: scripts/test_openai.sh [model]   (default tests/fixtures/gguf/tiny.gguf)
set -e
cd "$(dirname "$0")/.."
. scripts/build_host_modules.sh
"$PY" scripts/make_fixtures.py >/dev/null
MODEL=${1:-tests/fixtures/gguf/tiny.gguf}
PORT=8093
BASE=http://127.0.0.1:$PORT

"$PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --port $PORT \
    --served-model-name tiny >/tmp/vllm_openai_test.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
i=0
while ! "$PY" -c "import urllib.request,sys; urllib.request.urlopen('$BASE/v1/models',timeout=2)" >/dev/null 2>&1; do
    i=$((i+1)); [ $i -gt 60 ] && { echo "server did not come up"; cat /tmp/vllm_openai_test.log; exit 1; }
    sleep 0.5
done

"$PY" - "$BASE" <<'EOF'
import json, sys, threading, urllib.request, urllib.error

base = sys.argv[1]
npass = nfail = 0

def check(name, ok, extra=""):
    global npass, nfail
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name,
                           ("  " + extra) if extra else ""))
    npass += ok; nfail += (not ok)

def post(path, body, raw=False, timeout=120):
    data = body if raw else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def get(path):
    return urllib.request.urlopen(base + path, timeout=30)

def sse(resp):
    events, text, fin = [], "", None
    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            events.append("[DONE]"); break
        j = json.loads(payload); events.append(j)
        ch = j["choices"][0]
        d = ch.get("delta", {})
        text += d.get("content", ch.get("text", ""))
        if ch.get("finish_reason"):
            fin = ch["finish_reason"]
    return events, text, fin

# 1. models
r = json.load(get("/v1/models"))
check("GET /v1/models", r["object"] == "list" and len(r["data"]) == 1
      and r["data"][0]["id"] == "tiny", r["data"][0]["id"])

# 2. chat non-stream greedy + usage arithmetic
body = {"model": "tiny", "messages": [{"role": "user", "content": "Hi?"}],
        "temperature": 0, "max_tokens": 8}
r = json.load(post("/v1/chat/completions", body))
c = r["choices"][0]
check("chat non-stream", r["object"] == "chat.completion"
      and c["message"]["role"] == "assistant"
      and c["finish_reason"] == "length"
      and r["usage"]["total_tokens"] ==
          r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"],
      repr(c["message"]["content"]))
chat_text = c["message"]["content"]

# 3. greedy determinism
r2 = json.load(post("/v1/chat/completions", body))
check("greedy determinism",
      r2["choices"][0]["message"]["content"] == chat_text)

# 4. chat stream SSE
resp = post("/v1/chat/completions", dict(body, stream=True))
check("stream content-type",
      resp.headers["Content-Type"] == "text/event-stream")
events, text, fin = sse(resp)
check("chat stream chunks", len(events) >= 3 and events[-1] == "[DONE]"
      and events[0]["object"] == "chat.completion.chunk"
      and events[0]["choices"][0]["delta"].get("role") == "assistant"
      and text == chat_text and fin == "length",
      "%d events" % len(events))

# 5. completions non-stream
r = json.load(post("/v1/completions", {"model": "tiny",
    "prompt": "Hello, world", "temperature": 0, "max_tokens": 6}))
c = r["choices"][0]
check("completions non-stream", r["object"] == "text_completion"
      and c["finish_reason"] == "length" and len(c["text"]) > 0,
      repr(c["text"]))
cmp_text = c["text"]

# 6. completions stream
resp = post("/v1/completions", {"model": "tiny", "prompt": "Hello, world",
    "temperature": 0, "max_tokens": 6, "stream": True})
events, text, fin = sse(resp)
check("completions stream", events[-1] == "[DONE]" and text == cmp_text,
      repr(text))

# 7. stop string
r = json.load(post("/v1/completions", {"model": "tiny",
    "prompt": "Hello, world", "temperature": 0, "max_tokens": 8,
    "stop": [cmp_text[:1]]}))
c = r["choices"][0]
check("stop string", c["finish_reason"] == "stop"
      and cmp_text[:1] not in c["text"], repr(c["text"]))

# 8. concurrent requests (continuous batching across HTTP threads)
results = {}
def worker(k):
    rr = json.load(post("/v1/completions", {"model": "tiny",
        "prompt": "Hello, world", "temperature": 0, "max_tokens": 6}))
    results[k] = rr["choices"][0]["text"]
ts = [threading.Thread(target=worker, args=(k,)) for k in range(3)]
[t.start() for t in ts]; [t.join() for t in ts]
check("concurrent batching", len(results) == 3
      and all(v == cmp_text for v in results.values()), repr(results))

# 9. error paths
try:
    post("/v1/chat/completions", b"{not json", raw=True)
    check("400 invalid JSON", False)
except urllib.error.HTTPError as e:
    j = json.loads(e.read())
    check("400 invalid JSON", e.code == 400 and "error" in j)
try:
    get("/v1/nope")
    check("404 unknown route", False)
except urllib.error.HTTPError as e:
    check("404 unknown route", e.code == 404)
try:
    post("/v1/chat/completions", {"messages": []})
    check("400 empty messages", False)
except urllib.error.HTTPError as e:
    check("400 empty messages", e.code == 400)

# 10. early client disconnect must not kill the server
resp = post("/v1/chat/completions", dict(body, stream=True, max_tokens=64))
resp.read(120)
resp.close()
import time; time.sleep(1)
r = json.load(get("/v1/models"))
check("survives early disconnect", r["object"] == "list")

print("openai protocol: %d passed, %d failed" % (npass, nfail))
sys.exit(1 if nfail else 0)
EOF