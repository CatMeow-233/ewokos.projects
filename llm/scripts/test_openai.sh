#!/bin/sh
# End-to-end OpenAI protocol tests against the host llm_server (CPU sim).
# Usage: scripts/test_openai.sh [model.gguf]   (default Llama-3.2-1B)
#        scripts/test_openai.sh --stop-fixture /path/to/built/llm_server
set -e
if [ "${1:-}" = "--stop-fixture" ]; then
    exec python3 "$(dirname "$0")/../tests/host/test_openai_stop.py" \
        "${2:?pass the path to a freshly built host llm_server}"
fi
cd "$(dirname "$0")/.."
MODEL=${1:-/Users/tony/work/models/llama-3.2-1b-instruct/Llama-3.2-1B-Instruct-Q4_K_M.gguf}
KUDA=$(dirname "$(pwd)")/kuda
PORT=8092
BASE=http://127.0.0.1:$PORT

[ -x tests/llm_server_host.bin ] || scripts/build_host_server.sh
tests/llm_server_host.bin "$MODEL" "$KUDA/cubin" --port $PORT >/tmp/llm_server_test.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
i=0
while ! curl -s --max-time 2 $BASE/v1/models >/dev/null 2>&1; do
    i=$((i+1)); [ $i -gt 120 ] && { echo "server did not come up"; cat /tmp/llm_server_test.log; exit 1; }
    sleep 1
done

python3 - "$BASE" <<'EOF'
import json, sys, urllib.request, urllib.error

base = sys.argv[1]
npass = nfail = 0

def check(name, ok, extra=""):
    global npass, nfail
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {extra}" if extra else ""))
    npass += ok; nfail += (not ok)

def post(path, body, raw=False, timeout=300):
    data = body if raw else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def get(path):
    return urllib.request.urlopen(base + path, timeout=30)

# 1. models
r = json.load(get("/v1/models"))
check("GET /v1/models", r["object"] == "list" and len(r["data"]) == 1
      and r["data"][0]["object"] == "model", r["data"][0]["id"])
model = r["data"][0]["id"]

# 2. chat non-stream, greedy
r = json.load(post("/v1/chat/completions", {
    "model": model, "messages": [{"role": "user",
    "content": "What is 2+2? Answer briefly."}],
    "temperature": 0, "max_tokens": 32}))
c = r["choices"][0]
check("chat non-stream", r["object"] == "chat.completion"
      and c["message"]["role"] == "assistant"
      and c["message"]["content"] == "4."
      and c["finish_reason"] == "stop"
      and r["usage"]["total_tokens"] ==
          r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"],
      repr(c["message"]["content"]))

# 3. chat stream SSE
resp = post("/v1/chat/completions", {
    "model": model, "messages": [{"role": "user",
    "content": "What is 2+2? Answer briefly."}],
    "temperature": 0, "max_tokens": 32, "stream": True})
check("stream content-type",
      resp.headers["Content-Type"] == "text/event-stream")
events, text, fin = [], "", None
for line in resp:
    line = line.decode().strip()
    if not line.startswith("data: "):
        continue
    payload = line[6:]
    if payload == "[DONE]":
        events.append("[DONE]"); break
    j = json.loads(payload)
    events.append(j)
    d = j["choices"][0]["delta"]
    text += d.get("content", "")
    if j["choices"][0]["finish_reason"]:
        fin = j["choices"][0]["finish_reason"]
check("stream chunks", len(events) >= 3 and events[-1] == "[DONE]"
      and events[0]["object"] == "chat.completion.chunk"
      and events[0]["choices"][0]["delta"].get("role") == "assistant"
      and text == "4." and fin == "stop", f"{len(events)} events, {text!r}")

# 4. completions non-stream
r = json.load(post("/v1/completions", {
    "model": model, "prompt": "The capital of France is",
    "temperature": 0, "max_tokens": 8}))
c = r["choices"][0]
check("completions non-stream", r["object"] == "text_completion"
      and "Paris" in c["text"], repr(c["text"]))

# 5. completions stream
resp = post("/v1/completions", {
    "model": model, "prompt": "The capital of France is",
    "temperature": 0, "max_tokens": 8, "stream": True})
text, done = "", False
for line in resp:
    line = line.decode().strip()
    if line == "data: [DONE]":
        done = True; break
    if line.startswith("data: "):
        j = json.loads(line[6:])
        text += j["choices"][0]["text"]
check("completions stream", done and "Paris" in text, repr(text))

# 6. \uXXXX escapes (Python SDK ensure_ascii style) + UTF-8 response escaping
body = ('{"model":"m","messages":[{"role":"user","content":'
        '"\\u4f60\\u597d\\uff0c\\u8bf7\\u53ea\\u56de\\u590d\\u201cOK\\u201d\\u3002"}],'
        '"temperature":0,"max_tokens":24}').encode()
r = json.load(post("/v1/chat/completions", body, raw=True))
txt = r["choices"][0]["message"]["content"]
check("unicode \\u prompt", isinstance(txt, str) and len(txt) > 0, repr(txt))

# 7. stop string
r = json.load(post("/v1/chat/completions", {
    "model": model, "messages": [{"role": "user",
    "content": "Count from 1 to 10, comma separated."}],
    "temperature": 0, "max_tokens": 60, "stop": ["5"]}))
c = r["choices"][0]
check("stop string", "5" not in c["message"]["content"]
      and c["finish_reason"] == "stop", repr(c["message"]["content"]))

# 8. multi-turn context
r = json.load(post("/v1/chat/completions", {
    "model": model, "messages": [
        {"role": "user", "content": "My name is Alice."},
        {"role": "assistant", "content": "Nice to meet you, Alice!"},
        {"role": "user", "content": "What is my name?"}],
    "temperature": 0, "max_tokens": 24}))
txt = r["choices"][0]["message"]["content"]
check("multi-turn context", "Alice" in txt, repr(txt))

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
resp = post("/v1/chat/completions", {
    "model": model, "messages": [{"role": "user",
    "content": "Write a long story about a dragon."}],
    "temperature": 0, "max_tokens": 200, "stream": True})
resp.read(200)
resp.close()
import time; time.sleep(2)
r = json.load(get("/v1/models"))
check("survives early disconnect", r["object"] == "list")

print(f"openai protocol: {npass} passed, {nfail} failed")
sys.exit(1 if nfail else 0)
EOF