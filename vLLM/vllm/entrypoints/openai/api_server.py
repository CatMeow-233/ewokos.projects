"""OpenAI-compatible HTTP entrypoint for the EwokOS vLLM subset.

    python3 -m vllm.entrypoints.openai.api_server --model PATH [--port 8080]

(EwokOS execs only ELF images -- no /bin/sh, no shebang -- so the module
form above is the entrypoint, exactly as upstream vLLM is launched.)

Routes: GET /v1/models, POST /v1/completions, POST /v1/chat/completions
(the latter two honour "stream": true as SSE).  stdlib
http.server.ThreadingHTTPServer: HTTP threads only parse/serialize; a
single global lock serializes every engine step because the torch subset
and KUDA contexts are single-threaded.  The lock is held per step (not
per request), so concurrent requests still share one continuous-batching
scheduler and interleave their decode tokens.
"""

import argparse
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ... import LLM
from . import protocol

_llm = None
_mu = threading.Lock()
_model_id = "vllm"
_created = 0


class _HTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer whose server_bind skips getsockname()/getfqdn().

    The EwokOS socket layer implements neither getsockname nor ephemeral
    bind(port 0), yet the stdlib TCPServer.server_bind calls getsockname and
    HTTPServer.server_bind calls getfqdn.  The entrypoint always binds a
    concrete host:port, so keep the configured address instead of querying
    it back.  On a full libc this is equivalent to the stdlib behavior.
    """

    def server_bind(self):
        if self.allow_reuse_address:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(self.server_address)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


def _drive(rid, on_step=None):
    """Step the shared engine until rid finishes; return its RequestOutput.

    on_step(out) (SSE only) is invoked outside the lock with the cumulative
    output after each step; raising from it aborts the request (client
    disconnect).  Returns None if the request was aborted elsewhere.
    """
    eng = _llm.llm_engine
    while True:
        with _mu:
            if eng.has_unfinished_requests():
                eng.step()
            req = eng.requests.get(rid)
            if req is None:
                return None
            out = eng._output(req)
            done = out.finished
        if on_step is not None:
            on_step(out)
        if done:
            with _mu:
                eng.requests.pop(rid, None)
            return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # buffered writer: EwokOS send() can short-write, BufferedWriter loops
    wbufsize = -1
    server_version = "ewokos-vllm/0.1"

    def log_message(self, fmt, *args):
        pass

    # -- wire helpers -------------------------------------------------------
    def _json(self, obj, status=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _error(self, err):
        self._json(err.body(), err.status)

    def _read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise protocol.ApiError("invalid JSON body")
        if not isinstance(body, dict):
            raise protocol.ApiError("body must be a JSON object")
        return body

    def _sse_open(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, obj):
        self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
        self.wfile.flush()

    def _sse_done(self):
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    # -- routes -------------------------------------------------------------
    def do_GET(self):
        if self.path == "/v1/models":
            self._json(protocol.model_list(_model_id, _created))
        else:
            self._error(protocol.ApiError("unknown route %s" % self.path,
                                          404, "invalid_request_error"))

    def do_POST(self):
        if self.path == "/v1/completions":
            self._completion(chat=False)
        elif self.path == "/v1/chat/completions":
            self._completion(chat=True)
        else:
            self._error(protocol.ApiError("unknown route %s" % self.path,
                                          404, "invalid_request_error"))

    def _completion(self, chat):
        try:
            body = self._read_body()
            params = protocol.sampling_params(body)
            if chat:
                msgs = protocol.chat_messages(body)
                prompt = _llm.tokenizer.chat(msgs, add_generation_prompt=True)
            else:
                prompt = protocol.completion_prompt(body)
            ids = _llm.tokenizer.encode(
                prompt, add_bos=_llm.tokenizer.bos_id is not None)
            stream = bool(body.get("stream", False))
            rid = ("chatcmpl-%d" if chat else "cmpl-%d") % int(time.time() * 1000)
            with _mu:
                _llm.llm_engine.add_request(rid, ids, params,
                                            prompt_text=prompt)
        except protocol.ApiError as e:
            self._error(e)
            return
        except ValueError as e:
            self._error(protocol.ApiError(str(e)))
            return

        if stream:
            self._stream(chat, rid, ids)
        else:
            out = _drive(rid)
            if out is None:
                self._error(protocol.ApiError("request aborted", 500))
                return
            if chat:
                resp = protocol.chat_response(rid, _model_id, _created,
                                              ids, out.outputs)
            else:
                resp = protocol.completion_response(rid, _model_id, _created,
                                                    ids, out.outputs)
            self._json(resp)

    def _stream(self, chat, rid, ids):
        self._sse_open()
        sent = {}
        state = {"fin": None}
        if chat:
            self._sse(protocol.chat_chunk(rid, _model_id, _created, 0,
                                          {"role": "assistant", "content": ""},
                                          None))

        def on_step(out):
            for c in out.outputs:
                prev = sent.get(c.index, 0)
                delta = c.text[prev:]
                sent[c.index] = len(c.text)
                if not delta and c.finish_reason is None:
                    continue
                if chat:
                    d = {"content": delta} if delta else {}
                    self._sse(protocol.chat_chunk(rid, _model_id, _created,
                                                  c.index, d,
                                                  c.finish_reason))
                else:
                    self._sse(protocol.completion_chunk(
                        rid, _model_id, _created, c.index, delta,
                        c.finish_reason))
                if c.finish_reason is not None:
                    state["fin"] = c.finish_reason

        try:
            _drive(rid, on_step)
        except (BrokenPipeError, ConnectionResetError, OSError):
            with _mu:
                _llm.llm_engine.abort_request(rid)
            return
        self._sse_done()


def main(argv=None):
    global _llm, _model_id, _created
    ap = argparse.ArgumentParser(prog="vllm.entrypoints.openai.api_server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--num-blocks", type=int, default=None)
    ap.add_argument("--enable-prefix-caching", action="store_true")
    args = ap.parse_args(argv)
    _llm = LLM(args.model, device=args.device,
               max_num_seqs=args.max_num_seqs, num_blocks=args.num_blocks,
               enable_prefix_caching=args.enable_prefix_caching)
    _model_id = args.served_model_name or args.model
    _created = int(time.time())
    srv = _HTTPServer((args.host, args.port), Handler)
    print("vllm openai server: model=%s device=%s listening on %s:%d"
          % (_model_id, args.device, args.host, args.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())