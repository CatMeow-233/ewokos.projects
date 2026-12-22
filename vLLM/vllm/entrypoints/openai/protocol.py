"""OpenAI-compatible wire protocol helpers (stdlib only).

Pure parse/serialize: no engine or torch imports, so the HTTP threads can
build/validate requests and format responses without touching the
(single-threaded) engine.  Field names follow the OpenAI REST surface;
anything unsupported is rejected honestly rather than silently ignored.
"""

from ...sampling_params import SamplingParams


class ApiError(Exception):
    """An OpenAI-style error carrying an HTTP status code."""

    def __init__(self, message, status=400, type_="invalid_request_error"):
        super().__init__(message)
        self.status = status
        self.type = type_

    def body(self):
        return {"error": {"message": str(self), "type": self.type,
                          "param": None, "code": None}}


def _num(body, key, default, lo=None, hi=None):
    v = body.get(key, default)
    if v is None:
        return default
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        raise ApiError("%s must be a number" % key)
    if lo is not None and v < lo:
        raise ApiError("%s must be >= %s" % (key, lo))
    if hi is not None and v > hi:
        raise ApiError("%s must be <= %s" % (key, hi))
    return v


def _int(body, key, default, lo=None):
    v = body.get(key, default)
    if v is None:
        return default
    if not isinstance(v, int) or isinstance(v, bool):
        raise ApiError("%s must be an integer" % key)
    if lo is not None and v < lo:
        raise ApiError("%s must be >= %s" % (key, lo))
    return v


def sampling_params(body):
    """Map OpenAI request fields onto the subset's SamplingParams."""
    stop = body.get("stop")
    if stop is None:
        stop = []
    elif isinstance(stop, str):
        stop = [stop]
    elif not isinstance(stop, list) or \
            not all(isinstance(s, str) for s in stop):
        raise ApiError("stop must be a string or list of strings")
    try:
        return SamplingParams(
            n=_int(body, "n", 1, lo=1),
            temperature=_num(body, "temperature", 1.0, lo=0.0),
            top_p=_num(body, "top_p", 1.0, lo=0.0, hi=1.0),
            max_tokens=_int(body, "max_tokens", 16, lo=1),
            stop=stop,
            seed=body.get("seed"),
            presence_penalty=_num(body, "presence_penalty", 0.0),
            frequency_penalty=_num(body, "frequency_penalty", 0.0),
            ignore_eos=bool(body.get("ignore_eos", False)),
        )
    except (TypeError, ValueError) as e:
        raise ApiError(str(e))


def completion_prompt(body):
    """/v1/completions prompt: str or list[str] (batch -> first only)."""
    p = body.get("prompt")
    if p is None:
        raise ApiError("prompt is required")
    if isinstance(p, list):
        if not p or not all(isinstance(x, str) for x in p):
            raise ApiError("prompt list must contain strings")
        return p[0]
    if not isinstance(p, str):
        raise ApiError("prompt must be a string or list of strings")
    return p


def chat_messages(body):
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ApiError("messages must be a non-empty list")
    out = []
    for m in msgs:
        if not isinstance(m, dict) or "role" not in m or "content" not in m:
            raise ApiError("each message needs role and content")
        if not isinstance(m["content"], str):
            raise ApiError("message content must be a string")
        out.append({"role": m["role"], "content": m["content"]})
    return out


def usage(prompt_ids, choices):
    pt = len(prompt_ids)
    ct = sum(len(c["token_ids"]) for c in choices)
    return {"prompt_tokens": pt, "completion_tokens": ct,
            "total_tokens": pt + ct}


def model_list(model_id, created):
    return {"object": "list",
            "data": [{"id": model_id, "object": "model",
                      "created": created, "owned_by": "ewokos-vllm"}]}


def completion_response(req_id, model_id, created, prompt_ids, comps):
    choices = [{"index": c.index, "text": c.text, "logprobs": None,
                "finish_reason": c.finish_reason,
                "token_ids": c.token_ids} for c in comps]
    return {"id": req_id, "object": "text_completion", "created": created,
            "model": model_id, "choices": choices,
            "usage": usage(prompt_ids, choices)}


def chat_response(req_id, model_id, created, prompt_ids, comps):
    choices = [{"index": c.index,
                "message": {"role": "assistant", "content": c.text},
                "logprobs": None, "finish_reason": c.finish_reason,
                "token_ids": c.token_ids} for c in comps]
    return {"id": req_id, "object": "chat.completion", "created": created,
            "model": model_id, "choices": choices,
            "usage": usage(prompt_ids, choices)}


def chat_chunk(req_id, model_id, created, index, delta, finish_reason):
    return {"id": req_id, "object": "chat.completion.chunk",
            "created": created, "model": model_id,
            "choices": [{"index": index, "delta": delta,
                         "finish_reason": finish_reason}]}


def completion_chunk(req_id, model_id, created, index, text, finish_reason):
    return {"id": req_id, "object": "text_completion", "created": created,
            "model": model_id,
            "choices": [{"index": index, "text": text, "logprobs": None,
                         "finish_reason": finish_reason}]}