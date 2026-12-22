"""RequestOutput / CompletionOutput — vLLM-compatible result objects."""


class CompletionOutput:
    """One sampled completion (index i of SamplingParams.n)."""

    def __init__(self, index, text, token_ids, finish_reason=None):
        self.index = index
        self.text = text
        self.token_ids = list(token_ids)
        self.finish_reason = finish_reason   # None | "stop" | "length"

    @property
    def finished(self):
        return self.finish_reason is not None

    def __repr__(self):
        return ("CompletionOutput(index=%d, text=%r, finish_reason=%r)"
                % (self.index, self.text, self.finish_reason))


class RequestOutput:
    """Aggregate output of one request; finished when all n complete."""

    def __init__(self, request_id, prompt, prompt_token_ids, outputs):
        self.request_id = request_id
        self.prompt = prompt
        self.prompt_token_ids = list(prompt_token_ids)
        self.outputs = list(outputs)

    @property
    def finished(self):
        return all(o.finished for o in self.outputs)

    def __repr__(self):
        return ("RequestOutput(request_id=%r, n=%d, finished=%s)"
                % (self.request_id, len(self.outputs), self.finished))