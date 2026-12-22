"""SamplingParams — the vLLM-compatible sampling surface.

Supported: n, temperature, top_p, top_k, max_tokens, stop, seed,
presence_penalty, frequency_penalty, repetition_penalty, ignore_eos.
Everything else upstream offers (beam search, logprobs, logits processors,
guided decoding, ...) is rejected honestly at construction time.
"""


class SamplingParams:

    def __init__(self, n=1, temperature=1.0, top_p=1.0, top_k=0,
                 max_tokens=16, stop=None, seed=None,
                 presence_penalty=0.0, frequency_penalty=0.0,
                 repetition_penalty=1.0, ignore_eos=False, **kwargs):
        if kwargs:
            raise TypeError("unsupported SamplingParams fields: %s"
                            % ", ".join(sorted(kwargs)))
        if n < 1:
            raise ValueError("n must be >= 1")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not (0.0 < top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if top_k < 0:
            raise ValueError("top_k must be >= 0 (0 disables)")
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        self.n = n
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        if stop is None:
            self.stop = []
        elif isinstance(stop, str):
            self.stop = [stop]
        else:
            self.stop = list(stop)
        self.seed = seed
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        self.repetition_penalty = repetition_penalty
        self.ignore_eos = ignore_eos

    def __repr__(self):
        return ("SamplingParams(n=%d, temperature=%g, top_p=%g, top_k=%d, "
                "max_tokens=%d, seed=%r)" % (self.n, self.temperature,
                                             self.top_p, self.top_k,
                                             self.max_tokens, self.seed))