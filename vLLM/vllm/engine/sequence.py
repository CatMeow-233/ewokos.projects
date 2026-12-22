"""Sequence state shared by the block manager, scheduler and engine.

Token model: `tokens` is the full stream (original prompt + every sampled
token, never reset).  `prefill_len` is how far the stream must be
prefilled before decoding resumes; preemption-by-recompute moves it to
len(tokens) so prompt+output are re-prefilled without losing outputs.
num_computed_tokens counts tokens whose K/V already sit in the paged
cache; the next token to process always lands at slot == that count.
"""

import random

WAITING = "waiting"
RUNNING = "running"
FINISHED = "finished"


class Sequence:
    """One sampled continuation (a request with n>1 owns n sequences)."""

    def __init__(self, seq_id, request_id, prompt_ids, params, index=0):
        self.seq_id = seq_id
        self.request_id = request_id
        self.orig_prompt_ids = list(prompt_ids)
        self.tokens = list(prompt_ids)
        self.prefill_len = len(prompt_ids)
        self.params = params
        self.index = index            # completion index within the request
        self.status = WAITING
        self.num_computed_tokens = 0
        self.block_table = []         # physical block ids, logical order
        self.finish_reason = None
        seed = params.seed
        self.rng = random.Random(seed + index if seed is not None else None)

    @property
    def prompt_ids(self):
        return self.orig_prompt_ids

    @property
    def output_ids(self):
        return self.tokens[len(self.orig_prompt_ids):]

    @property
    def all_token_ids(self):
        return self.tokens

    @property
    def prompt_len(self):
        """Current prefill target (grows on recompute preemption)."""
        return self.prefill_len

    def is_finished(self):
        return self.status == FINISHED