"""Continuous-batching scheduler (iteration-level, vLLM-style).

Every schedule() call builds ONE step: continue chunked prefills of
running sequences, admit waiting sequences FCFS (chunked to the token
budget), then one decode token per fully-prefilled running sequence.
Admission never preempts: a waiting head that does not fit stays queued
until running sequences finish or are preempted in the decode phase
(block exhaustion there frees the newest failing sequence for
recompute).  This keeps every schedule() call terminating and makes
progress guaranteed: a preempted sequence's prefill target always fits
an empty pool (the engine caps sequences at the cache capacity).
Finished sequences leave immediately, so waiting requests join at the
very next token iteration — not the next batch.
"""

from collections import deque

from .sequence import WAITING, RUNNING, FINISHED


class ScheduledEntry:
    __slots__ = ("seq", "token_ids", "positions", "slots", "is_prefill")

    def __init__(self, seq, token_ids, positions, slots, is_prefill):
        self.seq = seq
        self.token_ids = token_ids    # tokens to feed this step
        self.positions = positions    # rope positions, parallel list
        self.slots = slots            # [(block_id, offset)] KV write targets
        self.is_prefill = is_prefill


class Scheduler:

    def __init__(self, block_manager, sched_cfg):
        self.bm = block_manager
        self.cfg = sched_cfg
        self.waiting = deque()
        self.running = []

    def add_sequence(self, seq):
        self.waiting.append(seq)

    def has_unfinished(self):
        return bool(self.waiting or self.running)

    def _preempt(self, victim):
        """Recompute preemption: free blocks, re-prefill prompt+output."""
        self.running.remove(victim)
        self.bm.free(victim)
        victim.prefill_len = len(victim.tokens)
        victim.num_computed_tokens = 0
        victim.status = WAITING
        self.waiting.appendleft(victim)

    def _prefill_entry(self, seq, chunk):
        start = seq.num_computed_tokens
        bs = self.bm.block_size
        tokens = seq.tokens[start:start + chunk]
        slots = [(seq.block_table[(start + i) // bs], (start + i) % bs)
                 for i in range(chunk)]
        return ScheduledEntry(seq, tokens, list(range(start, start + chunk)),
                              slots, True)

    def schedule(self):
        budget = self.cfg.max_num_batched_tokens
        entries = []

        # 1. continue chunked prefills already in flight
        for seq in self.running:
            if budget <= 0:
                break
            if seq.num_computed_tokens < seq.prompt_len:
                chunk = min(seq.prompt_len - seq.num_computed_tokens, budget)
                entries.append(self._prefill_entry(seq, chunk))
                budget -= chunk

        # 2. admit waiting sequences FCFS
        while self.waiting and budget > 0:
            seq = self.waiting[0]
            if len(self.running) + 1 > self.cfg.max_num_seqs:
                break
            if seq.num_computed_tokens == 0 and not seq.block_table:
                # admission: reserve the whole prefill target up front;
                # if it does not fit, leave it queued (never preempt here:
                # preempting to admit would thrash when two sequences each
                # need more than half the pool)
                if not self.bm.can_allocate_prompt(seq, seq.prompt_len):
                    break
                hit = self.bm.allocate_prompt(seq, seq.prompt_len)
                # the last prompt token must always be computed: its
                # logits produce the first sample
                seq.num_computed_tokens = min(hit, seq.prompt_len - 1)
            remaining = seq.prompt_len - seq.num_computed_tokens
            self.waiting.popleft()
            seq.status = RUNNING
            self.running.append(seq)
            if remaining == 0:
                continue        # fully cached: decode picks it up below
            chunk = min(remaining, budget)
            entries.append(self._prefill_entry(seq, chunk))
            budget -= chunk

        # 3. decodes: one token per fully-prefilled running sequence
        for seq in list(self.running):
            if seq.num_computed_tokens < seq.prompt_len:
                continue        # prefill still chunking
            if not self.bm.can_append(seq):
                self._preempt(seq)
                continue
            slots = self.bm.append_slots(seq)
            pos = seq.num_computed_tokens
            entries.append(ScheduledEntry(seq, [seq.tokens[pos]], [pos],
                                          slots, False))
        return entries

    def finish(self, seq, reason):
        seq.status = FINISHED
        seq.finish_reason = reason
        if seq in self.running:
            self.running.remove(seq)
        if seq in self.waiting:
            self.waiting.remove(seq)
        self.bm.free(seq)