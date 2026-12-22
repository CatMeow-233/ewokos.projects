"""LLMEngine — add_request / step / generate over the paged-KV scheduler.

Single-threaded by contract (the torch subset and KUDA contexts are not
thread safe); the OpenAI entrypoint serializes engine calls with a lock.
"""

from ..outputs import RequestOutput, CompletionOutput
from ..sampling import sample
from .block_manager import BlockManager
from .scheduler import Scheduler
from .sequence import Sequence, RUNNING


class _Request:
    def __init__(self, request_id, prompt_text, prompt_ids, params):
        self.request_id = request_id
        self.prompt_text = prompt_text
        self.prompt_ids = list(prompt_ids)
        self.params = params
        self.seqs = []
        self.forked = False


class LLMEngine:

    def __init__(self, model, tokenizer, cache_cfg, sched_cfg):
        self.model = model
        self.tokenizer = tokenizer
        num_blocks = cache_cfg.resolve_num_blocks(model.cfg)
        model.init_kv(num_blocks, cache_cfg.block_size)
        self.cache_capacity = num_blocks * cache_cfg.block_size
        self.block_manager = BlockManager(
            num_blocks, cache_cfg.block_size,
            enable_prefix_caching=cache_cfg.enable_prefix_caching,
            copy_block=model.copy_block)
        self.scheduler = Scheduler(self.block_manager, sched_cfg)
        self.requests = {}
        self._next_seq_id = 0

    # -- request intake ------------------------------------------------------

    def add_request(self, request_id, prompt_ids, params, prompt_text=None):
        if request_id in self.requests:
            raise ValueError("duplicate request id %r" % request_id)
        if not prompt_ids:
            raise ValueError("empty prompt")
        if len(prompt_ids) > self.model.cfg.ctx_len:
            raise ValueError("prompt longer than model context")
        if len(prompt_ids) > self.cache_capacity:
            raise ValueError("prompt longer than the KV cache capacity "
                             "(%d tokens)" % self.cache_capacity)
        req = _Request(request_id, prompt_text, prompt_ids, params)
        seq = self._new_seq(request_id, prompt_ids, params, 0)
        req.seqs.append(seq)
        self.scheduler.add_sequence(seq)
        self.requests[request_id] = req
        return request_id

    def _new_seq(self, request_id, prompt_ids, params, index):
        self._next_seq_id += 1
        return Sequence(self._next_seq_id, request_id, prompt_ids, params,
                        index)

    def abort_request(self, request_id):
        req = self.requests.pop(request_id, None)
        if req is None:
            return
        for seq in req.seqs:
            if not seq.is_finished():
                self.scheduler.finish(seq, "abort")

    def has_unfinished_requests(self):
        return self.scheduler.has_unfinished()

    # -- one iteration -------------------------------------------------------

    def step(self):
        entries = self.scheduler.schedule()
        if not entries:
            if self.scheduler.has_unfinished():
                raise RuntimeError("scheduler stalled: requests pending "
                                   "but nothing schedulable")
            return []
        logits = self.model.execute(entries)
        touched = {}
        for i, e in enumerate(entries):
            seq = e.seq
            seq.num_computed_tokens += len(e.token_ids)
            self.block_manager.cache_full_blocks(seq)
            if seq.num_computed_tokens < seq.prompt_len:
                continue        # chunked prefill still in flight
            tok = sample(logits.select(0, i), seq)
            seq.tokens.append(tok)
            req = self.requests[seq.request_id]
            touched[seq.request_id] = req
            self._maybe_fork(req, seq)
            self._check_finish(req, seq)
        return [self._output(req) for req in touched.values()]

    def _maybe_fork(self, req, seq):
        """n>1: after the shared prefill, fork siblings sharing KV blocks."""
        p = req.params
        if req.forked or p.n <= 1 or seq.index != 0:
            return
        if seq.num_computed_tokens != seq.prompt_len:
            return
        req.forked = True
        for index in range(1, p.n):
            child = self._new_seq(req.request_id, seq.orig_prompt_ids,
                                  p, index)
            child.tokens = list(seq.tokens)
            self.block_manager.fork(seq, child)
            child.status = RUNNING
            self.scheduler.running.append(child)
            req.seqs.append(child)

    def _check_finish(self, req, seq):
        p = seq.params
        out_ids = seq.output_ids
        reason = None
        tok = out_ids[-1]
        if self.tokenizer.eos_id is not None and tok == self.tokenizer.eos_id \
                and not p.ignore_eos:
            reason = "stop"
        elif len(out_ids) >= p.max_tokens:
            reason = "length"
        elif len(seq.tokens) >= self.cache_capacity:
            # the whole pool is this sequence's: no further token can
            # ever be computed (documented deviation: capacity caps
            # max_tokens instead of swapping)
            reason = "length"
        elif p.stop:
            text = self.tokenizer.decode(out_ids)
            if any(s in text for s in p.stop if s):
                reason = "stop"
        if reason is not None:
            self.scheduler.finish(seq, reason)

    def _completion(self, seq):
        p = seq.params
        out_ids = seq.output_ids
        text = self.tokenizer.decode(out_ids)
        if seq.finish_reason == "stop" and p.stop:
            cut = len(text)
            for s in p.stop:
                idx = text.find(s) if s else -1
                if idx >= 0:
                    cut = min(cut, idx)
            text = text[:cut]
        if seq.finish_reason == "stop" and self.tokenizer.eos_id is not None \
                and out_ids and out_ids[-1] == self.tokenizer.eos_id:
            text = self.tokenizer.decode(out_ids[:-1])
        return CompletionOutput(seq.index, text, out_ids, seq.finish_reason)

    def _output(self, req):
        comps = [self._completion(s)
                 for s in sorted(req.seqs, key=lambda s: s.index)]
        return RequestOutput(req.request_id, req.prompt_text,
                             req.prompt_ids, comps)

    # -- offline convenience ---------------------------------------------------

    def generate(self, prompts, params, use_tqdm=False):
        """prompts: list of token-id lists; returns final RequestOutputs."""
        ids = []
        for i, prompt in enumerate(prompts):
            rid = "gen-%d-%d" % (self._next_seq_id, i)
            self.add_request(rid, prompt, params)
            ids.append(rid)
        finals = {}
        while self.has_unfinished_requests():
            for out in self.step():
                finals[out.request_id] = out
        results = []
        for rid in ids:
            out = finals.get(rid)
            if out is None:
                out = self._output(self.requests[rid])
            results.append(out)
            del self.requests[rid]
        return results