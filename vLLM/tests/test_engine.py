"""Engine tests: known-value logits vs the pure-Python reference, CPU vs
KUDA equivalence, generate determinism, chunked prefill / preemption
invariance, parallel sampling, stop strings, prefix caching."""

import unittest

import helpers

import torch

from vllm import LLM, SamplingParams
from vllm.engine.block_manager import BlockManager
from vllm.engine.scheduler import ScheduledEntry
from vllm.engine.sequence import Sequence
from vllm.model_executor.llama import LlamaModel
from vllm.model_executor.loader import load_model

IDS = [72, 101, 108, 108, 111]      # "Hello"


def prefill_entry(model, ids, num_blocks=8, block_size=16):
    """One full-prefill step wired by hand (no engine)."""
    model.init_kv(num_blocks, block_size)
    bm = BlockManager(num_blocks, block_size, copy_block=model.copy_block)
    seq = Sequence(1, "r", ids, SamplingParams())
    bm.allocate_prompt(seq, len(ids))
    slots = [(seq.block_table[i // block_size], i % block_size)
             for i in range(len(ids))]
    entry = ScheduledEntry(seq, list(ids), list(range(len(ids))), slots,
                           True)
    return bm, seq, entry


class TestKnownValues(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        helpers.ensure_fixtures()

    def _check(self, path, style, device="cpu"):
        cfg, weights = load_model(path)
        model = LlamaModel(cfg, weights, device)
        bm, seq, entry = prefill_entry(model, IDS)
        got = model.execute([entry]).select(0, 0).tolist()
        want = helpers.ref_logits(IDS, rope_style=style)
        self.assertEqual(len(got), cfg.n_vocab)
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, delta=1e-3)
        return model, bm, seq

    def test_gguf_pair_rope_logits(self):
        self._check(helpers.GGUF, "pair")

    def test_npz_neox_rope_logits(self):
        self._check(helpers.NPZ, "neox")

    def test_hf_neox_rope_logits(self):
        self._check(helpers.HF, "neox")

    def test_kuda_matches_cpu(self):
        cfg, weights = load_model(helpers.GGUF)
        rows = {}
        for device in ("cpu", "kuda"):
            model = LlamaModel(cfg, weights, device)
            bm, seq, entry = prefill_entry(model, IDS)
            rows[device] = model.execute([entry]).select(0, 0).tolist()
        for a, b in zip(rows["cpu"], rows["kuda"]):
            self.assertAlmostEqual(a, b, delta=1e-3)

    def test_decode_step_matches_reference(self):
        cfg, weights = load_model(helpers.GGUF)
        model = LlamaModel(cfg, weights, "cpu")
        bm, seq, entry = prefill_entry(model, IDS)
        model.execute([entry])
        seq.num_computed_tokens = len(IDS)
        nxt = 42
        seq.tokens.append(nxt)
        slots = bm.append_slots(seq, 1)
        de = ScheduledEntry(seq, [nxt], [len(IDS)], slots, False)
        got = model.execute([de]).select(0, 0).tolist()
        want = helpers.ref_logits(IDS + [nxt], rope_style="pair")
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, delta=1e-3)

    def test_chunked_prefill_matches_full(self):
        cfg, weights = load_model(helpers.GGUF)
        model = LlamaModel(cfg, weights, "cpu")
        bm, seq, entry = prefill_entry(model, IDS)
        full = model.execute([entry]).select(0, 0).tolist()
        # redo the same prompt in two chunks (3 + 2)
        model2 = LlamaModel(cfg, weights, "cpu")
        bm2, seq2, _ = prefill_entry(model2, IDS)
        e1 = ScheduledEntry(seq2, IDS[:3], [0, 1, 2],
                            [(seq2.block_table[0], i) for i in range(3)],
                            True)
        model2.execute([e1])
        seq2.num_computed_tokens = 3
        e2 = ScheduledEntry(seq2, IDS[3:], [3, 4],
                            [(seq2.block_table[0], i) for i in (3, 4)],
                            True)
        chunked = model2.execute([e2]).select(0, 0).tolist()
        for a, b in zip(full, chunked):
            self.assertAlmostEqual(a, b, delta=1e-3)


class TestGenerate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        helpers.ensure_fixtures()

    def test_greedy_deterministic(self):
        params = SamplingParams(temperature=0.0, max_tokens=8)
        outs = []
        for _ in range(2):
            llm = LLM(helpers.NPZ, num_blocks=16)
            outs.append(llm.generate(["Hello, my name is"], params))
        a, b = outs
        self.assertEqual(a[0].outputs[0].token_ids,
                         b[0].outputs[0].token_ids)
        self.assertEqual(len(a[0].outputs[0].token_ids), 8)
        self.assertEqual(a[0].outputs[0].finish_reason, "length")
        self.assertEqual(a[0].prompt, "Hello, my name is")
        self.assertTrue(a[0].finished)

    def test_batch_matches_single(self):
        llm = LLM(helpers.NPZ, num_blocks=32)
        params = SamplingParams(temperature=0.0, max_tokens=6)
        prompts = ["Hello, my name is", "The capital of France is"]
        batch = llm.generate(prompts, params)
        singles = [llm.generate([p], params)[0] for p in prompts]
        for b, s in zip(batch, singles):
            self.assertEqual(b.outputs[0].token_ids,
                             s.outputs[0].token_ids)

    def test_chunked_prefill_invariance(self):
        params = SamplingParams(temperature=0.0, max_tokens=6)
        big = LLM(helpers.NPZ, num_blocks=32, max_num_batched_tokens=512)
        small = LLM(helpers.NPZ, num_blocks=32, max_num_batched_tokens=3)
        a = big.generate(["Hello, my name is"], params)
        b = small.generate(["Hello, my name is"], params)
        self.assertEqual(a[0].outputs[0].token_ids,
                         b[0].outputs[0].token_ids)

    def test_preemption_invariance(self):
        # 6 blocks x 4 slots = 24 tokens of KV: each 12-byte prompt + 8
        # output tokens fits alone (20 <= 24) but not two at once (40 > 24),
        # forcing preempt-by-recompute; greedy results must be identical
        # to a roomy pool.
        params = SamplingParams(temperature=0.0, max_tokens=8)
        prompts = ["Hello, world", "Hi there!!!"]
        roomy = LLM(helpers.NPZ, num_blocks=64, block_size=16)
        tight = LLM(helpers.NPZ, num_blocks=6, block_size=4)
        a = roomy.generate(prompts, params)
        b = tight.generate(prompts, params)
        for x, y in zip(a, b):
            self.assertEqual(x.outputs[0].token_ids,
                             y.outputs[0].token_ids)

    def test_capacity_cap_finishes(self):
        # single sequence, pool smaller than prompt+max_tokens: generation
        # stops at capacity with finish_reason "length" (no deadlock)
        llm = LLM(helpers.NPZ, num_blocks=2, block_size=4)   # 8 slots
        params = SamplingParams(temperature=0.0, max_tokens=100)
        out = llm.generate(["Hi"], params)[0]
        self.assertEqual(out.outputs[0].finish_reason, "length")
        self.assertEqual(len(out.outputs[0].token_ids), 6)   # 8 - 2 prompt

    def test_prompt_over_capacity_rejected(self):
        llm = LLM(helpers.NPZ, num_blocks=1, block_size=4)
        with self.assertRaises(ValueError):
            llm.generate(["this prompt is way too long"],
                         SamplingParams(max_tokens=1))

    def test_parallel_sampling_n2(self):
        llm = LLM(helpers.NPZ, num_blocks=32, seed=7)
        params = SamplingParams(n=2, temperature=0.9, max_tokens=8, seed=7)
        out = llm.generate(["Hello, my name is"], params)[0]
        self.assertEqual(len(out.outputs), 2)
        self.assertEqual([c.index for c in out.outputs], [0, 1])
        for c in out.outputs:
            self.assertEqual(len(c.token_ids), 8)
        self.assertNotEqual(out.outputs[0].token_ids,
                            out.outputs[1].token_ids)

    def test_stop_string(self):
        llm = LLM(helpers.NPZ, num_blocks=32)
        params = SamplingParams(temperature=0.0, max_tokens=8)
        text = llm.generate(["Hello, my name is"], params)[0].outputs[0].text
        self.assertGreaterEqual(len(text), 2)
        stop = text[:1]
        out = llm.generate(["Hello, my name is"],
                           SamplingParams(temperature=0.0, max_tokens=8,
                                          stop=stop))[0]
        self.assertEqual(out.outputs[0].finish_reason, "stop")
        self.assertNotIn(stop, out.outputs[0].text)

    def test_prefix_caching_end_to_end(self):
        params = SamplingParams(temperature=0.0, max_tokens=6)
        llm = LLM(helpers.NPZ, num_blocks=32, enable_prefix_caching=True)
        a = llm.generate(["Hello, my name is"], params)
        self.assertTrue(llm.llm_engine.block_manager.cached)
        b = llm.generate(["Hello, my name is"], params)
        self.assertEqual(a[0].outputs[0].token_ids,
                         b[0].outputs[0].token_ids)

    def test_seed_reproducible_sampling(self):
        params = SamplingParams(temperature=0.9, max_tokens=8, seed=99)
        runs = []
        for _ in range(2):
            llm = LLM(helpers.NPZ, num_blocks=32)
            runs.append(llm.generate(["Hello, my name is"],
                                     params)[0].outputs[0].token_ids)
        self.assertEqual(runs[0], runs[1])


if __name__ == "__main__":
    unittest.main()