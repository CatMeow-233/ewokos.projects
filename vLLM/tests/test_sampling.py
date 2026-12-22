"""Sampler units: greedy, determinism, top-k/top-p, penalties."""

import unittest

import torch

from vllm.engine.sequence import Sequence
from vllm.sampling import sample
from vllm.sampling_params import SamplingParams


def seq_with(logits_hist, params):
    s = Sequence(1, "r", [0], params)
    s.tokens = list(logits_hist)
    return s


class TestSampling(unittest.TestCase):

    def test_greedy_is_argmax(self):
        logits = torch.tensor([0.1, 0.9, -0.3, 0.5])
        s = seq_with([0], SamplingParams(temperature=0.0))
        self.assertEqual(sample(logits, s), 1)

    def test_top_k1_matches_greedy(self):
        logits = torch.tensor([0.1, 0.9, -0.3, 0.5])
        p = SamplingParams(temperature=1.0, top_k=1, seed=7)
        self.assertEqual(sample(logits, seq_with([0], p)), 1)

    def test_seed_determinism(self):
        logits = torch.tensor([0.2, 0.5, 0.4, 0.1])
        p = SamplingParams(temperature=1.0, seed=123)
        a = [sample(logits, seq_with([0], p)) for _ in range(20)]
        b = [sample(logits, seq_with([0], p)) for _ in range(20)]
        self.assertEqual(a, b)

    def test_parallel_indices_differ(self):
        logits = torch.tensor([0.2, 0.5, 0.4, 0.1])
        p = SamplingParams(temperature=1.0, seed=123)
        s0 = Sequence(1, "r", [0], p, index=0)
        s1 = Sequence(2, "r", [0], p, index=1)
        a = [sample(logits, s0) for _ in range(20)]
        b = [sample(logits, s1) for _ in range(20)]
        self.assertNotEqual(a, b)

    def test_top_p_keeps_nucleus(self):
        # token 0 dominates (p ~ 0.999); nucleus 0.5 must always pick it
        logits = torch.tensor([8.0, 0.0, 0.0, 0.0])
        p = SamplingParams(temperature=1.0, top_p=0.5, seed=3)
        for _ in range(10):
            self.assertEqual(sample(logits, seq_with([0], p)), 0)

    def test_penalties_suppress_repeats(self):
        # token 1 appears twice in history; a strong frequency penalty
        # must flip the argmax from 1 to 0
        logits = torch.tensor([0.5, 0.9])
        p = SamplingParams(temperature=0.0, frequency_penalty=1.0)
        s = seq_with([1, 1, 0], p)
        self.assertEqual(sample(logits, s), 0)

    def test_repetition_penalty_sign_aware(self):
        logits = torch.tensor([-0.5, 0.9])
        p = SamplingParams(temperature=0.0, repetition_penalty=2.0)
        s = seq_with([0, 1], p)
        # negative score -0.5 * 2 = -1.0; positive 0.9 / 2 = 0.45
        self.assertEqual(sample(logits, s), 1)


class TestSamplingParams(unittest.TestCase):

    def test_stop_normalization(self):
        self.assertEqual(SamplingParams(stop="ab").stop, ["ab"])
        self.assertEqual(SamplingParams(stop=["a", "b"]).stop, ["a", "b"])
        self.assertEqual(SamplingParams().stop, [])

    def test_rejects_unknown_fields(self):
        with self.assertRaises(TypeError):
            SamplingParams(beam_width=4)

    def test_rejects_bad_values(self):
        for kw in ({"n": 0}, {"temperature": -1.0}, {"top_p": 0.0},
                   {"top_k": -1}, {"max_tokens": 0},
                   {"repetition_penalty": 0.0}):
            with self.assertRaises(ValueError):
                SamplingParams(**kw)


if __name__ == "__main__":
    unittest.main()