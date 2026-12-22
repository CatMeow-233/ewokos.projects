"""Scheduler units: batch mix, chunked prefill, preemption, finish."""

import unittest

from vllm.config import SchedulerConfig
from vllm.engine.block_manager import BlockManager
from vllm.engine.scheduler import Scheduler
from vllm.engine.sequence import Sequence, WAITING, RUNNING, FINISHED
from vllm.sampling_params import SamplingParams


def seq(ids, sid=1):
    return Sequence(sid, "r%d" % sid, ids, SamplingParams())


def make(num_blocks=16, block_size=4, budget=512, max_seqs=8):
    bm = BlockManager(num_blocks, block_size)
    sch = Scheduler(bm, SchedulerConfig(max_num_seqs=max_seqs,
                                        max_num_batched_tokens=budget))
    return bm, sch


def run_prefill(sch, entries):
    """Fake model execution: mark the scheduled tokens computed."""
    for e in entries:
        e.seq.num_computed_tokens += len(e.token_ids)


class TestBatchMix(unittest.TestCase):

    def test_prefill_then_decode(self):
        bm, sch = make()
        a = seq(list(range(6)))
        sch.add_sequence(a)
        entries = sch.schedule()
        self.assertEqual(len(entries), 1)
        self.assertTrue(entries[0].is_prefill)
        self.assertEqual(entries[0].token_ids, list(range(6)))
        self.assertEqual(entries[0].positions, list(range(6)))
        run_prefill(sch, entries)
        a.tokens.append(42)                     # engine samples after prefill
        # next step: one decode token at position 6
        entries = sch.schedule()
        self.assertEqual(len(entries), 1)
        self.assertFalse(entries[0].is_prefill)
        self.assertEqual(entries[0].positions, [6])
        self.assertEqual(entries[0].token_ids, [42])
        self.assertEqual(len(entries[0].slots), 1)

    def test_mixed_prefill_and_decode(self):
        bm, sch = make()
        a = seq(list(range(4)))
        sch.add_sequence(a)
        run_prefill(sch, sch.schedule())
        a.tokens.append(42)
        b = seq(list(range(100, 104)), sid=2)
        sch.add_sequence(b)
        entries = sch.schedule()
        self.assertEqual(len(entries), 2)
        by_seq = {e.seq.seq_id: e for e in entries}
        self.assertTrue(by_seq[2].is_prefill)     # b prefills
        self.assertFalse(by_seq[1].is_prefill)    # a decodes
        self.assertEqual(by_seq[1].token_ids, [42])

    def test_max_num_seqs(self):
        bm, sch = make(max_seqs=1)
        sch.add_sequence(seq([1, 2]))
        sch.add_sequence(seq([3, 4], sid=2))
        entries = sch.schedule()
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(sch.waiting), 1)


class TestChunkedPrefill(unittest.TestCase):

    def test_chunks_continue_from_running(self):
        bm, sch = make(budget=4)
        a = seq(list(range(10)))
        sch.add_sequence(a)
        e1 = sch.schedule()
        self.assertEqual(len(e1[0].token_ids), 4)
        run_prefill(sch, e1)
        self.assertEqual(a.num_computed_tokens, 4)
        self.assertIn(a, sch.running)
        e2 = sch.schedule()
        self.assertEqual(len(e2[0].token_ids), 4)
        self.assertEqual(e2[0].positions, list(range(4, 8)))
        run_prefill(sch, e2)
        e3 = sch.schedule()
        self.assertEqual(len(e3[0].token_ids), 2)
        run_prefill(sch, e3)
        self.assertEqual(a.num_computed_tokens, 10)
        a.tokens.append(42)
        e4 = sch.schedule()
        self.assertFalse(e4[0].is_prefill)        # decode resumes

    def test_budget_shared_across_seqs(self):
        bm, sch = make(budget=5)
        sch.add_sequence(seq(list(range(4))))
        sch.add_sequence(seq(list(range(4)), sid=2))
        entries = sch.schedule()
        total = sum(len(e.token_ids) for e in entries)
        self.assertEqual(total, 5)                # 4 + 1, budget honored


class TestPreemption(unittest.TestCase):

    def test_decode_preempt_preserves_tokens(self):
        bm, sch = make(num_blocks=2, block_size=4)
        a = seq(list(range(4)))
        sch.add_sequence(a)
        run_prefill(sch, sch.schedule())          # 1 block
        # four decode steps fill the second block (computed 8, tokens 8)
        for _ in range(4):
            a.tokens.append(99)
            run_prefill(sch, sch.schedule())
        self.assertEqual(a.num_computed_tokens, 8)
        b = seq(list(range(100, 104)), sid=2)
        sch.add_sequence(b)
        # a needs a third block; pool is dry -> decode-phase preemption.
        # b stays queued (admission never preempts) and joins next step.
        entries = sch.schedule()
        self.assertEqual(entries, [])
        self.assertEqual(a.status, WAITING)
        self.assertEqual(a.prefill_len, len(a.tokens))
        self.assertEqual(a.num_computed_tokens, 0)
        self.assertEqual(a.tokens[:4], list(range(4)))
        self.assertEqual(a.tokens[4:], [99, 99, 99, 99])
        self.assertEqual(a.block_table, [])
        self.assertIn(a, sch.waiting)
        # the victim requeues at the HEAD: it re-prefills before b
        entries = sch.schedule()
        self.assertEqual(len(entries), 1)
        self.assertIs(entries[0].seq, a)
        self.assertEqual(entries[0].token_ids, a.tokens)
        self.assertIn(b, sch.waiting)

    def test_preempted_seq_readmitted(self):
        bm, sch = make(num_blocks=2, block_size=4)
        a = seq(list(range(4)))
        sch.add_sequence(a)
        run_prefill(sch, sch.schedule())
        for _ in range(4):
            a.tokens.append(99)
            run_prefill(sch, sch.schedule())
        b = seq(list(range(100, 104)), sid=2)
        sch.add_sequence(b)
        self.assertEqual(sch.schedule(), [])      # a preempted, b queued
        entries = sch.schedule()                  # a re-prefills prompt+output
        self.assertEqual(len(entries), 1)
        self.assertIs(entries[0].seq, a)
        self.assertTrue(entries[0].is_prefill)
        self.assertEqual(entries[0].token_ids, a.tokens)
        run_prefill(sch, entries)
        sch.finish(a, "length")
        entries = sch.schedule()                  # b finally admitted
        self.assertEqual(len(entries), 1)
        self.assertIs(entries[0].seq, b)
        self.assertTrue(entries[0].is_prefill)


class TestFinish(unittest.TestCase):

    def test_finish_running(self):
        bm, sch = make()
        a = seq(list(range(4)))
        sch.add_sequence(a)
        run_prefill(sch, sch.schedule())
        sch.finish(a, "length")
        self.assertEqual(a.status, FINISHED)
        self.assertEqual(a.finish_reason, "length")
        self.assertFalse(sch.has_unfinished())
        self.assertEqual(bm.num_free_blocks(), 16)

    def test_finish_waiting(self):
        bm, sch = make(max_seqs=1)
        a = seq([1, 2])
        b = seq([3, 4], sid=2)
        sch.add_sequence(a)
        sch.add_sequence(b)
        sch.schedule()
        sch.finish(b, "abort")
        self.assertEqual(b.status, FINISHED)
        self.assertNotIn(b, sch.waiting)
        self.assertEqual(len(sch.waiting), 0)


if __name__ == "__main__":
    unittest.main()