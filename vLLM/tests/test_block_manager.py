"""Block manager units: alloc/free, append, COW fork, prefix caching."""

import unittest

from vllm.engine.block_manager import BlockManager
from vllm.engine.sequence import Sequence
from vllm.sampling_params import SamplingParams


def seq(ids, sid=1):
    return Sequence(sid, "r%d" % sid, ids, SamplingParams())


class TestBlockPool(unittest.TestCase):

    def test_alloc_free(self):
        bm = BlockManager(4, 4)
        s = seq(list(range(10)))
        self.assertEqual(bm.allocate_prompt(s, 10), 0)
        self.assertEqual(len(s.block_table), 3)      # ceil(10/4)
        self.assertEqual(bm.num_free_blocks(), 1)
        bm.free(s)
        self.assertEqual(bm.num_free_blocks(), 4)
        self.assertEqual(s.block_table, [])

    def test_alloc_exhausted_is_atomic(self):
        bm = BlockManager(2, 4)
        s = seq(list(range(10)))
        self.assertEqual(bm.allocate_prompt(s, 10), -1)
        self.assertEqual(s.block_table, [])
        self.assertEqual(bm.num_free_blocks(), 2)

    def test_append_slots_crosses_blocks(self):
        bm = BlockManager(4, 4)
        s = seq(list(range(4)))
        bm.allocate_prompt(s, 4)
        s.num_computed_tokens = 4
        slots = bm.append_slots(s, 3)
        self.assertEqual(slots, [(s.block_table[1], 0),
                                 (s.block_table[1], 1),
                                 (s.block_table[1], 2)])
        self.assertEqual(len(s.block_table), 2)

    def test_append_partial_block(self):
        bm = BlockManager(4, 4)
        s = seq(list(range(2)))
        bm.allocate_prompt(s, 2)
        s.num_computed_tokens = 2
        slots = bm.append_slots(s, 1)
        self.assertEqual(slots, [(s.block_table[0], 2)])
        self.assertEqual(len(s.block_table), 1)


class TestForkCOW(unittest.TestCase):

    def test_fork_shares_and_cow_privatizes(self):
        copies = []
        bm = BlockManager(8, 4, copy_block=lambda a, b: copies.append((a, b)))
        parent = seq(list(range(6)))
        bm.allocate_prompt(parent, 6)
        parent.num_computed_tokens = 6
        child = seq(list(range(6)), sid=2)
        bm.fork(parent, child)
        self.assertEqual(child.block_table, parent.block_table)
        self.assertEqual(child.num_computed_tokens, 6)
        self.assertEqual(bm.blocks[parent.block_table[-1]].ref_count, 2)
        # both append into the shared partial last block -> one COW copy
        bm.append_slots(parent, 1)
        bm.append_slots(child, 1)
        self.assertEqual(len(copies), 1)
        self.assertNotEqual(parent.block_table[-1], child.block_table[-1])
        self.assertEqual(bm.blocks[parent.block_table[-1]].ref_count, 1)
        # full blocks stay shared
        self.assertEqual(parent.block_table[0], child.block_table[0])
        bm.free(parent)
        bm.free(child)
        self.assertEqual(bm.num_free_blocks(), 8)

    def test_can_append_accounts_cow(self):
        bm = BlockManager(3, 4, copy_block=lambda a, b: None)
        parent = seq(list(range(6)))
        bm.allocate_prompt(parent, 6)      # 2 blocks
        parent.num_computed_tokens = 6
        child = seq(list(range(6)), sid=2)
        bm.fork(parent, child)
        # 1 free block: enough for the COW privatization, not a new block
        self.assertTrue(bm.can_append(child))
        bm.append_slots(child, 1)
        self.assertEqual(bm.num_free_blocks(), 0)
        # the parent's last block is private now (refcount 1): its append
        # needs neither a new block nor a COW copy
        self.assertTrue(bm.can_append(parent))
        bm.append_slots(parent, 1)
        self.assertEqual(bm.num_free_blocks(), 0)
        self.assertEqual(len(parent.block_table), 2)


class TestPrefixCache(unittest.TestCase):

    def _computed_seq(self, bm, ids, sid=1):
        s = seq(ids, sid)
        bm.allocate_prompt(s, len(ids))
        s.num_computed_tokens = len(ids)
        bm.cache_full_blocks(s)
        return s

    def test_hit_after_compute(self):
        bm = BlockManager(8, 4, enable_prefix_caching=True)
        ids = list(range(12))
        a = self._computed_seq(bm, ids)
        self.assertEqual(len(bm.cached), 3)
        b = seq(ids, sid=2)
        hit = bm.allocate_prompt(b, 12)
        self.assertEqual(hit, 12)
        self.assertEqual(b.block_table, a.block_table)
        self.assertEqual(bm.num_free_blocks(), 5)   # no new blocks
        bm.free(a)
        bm.free(b)

    def test_no_hit_before_compute(self):
        bm = BlockManager(8, 4, enable_prefix_caching=True)
        ids = list(range(12))
        a = seq(ids)
        bm.allocate_prompt(a, 12)
        # allocated but NOT computed yet: a second prompt must not hit
        b = seq(ids, sid=2)
        self.assertEqual(bm.allocate_prompt(b, 12), 0)
        self.assertNotEqual(b.block_table, a.block_table)

    def test_partial_prefix_hit(self):
        bm = BlockManager(8, 4, enable_prefix_caching=True)
        a = self._computed_seq(bm, list(range(8)))
        b = seq(list(range(8)) + [99, 98, 97, 96], sid=2)
        hit = bm.allocate_prompt(b, 12)
        self.assertEqual(hit, 8)
        self.assertEqual(b.block_table[:2], a.block_table)
        self.assertNotEqual(b.block_table[2], a.block_table[0])

    def test_eviction_when_pool_dry(self):
        bm = BlockManager(3, 4, enable_prefix_caching=True)
        a = self._computed_seq(bm, list(range(12)))   # all 3 blocks
        bm.free(a)                                    # cached, refcount 0
        self.assertEqual(len(bm.cached), 3)
        b = seq(list(range(100, 112)), sid=2)
        self.assertEqual(bm.allocate_prompt(b, 12), 0)
        self.assertEqual(len(bm.cached), 0)           # stale entries evicted
        self.assertEqual(bm.num_free_blocks(), 0)

    def test_disabled_cache_never_hits(self):
        bm = BlockManager(8, 4, enable_prefix_caching=False)
        self._computed_seq(bm, list(range(12)))
        b = seq(list(range(12)), sid=2)
        self.assertEqual(bm.allocate_prompt(b, 12), 0)
        self.assertEqual(len(bm.cached), 0)


if __name__ == "__main__":
    unittest.main()