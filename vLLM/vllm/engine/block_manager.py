"""Paged KV block manager — the PagedAttention memory half.

Blocks are fixed-size token slots referenced through per-sequence block
tables (OS-style paging).  The manager owns only the bookkeeping; the K/V
payloads live in the model runner's per-layer pools, and physical block
copies (copy-on-write) go through the copy_block callback it installs.

Prefix caching: full blocks are content-addressed by
hash((parent_hash, token_tuple)); a new prompt reuses cached blocks by
hash instead of allocating.  Freed cached blocks stay reusable until the
free list runs dry, then they are evicted (refcount-0 only).
"""


class Block:
    __slots__ = ("block_id", "ref_count", "content_hash")

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.content_hash = None


class BlockManager:

    def __init__(self, num_blocks, block_size, enable_prefix_caching=False,
                 copy_block=None):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.copy_block = copy_block    # fn(src_id, dst_id), set by runner
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_ids = list(range(num_blocks))
        self.cached = {}                # content_hash -> block_id
        self.num_used = 0

    # -- low-level pool ----------------------------------------------------

    def _alloc_one(self):
        if not self.free_ids:
            return None
        bid = self.free_ids.pop()
        b = self.blocks[bid]
        # evict any stale prefix-cache entry pointing at this block
        if b.content_hash is not None and \
                self.cached.get(b.content_hash) == bid:
            del self.cached[b.content_hash]
        b.content_hash = None
        b.ref_count = 1
        self.num_used += 1
        return bid

    def _decref(self, bid):
        b = self.blocks[bid]
        b.ref_count -= 1
        if b.ref_count == 0:
            self.free_ids.append(bid)
            self.num_used -= 1

    def num_free_blocks(self):
        return len(self.free_ids)

    # -- hashing -----------------------------------------------------------

    def _block_hash(self, parent_hash, tokens):
        return hash((parent_hash, tuple(tokens)))

    def cache_full_blocks(self, seq):
        """Register every block fully covered by computed tokens.

        Called by the engine AFTER the K/V payloads are written, so a
        prefix-cache hit always points at computed cache contents.
        """
        if not self.enable_prefix_caching:
            return
        bs = self.block_size
        parent = None
        for i in range(seq.num_computed_tokens // bs):
            bid = seq.block_table[i]
            b = self.blocks[bid]
            tokens = seq.all_token_ids[i * bs:(i + 1) * bs]
            h = self._block_hash(parent, tokens)
            if b.content_hash is None:
                b.content_hash = h
                self.cached[h] = bid
            parent = h

    # -- prompt allocation (with prefix-cache hits) -------------------------

    def can_allocate_prompt(self, seq, num_tokens):
        """Worst-case free-block check ignoring prefix hits."""
        need = (num_tokens + self.block_size - 1) // self.block_size
        return len(self.free_ids) >= need

    def allocate_prompt(self, seq, num_tokens):
        """Reserve slots for the first num_tokens prompt tokens of seq.

        Returns the number of leading tokens covered by prefix-cache hits
        (their K/V is already computed; the caller may skip their prefill),
        or -1 when blocks run out (nothing is allocated then).
        """
        bs = self.block_size
        need = (num_tokens + bs - 1) // bs
        if len(self.free_ids) < need:
            return -1
        tokens = seq.tokens[:num_tokens]
        parent = None
        hit_tokens = 0
        hits_unbroken = True
        for i in range(need):
            chunk = tokens[i * bs:(i + 1) * bs]
            h = self._block_hash(parent, chunk) if len(chunk) == bs else None
            bid = None
            if self.enable_prefix_caching and h is not None:
                cand = self.cached.get(h)
                # live cached blocks only: registration happens after
                # compute, so ref_count > 0 implies valid K/V contents
                if cand is not None and self.blocks[cand].ref_count > 0:
                    bid = cand
                    self.blocks[bid].ref_count += 1
            if bid is None:
                bid = self._alloc_one()
                hits_unbroken = False
            elif hits_unbroken:
                hit_tokens += len(chunk)
            seq.block_table.append(bid)
            parent = h
        return hit_tokens

    # -- decode append ------------------------------------------------------

    def can_append(self, seq, num_tokens=1):
        last = len(seq.block_table) * self.block_size
        have = seq.num_computed_tokens
        extra = max(0, have + num_tokens - last)
        need = (extra + self.block_size - 1) // self.block_size
        cow = 0
        if seq.block_table and have % self.block_size != 0:
            if self.blocks[seq.block_table[-1]].ref_count > 1:
                cow = 1
        return len(self.free_ids) >= need + cow

    def append_slots(self, seq, num_tokens=1):
        """Reserve the next num_tokens slots; returns [(block_id, offset)].

        Copy-on-write: writing into a shared, partially filled last block
        first privatizes it through the copy_block callback.
        """
        bs = self.block_size
        slots = []
        for _ in range(num_tokens):
            pos = seq.num_computed_tokens + len(slots)
            if pos % bs == 0:
                bid = self._alloc_one()
                if bid is None:
                    raise RuntimeError("append_slots: block pool exhausted")
                seq.block_table.append(bid)
            else:
                bid = seq.block_table[-1]
                b = self.blocks[bid]
                if b.ref_count > 1:
                    if self.copy_block is None:
                        raise RuntimeError("COW requires a copy_block hook")
                    nb = self._alloc_one()
                    if nb is None:
                        raise RuntimeError("append_slots: COW exhausted")
                    self.copy_block(bid, nb)
                    self._decref(bid)
                    seq.block_table[-1] = nb
                    bid = nb
            slots.append((bid, pos % bs))
        return slots

    # -- sharing / teardown --------------------------------------------------

    def fork(self, parent, child):
        """child shares every parent block (refcount++); COW on append."""
        child.block_table = list(parent.block_table)
        child.num_computed_tokens = parent.num_computed_tokens
        for bid in child.block_table:
            self.blocks[bid].ref_count += 1

    def free(self, seq):
        for bid in seq.block_table:
            self._decref(bid)
        seq.block_table = []