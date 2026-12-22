"""Dense Llama-family model runner on the torch subset.

Architectures: llama / mistral / qwen2 / qwen3 (the dense variants the
projects/llm architecture table covers; gemma/phi3/hybrid stay llm-only).

Continuous batching lives here: all GEMMs (qkv/o projections, MLP,
lm_head) run over the concatenated token rows of every scheduled
sequence, while RoPE + paged attention run per sequence (positions and
block tables differ).  K/V payloads live in per-layer block pools
[num_blocks, block_size, n_head_kv, head_dim]; slot writes go through
select views + stride-aware copy_, block gathers through cat.
"""

import torch
from torch import functional as F

from .layers import (gather_rows, rope_tables, apply_rope, attend_decode,
                     attend_prefill)


class LlamaModel:

    def __init__(self, cfg, weights, device="cpu"):
        self.cfg = cfg
        self.device = device
        self.w = {k: v.to(device) for k, v in weights.items()}
        if cfg.tie_embeddings and "lm_head.weight" not in self.w:
            self.w["lm_head.weight"] = self.w["embed_tokens.weight"]
        self.cos, self.sin = rope_tables(cfg.ctx_len, cfg.head_dim,
                                         cfg.rope_theta, device)
        self.group = cfg.n_head // cfg.n_head_kv
        self.scale = cfg.head_dim ** -0.5
        # causal-mask arange row, sliced per attention call
        self.mask_base = torch.arange(float(cfg.ctx_len),
                                      device=device).reshape(1, cfg.ctx_len)
        self.kv_k = None
        self.kv_v = None
        self.block_size = 0

    # -- paged KV pools ------------------------------------------------------

    def init_kv(self, num_blocks, block_size):
        c = self.cfg
        shape = (num_blocks, block_size, c.n_head_kv, c.head_dim)
        self.kv_k = [torch.zeros(*shape, device=self.device)
                     for _ in range(c.n_layers)]
        self.kv_v = [torch.zeros(*shape, device=self.device)
                     for _ in range(c.n_layers)]
        self.block_size = block_size

    def copy_block(self, src, dst):
        """COW hook: copy every layer's K/V block payload."""
        for l in range(self.cfg.n_layers):
            self.kv_k[l].select(0, dst).copy_(self.kv_k[l].select(0, src))
            self.kv_v[l].select(0, dst).copy_(self.kv_v[l].select(0, src))

    # -- forward -------------------------------------------------------------

    def _linear(self, x, name, bias_name=None):
        b = self.w.get(bias_name) if bias_name else None
        return F.linear(x, self.w[name], b)

    def _rms(self, x, name):
        return F.rms_norm(x, x.shape[-1], self.w[name], self.cfg.rms_eps)

    def execute(self, entries):
        """One scheduler step.  Returns logits [len(entries), n_vocab]."""
        c = self.cfg
        E, H, KVH, D = c.n_embd, c.n_head, c.n_head_kv, c.head_dim
        all_ids = []
        ranges = []
        for e in entries:
            start = len(all_ids)
            all_ids.extend(e.token_ids)
            ranges.append((start, len(all_ids)))
        T = len(all_ids)

        h = gather_rows(self.w["embed_tokens.weight"], all_ids)   # [T, E]

        for l in range(c.n_layers):
            pre = "layers.%d." % l
            x = self._rms(h, pre + "input_layernorm.weight")
            q = self._linear(x, pre + "self_attn.q_proj.weight",
                             pre + "self_attn.q_proj.bias")
            k = self._linear(x, pre + "self_attn.k_proj.weight",
                             pre + "self_attn.k_proj.bias")
            v = self._linear(x, pre + "self_attn.v_proj.weight",
                             pre + "self_attn.v_proj.bias")
            q = q.reshape(T, H, D)
            k = k.reshape(T, KVH, D)
            v = v.reshape(T, KVH, D)
            if c.qk_norm:
                q = F.rms_norm(q.reshape(T * H, D), D,
                               self.w[pre + "self_attn.q_norm.weight"],
                               c.rms_eps).reshape(T, H, D)
                k = F.rms_norm(k.reshape(T * KVH, D), D,
                               self.w[pre + "self_attn.k_norm.weight"],
                               c.rms_eps).reshape(T, KVH, D)

            outs = []
            for e, (start, end) in zip(entries, ranges):
                t = end - start
                qe = apply_rope(q[start:end], e.positions, self.cos,
                                self.sin, c.rope_style)
                ke = apply_rope(k[start:end], e.positions, self.cos,
                                self.sin, c.rope_style)
                ve = v[start:end]
                # write this chunk's K/V into the paged slots
                for i, (bid, off) in enumerate(e.slots):
                    self.kv_k[l].select(0, bid).select(0, off) \
                        .copy_(ke.select(0, i))
                    self.kv_v[l].select(0, bid).select(0, off) \
                        .copy_(ve.select(0, i))
                seq_len = e.seq.num_computed_tokens + t
                n_blocks = (seq_len + self.block_size - 1) // self.block_size
                kc = torch.cat([self.kv_k[l].select(0, b)
                                for b in e.seq.block_table[:n_blocks]], 0)
                vc = torch.cat([self.kv_v[l].select(0, b)
                                for b in e.seq.block_table[:n_blocks]], 0)
                kc = kc[:seq_len]
                vc = vc[:seq_len]
                if t == 1 and not e.is_prefill:
                    outs.append(attend_decode(qe, kc, vc, KVH, self.group,
                                              self.scale))
                else:
                    outs.append(attend_prefill(qe, kc, vc, e.positions, KVH,
                                               self.group, self.scale,
                                               self.mask_base))
            attn = torch.cat(outs, 0) if len(outs) > 1 else outs[0]
            h = h + self._linear(attn, pre + "self_attn.o_proj.weight")

            x = self._rms(h, pre + "post_attention_layernorm.weight")
            gate = self._linear(x, pre + "mlp.gate_proj.weight")
            up = self._linear(x, pre + "mlp.up_proj.weight")
            h = h + self._linear(F.silu(gate) * up,
                                 pre + "mlp.down_proj.weight")

        h = self._rms(h, "norm.weight")
        # only each sequence's last token row feeds lm_head
        lasts = [h.select(0, end - 1).reshape(1, E)
                 for (_, end) in ranges]
        last = torch.cat(lasts, 0) if len(lasts) > 1 else lasts[0]
        return self._linear(last, "lm_head.weight")