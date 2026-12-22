"""vLLM-compatible config objects for the EwokOS subset.

Deviations from upstream vllm.Config classes:
- CacheConfig paging manages HOST memory: torch-subset tensors keep a host
  master copy, so num_blocks budgets host RAM, not device VRAM.
- No parallelism / quantization knobs until the quantized convergence
  phase (quantization is auto-detected from GGUF tensor types).
"""


class ModelConfig:
    """Dense Llama-family model dimensions (llama/mistral/qwen2/qwen3)."""

    def __init__(self, arch, n_layers, n_embd, n_head, n_head_kv, head_dim,
                 n_ff, n_vocab, ctx_len=2048, rope_theta=10000.0,
                 rms_eps=1e-5, rope_style="neox", qkv_bias=False,
                 qk_norm=False, tie_embeddings=False, model_path=""):
        self.arch = arch
        self.n_layers = n_layers
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_head_kv = n_head_kv
        self.head_dim = head_dim
        self.n_ff = n_ff
        self.n_vocab = n_vocab
        self.ctx_len = ctx_len
        self.rope_theta = rope_theta
        self.rms_eps = rms_eps
        # "pair": interleaved (GGUF llama/mistral); "neox": half-split (HF)
        self.rope_style = rope_style
        self.qkv_bias = qkv_bias      # qwen2
        self.qk_norm = qk_norm        # qwen3 per-head QK RMSNorm
        self.tie_embeddings = tie_embeddings
        self.model_path = model_path
        if n_head % n_head_kv != 0:
            raise ValueError("n_head must be a multiple of n_head_kv")

    def __repr__(self):
        return ("ModelConfig(arch=%r, layers=%d, embd=%d, heads=%d/%d, "
                "ff=%d, vocab=%d)" % (self.arch, self.n_layers, self.n_embd,
                                      self.n_head, self.n_head_kv, self.n_ff,
                                      self.n_vocab))


class CacheConfig:
    """Paged KV cache budget.

    num_blocks: explicit block count (wins over the memory budget).
    mem_budget_mb: host-memory budget for the KV pools; block count is
        derived from the per-layer K+V block footprint.
    swap_space_mb is accepted for API compatibility and ignored (no swap).
    """

    def __init__(self, block_size=16, num_blocks=None, mem_budget_mb=256,
                 enable_prefix_caching=False, swap_space_mb=0):
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.mem_budget_mb = mem_budget_mb
        self.enable_prefix_caching = enable_prefix_caching

    def resolve_num_blocks(self, model_cfg):
        if self.num_blocks is not None:
            if self.num_blocks <= 0:
                raise ValueError("num_blocks must be positive")
            return self.num_blocks
        # fp32 K + V per layer per block
        per_block = (2 * model_cfg.n_layers * self.block_size *
                     model_cfg.n_head_kv * model_cfg.head_dim * 4)
        n = int(self.mem_budget_mb * 1024 * 1024) // per_block
        if n < 1:
            raise ValueError("KV memory budget too small for one block")
        return n


class SchedulerConfig:
    def __init__(self, max_num_seqs=8, max_num_batched_tokens=512):
        if max_num_seqs <= 0 or max_num_batched_tokens <= 0:
            raise ValueError("scheduler limits must be positive")
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens