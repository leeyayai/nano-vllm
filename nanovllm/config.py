import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    # Tiered KV Cache (L1 GPU HBM -> L2 CPU Pinned DRAM)
    enable_tiered_cache: bool = False
    cpu_kvcache_gb: float = 16.0
    num_cpu_kvcache_blocks: int = -1
    transfer_staging_blocks: int = 8
    async_prefetch: bool = True
    offload_policy: str = "write_through"  # "write_through" | "evict"
    # Reserved preemption mode ("recompute" active; "swap" interface reserved)
    preempt_mode: str = "recompute"  # "recompute" | "swap"

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.offload_policy in ("write_through", "evict")
        assert self.preempt_mode in ("recompute", "swap")
        assert self.cpu_kvcache_gb >= 0.0
        assert self.transfer_staging_blocks >= 1
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
