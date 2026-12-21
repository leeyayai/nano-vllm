from dataclasses import dataclass, field
from time import perf_counter

try:
    import torch
except ImportError:  # pragma: no cover - allows offline control-plane tests
    torch = None


@dataclass(slots=True)
class TransferPlan:
    """Unified KV transfer plan shared by Prefix tiering and reserved Swap preemption.

    - sync_h2d_pairs: (cpu_block_id, gpu_block_id) required before the current step's forward pass.
    - async_h2d_tasks: list of (tag, [(cpu_block_id, gpu_block_id), ...]) prefetched asynchronously
      on transfer_stream to overlap with the current step's GPU compute.
    - wait_h2d_tags: previously launched async H2D tags that the current step's compute stream
      must wait on before executing forward.
    - d2h_pairs: (gpu_block_id, cpu_block_id) to offload asynchronously on transfer_stream.
    """

    sync_h2d_pairs: list[tuple[int, int]] = field(default_factory=list)
    async_h2d_tasks: list[tuple[int, list[tuple[int, int]]]] = field(default_factory=list)
    wait_h2d_tags: list[int] = field(default_factory=list)
    d2h_pairs: list[tuple[int, int]] = field(default_factory=list)

    def has_pre_forward_work(self) -> bool:
        return bool(self.sync_h2d_pairs or self.async_h2d_tasks or self.wait_h2d_tags)


@dataclass
class TieredCacheStats:
    l1_hit_blocks: int = 0
    l2_hit_blocks: int = 0
    miss_blocks: int = 0
    d2h_blocks: int = 0
    h2d_blocks: int = 0
    h2d_time_ms: float = 0.0
    d2h_time_ms: float = 0.0
    block_bytes: int = 0

    @property
    def total_lookup_blocks(self) -> int:
        return self.l1_hit_blocks + self.l2_hit_blocks + self.miss_blocks

    @property
    def l1_hit_rate(self) -> float:
        total = self.total_lookup_blocks
        return self.l1_hit_blocks / total if total > 0 else 0.0

    @property
    def l2_hit_rate(self) -> float:
        total = self.total_lookup_blocks
        return self.l2_hit_blocks / total if total > 0 else 0.0

    @property
    def total_hit_rate(self) -> float:
        total = self.total_lookup_blocks
        return (self.l1_hit_blocks + self.l2_hit_blocks) / total if total > 0 else 0.0

    @property
    def effective_h2d_gbps(self) -> float:
        if self.h2d_time_ms <= 0 or self.block_bytes <= 0:
            return 0.0
        total_gb = (self.h2d_blocks * self.block_bytes) / (1024 ** 3)
        return total_gb / (self.h2d_time_ms / 1000.0)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "l1_hit_blocks": self.l1_hit_blocks,
            "l2_hit_blocks": self.l2_hit_blocks,
            "miss_blocks": self.miss_blocks,
            "l1_hit_rate": round(self.l1_hit_rate, 4),
            "l2_hit_rate": round(self.l2_hit_rate, 4),
            "total_hit_rate": round(self.total_hit_rate, 4),
            "h2d_blocks": self.h2d_blocks,
            "d2h_blocks": self.d2h_blocks,
            "h2d_time_ms": round(self.h2d_time_ms, 2),
            "d2h_time_ms": round(self.d2h_time_ms, 2),
            "effective_h2d_gbps": round(self.effective_h2d_gbps, 2),
        }


class KVTransferEngine:
    """Data-plane engine for L1 (GPU HBM) <-> L2 (Pinned CPU DRAM) block transfers.

    Preserves ModelRunner.kv_cache in-place with layout:
        [2, num_layers, num_gpu_blocks, block_size, num_kv_heads, head_dim]
    so FlashAttention / PagedAttention kernels and Decode CUDA Graphs remain untouched.

    CPU L2 pool uses a block-first layout:
        [num_cpu_blocks, 2, num_layers, block_size, num_kv_heads, head_dim]
    so each block is a single contiguous pinned slab (28-36 MB for Qwen3 with block_size=256),
    saturating PCIe 4.0 x16 DMA bandwidth with minimal kernel launches and zero temporary VRAM
    allocation via a pre-allocated GPU staging buffer.
    """

    def __init__(
        self,
        kv_cache: "torch.Tensor",
        num_cpu_blocks: int,
        staging_blocks: int = 8,
    ):
        assert torch is not None, "PyTorch is required for KVTransferEngine"
        assert kv_cache.ndim == 6, f"Expected 6D kv_cache, got {kv_cache.shape}"
        self.kv_cache = kv_cache
        self.device = kv_cache.device
        self.is_cuda = kv_cache.is_cuda
        self.dtype = kv_cache.dtype

        num_kv, num_layers, num_gpu_blocks, block_size, num_kv_heads, head_dim = kv_cache.shape
        assert num_kv == 2
        self.num_gpu_blocks = num_gpu_blocks
        self.num_cpu_blocks = num_cpu_blocks
        self.staging_blocks = max(1, min(staging_blocks, num_gpu_blocks))
        self.block_shape = (2, num_layers, block_size, num_kv_heads, head_dim)
        self.block_bytes = (
            2 * num_layers * block_size * num_kv_heads * head_dim * kv_cache.element_size()
        )

        # Block-first pinned CPU pool
        self.cpu_pool = torch.empty(
            (num_cpu_blocks, *self.block_shape),
            dtype=self.dtype,
            device="cpu",
            pin_memory=self.is_cuda,
        )
        # Pre-allocated GPU staging buffer (zero runtime VRAM allocations)
        self.staging_buf = torch.empty(
            (self.staging_blocks, *self.block_shape),
            dtype=self.dtype,
            device=self.device,
        )

        self.transfer_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        # cpu_block_id -> Event indicating D2H into cpu_pool[cpu_block_id] finished
        self._inflight_d2h_cpu_events: dict[int, "torch.cuda.Event"] = {}
        # gpu_block_id -> Event indicating D2H reading kv_cache[:, :, gpu_block_id] finished
        self._inflight_d2h_gpu_events: dict[int, "torch.cuda.Event"] = {}
        # tag (e.g. seq_id) -> Event indicating async H2D finished
        self._inflight_h2d_events: dict[int, "torch.cuda.Event"] = {}

        # Timing accumulators
        self.total_h2d_blocks = 0
        self.total_d2h_blocks = 0
        self.total_h2d_time_ms = 0.0
        self.total_d2h_time_ms = 0.0
        self._h2d_timing_pairs: list[tuple] = []
        self._d2h_timing_pairs: list[tuple] = []

    def _wait_d2h_for_cpu_blocks(self, cpu_ids: list[int]):
        if not self.is_cuda:
            return
        for cid in cpu_ids:
            ev = self._inflight_d2h_cpu_events.get(cid)
            if ev is not None:
                self.transfer_stream.wait_event(ev)

    def ensure_gpu_blocks_safe_to_write(self, gpu_ids: list[int]):
        """Ensure compute stream waits if any target GPU block still has an in-flight D2H read."""
        if not self.is_cuda or not self._inflight_d2h_gpu_events:
            return
        compute_stream = torch.cuda.current_stream(self.device)
        for gid in gpu_ids:
            ev = self._inflight_d2h_gpu_events.get(gid)
            if ev is not None:
                if ev.query():
                    del self._inflight_d2h_gpu_events[gid]
                else:
                    compute_stream.wait_event(ev)

    def execute_h2d(
        self,
        h2d_pairs: list[tuple[int, int]],
        tag: int | None = None,
        wait_on_compute_stream: bool = True,
    ):
        """Copy (cpu_block_id, gpu_block_id) pairs from L2 CPU pool into L1 GPU kv_cache."""
        if not h2d_pairs:
            return

        t0 = perf_counter()
        if self.is_cuda:
            compute_stream = torch.cuda.current_stream(self.device)
            start_ev = torch.cuda.Event(enable_timing=True)
            done_event = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(self.transfer_stream):
                start_ev.record(self.transfer_stream)
                for start in range(0, len(h2d_pairs), self.staging_blocks):
                    chunk = h2d_pairs[start: start + self.staging_blocks]
                    cpu_ids = [c for c, _ in chunk]
                    self._wait_d2h_for_cpu_blocks(cpu_ids)
                    # Stage contiguous pinned CPU slabs into GPU staging buffer
                    for idx, (cid, _) in enumerate(chunk):
                        self.staging_buf[idx].copy_(self.cpu_pool[cid], non_blocking=True)
                    # Scatter in-place into kv_cache[:, :, gid] (HBM-to-HBM, zero temp alloc)
                    for idx, (_, gid) in enumerate(chunk):
                        self.kv_cache[:, :, gid].copy_(self.staging_buf[idx], non_blocking=True)

                done_event.record(self.transfer_stream)
                self._h2d_timing_pairs.append((start_ev, done_event))
                if tag is not None:
                    self._inflight_h2d_events[tag] = done_event
                if wait_on_compute_stream:
                    compute_stream.wait_event(done_event)
        else:
            for cid, gid in h2d_pairs:
                self.kv_cache[:, :, gid].copy_(self.cpu_pool[cid])
            self.total_h2d_time_ms += (perf_counter() - t0) * 1000.0

        self.total_h2d_blocks += len(h2d_pairs)

    def execute_d2h(self, d2h_pairs: list[tuple[int, int]]):
        """Copy (gpu_block_id, cpu_block_id) pairs asynchronously from L1 GPU kv_cache to L2 CPU pool."""
        if not d2h_pairs:
            return

        t0 = perf_counter()
        if self.is_cuda:
            compute_stream = torch.cuda.current_stream(self.device)
            # Ensure forward pass writes into kv_cache complete before transfer_stream reads them
            self.transfer_stream.wait_stream(compute_stream)
            with torch.cuda.stream(self.transfer_stream):
                for start in range(0, len(d2h_pairs), self.staging_blocks):
                    chunk = d2h_pairs[start: start + self.staging_blocks]
                    # Gather strided GPU blocks into contiguous staging slabs
                    for idx, (gid, _) in enumerate(chunk):
                        self.staging_buf[idx].copy_(self.kv_cache[:, :, gid], non_blocking=True)
                    # DMA contiguous slabs into pinned CPU pool
                    for idx, (_, cid) in enumerate(chunk):
                        self.cpu_pool[cid].copy_(self.staging_buf[idx], non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self.transfer_stream)
                    for gid, cid in chunk:
                        self._inflight_d2h_cpu_events[cid] = ev
                        self._inflight_d2h_gpu_events[gid] = ev
        else:
            for gid, cid in d2h_pairs:
                self.cpu_pool[cid].copy_(self.kv_cache[:, :, gid])

        self.total_d2h_blocks += len(d2h_pairs)
        self.total_d2h_time_ms += (perf_counter() - t0) * 1000.0

    def wait_h2d_tags(self, tags: list[int]):
        """Make compute stream wait on previously launched async H2D tags."""
        if not tags:
            return
        if self.is_cuda:
            compute_stream = torch.cuda.current_stream(self.device)
            for tag in tags:
                ev = self._inflight_h2d_events.pop(tag, None)
                if ev is not None:
                    compute_stream.wait_event(ev)
        else:
            for tag in tags:
                self._inflight_h2d_events.pop(tag, None)

    def poll_completed_events(self) -> tuple[list[int], list[int]]:
        """Non-blocking poll returning (completed_d2h_cpu_ids, completed_h2d_tags)."""
        completed_d2h: list[int] = []
        completed_h2d: list[int] = []
        if not self.is_cuda:
            completed_d2h = list(self._inflight_d2h_cpu_events.keys())
            self._inflight_d2h_cpu_events.clear()
            self._inflight_d2h_gpu_events.clear()
            completed_h2d = list(self._inflight_h2d_events.keys())
            self._inflight_h2d_events.clear()
            return completed_d2h, completed_h2d

        for cid, ev in list(self._inflight_d2h_cpu_events.items()):
            if ev.query():
                completed_d2h.append(cid)
                del self._inflight_d2h_cpu_events[cid]
        for gid, ev in list(self._inflight_d2h_gpu_events.items()):
            if ev.query():
                del self._inflight_d2h_gpu_events[gid]
        for tag, ev in list(self._inflight_h2d_events.items()):
            if ev.query():
                completed_h2d.append(tag)
                del self._inflight_h2d_events[tag]
        return completed_d2h, completed_h2d

    def flush_timing_stats(self):
        if not self.is_cuda:
            return
        if self.transfer_stream is not None:
            self.transfer_stream.synchronize()
        for s_ev, e_ev in self._h2d_timing_pairs:
            self.total_h2d_time_ms += s_ev.elapsed_time(e_ev)
        self._h2d_timing_pairs.clear()
        for s_ev, e_ev in self._d2h_timing_pairs:
            self.total_d2h_time_ms += s_ev.elapsed_time(e_ev)
        self._d2h_timing_pairs.clear()

    def synchronize(self):
        if self.is_cuda and self.transfer_stream is not None:
            self.flush_timing_stats()
            self._inflight_d2h_cpu_events.clear()
            self._inflight_d2h_gpu_events.clear()
            self._inflight_h2d_events.clear()
