# Tiered KV Cache for nano-vllm (L1 GPU HBM -> L2 CPU Pinned DRAM)

## Architecture Summary

- **Data Plane (`nanovllm/engine/kv_transfer.py`)**:
  - Keeps `ModelRunner.kv_cache` in-place (`[2, L, N_gpu, 256, H_kv, D]`) so FlashAttention/PagedAttention kernels and Decode CUDA Graphs stay 100% compatible without re-capture.
  - Allocates a block-first pinned CPU pool (`[N_cpu, 2, L, 256, H_kv, D]`) and a small pre-allocated GPU staging buffer (`transfer_staging_blocks`, default `8`) to saturate PCIe 4.0 x16 DMA with zero runtime VRAM allocation.
  - Uses a unified `TransferPlan` shared by Prefix tiering and reserved Phase 2 Swap preemption.
- **Control Plane (`nanovllm/engine/block_manager.py`)**:
  - Extends chained-hash Prefix Cache across L1 (`hash_to_block_id`) and L2 (`cpu_hash_to_block_id` with LRU eviction and `WRITING/READY/SWAPPED` state tracking).
  - Supports `offload_policy="write_through"` (default, zero-stall eviction) and `"evict"`.
  - Reserves `can_swap_out` / `swap_out` / `can_swap_in` / `swap_in` interfaces (full prefix blocks reuse L2 hash; only partial tail blocks are pinned privately).
- **Scheduling Overlap (`nanovllm/engine/scheduler.py`, `model_runner.py`, `llm_engine.py`)**:
  - Adds `SequenceStatus.LOADING` (active) and `SequenceStatus.SWAPPED` (reserved).
  - When `async_prefetch=True` and decode sequences are running, L2-hit requests launch H2D asynchronously on `transfer_stream` while GPU runs Decode, then transition to Prefill once the CUDA event completes.

## Quick Verification on RTX 4090 (24GB) + 100GB RAM

### 1. Run Unit Tests (includes real GPU DMA roundtrip when CUDA is present)
```bash
python -m unittest tests/test_tiered_cache.py -v
```

### 2. Greedy Exact-Match Correctness Check (Fast, Qwen3-0.6B)
```bash
python bench_tiered.py \
  --model /path/to/Qwen3-0.6B \
  --verify-correctness \
  --gpu-memory-utilization 0.20 \
  --cpu-kvcache-gb 16 \
  --num-sessions 16 --num-turns 3 --base-prefix-tokens 2048
```

### 3. Multi-Turn Chat Benchmark (Recommended: Qwen3-8B or Qwen3-4B)
```bash
python bench_tiered.py \
  --model /path/to/Qwen3-8B \
  --scenario multi-turn \
  --compare-all \
  --gpu-memory-utilization 0.88 \
  --cpu-kvcache-gb 48 \
  --max-model-len 12288 \
  --max-num-batched-tokens 4096 \
  --num-sessions 20 --num-turns 4 --base-prefix-tokens 4096 --turn-delta-tokens 256
```

### 4. Agentic Tool-Use Benchmark (Async H2D Overlap Showcase)
```bash
python bench_tiered.py \
  --model /path/to/Qwen3-8B \
  --scenario agent \
  --compare-all \
  --gpu-memory-utilization 0.88 \
  --cpu-kvcache-gb 48 \
  --max-model-len 12288 \
  --max-num-batched-tokens 4096 \
  --num-sessions 16 --num-turns 5 --base-prefix-tokens 4096 --turn-delta-tokens 512
```
