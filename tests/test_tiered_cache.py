"""Offline + GPU unit tests for nano-vllm tiered KV cache (L1+L2 Prefix + reserved Swap)."""

import hashlib
import os
import sys
import types
import unittest
from dataclasses import dataclass

# Allow running control-plane unit tests even in minimal offline environments
# without xxhash / transformers / torch installed.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

if "xxhash" not in sys.modules:
    try:
        import xxhash  # noqa: F401
    except ImportError:
        fake_xxhash = types.ModuleType("xxhash")

        class _FakeXXH64:
            def __init__(self):
                self._h = hashlib.blake2b(digest_size=8)

            def update(self, data: bytes):
                self._h.update(data)

            def intdigest(self) -> int:
                return int.from_bytes(self._h.digest(), "little")

        fake_xxhash.xxh64 = _FakeXXH64
        sys.modules["xxhash"] = fake_xxhash

try:
    import transformers  # noqa: F401
except ImportError:
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoConfig = object
    fake_tf.AutoTokenizer = object
    sys.modules["transformers"] = fake_tf
    if "nanovllm" not in sys.modules:
        pkg = types.ModuleType("nanovllm")
        pkg.__path__ = [os.path.join(_REPO_ROOT, "nanovllm")]
        sys.modules["nanovllm"] = pkg

from nanovllm.engine.block_manager import BlockManager, CPUBlockState
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


@dataclass
class _DummyConfig:
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 512
    eos: int = 999999
    kvcache_block_size: int = 4
    num_kvcache_blocks: int = 8
    enable_tiered_cache: bool = True
    num_cpu_kvcache_blocks: int = 16
    async_prefetch: bool = True
    offload_policy: str = "write_through"
    preempt_mode: str = "recompute"


class TestTieredBlockManager(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = 4

    def test_l1_eviction_then_l2_reload_and_chained_hash(self):
        bm = BlockManager(
            num_blocks=4,
            block_size=4,
            enable_tiered_cache=True,
            num_cpu_blocks=8,
            offload_policy="write_through",
        )

        # Seq A: 3 blocks (10 tokens -> 2 full prefix blocks + 1 partial)
        seq_a = Sequence(list(range(10)), SamplingParams(max_tokens=4))
        l1, l2 = bm.can_allocate(seq_a)
        self.assertEqual((l1, l2), (0, 0))
        h2d = bm.allocate(seq_a, l1, l2)
        self.assertEqual(h2d, [])
        seq_a.num_scheduled_tokens = len(seq_a)
        bm.hash_blocks(seq_a)
        d2h = bm.drain_d2h_pairs()
        self.assertEqual(len(d2h), 2)
        bm.mark_d2h_completed([cid for _, cid in d2h])
        bm.deallocate(seq_a)

        # Flush L1 completely with Seq B (4 blocks = 14 tokens)
        seq_b = Sequence([100 + i for i in range(14)], SamplingParams(max_tokens=4))
        l1, l2 = bm.can_allocate(seq_b)
        self.assertEqual((l1, l2), (0, 0))
        bm.allocate(seq_b, l1, l2)
        seq_b.num_scheduled_tokens = len(seq_b)
        bm.hash_blocks(seq_b)
        bm.mark_d2h_completed([cid for _, cid in bm.drain_d2h_pairs()])
        bm.deallocate(seq_b)

        # Seq A2: shares first 2 full blocks (8 tokens) + 5 new tokens (13 tokens -> 4 blocks)
        seq_a2 = Sequence(list(range(8)) + [500, 501, 502, 503, 504], SamplingParams(max_tokens=4))
        l1, l2 = bm.can_allocate(seq_a2)
        self.assertEqual(l1, 0)
        self.assertEqual(l2, 2)
        h2d = bm.allocate(seq_a2, l1, l2)
        self.assertEqual(len(h2d), 2)
        self.assertEqual(seq_a2.num_cached_tokens, 8)

        # Verify chained hash continuity on block 2 (tokens 8..11)
        seq_a2.num_scheduled_tokens = 5
        bm.hash_blocks(seq_a2)
        block2_id = seq_a2.block_table[2]
        self.assertNotEqual(bm.blocks[block2_id].hash, -1)
        h0 = bm.compute_hash(seq_a2.block(0), -1)
        h1 = bm.compute_hash(seq_a2.block(1), h0)
        h2 = bm.compute_hash(seq_a2.block(2), h1)
        self.assertEqual(bm.blocks[block2_id].hash, h2)
        self.assertEqual(bm.stats.l2_hit_blocks, 2)

    def test_evict_policy_offloads_on_eviction(self):
        bm = BlockManager(
            num_blocks=3,
            block_size=4,
            enable_tiered_cache=True,
            num_cpu_blocks=8,
            offload_policy="evict",
        )
        seq1 = Sequence(list(range(9)), SamplingParams(max_tokens=4))
        bm.allocate(seq1, 0, 0)
        seq1.num_scheduled_tokens = 9
        bm.hash_blocks(seq1)
        self.assertEqual(bm.drain_d2h_pairs(), [])
        bm.deallocate(seq1)

        seq2 = Sequence([200 + i for i in range(9)], SamplingParams(max_tokens=4))
        bm.allocate(seq2, 0, 0)
        d2h = bm.drain_d2h_pairs()
        self.assertEqual(len(d2h), 2)

    def test_reserved_swap_out_and_swap_in_interface(self):
        bm = BlockManager(
            num_blocks=6,
            block_size=4,
            enable_tiered_cache=True,
            num_cpu_blocks=8,
            offload_policy="write_through",
        )
        seq = Sequence(list(range(10)), SamplingParams(max_tokens=8))
        bm.allocate(seq, 0, 0)
        seq.num_scheduled_tokens = 10
        bm.hash_blocks(seq)
        seq.num_cached_tokens = 10
        bm.mark_d2h_completed([cid for _, cid in bm.drain_d2h_pairs()])

        self.assertTrue(bm.can_swap_out(seq))
        swap_d2h = bm.swap_out(seq)
        # 2 full blocks already in L2 -> only 1 partial tail block copied!
        self.assertEqual(len(swap_d2h), 1)
        self.assertEqual(len(seq.block_table), 0)
        self.assertEqual(len(bm.free_block_ids), 6)

        self.assertTrue(bm.can_swap_in(seq))
        swap_h2d = bm.swap_in(seq)
        self.assertEqual(len(swap_h2d), 3)
        self.assertEqual(len(seq.block_table), 3)
        ready_cnt = sum(1 for b in bm.cpu_blocks if b.state == CPUBlockState.READY)
        self.assertEqual(ready_cnt, 2)


class TestTieredSchedulerAsyncPrefetch(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = 4

    def test_async_prefetch_overlap_during_decode(self):
        cfg = _DummyConfig(
            num_kvcache_blocks=6,
            num_cpu_kvcache_blocks=16,
            kvcache_block_size=4,
            async_prefetch=True,
        )
        sched = Scheduler(cfg)

        # 1. Run Seq1 (9 tokens -> 3 blocks, 2 full) to completion so its 2 blocks sit in L2
        s1 = Sequence(list(range(9)), SamplingParams(max_tokens=1, ignore_eos=True))
        sched.add(s1)
        seqs, is_prefill, plan = sched.schedule()
        self.assertTrue(is_prefill)
        sched.postprocess(seqs, [77], is_prefill)
        d2h = sched.drain_d2h_pairs()
        self.assertEqual(len(d2h), 2)
        sched.on_transfer_events([cid for _, cid in d2h], [])

        # 2. Run Seq2 + Seq3 to evict Seq1 from L1; Seq2 stays RUNNING
        s2 = Sequence([100 + i for i in range(10)], SamplingParams(max_tokens=4, ignore_eos=True))
        s3 = Sequence([200 + i for i in range(10)], SamplingParams(max_tokens=1, ignore_eos=True))
        sched.add(s2)
        sched.add(s3)
        seqs, is_prefill, _ = sched.schedule()
        sched.postprocess(seqs, [88, 89], is_prefill)
        self.assertEqual(len(sched.running), 1)

        # 3. Add Seq4 sharing Seq1's 2-block prefix (evicted from L1, resident in L2)
        s4 = Sequence(list(range(8)) + [999], SamplingParams(max_tokens=1, ignore_eos=True))
        sched.add(s4)

        # Schedule parks s4 in LOADING with async_h2d_tasks and runs DECODE for s2
        seqs, is_prefill, plan = sched.schedule()
        self.assertFalse(is_prefill)
        self.assertEqual([s.seq_id for s in seqs], [s2.seq_id])
        self.assertEqual(len(sched.loading), 1)
        self.assertEqual(s4.status, SequenceStatus.LOADING)
        self.assertEqual(len(plan.async_h2d_tasks), 1)
        self.assertEqual(plan.async_h2d_tasks[0][0], s4.seq_id)
        self.assertEqual(len(plan.async_h2d_tasks[0][1]), 2)
        sched.postprocess(seqs, [90], is_prefill)

        # 4. Simulate H2D completion event -> s4 promoted and runs 1-token suffix prefill
        sched.on_transfer_events([], [s4.seq_id])
        seqs, is_prefill, plan = sched.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual([s.seq_id for s in seqs], [s4.seq_id])
        self.assertEqual(s4.num_scheduled_tokens, 1)
        self.assertEqual(plan.sync_h2d_pairs, [])

    def test_deadlock_free_fallback_when_only_loading_remains(self):
        cfg = _DummyConfig(
            num_kvcache_blocks=6,
            num_cpu_kvcache_blocks=16,
            kvcache_block_size=4,
            async_prefetch=True,
        )
        sched = Scheduler(cfg)
        s1 = Sequence(list(range(9)), SamplingParams(max_tokens=1, ignore_eos=True))
        sched.add(s1)
        seqs, is_prefill, _ = sched.schedule()
        sched.postprocess(seqs, [1], is_prefill)
        d2h = sched.drain_d2h_pairs()
        sched.on_transfer_events([cid for _, cid in d2h], [])

        # Evict s1 from L1, leave s2 with max_tokens=2 so s2 finishes after 1 decode step
        s2 = Sequence([100 + i for i in range(10)], SamplingParams(max_tokens=2, ignore_eos=True))
        s3 = Sequence([200 + i for i in range(10)], SamplingParams(max_tokens=1, ignore_eos=True))
        sched.add(s2)
        sched.add(s3)
        seqs, is_prefill, _ = sched.schedule()
        sched.postprocess(seqs, [2, 3], is_prefill)

        s4 = Sequence(list(range(8)) + [999], SamplingParams(max_tokens=1, ignore_eos=True))
        sched.add(s4)
        seqs, is_prefill, plan = sched.schedule()  # launches async H2D for s4, decodes s2
        sched.postprocess(seqs, [4], is_prefill)   # s2 finishes! Now ONLY s4 is in loading!
        self.assertEqual(len(sched.running), 0)
        self.assertEqual(len(sched.waiting), 0)
        self.assertEqual(len(sched.loading), 1)

        # Next schedule must NOT deadlock; it must promote s4 with wait_h2d_tags=[s4.seq_id]
        seqs, is_prefill, plan = sched.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual([s.seq_id for s in seqs], [s4.seq_id])
        self.assertEqual(plan.wait_h2d_tags, [s4.seq_id])


class TestKVTransferEngineOptionalTorch(unittest.TestCase):
    def test_tensor_roundtrip_if_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in offline sandbox")

        from nanovllm.engine.kv_transfer import KVTransferEngine

        device = "cuda" if torch.cuda.is_available() else "cpu"
        kv_cache = torch.zeros((2, 2, 4, 4, 2, 8), dtype=torch.float16, device=device)
        engine = KVTransferEngine(kv_cache, num_cpu_blocks=6, staging_blocks=2)

        src_vals = torch.randn((2, 2, 4, 2, 8), dtype=torch.float16, device=device)
        kv_cache[:, :, 1].copy_(src_vals)

        engine.execute_d2h([(1, 3)])
        engine.execute_h2d([(3, 2)], wait_on_compute_stream=True)
        engine.synchronize()
        self.assertTrue(torch.equal(kv_cache[:, :, 2], src_vals))


if __name__ == "__main__":
    unittest.main()
