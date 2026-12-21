from collections import OrderedDict, deque
from enum import Enum, auto
import xxhash
import numpy as np

from nanovllm.engine.kv_transfer import TieredCacheStats
from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids: list[int] = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class CPUBlockState(Enum):
    FREE = auto()
    WRITING = auto()   # Async D2H in flight
    READY = auto()     # Valid immutable prefix block in L2
    SWAPPED = auto()   # Pinned for a swapped-out sequence (reserved Phase 2)


class CPUBlock:

    def __init__(self, cpu_block_id: int):
        self.cpu_block_id = cpu_block_id
        self.hash = -1
        self.token_ids: list[int] = []
        self.state = CPUBlockState.FREE
        self.pinned_for_swap = False

    def reset(self):
        self.hash = -1
        self.token_ids = []
        self.state = CPUBlockState.FREE
        self.pinned_for_swap = False


class BlockManager:

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        enable_tiered_cache: bool = False,
        num_cpu_blocks: int = 0,
        offload_policy: str = "write_through",
    ):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = {}
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

        # L2 (CPU DRAM) tiered prefix cache state
        self.enable_tiered_cache = enable_tiered_cache and num_cpu_blocks > 0
        self.offload_policy = offload_policy
        self.cpu_blocks: list[CPUBlock] = [
            CPUBlock(i) for i in range(num_cpu_blocks if self.enable_tiered_cache else 0)
        ]
        self.cpu_hash_to_block_id: dict[int, int] = {}
        # LRU order of non-swapped CPU blocks: front = oldest (evict first), back = MRU
        self.cpu_lru: OrderedDict[int, None] = OrderedDict(
            (i, None) for i in range(len(self.cpu_blocks))
        )
        # Pending (gpu_block_id, cpu_block_id) D2H pairs to be drained by Scheduler/Engine
        self.pending_d2h_pairs: list[tuple[int, int]] = []
        # Reserved for Phase 2 swap preemption: seq_id -> list of cpu_block_ids
        self.seq_swap_map: dict[int, list[int]] = {}
        self.stats = TieredCacheStats()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    # ------------------------------------------------------------------
    # L2 CPU block allocation & offload helpers
    # ------------------------------------------------------------------
    def _allocate_cpu_block(self) -> int:
        """Allocate a free or LRU-evictable CPU block. Returns -1 if all are busy/pinned."""
        for cpu_bid in list(self.cpu_lru.keys()):
            cblock = self.cpu_blocks[cpu_bid]
            if cblock.pinned_for_swap or cblock.state == CPUBlockState.WRITING:
                continue
            if cblock.hash != -1 and self.cpu_hash_to_block_id.get(cblock.hash) == cpu_bid:
                del self.cpu_hash_to_block_id[cblock.hash]
            cblock.reset()
            self.cpu_lru.move_to_end(cpu_bid)
            return cpu_bid
        return -1

    def _schedule_offload_block(self, gpu_block_id: int, block_hash: int, token_ids: list[int]):
        """Schedule an async D2H copy of a full immutable GPU block to L2 CPU pool."""
        if not self.enable_tiered_cache or block_hash == -1:
            return
        existing_cid = self.cpu_hash_to_block_id.get(block_hash, -1)
        if existing_cid != -1 and self.cpu_blocks[existing_cid].token_ids == token_ids:
            if existing_cid in self.cpu_lru:
                self.cpu_lru.move_to_end(existing_cid)
            return

        cpu_bid = self._allocate_cpu_block()
        if cpu_bid == -1:
            return
        cblock = self.cpu_blocks[cpu_bid]
        cblock.hash = block_hash
        cblock.token_ids = list(token_ids)
        cblock.state = CPUBlockState.WRITING
        self.cpu_hash_to_block_id[block_hash] = cpu_bid
        self.pending_d2h_pairs.append((gpu_block_id, cpu_bid))
        self.stats.d2h_blocks += 1

    def mark_d2h_completed(self, cpu_block_ids: list[int]):
        """Transition CPU blocks from WRITING -> READY once their D2H CUDA event completes."""
        for cid in cpu_block_ids:
            cblock = self.cpu_blocks[cid]
            if cblock.state == CPUBlockState.WRITING:
                cblock.state = CPUBlockState.READY

    def drain_d2h_pairs(self) -> list[tuple[int, int]]:
        if not self.pending_d2h_pairs:
            return []
        pairs = self.pending_d2h_pairs
        self.pending_d2h_pairs = []
        return pairs

    # ------------------------------------------------------------------
    # L1 GPU block allocation & deallocation
    # ------------------------------------------------------------------
    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1:
            if self.enable_tiered_cache and self.offload_policy == "evict":
                self._schedule_offload_block(block_id, block.hash, block.token_ids)
            if self.hash_to_block_id.get(block.hash) == block_id:
                del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> tuple[int, int]:
        """Check if seq can be allocated in L1.

        Returns (l1_cached_blocks, l2_cached_blocks), or (-1, -1) if L1 free blocks
        are insufficient.
        """
        h = -1
        l1_cached_blocks = 0
        l2_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        max_prefix_blocks = seq.num_blocks - 1

        # Phase 1: Match contiguous prefix in L1 (GPU HBM)
        idx = 0
        while idx < max_prefix_blocks:
            token_ids = seq.block(idx)
            h_next = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h_next, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            h = h_next
            l1_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
            idx += 1

        # Phase 2: Continue matching contiguous prefix in L2 (CPU DRAM)
        # Note: L2 hits still require free L1 GPU blocks to load into, so num_new_blocks
        # is not decremented.
        if self.enable_tiered_cache:
            while idx < max_prefix_blocks:
                token_ids = seq.block(idx)
                h_next = self.compute_hash(token_ids, h)
                cpu_bid = self.cpu_hash_to_block_id.get(h_next, -1)
                if (
                    cpu_bid == -1
                    or self.cpu_blocks[cpu_bid].token_ids != token_ids
                    or self.cpu_blocks[cpu_bid].state not in (CPUBlockState.READY, CPUBlockState.WRITING)
                ):
                    break
                h = h_next
                l2_cached_blocks += 1
                idx += 1

        if len(self.free_block_ids) < num_new_blocks:
            return -1, -1
        return l1_cached_blocks, l2_cached_blocks

    def allocate(
        self,
        seq: Sequence,
        l1_cached_blocks: int,
        l2_cached_blocks: int = 0,
    ) -> list[tuple[int, int]]:
        """Allocate L1 blocks for seq and return (cpu_block_id, gpu_block_id) H2D pairs."""
        assert not seq.block_table
        h = -1
        h2d_pairs: list[tuple[int, int]] = []

        # 1. Reuse L1 cached blocks
        for i in range(l1_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

        # 2. Allocate L1 blocks for L2 hits and register their hashes immediately
        #    so chained hashing in hash_blocks() and concurrent sharing work seamlessly.
        for i in range(l1_cached_blocks, l1_cached_blocks + l2_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            cpu_bid = self.cpu_hash_to_block_id[h]
            if cpu_bid in self.cpu_lru:
                self.cpu_lru.move_to_end(cpu_bid)
            gpu_bid = self._allocate_block()
            self.blocks[gpu_bid].update(h, list(token_ids))
            self.hash_to_block_id[h] = gpu_bid
            seq.block_table.append(gpu_bid)
            h2d_pairs.append((cpu_bid, gpu_bid))

        # 3. Allocate fresh L1 blocks for uncached suffix
        total_cached = l1_cached_blocks + l2_cached_blocks
        for _ in range(total_cached, seq.num_blocks):
            seq.block_table.append(self._allocate_block())

        seq.num_cached_tokens = total_cached * self.block_size

        # Update prefix cache statistics (counting full prefix blocks)
        self.stats.l1_hit_blocks += l1_cached_blocks
        self.stats.l2_hit_blocks += l2_cached_blocks
        self.stats.miss_blocks += max(0, (seq.num_blocks - 1) - total_cached)
        self.stats.h2d_blocks += len(h2d_pairs)
        return h2d_pairs

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end:
            return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
            if self.enable_tiered_cache and self.offload_policy == "write_through":
                self._schedule_offload_block(block.block_id, h, token_ids)

    # ------------------------------------------------------------------
    # Reserved Phase 2 interfaces: Swap-based preemption (Long CoT)
    # ------------------------------------------------------------------
    def _num_evictable_cpu_blocks(self) -> int:
        return sum(
            1 for cid in self.cpu_lru
            if not self.cpu_blocks[cid].pinned_for_swap
            and self.cpu_blocks[cid].state != CPUBlockState.WRITING
        )

    def can_swap_out(self, seq: Sequence) -> bool:
        """Check whether L2 has enough capacity to swap out all blocks of seq."""
        if not self.enable_tiered_cache:
            return False
        needed = 0
        for gpu_bid in seq.block_table:
            block = self.blocks[gpu_bid]
            if block.hash != -1 and block.hash in self.cpu_hash_to_block_id:
                continue  # Already mirrored in L2 prefix cache
            needed += 1
        return self._num_evictable_cpu_blocks() >= needed

    def swap_out(self, seq: Sequence) -> list[tuple[int, int]]:
        """Swap a running sequence from L1 to L2, reusing full prefix blocks in L2
        and pinning only the private/partial tail block(s). Returns (gpu_bid, cpu_bid) D2H pairs.
        """
        assert self.enable_tiered_cache and seq.seq_id not in self.seq_swap_map
        d2h_pairs: list[tuple[int, int]] = []
        cpu_block_ids: list[int] = []
        for gpu_bid in seq.block_table:
            block = self.blocks[gpu_bid]
            existing_cid = (
                self.cpu_hash_to_block_id.get(block.hash, -1)
                if block.hash != -1 else -1
            )
            if existing_cid != -1 and self.cpu_blocks[existing_cid].token_ids == block.token_ids:
                cblock = self.cpu_blocks[existing_cid]
                cblock.pinned_for_swap = True
                self.cpu_lru.pop(existing_cid, None)
                cpu_block_ids.append(existing_cid)
            else:
                cpu_bid = self._allocate_cpu_block()
                assert cpu_bid != -1, "Insufficient L2 CPU blocks for swap_out"
                cblock = self.cpu_blocks[cpu_bid]
                cblock.hash = block.hash
                cblock.token_ids = list(block.token_ids)
                cblock.state = CPUBlockState.SWAPPED
                cblock.pinned_for_swap = True
                self.cpu_lru.pop(cpu_bid, None)
                if block.hash != -1:
                    self.cpu_hash_to_block_id[block.hash] = cpu_bid
                d2h_pairs.append((gpu_bid, cpu_bid))
                cpu_block_ids.append(cpu_bid)

        self.seq_swap_map[seq.seq_id] = cpu_block_ids
        saved_cached_tokens = seq.num_cached_tokens
        self.deallocate(seq)
        seq.num_cached_tokens = saved_cached_tokens
        return d2h_pairs

    def can_swap_in(self, seq: Sequence) -> bool:
        if not self.enable_tiered_cache or seq.seq_id not in self.seq_swap_map:
            return False
        return len(self.free_block_ids) >= len(self.seq_swap_map[seq.seq_id])

    def swap_in(self, seq: Sequence) -> list[tuple[int, int]]:
        """Restore a swapped sequence from L2 back to L1. Returns (cpu_bid, gpu_bid) H2D pairs."""
        assert self.enable_tiered_cache and seq.seq_id in self.seq_swap_map
        cpu_block_ids = self.seq_swap_map.pop(seq.seq_id)
        h2d_pairs: list[tuple[int, int]] = []
        for cpu_bid in cpu_block_ids:
            cblock = self.cpu_blocks[cpu_bid]
            gpu_bid = self._allocate_block()
            if cblock.hash != -1:
                self.blocks[gpu_bid].update(cblock.hash, list(cblock.token_ids))
                self.hash_to_block_id[cblock.hash] = gpu_bid
                cblock.state = CPUBlockState.READY
            else:
                # Partial tail block is private; once copied back to GPU it becomes free in L2
                cblock.reset()
            cblock.pinned_for_swap = False
            self.cpu_lru[cpu_bid] = None
            seq.block_table.append(gpu_bid)
            h2d_pairs.append((cpu_bid, gpu_bid))
        return h2d_pairs
