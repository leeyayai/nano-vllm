from collections import deque

from nanovllm.config import Config
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.kv_transfer import TransferPlan
from nanovllm.engine.sequence import Sequence, SequenceStatus


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.enable_tiered_cache = config.enable_tiered_cache
        self.async_prefetch = config.enable_tiered_cache and config.async_prefetch
        self.preempt_mode = config.preempt_mode

        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            enable_tiered_cache=config.enable_tiered_cache,
            num_cpu_blocks=config.num_cpu_kvcache_blocks,
            offload_policy=config.offload_policy,
        )
        self.waiting: deque[Sequence] = deque()
        self.loading: deque[Sequence] = deque()   # Async H2D prefetch queue (L2 -> L1)
        self.running: deque[Sequence] = deque()
        self.swapped: deque[Sequence] = deque()   # Reserved for Phase 2 swap preemption

    def is_finished(self):
        return (
            not self.waiting
            and not self.loading
            and not self.running
            and not self.swapped
        )

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def on_transfer_events(
        self,
        completed_d2h_cpu_ids: list[int],
        completed_h2d_tags: list[int],
    ):
        """Advance L2 block states and promote sequences whose async H2D finished."""
        if completed_d2h_cpu_ids:
            self.block_manager.mark_d2h_completed(completed_d2h_cpu_ids)
        if completed_h2d_tags and self.loading:
            ready_tags = set(completed_h2d_tags)
            remaining_loading: deque[Sequence] = deque()
            promoted: list[Sequence] = []
            while self.loading:
                seq = self.loading.popleft()
                if seq.seq_id in ready_tags:
                    seq.status = SequenceStatus.WAITING
                    promoted.append(seq)
                else:
                    remaining_loading.append(seq)
            self.loading = remaining_loading
            # Promote ready sequences to the front of waiting so they enter prefill next
            for seq in reversed(promoted):
                self.waiting.appendleft(seq)

    def drain_d2h_pairs(self) -> list[tuple[int, int]]:
        return self.block_manager.drain_d2h_pairs()

    def _schedule_prefill(
        self,
        transfer_plan: TransferPlan,
    ) -> list[Sequence]:
        scheduled_seqs: list[Sequence] = []
        num_batched_tokens = 0

        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break

            l1_cached = 0
            l2_cached = 0
            if not seq.block_table:
                l1_cached, l2_cached = self.block_manager.can_allocate(seq)
                if l1_cached == -1:
                    break
                num_tokens = seq.num_tokens - (l1_cached + l2_cached) * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens

            # Async prefetch overlap: if this request hits L2 and we have running decode
            # work to overlap H2D with, launch H2D on transfer_stream and park seq in loading.
            if (
                not seq.block_table
                and l2_cached > 0
                and self.async_prefetch
                and self.running
                and not scheduled_seqs
            ):
                h2d_pairs = self.block_manager.allocate(seq, l1_cached, l2_cached)
                seq.status = SequenceStatus.LOADING
                self.waiting.popleft()
                self.loading.append(seq)
                transfer_plan.async_h2d_tasks.append((seq.seq_id, h2d_pairs))
                # Continue scanning waiting (or fall through to decode to overlap H2D)
                continue

            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                h2d_pairs = self.block_manager.allocate(seq, l1_cached, l2_cached)
                if h2d_pairs:
                    transfer_plan.sync_h2d_pairs.extend(h2d_pairs)

            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        return scheduled_seqs

    def schedule(self) -> tuple[list[Sequence], bool, TransferPlan]:
        transfer_plan = TransferPlan()

        # 1. Prefill (and optional async H2D prefetch launch for L2 hits)
        scheduled_seqs = self._schedule_prefill(transfer_plan)
        if scheduled_seqs:
            return scheduled_seqs, True, transfer_plan

        # 2. Decode (overlaps with any async_h2d_tasks launched above)
        if self.running:
            while self.running and len(scheduled_seqs) < self.max_num_seqs:
                seq = self.running.popleft()
                while not self.block_manager.can_append(seq):
                    if self.running:
                        self.preempt(self.running.pop(), transfer_plan)
                    else:
                        self.preempt(seq, transfer_plan)
                        break
                else:
                    seq.num_scheduled_tokens = 1
                    seq.is_prefill = False
                    self.block_manager.may_append(seq)
                    scheduled_seqs.append(seq)
            if scheduled_seqs:
                self.running.extendleft(reversed(scheduled_seqs))
                return scheduled_seqs, False, transfer_plan

        # 3. Deadlock-free fallback: if only loading sequences remain, wait on the head
        #    sequence's H2D event on the GPU stream and run its prefill now.
        if self.loading:
            seq = self.loading.popleft()
            seq.status = SequenceStatus.WAITING
            transfer_plan.wait_h2d_tags.append(seq.seq_id)
            self.waiting.appendleft(seq)
            scheduled_seqs = self._schedule_prefill(transfer_plan)
            assert scheduled_seqs
            return scheduled_seqs, True, transfer_plan

        # 4. Reserved Phase 2 swap-in entry point
        if self.swapped:
            self._try_swap_in(transfer_plan)
            if self.running:
                seq = self.running.popleft()
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                self.running.appendleft(seq)
                return [seq], False, transfer_plan

        raise RuntimeError("Scheduler has no schedulable sequences")

    def preempt(self, seq: Sequence, transfer_plan: TransferPlan | None = None):
        if (
            self.preempt_mode == "swap"
            and self.enable_tiered_cache
            and transfer_plan is not None
            and self.block_manager.can_swap_out(seq)
        ):
            # Reserved Phase 2 swap-out path
            d2h_pairs = self.block_manager.swap_out(seq)
            if d2h_pairs:
                transfer_plan.d2h_pairs.extend(d2h_pairs)
            seq.status = SequenceStatus.SWAPPED
            self.swapped.appendleft(seq)
            return

        # Default recompute preemption (Phase 1)
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def _try_swap_in(self, transfer_plan: TransferPlan):
        """Reserved Phase 2 swap-in helper."""
        while self.swapped and self.block_manager.can_swap_in(self.swapped[0]):
            seq = self.swapped.popleft()
            h2d_pairs = self.block_manager.swap_in(seq)
            if h2d_pairs:
                transfer_plan.sync_h2d_pairs.extend(h2d_pairs)
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
