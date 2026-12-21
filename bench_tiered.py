"""Tiered KV Cache Benchmark for nano-vllm (Multi-Turn Chat & Agentic Tool-Use).

Designed for RTX 4090 (24GB VRAM) + 100GB Host RAM:
  - Quick functional verification (Qwen3-0.6B):
      python bench_tiered.py --model /path/to/Qwen3-0.6B --verify-correctness
  - Multi-turn benchmark comparing L1-only vs L1+L2 sync vs L1+L2 async (Qwen3-8B):
      python bench_tiered.py --model /path/to/Qwen3-8B --scenario multi-turn \\
          --compare-all --gpu-memory-utilization 0.88 --cpu-kvcache-gb 48 \\
          --max-num-batched-tokens 4096 --max-model-len 12288
  - Agentic Tool-Use benchmark (Qwen3-4B / 8B):
      python bench_tiered.py --model /path/to/Qwen3-8B --scenario agent \\
          --compare-all --gpu-memory-utilization 0.88 --cpu-kvcache-gb 48 \\
          --max-num-batched-tokens 4096 --max-model-len 12288
"""

import argparse
import gc
import time
from dataclasses import dataclass
from random import Random

import numpy as np
import torch

from nanovllm import LLM, SamplingParams


@dataclass
class RequestEvent:
    arrival_time: float
    session_id: int
    turn_id: int
    prompt_ids: list[int]
    max_output_tokens: int


class RequestMetrics:
    def __init__(self, seq_id: int, session_id: int, turn_id: int, input_len: int):
        self.seq_id = seq_id
        self.session_id = session_id
        self.turn_id = turn_id
        self.input_len = input_len
        self.submission_time = -1.0
        self.first_token_time = -1.0
        self.completion_time = -1.0
        self.output_len = 0

    @property
    def ttft_ms(self) -> float:
        return (self.first_token_time - self.submission_time) * 1000.0

    @property
    def e2e_ms(self) -> float:
        return (self.completion_time - self.submission_time) * 1000.0


def build_multi_turn_workload(
    num_sessions: int,
    num_turns: int,
    base_prefix_tokens: int,
    turn_delta_tokens: int,
    output_tokens: int,
    think_time_s: float,
    seed: int = 42,
) -> list[RequestEvent]:
    """Multi-user multi-turn conversation workload.

    Each session has a unique long initial context (base_prefix_tokens) and sends
    num_turns follow-up turns in round-robin waves separated by think_time_s so
    earlier sessions are naturally evicted from L1 GPU cache into L2 CPU cache.
    """
    rng = Random(seed)
    session_histories: dict[int, list[int]] = {
        sid: [rng.randint(100, 30000) for _ in range(base_prefix_tokens)]
        for sid in range(num_sessions)
    }
    events: list[RequestEvent] = []
    t = 0.0
    for turn in range(num_turns):
        for sid in range(num_sessions):
            if turn > 0:
                # Append previous assistant output + new user query
                session_histories[sid].extend(
                    rng.randint(100, 30000) for _ in range(turn_delta_tokens)
                )
            events.append(
                RequestEvent(
                    arrival_time=t,
                    session_id=sid,
                    turn_id=turn,
                    prompt_ids=list(session_histories[sid]),
                    max_output_tokens=output_tokens,
                )
            )
            t += 0.02  # Stagger arrivals slightly within a wave
        t += think_time_s
    return events


def build_agent_workload(
    num_agents: int,
    num_steps: int,
    system_prompt_tokens: int,
    obs_delta_tokens: int,
    output_tokens: int,
    tool_latency_s: float,
    seed: int = 42,
) -> list[RequestEvent]:
    """Agentic Tool-Use workload with growing trajectories and tool-call wait gaps."""
    rng = Random(seed)
    shared_sys = [rng.randint(100, 30000) for _ in range(system_prompt_tokens)]
    trajectories: dict[int, list[int]] = {
        aid: list(shared_sys) + [rng.randint(100, 30000) for _ in range(512)]
        for aid in range(num_agents)
    }
    events: list[RequestEvent] = []
    t = 0.0
    for step in range(num_steps):
        for aid in range(num_agents):
            if step > 0:
                trajectories[aid].extend(
                    rng.randint(100, 30000) for _ in range(obs_delta_tokens)
                )
            events.append(
                RequestEvent(
                    arrival_time=t,
                    session_id=aid,
                    turn_id=step,
                    prompt_ids=list(trajectories[aid]),
                    max_output_tokens=output_tokens,
                )
            )
            t += 0.015
        t += tool_latency_s
    return events


def run_single_config(
    label: str,
    model_path: str,
    events: list[RequestEvent],
    *,
    enable_tiered_cache: bool,
    async_prefetch: bool,
    offload_policy: str,
    gpu_memory_utilization: float,
    cpu_kvcache_gb: float,
    max_model_len: int,
    max_num_batched_tokens: int,
    enforce_eager: bool,
    temperature: float = 0.0,
) -> dict:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    print(f"\n================ [{label}] ================")
    engine = LLM(
        model_path,
        enforce_eager=enforce_eager,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_tiered_cache=enable_tiered_cache,
        cpu_kvcache_gb=cpu_kvcache_gb,
        async_prefetch=async_prefetch,
        offload_policy=offload_policy,
    )
    print(
        f"L1 GPU blocks: {engine.config.num_kvcache_blocks} "
        f"({engine.config.num_kvcache_blocks * engine.config.kvcache_block_size} tokens) | "
        f"L2 CPU blocks: {max(0, engine.config.num_cpu_kvcache_blocks)} "
        f"({max(0, engine.config.num_cpu_kvcache_blocks) * engine.config.kvcache_block_size} tokens)"
    )

    metrics: dict[int, RequestMetrics] = {}
    outputs_by_key: dict[tuple[int, int], list[int]] = {}
    idx = 0
    total = len(events)
    start_time = time.perf_counter()

    while idx < total or not engine.is_finished():
        now = time.perf_counter() - start_time
        while idx < total and now >= events[idx].arrival_time:
            ev = events[idx]
            sp = SamplingParams(
                temperature=temperature,
                ignore_eos=True,
                max_tokens=ev.max_output_tokens,
            )
            engine.add_request(ev.prompt_ids, sp)
            seq = engine.scheduler.waiting[-1]
            m = RequestMetrics(seq.seq_id, ev.session_id, ev.turn_id, len(ev.prompt_ids))
            m.submission_time = time.perf_counter()
            metrics[seq.seq_id] = m
            idx += 1

        if not engine.is_finished():
            finished, _ = engine.step()
            step_now = time.perf_counter()
            for seq in engine.scheduler.running:
                m = metrics.get(seq.seq_id)
                if m is not None and m.first_token_time < 0:
                    m.first_token_time = step_now
            for seq_id, token_ids in finished:
                m = metrics[seq_id]
                if m.first_token_time < 0:
                    m.first_token_time = step_now
                m.completion_time = step_now
                m.output_len = len(token_ids)
                outputs_by_key[(m.session_id, m.turn_id)] = token_ids
        else:
            # Fast-forward sleep until next arrival (capped for responsiveness)
            sleep_s = max(0.0, events[idx].arrival_time - (time.perf_counter() - start_time))
            time.sleep(min(sleep_s, 0.005))

    total_time_s = time.perf_counter() - start_time
    cache_stats = engine.get_cache_stats()

    # Separate Turn-0 (cold) vs Turn>=1 (warm reuse) TTFT
    total_in_toks = sum(m.input_len for m in metrics.values())
    total_out_toks = sum(m.output_len for m in metrics.values())
    total_toks = total_in_toks + total_out_toks
    all_ttft = [m.ttft_ms for m in metrics.values()]
    warm_ttft = [m.ttft_ms for m in metrics.values() if m.turn_id > 0]
    summary = {
        "label": label,
        "total_time_s": round(total_time_s, 2),
        "total_tok_s": round(total_toks / total_time_s, 1),
        "qps": round(len(metrics) / total_time_s, 2),
        "ttft_p50_ms": round(float(np.percentile(all_ttft, 50)), 2),
        "ttft_p99_ms": round(float(np.percentile(all_ttft, 99)), 2),
        "warm_ttft_p50_ms": round(float(np.percentile(warm_ttft, 50)), 2) if warm_ttft else 0.0,
        "warm_ttft_p99_ms": round(float(np.percentile(warm_ttft, 99)), 2) if warm_ttft else 0.0,
        "cache_stats": cache_stats,
        "outputs": outputs_by_key,
    }
    print(
        f"[{label}] Total={summary['total_time_s']}s | "
        f"Warm TTFT P50={summary['warm_ttft_p50_ms']}ms P99={summary['warm_ttft_p99_ms']}ms | "
        f"L1 Hit={cache_stats['l1_hit_rate']*100:.1f}% L2 Hit={cache_stats['l2_hit_rate']*100:.1f}% | "
        f"H2D={cache_stats['h2d_blocks']} blks ({cache_stats['effective_h2d_gbps']} GB/s)"
    )

    engine.exit()
    del engine
    gc.collect()
    return summary


def main():
    parser = argparse.ArgumentParser(description="Tiered KV Cache Benchmark for nano-vllm")
    parser.add_argument("--model", type=str, required=True, help="Local path to Qwen3 model directory")
    parser.add_argument("--scenario", choices=["multi-turn", "agent"], default="multi-turn")
    parser.add_argument("--compare-all", action="store_true", help="Run L1-only, L1+L2 sync, and L1+L2 async")
    parser.add_argument("--verify-correctness", action="store_true", help="Verify greedy token-level exact match")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--cpu-kvcache-gb", type=float, default=32.0)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--offload-policy", choices=["write_through", "evict"], default="write_through")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--num-sessions", type=int, default=24)
    parser.add_argument("--num-turns", type=int, default=4)
    parser.add_argument("--base-prefix-tokens", type=int, default=4096)
    parser.add_argument("--turn-delta-tokens", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--think-time-s", type=float, default=0.1)
    args = parser.parse_args()

    if args.scenario == "multi-turn":
        events = build_multi_turn_workload(
            num_sessions=args.num_sessions,
            num_turns=args.num_turns,
            base_prefix_tokens=args.base_prefix_tokens,
            turn_delta_tokens=args.turn_delta_tokens,
            output_tokens=args.output_tokens,
            think_time_s=args.think_time_s,
        )
    else:
        events = build_agent_workload(
            num_agents=args.num_sessions,
            num_steps=args.num_turns,
            system_prompt_tokens=args.base_prefix_tokens,
            obs_delta_tokens=max(512, args.turn_delta_tokens),
            output_tokens=args.output_tokens,
            tool_latency_s=args.think_time_s,
        )

    common_kw = dict(
        model_path=args.model,
        events=events,
        offload_policy=args.offload_policy,
        gpu_memory_utilization=args.gpu_memory_utilization,
        cpu_kvcache_gb=args.cpu_kvcache_gb,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enforce_eager=args.enforce_eager,
        temperature=1e-4,
    )

    if args.verify_correctness:
        base = run_single_config("Baseline (L1 only)", enable_tiered_cache=False, async_prefetch=False, **common_kw)
        tiered = run_single_config("Tiered (L1+L2 Async)", enable_tiered_cache=True, async_prefetch=True, **common_kw)
        mismatches = 0
        for key, ref_tokens in base["outputs"].items():
            got_tokens = tiered["outputs"][key]
            if ref_tokens != got_tokens:
                mismatches += 1
        assert mismatches == 0, f"Greedy token mismatch on {mismatches}/{len(base['outputs'])} requests!"
        print(f"\n[PASS] Greedy output exact-match verified on all {len(base['outputs'])} requests.")
        return

    if args.compare_all:
        results = [
            run_single_config("1. Baseline (L1 only)", enable_tiered_cache=False, async_prefetch=False, **common_kw),
            run_single_config("2. Tiered (L1+L2 Sync)", enable_tiered_cache=True, async_prefetch=False, **common_kw),
            run_single_config("3. Tiered (L1+L2 Async)", enable_tiered_cache=True, async_prefetch=True, **common_kw),
        ]
        print("\n=== Summary Comparison ===")
        for r in results:
            cs = r["cache_stats"]
            print(
                f"{r['label']:<25} | Thr={r['total_tok_s']:>7.1f} tok/s ({r['qps']:>4.2f} req/s) | Warm TTFT P50={r['warm_ttft_p50_ms']:>7.1f}ms | "
                f"P99={r['warm_ttft_p99_ms']:>7.1f}ms | L1={cs['l1_hit_rate']*100:>5.1f}% | "
                f"L2={cs['l2_hit_rate']*100:>5.1f}% | H2D={cs['effective_h2d_gbps']:>5.2f} GB/s"
            )
    else:
        run_single_config("Tiered (L1+L2 Async)", enable_tiered_cache=True, async_prefetch=True, **common_kw)


if __name__ == "__main__":
    main()
