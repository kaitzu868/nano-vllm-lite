"""L1 压测直接驱动调度器和模型，计时包含排队与重算，不含 HTTP 和分词。

TTFT 从计划到达到首个输出。TPOT 为首个输出到末次输出的平均间隔。
设置 NANOVLLM_BENCH_SEED 可固定输入长度、内容和请求到达计划。
"""

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from nano_vllm.config import Config
from nano_vllm.engine.model_runner import ModelRunner
from nano_vllm.engine.scheduler import Scheduler
from nano_vllm.engine.sequence import Sequence
from nano_vllm.sampling_params import SamplingParams


@dataclass
class ScenarioResult:
    """单场景压测结果"""

    scenario: str = ""
    num_requests: int = 0
    avg_input_len: float = 0
    avg_output_len: float = 0
    prefix_hit_ratio: float = 0
    ttft_avg_ms: float = 0
    ttft_p99_ms: float = 0
    tpot_avg_ms: float = 0
    tpot_p99_ms: float = 0
    e2e_avg_ms: float = 0
    output_tps: float = 0
    qps: float = 0
    peak_mem_gb: float = 0
    steps: int = 0
    prefill_steps: int = 0
    preempt_events: int = 0
    preempted_tokens: int = 0
    goodput_tps: float = 0
    metrics_version: int = 2
    workload_seed: int | None = None
    request_rate: float = 0.0
    prefill_budget: int | None = None
    kv_dtype: str = ""
    gpu_memory_utilization: float = 0.0
    prefix_caching: bool = False
    kv_blocks: int = 0


def workload_seed():
    value = os.environ.get("NANOVLLM_BENCH_SEED")
    return int(value) if value else None


def arrival_offsets(count, rate, rng):
    """The first request arrives at time zero. Later gaps are independent."""
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("request_rate must be finite and non-negative")
    offsets = [0.0] * count
    if rate:
        for i in range(1, count):
            offsets[i] = offsets[i - 1] + rng.expovariate(rate)
    return offsets


def percentile(arr, p):
    if not arr:
        return 0.0
    arr = sorted(arr)
    idx = min(int(len(arr) * p / 100), len(arr) - 1)
    return arr[idx]


class ServiceBenchmark:
    """L1 服务层压测器：直驱引擎循环, 逐请求记录时间戳"""

    def __init__(
        self,
        model_path: str,
        max_model_len: int = 4096,
        enable_chunked_prefill: bool = True,
        enable_fp8_kvcache: bool = False,
        enable_int8_kvcache: bool = False,
        enforce_eager: bool = False,
    ):
        self.config = Config(
            model=model_path,
            max_model_len=max_model_len,
            enable_chunked_prefill=enable_chunked_prefill,
            enable_fp8_kvcache=enable_fp8_kvcache,
            enable_int8_kvcache=enable_int8_kvcache,
            enforce_eager=enforce_eager,
        )
        Sequence.block_size = self.config.kvcache_block_size
        print(
            f"[Init] model={model_path} len={max_model_len} "
            f"chunked={enable_chunked_prefill} fp8={enable_fp8_kvcache} int8={enable_int8_kvcache} eager={enforce_eager}"
        )
        self.model_runner = ModelRunner(self.config, rank=0, events=[])
        self.config.eos = -1  # 压测禁用 EOS, 输出长度可控

    def run(
        self,
        name: str,
        num_requests: int,
        input_lens: list[int],
        output_len: int,
        prefix_ratio: float = 0.0,
        request_rate: float = 0.0,
    ) -> ScenarioResult:
        """运行单个场景

        Args:
            request_rate: >0 时按泊松到达提交请求（模拟在线流量）, 0=全部同时提交
        """
        print(
            f"\n[Scenario] {name}: {num_requests} reqs, "
            f"in~{sum(input_lens) // len(input_lens)}, out={output_len}, "
            f"prefix={prefix_ratio:.0%}"
        )

        seed = workload_seed()
        rng = random.Random(seed)
        arrivals = arrival_offsets(
            num_requests, request_rate, random.Random(None if seed is None else f"arrival:{seed}")
        )
        scheduler = Scheduler(self.config)
        shared_len = int(input_lens[0] * prefix_ratio) if prefix_ratio > 0 else 0
        shared_prefix = list(range(shared_len)) if shared_len else []

        # 生成请求
        seqs = []
        for i in range(num_requests):
            body = [rng.randint(100, 30000) for _ in range(input_lens[i % len(input_lens)] - shared_len)]
            sp = SamplingParams(temperature=1.0, max_tokens=output_len, ignore_eos=True)
            seq = Sequence(shared_prefix + body if shared_prefix else body, sp)
            seqs.append(seq)

        # Use planned arrival times so a long step cannot hide queueing latency.
        first, end = {}, {}
        pending = 0
        t_origin = time.perf_counter()
        while pending < num_requests or not scheduler.is_finished():
            now = time.perf_counter()
            while pending < num_requests and t_origin + arrivals[pending] <= now:
                scheduler.add(seqs[pending])
                pending += 1
            if scheduler.is_finished():
                time.sleep(t_origin + arrivals[pending] - now)
                continue

            scheduled, has_prefill = scheduler.schedule()
            if not scheduled:
                raise RuntimeError("No runnable requests. Check KV capacity and prefill budget.")
            token_ids = self.model_runner.call("run", scheduled, has_prefill)
            scheduler.postprocess(scheduled, token_ids)
            step_end = time.perf_counter()
            for seq in scheduled:
                if seq.num_completion_tokens:
                    first.setdefault(seq.seq_id, step_end)
                if seq.is_finished:
                    end[seq.seq_id] = step_end

        span = max(end.values()) - t_origin
        ttfts, tpots, e2es = [], [], []
        total_out = good_tokens = 0
        for seq, offset in zip(seqs, arrivals):
            # Recomputing an evicted prefix can take several steps without emitting a token.
            count = seq.num_completion_tokens
            start = t_origin + offset
            first_token = first[seq.seq_id]
            last_token = end[seq.seq_id]
            ttft = (first_token - start) * 1000
            ttfts.append(ttft)
            e2es.append((last_token - start) * 1000)
            tpot = 0.0
            if count > 1:
                tpot = (last_token - first_token) * 1000 / (count - 1)
                tpots.append(tpot)
            total_out += count
            if ttft <= 1000.0 and tpot <= 50.0:
                good_tokens += count

        kv_dtype = str(self.config.hf_config.torch_dtype)
        if self.config.enable_int8_kvcache:
            kv_dtype = "int8"
        elif self.config.enable_fp8_kvcache:
            kv_dtype = "fp8"
        result = ScenarioResult(
            scenario=name,
            num_requests=num_requests,
            avg_input_len=sum(input_lens) / len(input_lens),
            avg_output_len=total_out / num_requests,
            prefix_hit_ratio=prefix_ratio,
            ttft_avg_ms=sum(ttfts) / len(ttfts) if ttfts else 0,
            ttft_p99_ms=percentile(ttfts, 99),
            tpot_avg_ms=sum(tpots) / len(tpots) if tpots else 0,
            tpot_p99_ms=percentile(tpots, 99),
            e2e_avg_ms=sum(e2es) / len(e2es) if e2es else 0,
            output_tps=total_out / span,
            qps=num_requests / span,
            peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
            steps=scheduler.step_count,
            prefill_steps=scheduler.prefill_steps,
            preempt_events=scheduler.preempt_count,
            preempted_tokens=scheduler.preempted_tokens,
            goodput_tps=good_tokens / span,
            workload_seed=seed,
            request_rate=request_rate,
            prefill_budget=scheduler.prefill_budget_global if self.config.enable_chunked_prefill else None,
            kv_dtype=kv_dtype,
            kv_blocks=self.config.num_kvcache_blocks,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            prefix_caching=self.config.enable_prefix_caching,
        )
        torch.cuda.reset_peak_memory_stats()
        return result


def print_table(results: list[ScenarioResult]):
    header = (
        f"{'场景':<22}{'请求':>5}{'输入':>6}{'输出':>6}"
        f"{'TTFT avg':>10}{'TTFT P99':>10}{'TPOT avg':>10}{'TPOT P99':>10}"
        f"{'TPS':>8}{'QPS':>7}"
    )
    print("\n" + "=" * len(header))
    print("L1 服务层压测汇总")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.scenario:<22}{r.num_requests:>5}{r.avg_input_len:>6.0f}"
            f"{r.avg_output_len:>6.0f}{r.ttft_avg_ms:>10.1f}{r.ttft_p99_ms:>10.1f}"
            f"{r.tpot_avg_ms:>10.2f}{r.tpot_p99_ms:>10.2f}"
            f"{r.output_tps:>8.0f}{r.qps:>7.1f}"
        )
    print("=" * len(header))


def build_scenarios():
    rng = random.Random(workload_seed())
    return {
        "low_latency": [
            dict(name="低时延-短输入", num_requests=8, input_lens=[128] * 8, output_len=32),
            dict(name="低时延-中输入", num_requests=8, input_lens=[512] * 8, output_len=64),
            dict(name="低时延-长输入", num_requests=4, input_lens=[1024] * 4, output_len=32),
        ],
        "high_throughput": [
            dict(
                name="高吞吐-256并发",
                num_requests=256,
                input_lens=[rng.randint(100, 512) for _ in range(256)],
                output_len=128,
            ),
            dict(
                name="高吞吐-256并发长输出",
                num_requests=256,
                input_lens=[rng.randint(100, 1024) for _ in range(256)],
                output_len=512,
            ),
        ],
        "prefix_cache": [
            dict(name="PrefixCache-90%", num_requests=64, input_lens=[512] * 64, output_len=64, prefix_ratio=0.9),
            dict(name="PrefixCache-50%", num_requests=64, input_lens=[512] * 64, output_len=64, prefix_ratio=0.5),
        ],
        "long_context": [
            dict(name="长上下文-2K", num_requests=16, input_lens=[2048] * 16, output_len=128),
        ],
        "mixed": [
            # 教学点: 长短混合是唯一暴露 TPOT P99 的场景 (长 prefill 阻塞 decode)
            dict(name="混合-64短+4长", num_requests=68, input_lens=[128] * 64 + [2048] * 4, output_len=128),
            dict(name="混合-512短+8长", num_requests=520, input_lens=[128] * 512 + [2048] * 8, output_len=128),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="L1 服务层压测")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["all"],
        choices=["all", "low_latency", "high_throughput", "prefix_cache", "long_context", "mixed"],
    )
    parser.add_argument("--enable-fp8-kvcache", action="store_true")
    parser.add_argument("--enable-int8-kvcache", action="store_true")
    parser.add_argument("--disable-chunked-prefill", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--request-rate", type=float, default=0.0, help="Requests per second, 0 for a single burst")
    parser.add_argument("--output", type=str, default="l1_results.json")
    args = parser.parse_args()

    if args.request_rate < 0 or not math.isfinite(args.request_rate):
        parser.error("--request-rate must be finite and non-negative")
    if args.enable_int8_kvcache and (args.enable_fp8_kvcache or not args.disable_chunked_prefill):
        parser.error("INT8 KV benchmarks require --disable-chunked-prefill and FP8 disabled")
    scenarios = build_scenarios()
    bench = ServiceBenchmark(
        args.model,
        args.max_model_len,
        enable_chunked_prefill=not args.disable_chunked_prefill,
        enable_fp8_kvcache=args.enable_fp8_kvcache,
        enable_int8_kvcache=args.enable_int8_kvcache,
        enforce_eager=args.enforce_eager,
    )

    names = list(scenarios) if "all" in args.scenarios else args.scenarios
    results = []
    for name in names:
        for sc in scenarios[name]:
            results.append(bench.run(**sc, request_rate=args.request_rate))
    print_table(results)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {args.output}")


if __name__ == "__main__":
    main()
