"""Exercise the real scheduler on CPU with fixed model step times."""

import random
from types import SimpleNamespace

import pytest

from benchmarks import level1_service as service
from tests.test_chunked_prefill import make_config


class FakeRunner:
    def __init__(self):
        self.now = 0.0
        self.batches = []

    def call(self, method, scheduled, has_prefill):
        assert method == "run"
        assert len(self.batches) < 20, "scheduler failed to make progress"
        self.batches.append([list(seq.prompt_token_ids) for seq in scheduled])
        self.now += 0.04
        return [42] * len(scheduled)

    def sleep(self, delay):
        assert delay >= 0
        self.now += delay


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.delenv("NANOVLLM_PREFILL_BUDGET", raising=False)
    monkeypatch.setenv("NANOVLLM_BENCH_SEED", "42")
    runner = FakeRunner()
    monkeypatch.setattr(service, "time", SimpleNamespace(perf_counter=lambda: runner.now, sleep=runner.sleep))
    monkeypatch.setattr(service.torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(service.torch.cuda, "reset_peak_memory_stats", lambda: None)
    obj = service.ServiceBenchmark.__new__(service.ServiceBenchmark)
    obj.config = make_config(
        hf_config=SimpleNamespace(torch_dtype=service.torch.bfloat16),
        gpu_memory_utilization=0.9,
        enable_int8_kvcache=False,
        enable_fp8_kvcache=False,
    )
    obj.model_runner = runner
    return obj


def test_replayed_prefill_is_not_output(bench):
    # Both requests fill their first block. The first request then evicts the
    # second, whose 256-token prefix needs two steps to replay at budget 255.
    bench.config.num_kvcache_blocks = 2
    bench.config.chunk_size = 255
    r = bench.run("eviction", 2, [255, 255], 3)
    assert (r.steps, r.preempt_events, r.preempted_tokens) == (6, 1, 255)
    assert r.avg_output_len == 3
    assert r.output_tps == pytest.approx(6 / 0.24)
    assert r.tpot_avg_ms == pytest.approx(60)
    assert r.tpot_p99_ms == pytest.approx(80)
    assert r.goodput_tps == pytest.approx(3 / 0.24)


def test_budget_shared_across_requests(bench, monkeypatch):
    monkeypatch.setenv("NANOVLLM_PREFILL_BUDGET", "400")
    r = bench.run("budget", 3, [200] * 3, 1)
    assert r.prefill_budget == 400
    assert [len(batch) for batch in bench.model_runner.batches] == [2, 1]
    assert r.tpot_avg_ms == 0
    assert r.goodput_tps == r.output_tps


def test_seed_repeats_inputs_without_touching_global_rng(bench, monkeypatch):
    state = random.getstate()
    original = service.build_scenarios()["high_throughput"]
    assert original == service.build_scenarios()["high_throughput"]
    for _ in range(2):
        r = bench.run("replay", 2, [10, 30], 1)
        assert r.workload_seed == 42
    assert bench.model_runner.batches[0] == bench.model_runner.batches[1]
    assert random.getstate() == state
    monkeypatch.setenv("NANOVLLM_BENCH_SEED", "43")
    assert original != service.build_scenarios()["high_throughput"]


def test_arrivals_accumulate():
    gaps = iter([0.1, 0.3, 0.2])
    rng = SimpleNamespace(expovariate=lambda rate: next(gaps))
    assert service.arrival_offsets(4, 2, rng) == pytest.approx([0, 0.1, 0.4, 0.6])
    assert service.arrival_offsets(3, 0, rng) == [0, 0, 0]
    for rate in [-1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            service.arrival_offsets(2, rate, rng)


def test_arrivals_during_execution_and_idle(bench, monkeypatch):
    monkeypatch.setattr(service, "arrival_offsets", lambda *args: [0, 0.01, 0.2])
    r = bench.run("arrivals", 3, [20] * 3, 1, request_rate=10)
    assert [len(batch) for batch in bench.model_runner.batches] == [1, 1, 1]
    assert r.ttft_p99_ms == pytest.approx(70)
    assert r.output_tps == pytest.approx(3 / 0.24)


def test_invalid_budget_cannot_stall_scheduler(bench, monkeypatch):
    monkeypatch.setenv("NANOVLLM_PREFILL_BUDGET", "0")
    with pytest.raises(ValueError, match="NANOVLLM_PREFILL_BUDGET"):
        bench.run("invalid", 1, [8], 2)
