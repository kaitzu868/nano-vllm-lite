<p align="center">
  <img src="docs/assets/logo.svg" width="180" alt="nano-vllm-lite">
</p>

# nano-vllm-lite · Single-GPU inference with Qwen3

[简体中文](README.md) · [Experiment guide](experiments/4090/README.md) · [Raw measurements](experiments/4090/data/raw/) · [Engine docs](docs/README.md)

This fork of [pzsacc/nano-vllm-lite](https://github.com/pzsacc/nano-vllm-lite) investigates two bottlenecks on a **24 GB RTX 4090 running Qwen3-0.6B**. It adds a configurable prefill budget, preemption and goodput counters, a Triton INT8 KV cache, and an SSE timing calibration experiment.

## RTX 4090 results

| Workload | Change | Result | Evidence |
|---|---|---|---|
| 256 requests × 512 output tokens | Prefill budget 1,024 → 4,096 | P99 time to first token (TTFT) **20.81 → 2.48 s** (−88.1%) | Single sweep [1024](experiments/4090/data/raw/budget_1024.json) / [4096](experiments/4090/data/raw/budget_4096.json) |
| Same workload, repeated runs | Prefill budget 1,024 → 4,096 | Goodput **1,297 → 2,401 tok/s**, preemptions persisted | [E2, two-run medians](experiments/4090/data/summary.csv) |
| 256 requests × 512 output tokens | BF16 → INT8 KV | Median preemptions **99 → 0**, throughput **5,003 → 6,020 tok/s** (+20.3%) | [E3, two-run medians](experiments/4090/data/summary.csv) |
| 256 requests × 128 output tokens | BF16 → INT8 KV | Zero preemptions in both arms, throughput **7,926 → 5,687 tok/s** (−28.2%) | [E3, two-run medians](experiments/4090/data/summary.csv) |

[Goodput](benchmarks/level1_service.py) counts output tokens from requests with TTFT ≤ 1 s and mean measured step time ≤ 50 ms, divided by total elapsed time. These measurements come from the engine loop. The [SSE calibration](experiments/4090/figs/fig3_p99_calibration.png) separately measures client timing error.

### Queueing and prefill

The [scheduler](nano_vllm/engine/scheduler.py) prioritizes decode, then shares a prefill budget across waiting requests. Raising the budget reduced steps containing prefill from 203 and 200 to 54 and 52 in two long-output runs. In the single sweep, P99 TTFT rose slightly to 2.51 s at 8,192 tokens.

![Prefill sweep and preemptions on RTX 4090](experiments/4090/figs/fig1_budget_sweep.png)

### KV capacity and decode cost

The [Triton kernel](nano_vllm/layers/int8_kv.py) stores separate per-token, per-head scales and dequantizes inside paged attention. The KV pool grew from 732 to 1,383 blocks (**1.89×**). Long-output throughput improved while P99 TTFT rose from 2.44 to 2.78 s. When BF16 already fit, INT8 reduced throughput.

Both KV runs disabled chunked prefill. GPU memory utilization was 0.90 for BF16 and 0.82 for INT8. The budget sweep used chunked prefill, so the gains come from separate configurations. Input lengths also varied across runs.

![KV capacity, throughput, request-level step time and preemptions](experiments/4090/figs/fig2_int8_kv.png)

Rebuild both charts and the 67-row CSV with `python experiments/4090/build_figs.py` after installing Matplotlib and a supported Chinese font. See the [experiment guide](experiments/4090/README.md) for GPU commands and measurement limits.

## Quick Start

Use Linux with a compatible NVIDIA GPU, CUDA toolkit and PyTorch. This example disables FP8 KV because the Triton version used in the 4090 experiments required SM90 for the relevant conversion.

```bash
python -m pip install -e ".[gpu]"
```

```python
from nano_vllm import LLM, SamplingParams

llm = LLM(model="/path/to/Qwen3-0.6B", enable_fp8_kvcache=False)
out = llm.generate(["Explain CUDA Graph"], SamplingParams(temperature=0.6, max_tokens=128))
print(out[0]["text"])
```

The [SSE example](examples/streaming_server.py) also needs the `.[server]` extras. Its engine uses the default FP8 KV setting. For the 4090 setup above, pass `enable_fp8_kvcache=False` to `AsyncLLMEngine` there too.

```bash
python -m pip install -e ".[server]"
python examples/streaming_server.py --model /path/to/Qwen3-0.6B --host 127.0.0.1 --port 8000
curl http://localhost:8000/v1/completions -H "Content-Type: application/json" \
    -d '{"prompt": "Hello", "max_tokens": 64, "stream": true}'
```

## Upstream documentation

The upstream RTX 5090 and 4080 Super results use different hardware and workloads. See the linked chapters for their original conditions.

<details>
<summary>View upstream 5090 and 4080 Super results</summary>

| Optimization | Metric | Value | Details |
|---|---|---|---|
| CUDA Graph | Decode TPOT (8 concurrent) | 36.30 → **3.90 ms** (9.3×) | [docs/01](docs/01-cuda-graph.md) |
| Prefix Caching | TTFT (90% hit rate) | **-67%**, throughput +78% | [docs/02](docs/02-prefix-caching.md) |
| Chunked Prefill | Mixed-load TPOT P99 | unbounded spikes → bounded | [docs/03](docs/03-chunked-prefill.md) |
| FP8 KV Cache | Capacity (4096 ctx) | 61 → **123 seqs** (2×) | [docs/04](docs/04-fp8-kv-cache.md) |
| Fused Add+RMSNorm | Op bandwidth | **3-4×** vs eager | [docs/05](docs/05-cuda-kernels.md) |
| End-to-end | Output throughput (256 conc., 4080S) | **2626 tok/s** | [docs/07](docs/07-benchmarks-5090.md) |

</details>

| Ch | Document | Content |
|---|------|------|
| 00 | [Architecture: modules and reading path](docs/00-architecture.md) | Data flow, dependencies, reading order |
| 01 | [CUDA Graph: eliminating decode kernel launch overhead](docs/01-cuda-graph.md) | Static capture/replay, memory cost |
| 02 | [Prefix Caching: content-addressed KV reuse](docs/02-prefix-caching.md) | Chained hashing, ref-count sharing |
| 03 | [Chunked Prefill: latency control under mixed load](docs/03-chunked-prefill.md) | Decode-first scheduling, budgeted chunks |
| 04 | [FP8 KV Cache: capacity vs throughput trade-off](docs/04-fp8-kv-cache.md) | Triton quantized store, when to enable |
| 05 | [CUDA Kernel: operator fusion and memory traffic](docs/05-cuda-kernels.md) | Fused Add+RMSNorm, Inplace RoPE |
| 06 | [Debugging: locating two silent bugs](docs/06-debugging-stories.md) | Root-cause analysis with green metrics |
| 07 | [Performance measurement: design and data](docs/07-benchmarks-5090.md) | 3-level benchmarking methodology |
| 08 | [Async engine: cancellation and incremental decoding](docs/08-async-engine.md) | Background-thread engine, UTF-8 handling |

## Profiling

```
L0 Correctness  pytest tests/                parity assertions
L1 Service      bench.py 1                   TTFT / TPOT / P99 / TPS / QPS
L2 Memory       bench.py 2                   footprint / KV capacity probe
L3 Kernel       bench.py 3                   torch.profiler / bandwidth / nsys
```

```bash
python -m benchmarks.bench 1 --model /path/to/model --scenarios mixed
python -m benchmarks.bench 2 --model /path/to/model
python -m benchmarks.bench 3 --tool bandwidth
```

Methodology and result interpretation: [docs/07](docs/07-benchmarks-5090.md).

## Tests

```bash
python -m pip install -e ".[dev]"
pytest tests/ -m "not gpu"   # CPU-only: scheduling / caching / decoding logic
pytest tests/                # full: CUDA Graph parity / kernel parity
```

Each test file header documents the regression it guards against.

## Upstream roadmap

- FlashInfer-backed FP8 decode (verified locally: runs and outperforms FP16)
- ZMQ-based multi-process engine (mirroring vLLM V1 EngineCore)
- Speculative Decoding (N-gram proposer)
- Expand model support (LLaMA / Mistral via MODEL_REGISTRY)

## Acknowledgements

- [pzsacc/nano-vllm-lite](https://github.com/pzsacc/nano-vllm-lite) — direct upstream
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) — the starting point and baseline of this project
- [vLLM](https://github.com/vllm-project/vllm) — architecture reference

## License

MIT
