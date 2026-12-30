# nano-vllm-lite · Single-GPU Inference for Qwen3

<p align="center">
  <a href="README.md">简体中文</a> | <b>English</b>
</p>

A lightweight Qwen3 engine for batch generation and streaming. [Upstream](https://github.com/pzsacc/nano-vllm-lite) provides chunked prefill, paged caching and CUDA Graphs. This fork adds a [tunable global prefill budget](nano_vllm/engine/scheduler.py), [Triton INT8 paged decoding](nano_vllm/layers/int8_kv.py) and [preemption and goodput metrics](benchmarks/level1_service.py).

![The CPU schedules requests and manages KV blocks. The GPU runs Qwen3 and returns sampled tokens.](docs/charts/fig1_system_architecture_en.png)

## Benchmark highlights

Archived measurements on one **24 GB RTX 4090** with 256 concurrent synthetic requests to Qwen3-0.6B. [Implementation and validation scope](experiments/4090/OUTLINE.md)

| Experiment | Output per request | Result |
|---|---:|---|
| Prefill budget from 1,024 to 4,096 tokens per step | 512 tokens | P99 time to first token fell from 20.81 to **2.48 s** (−88.1%) |
| BF16 to INT8 KV, preemptions fell from 99 to 0 | 512 tokens | Throughput rose from 5,003 to **6,020 tok/s** (+20.3%) |
| BF16 to INT8 KV, no preemptions in either configuration | 128 tokens | Throughput fell from 7,926 to **5,687 tok/s** (−28.2%) |

![P99 latency across four prefill budgets and throughput by KV precision and output length](docs/charts/fig2_benchmarks_en.png)

The sweep used one run per budget. In the repeat runs, median P99 fell from 20.20 to 2.46 s as the budget increased. The KV comparison used two-run medians with chunked prefill disabled. With 512 output tokens, INT8 improved throughput but raised P99 time to first token from 2.44 to 2.78 s.

Memory settings and input lengths varied across KV configurations. The current benchmark fixes workload seeding and replay counting. New GPU results are pending. Run `python scripts/check_results.py` to verify the archived figures without a GPU. [Measurement changes](experiments/4090/code/DEFECTS.md) · [Experiment guide](experiments/4090/README.md)

## Repository layout

| Directory | Contents |
|---|---|
| [nano_vllm](nano_vllm/) | Scheduler, KV block manager, Qwen3 model and CUDA kernels |
| [benchmarks](benchmarks/) | [Service benchmarks](benchmarks/level1_service.py) for preemptions and goodput, memory analysis and kernel profiling |
| [experiments](experiments/4090/) | RTX 4090 reports, raw measurements and reproduction scripts |
| [docs](docs/README.md) | Engine architecture and implementation notes |
| [scripts](scripts/) | [README chart generator](scripts/build_readme_charts.py) |
| [tests](tests/) | Scheduling, caching, CUDA Graph and kernel correctness tests |

## Quick start

From the repository root, install on Linux with an NVIDIA GPU, the CUDA toolkit and a compatible PyTorch build.

```bash
python -m pip install -e ".[gpu]"
```

```python
from nano_vllm import LLM, SamplingParams

llm = LLM(model="/path/to/Qwen3-0.6B", enable_fp8_kvcache=False)
outputs = llm.generate(["Explain CUDA Graphs"], SamplingParams(max_tokens=128))
print(outputs[0]["text"])
```

The [streaming example](examples/streaming_server.py) also requires `.[server]`. On the tested RTX 4090 setup, pass `enable_fp8_kvcache=False` to `AsyncLLMEngine` as well.

Based on [pzsacc/nano-vllm-lite](https://github.com/pzsacc/nano-vllm-lite) and [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm), with architecture inspired by [vLLM](https://github.com/vllm-project/vllm). [MIT license](LICENSE)
