<p align="center">
  <img src="docs/assets/logo.svg" width="112" alt="nano-vllm-lite">
</p>

# nano-vllm-lite

[简体中文](README.md) · [Documentation](docs/README.md) · [Benchmarks](experiments/4090/README.md)

A lightweight Qwen3 inference engine for batch generation and streaming. This fork optimizes request scheduling and KV cache management on a single RTX 4090.

## Features

- [Chunked prefill](nano_vllm/engine/scheduler.py) prioritizes decode and lets you tune the global prefill budget per step.
- [INT8 KV caching](nano_vllm/layers/int8_kv.py) uses per-token, per-head scales and dequantizes inside a Triton paged attention kernel.
- [Service benchmarks](benchmarks/level1_service.py) track time to first token, preemptions and throughput within latency targets.

```mermaid
flowchart LR
    A["Batch / streaming"] --> B["Scheduler"]
    B --> C["Prefill / decode"]
    C --> D["Qwen3 + sampling"]
    D -->|Next token| B
    D --> E["Output"]
    B --> F["KV block manager"]
    F -->|Block tables| C
```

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

## Benchmarks

Qwen3-0.6B · RTX 4090 24 GB · 256 concurrent requests

| Comparison | Output per request | Metric | Change |
|---|---:|---|---:|
| Prefill budget 1,024 → 4,096 | 512 tokens | P99 time to first token, 20.81 → 2.48 s | **−88.1%** |
| BF16 → INT8 KV (99 → 0 preemptions) | 512 tokens | Throughput, 5,003 → 6,020 tok/s | **+20.3%** |
| BF16 → INT8 KV without preemption | 128 tokens | Throughput, 7,926 → 5,687 tok/s | −28.2% |

The budget sweep used one run per setting. The separate KV comparison used two-run medians with chunked prefill disabled. [Methodology, plots and reproduction steps](experiments/4090/README.md)

Based on [pzsacc/nano-vllm-lite](https://github.com/pzsacc/nano-vllm-lite) and [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm), with architecture inspired by [vLLM](https://github.com/vllm-project/vllm). [MIT license](LICENSE)
