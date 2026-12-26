<p align="center">
  <img src="docs/assets/logo.svg" width="112" alt="nano-vllm-lite">
</p>

# nano-vllm-lite

[English](README.en.md) · [技术文档](docs/README.md) · [性能测试](experiments/4090/README.md)

面向 Qwen3 的轻量级推理引擎，支持离线批量生成与流式服务。本分支针对单张 RTX 4090 优化了请求调度和 KV Cache 管理。

## 核心特性

- [分块预填充](nano_vllm/engine/scheduler.py)优先调度解码请求，可按负载调整每步的全局 Prefill 预算。
- [INT8 KV Cache](nano_vllm/layers/int8_kv.py) 按 token 和 KV 头量化，在 Triton 分页注意力内核中完成反量化。
- [服务压测](benchmarks/level1_service.py)记录首 token 延迟、抢占次数和满足延迟目标的有效吞吐。

```mermaid
flowchart LR
    A["批量请求 / 流式请求"] --> B["调度器"]
    B --> C["预填充 / 解码"]
    C --> D["Qwen3 前向与采样"]
    D -->|继续生成| B
    D --> E["输出"]
    B --> F["KV 块管理"]
    F -->|页表| C
```

## 快速开始

在装有 NVIDIA GPU、CUDA Toolkit 和兼容版 PyTorch 的 Linux 环境中，从仓库根目录安装。

```bash
python -m pip install -e ".[gpu]"
```

```python
from nano_vllm import LLM, SamplingParams

llm = LLM(model="/path/to/Qwen3-0.6B", enable_fp8_kvcache=False)
outputs = llm.generate(["介绍一下 CUDA Graph"], SamplingParams(max_tokens=128))
print(outputs[0]["text"])
```

[流式服务示例](examples/streaming_server.py)需要额外安装 `.[server]`。在上述 4090 环境中，创建 `AsyncLLMEngine` 时同样传入 `enable_fp8_kvcache=False`。

## 性能测试

Qwen3-0.6B · RTX 4090 24 GB · 256 个并发请求

| 对照实验 | 每请求输出 | 指标 | 变化 |
|---|---:|---|---:|
| Prefill 预算 1,024 → 4,096 | 512 token | 首 token 延迟 P99，20.81 → 2.48 s | **−88.1%** |
| BF16 → INT8 KV，抢占 99 → 0 次 | 512 token | 吞吐，5,003 → 6,020 tok/s | **+20.3%** |
| BF16 → INT8 KV，均无抢占 | 128 token | 吞吐，7,926 → 5,687 tok/s | −28.2% |

预算扫描每档运行一次。KV 对照关闭分块预填充，取两轮中位数。两组实验独立进行。[实验条件、图表与复现命令](experiments/4090/README.md)

基于 [pzsacc/nano-vllm-lite](https://github.com/pzsacc/nano-vllm-lite) 和 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)，架构参考 [vLLM](https://github.com/vllm-project/vllm)。[MIT 许可证](LICENSE)
