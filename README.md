# nano-vllm-lite · Qwen3 单卡推理引擎

<p align="center">
  <b>简体中文</b> | <a href="README.en.md">English</a>
</p>

基于 [nano-vllm-lite](https://github.com/pzsacc/nano-vllm-lite) 的 Qwen3 推理引擎，支持离线批量生成和流式服务。上游提供分块预填充、分页缓存和 CUDA Graph。本分支新增[可调的全局预填充预算](nano_vllm/engine/scheduler.py)、[Triton INT8 分页解码](nano_vllm/layers/int8_kv.py)和[抢占与有效吞吐统计](benchmarks/level1_service.py)。

![CPU 调度请求并管理 KV 块，GPU 执行 Qwen3 前向计算并返回采样结果](docs/charts/fig1_system_architecture.png)

## 核心实测摘要

以下为 **RTX 4090 24 GB** 上的归档实测。Qwen3-0.6B 同时接收 256 个合成请求。[查看实现与验证范围](experiments/4090/OUTLINE.md)

| 实验 | 每请求输出 | 结果 |
|---|---:|---|
| 每步预填充预算从 1,024 提到 4,096 token | 512 token | 首 token 延迟 P99 从 20.81 s 降至 **2.48 s**，降低 88.1% |
| BF16 换为 INT8 KV，抢占从 99 次降至 0 次 | 512 token | 吞吐从 5,003 增至 **6,020 tok/s**，提高 20.3% |
| BF16 换为 INT8 KV，两组均无抢占 | 128 token | 吞吐从 7,926 降至 **5,687 tok/s**，降低 28.2% |

![四档预填充预算下的首 token 延迟，以及长短输出下的 BF16 与 INT8 吞吐](docs/charts/fig2_benchmarks.png)

预算扫描每档测一次，独立重复实验的 P99 中位数从 20.20 s 降至 2.46 s。KV 实验关闭分块预填充，取两轮中位数。长输出下 INT8 吞吐提高，但首 token 延迟 P99 从 2.44 s 升至 2.78 s。

两套 KV 配置的显存比例和输入长度有差异。当前版本已修正输入复现和重算计数，尚未在 4090 上重测。运行 `python scripts/check_results.py` 可从归档 JSON 复算上表，无需 GPU。[测量方法](experiments/4090/code/DEFECTS.md) · [实验与复现](experiments/4090/README.md)

## 项目结构

| 目录 | 内容 |
|---|---|
| [nano_vllm](nano_vllm/) | 调度器、KV 块管理、Qwen3 模型和 CUDA 算子 |
| [benchmarks](benchmarks/) | [服务压测](benchmarks/level1_service.py)记录抢占和有效吞吐，也提供显存分析与算子测试 |
| [experiments](experiments/4090/) | RTX 4090 实验报告、原始数据与复现脚本 |
| [docs](docs/README.md) | 引擎设计、实现细节与技术文档 |
| [scripts](scripts/) | [首页图表生成脚本](scripts/build_readme_charts.py) |
| [tests](tests/) | 调度、缓存、CUDA Graph 和算子正确性测试 |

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

基于 [pzsacc/nano-vllm-lite](https://github.com/pzsacc/nano-vllm-lite) 和 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)，架构参考 [vLLM](https://github.com/vllm-project/vllm)。[MIT 许可证](LICENSE)
