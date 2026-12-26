<p align="center">
  <img src="docs/assets/logo.svg" width="180" alt="nano-vllm-lite">
</p>

# nano-vllm-lite · Qwen3 单卡推理优化

[English](README.en.md) · [4090 实验报告](experiments/4090/README.md) · [原始数据](experiments/4090/data/raw/) · [引擎文档](docs/README.md)

在 **RTX 4090 24 GB** 上运行 **Qwen3-0.6B**，256 个请求同时到达，首 token 延迟的 P99 为什么会超过 20 秒？把 KV Cache 压到 INT8，吞吐为什么有时上升、有时下降？

这个分支基于 [pzsacc/nano-vllm-lite](https://github.com/pzsacc/nano-vllm-lite)，新增了可配置的全局 Prefill 预算、抢占与有效吞吐统计、Triton INT8 KV 内核和客户端延迟校准实验。**首 token 排队时间长，先看每步能处理多少输入。生成过程中反复抢占，再看 KV 池够不够用。**

## RTX 4090 实验结果

| 实验与负载 | 对照组 → 实验组 | 观察结果 | 数据来源 |
|---|---|---|---|
| 每步 Prefill 预算，256 请求 × 512 输出 | 1,024 → 4,096 token | 首 token 延迟（TTFT）P99 从 20.81 s 降至 **2.48 s**，降低 **88.1%** | 单次扫描 [1024](experiments/4090/data/raw/budget_1024.json) / [4096](experiments/4090/data/raw/budget_4096.json) |
| 同负载重复测试 | 1,024 → 4,096 token | 达到延迟目标的吞吐从 1,297 增至 **2,401 tok/s**，两组仍有抢占 | [E2 两轮中位数](experiments/4090/data/summary.csv) |
| KV 过载，256 请求 × 512 输出 | BF16 → INT8 | 抢占中位数 **99 → 0**，输出吞吐 5,003 → **6,020 tok/s**（+20.3%） | [E3 两轮中位数](experiments/4090/data/summary.csv) |
| KV 够用，256 请求 × 128 输出 | BF16 → INT8 | 两组都没有抢占，输出吞吐 7,926 → **5,687 tok/s**（−28.2%） | [E3 两轮中位数](experiments/4090/data/summary.csv) |

以上为仓库归档的引擎内压测。有效吞吐只计入 TTFT ≤ 1 s 且请求平均步耗时 ≤ 50 ms 的请求。预算实验采用混合调度，KV 实验采用传统调度，**两项收益不能相乘**。完整条件见[实验方法](experiments/4090/README.md)。

### 首 token 延迟为何下降

[调度器](nano_vllm/engine/scheduler.py)先安排正在生成的请求，再让等待队列共享本步 Prefill 预算。原先所有请求合计只能处理 1,024 个输入 token。调到 4,096 后，长输出重复实验中，包含 Prefill 的步数从 203、200 降到 54、52。继续增至 8,192 时，单次扫描的 TTFT P99 回升到 2.51 s。

![四档 Prefill 预算与传统调度的首 token 延迟、吞吐、步耗时和抢占次数](experiments/4090/figs/fig1_budget_sweep.png)

### INT8 什么时候值得用

[INT8 内核](nano_vllm/layers/int8_kv.py)为每个 token 的每个 KV 头分别保存缩放因子，解码时在注意力内核中反量化。两组配置下，KV 池从 732 块扩至 1,383 块（**1.89×**）。长输出时消除了抢占，但 TTFT P99 仍从 2.44 s 升至 2.78 s。若首要目标是响应速度，还要单独核对延迟。

![BF16 和 INT8 的容量、输出吞吐、请求平均步耗时及抢占对照](experiments/4090/figs/fig2_int8_kv.png)

### 客户端看到的延迟

[模拟服务](experiments/4090/code/client/mock_server.py)按 5 ms 间隔发出 token，客户端测得间隔中位数 5.12 ms，P99 达到 6.10 ms。这个偏差属于流式传输和计时链路。上表直接驱动引擎，独立于客户端测量。[查看校准图](experiments/4090/figs/fig3_p99_calibration.png)

## 推理路径

```mermaid
flowchart LR
    A["离线请求 / SSE"] --> B["调度器"]
    B --> C["分块预填充或逐步解码"]
    C --> D["Qwen3 前向与采样"]
    D --> E["返回输出"]
    D -->|继续生成| B
    B <-->|分配与回收| F["KV 块管理"]
    F -->|页表| C
```

| 想看什么 | 代码入口 |
|---|---|
| 请求如何进入引擎、流式输出和取消 | [LLMEngine](nano_vllm/engine/llm_engine.py) · [AsyncLLMEngine](nano_vllm/engine/async_llm_engine.py) |
| 谁先运行，KV 不足时谁被抢占 | [Scheduler](nano_vllm/engine/scheduler.py) · [BlockManager](nano_vllm/engine/block_manager.py) |
| KV 显存如何分配，注意力如何读取 INT8 | [ModelRunner](nano_vllm/engine/model_runner.py) · [Attention](nano_vllm/layers/attention.py) · [Triton 内核](nano_vllm/layers/int8_kv.py) |
| 指标如何计算，哪些请求达到延迟目标 | [服务压测](benchmarks/level1_service.py) · [实验设计](experiments/4090/DESIGN.md) |

## 快速开始

在有 NVIDIA GPU、CUDA Toolkit 和兼容 PyTorch 的 Linux 环境中运行。示例显式关闭 FP8 KV，避开本次 4090 实验所用 Triton 版本的 FP8 转换限制。

```bash
python -m pip install -e ".[gpu]"
```

```python
from nano_vllm import LLM, SamplingParams

llm = LLM(model="/path/to/Qwen3-0.6B", enable_fp8_kvcache=False)
out = llm.generate(["介绍一下 CUDA Graph"], SamplingParams(temperature=0.6, max_tokens=128))
print(out[0]["text"])
```

流式服务见 [SSE 示例](examples/streaming_server.py)，需额外安装 `.[server]`。该示例沿用默认 FP8 KV 设置，复用上述 4090 环境时请在 `AsyncLLMEngine` 构造处同样传入 `enable_fp8_kvcache=False`。

```bash
python -m pip install -e ".[server]"
python examples/streaming_server.py --model /path/to/Qwen3-0.6B --host 127.0.0.1 --port 8000
curl http://localhost:8000/v1/completions -H "Content-Type: application/json" \
    -d '{"prompt": "Hello", "max_tokens": 64, "stream": true}'
```

## 上游引擎文档

以下各章保留上游 RTX 5090 和 4080 Super 的测量记录。硬件和负载不同，不能与本页的 4090 数据直接比较。

<details>
<summary>展开上游 5090 和 4080 Super 的指标</summary>

| 优化项 | 指标 | 数值 | 明细 |
|---|---|---|---|
| CUDA Graph | Decode TPOT（8 并发） | 36.30 → **3.90 ms**（9.3×） | [docs/01](docs/01-cuda-graph.md) |
| Prefix Caching | TTFT（90% 命中） | **-67%**，吞吐 +78% | [docs/02](docs/02-prefix-caching.md) |
| Chunked Prefill | 混合负载 TPOT P99 | 无界尖刺 → 有界可控 | [docs/03](docs/03-chunked-prefill.md) |
| FP8 KV Cache | 并发容量（4096 上下文） | 61 → **123 seqs**（2×） | [docs/04](docs/04-fp8-kv-cache.md) |
| Fused Add+RMSNorm | 算子带宽 | **3-4×** vs eager | [docs/05](docs/05-cuda-kernels.md) |
| 整机吞吐 | 256 并发输出吞吐（4080S） | **2626 tok/s** | [docs/07](docs/07-benchmarks-5090.md) |

</details>

| 章 | 文档 | 内容 |
|---|------|------|
| 00 | [架构总览：模块分层与读码路径](docs/00-architecture.md) | 数据流图、模块依赖、读码顺序 |
| 01 | [CUDA Graph：消除 Decode 阶段的 Kernel 启动开销](docs/01-cuda-graph.md) | 静态捕获/回放、显存代价 |
| 02 | [Prefix Caching：基于内容寻址的 KV Cache 复用](docs/02-prefix-caching.md) | 链式哈希、引用计数共享 |
| 03 | [Chunked Prefill：混合负载下的延迟控制](docs/03-chunked-prefill.md) | decode 优先调度、预算分块 |
| 04 | [FP8 KV Cache：容量与吞吐的权衡分析](docs/04-fp8-kv-cache.md) | Triton 量化写入、适用场景决策 |
| 05 | [CUDA Kernel：算子融合与访存削减](docs/05-cuda-kernels.md) | 融合 Add+RMSNorm、Inplace RoPE |
| 06 | [正确性调试：两个隐性 Bug 的定位过程](docs/06-debugging-stories.md) | 指标正常但输出错误的根因分析 |
| 07 | [性能测量：基准测试设计与实测数据](docs/07-benchmarks-5090.md) | 三层压测体系、测量方法 |
| 08 | [异步流式引擎：请求取消与增量解码](docs/08-async-engine.md) | 后台线程引擎、UTF-8 完整性 |

## 性能分析方法

```
L0 正确性    pytest tests/                断言优化后行为一致
L1 服务压测  bench.py 1                   TTFT / TPOT / P99 / TPS / QPS
L2 显存分析  bench.py 2                   组件占比 / KV 容量探针
L3 算子剖析  bench.py 3                   torch.profiler / 带宽对拍 / nsys
```

```bash
python -m benchmarks.bench 1 --model /path/to/model --scenarios mixed
python -m benchmarks.bench 2 --model /path/to/model
python -m benchmarks.bench 3 --tool bandwidth
```

分层定位逻辑与结果解读见 [docs/07](docs/07-benchmarks-5090.md)。

## 测试

```bash
python -m pip install -e ".[dev]"
pytest tests/ -m "not gpu"   # CPU 可运行：调度 / 缓存 / 解码逻辑
pytest tests/                # 全量：含 CUDA Graph parity / kernel parity
```

每个测试文件头部说明其防护的回归点。

## 上游路线图

- FP8 decode 接入 FlashInfer（本地已验证 FP8 KV decode 可运行且快于 FP16）
- ZMQ 进程化引擎（参照 vLLM V1 EngineCore 架构）
- Speculative Decoding（N-gram proposer）
- 扩展模型支持（LLaMA / Mistral 等通过 MODEL_REGISTRY 注册）

## 致谢

- [pzsacc/nano-vllm-lite](https://github.com/pzsacc/nano-vllm-lite) — 本分支的直接上游
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) — 本项目的起点与 baseline
- [vLLM](https://github.com/vllm-project/vllm) — 架构参照

## License

MIT
