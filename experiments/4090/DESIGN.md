# 方案总览 — 在单卡 4090 上给 nano-vLLM 做一次「可复现」的推理优化

> [当前分支的复现命令与指标定义](README.md) · [数据汇总](data/summary.csv)

## 1. 上游实现与实验目标

被测对象是 `pzsacc/nano-vllm-lite`（基于 `GeeeekExplorer/nano-vllm` 的 ~1.2k 行教学实现），
它自带三个优化：融合算子（Add+RMSNorm、SiluAndMul）、Chunked Prefill 混合调度、
FP8 KV Cache 的 Triton 反量化 Decode。

本分支将调度预算和 KV 池容量分开测试，记录每个场景的延迟、吞吐和抢占次数，并用模拟服务校准客户端计时。

## 2. 实验分层

| 层 | 测什么 | 工具 | 产物 |
|---|---|---|---|
| **L0 客户端** | 测量链路本身的误差 | `code/client/`（零依赖 http.client SSE 客户端）+ 假引擎 `mock_server.py` | `figs/fig3_p99_calibration.png` |
| **L1 服务层** | TTFT / TPOT / 吞吐 / goodput / 抢占次数 | `code/engine/level1_service.py` | `data/raw/l1_*.json`、`budget_*.json`、`p0/`、`cap/` |
| **L2 显存层** | KV 池块数、每 token 开销、最大并发 | `benchmarks/level2_memory.py` | 20.02 GiB / 732 blocks / 112 KiB·token⁻¹ |
| **L3 算子层** | 融合 kernel 相对 roofline 的带宽利用率 | `code/scripts/bench_kernels.py` | 3.55/1.29/2.35/3.09×（1024/4096/16384/65536 token） |

模拟服务以 5 ms 间隔发出 token，客户端测得 P50 为 5.12 ms，P99 为 6.10 ms。该偏差只涉及客户端 ITL，L1 直接测量引擎内部耗时。

## 3. 三个实验

### E0 — 测量链路校准（先做，否则后面全是噪声）

| 项 | 设计 | 结论 |
|---|---|---|
| 客户端缓冲 | 假引擎定步长，对照服务端打点 | `requests.iter_lines` 会攒 512 B → ITL 出现 0.009/48 ms 双峰；改 `http.client` 逐行读后消失 |
| 尾部形态 | 8 种抖动（均匀/高斯/尖峰） | 客户端给尾部加的是**约 2 ms 的加性常数**：真尾 5 ms 时偏 +39%，40 ms 时只偏 +3% |
| 样本量 | 32/64/128/256/512 token | 尖峰 1% 场景下 P99 估计最大/最小差 3–6×；要稳分辨比例 p，需 N ≥ 100/p |
| 平台抖动 | Windows 定时器 | 默认调度粒度 15.6 ms，`sleep(0.005)` 实际睡 15 ms → `timeBeginPeriod(1)` + 尾部忙等，忙等窗口须 ≤ 0.5 ms，否则 mock 自己被 CPU 打满 |

[查看校准图](figs/fig3_p99_calibration.png)。客户端原始计时数据未随本仓库发布。

### E1 — 调度预算扫描（谁在决定 TTFT）

上游版本的 `_schedule_chunked()` 的 Phase 2 用 `prefill_budget = self.chunk_size`（默认 1024）作为
**整步**预算，而传统分支用 `max_num_batched_tokens`（16384）——两者差 16×，且这个预算不随 decode 数量变化。

| 变量 | 取值 |
|---|---|
| 每步 Prefill Token 预算 | 1024 / 2048 / 4096 / 8192 / 传统调度（16384） |
| 场景 | 混合（64 短 + 4 长）、256 并发、256 并发×长输出 |
| 固定 | Qwen3-0.6B、BF16、max_model_len=4096，seed=42 仅控制请求内容，输入长度另行随机生成 |

结果（`figs/fig1_budget_sweep.png`，`data/raw/budget_*.json`）：

- 混合负载 TTFT P99：425.5 → 246.6 ms（−42%），吞吐 5256 → 5890（+12%）；
- 256 并发：2555.8 → 1235.3 ms（−52%），吞吐 6858 → 8520（+24%）；
- 256 并发×长输出：**20815 → 2482 ms（−88%）**，吞吐 4870 → 5097（+4.7%）；
- 拐点在 **4096**：8192 时单步变长、KV 吃紧，TPOT P99 反而 27.74 → 30.57。

### E2 — 预算 × 重复 + 抢占计数（把「为什么」钉死）

E1 是单次运行，且 P99 样本量只有 68/256。E2 加了三件事：

1. `scheduler.py` 里加 `step_count / prefill_steps / preempt_count / preempted_tokens`（`:52`、`:225`）；
2. 场景扩到 520 请求，并加 goodput（TTFT ≤ 1 s 且平均 TPOT ≤ 50 ms 的请求所产 token / 跨度）；
3. 混合场景独立启动 3 次，每次连续运行两遍。256 并发场景独立运行 2 次。

256 并发长输出场景的抢占次数中位数为 86（预算 1024）和 93.5（预算 4096），两组仍有抢占（`fig1(d)`），
而 goodput 从 1297 → 2401（+85%）。容量账：29.4 GiB 需求 vs 20.0 GiB 池 = 1.47× 超额。

### E3 — INT8 KV：容量类优化的收益边界

**实现**（`code/engine/int8_kv.py`）：对称 per-token per-KV-head 量化（`s = max|x|/127`），
scale 存 fp16 按 slot 索引；decode 在 Triton kernel 内**就地反量化**，不落地 bf16 副本；
物理块寻址 + online softmax 全部在 kernel 里完成。

| | BF16 | INT8 |
|---|---|---|
| KV 池 | 732 blocks / 20.0 GiB | 1383 blocks / 18.9 GiB |
| 可容纳 token | 187 k | **354 k（1.89×）** |
| 过载场景（256×512） | 抢占 101/97，5003 tok/s | **抢占 0/0，6020 tok/s（+20.3%）** |
| 非过载（256×128） | 7926 tok/s | 5687 tok/s（**−28.2%**） |
| 低时延 8 并发 | 1627/1566/674 tok/s | 1113/896/491（−32/−43/−27%） |

结论：**KV 量化不是通用加速手段**，它买的是"把容量边界往外推"；
不抢占时它只带来 decode 单步 1.5× 的代价（我的 kernel 不如 flash-attn + 每层 `quantize_kv` 的 launch 开销，
两者未做 nsys 拆分）。这与上游在 5090 上"FP8 KV 容量 2×、吞吐 0.15×"的结论方向一致。

---

## 4. 代码地图

```
code/engine/            被改过的引擎（相对 nano-vllm-lite v0.4.0 的 diff）
  scheduler.py          :41 预算环境变量  :139 用全局预算  :225 抢占计数
  model_runner.py       :174-189 1 字节/元素的 KV 分配、:181 blocks 数、int8 cache + fp16 scale
  attention.py          :290 int8_enabled  :311 store  :334 prefill 守卫  :361 decode 分支
  int8_kv.py            :122 store_kvcache_int8  :141 custom_int8_decode_attention（Triton kernel）
  level1_service.py     :67 percentile  :213 抢占字段  :215 goodput
  config.py             enable_int8_kvcache / NANOVLLM_GPU_UTIL / prefill 预算
code/tools/             patch_*.py（幂等补丁）、test_int8.py（kernel 数值 + 端到端一致性）、scheduler_fixed.py
code/scripts/           在 GPU 机器上跑的实验脚本（run_l1 / sweep_budget / p0_suite / run_cap / run_int8 …）
code/client/            零依赖压测客户端 + 假引擎（metrics/workload/client/runner/sweep/plot/mock_server/calibrate_p99）
```

---

## 5. 如何根据指标选择配置

| 观察 | 先查什么 | 复测时同时记录 |
|---|---|---|
| 首 token 慢 | 每步共享的 Prefill 预算 | TTFT P99、含 Prefill 的步数、有效吞吐 |
| 长输出反复抢占 | KV 池的块数和每块容量 | 抢占次数、输出吞吐、首 token 延迟 |
| 短输出没有抢占 | 保留 BF16 对照组 | 平均步耗时与吞吐，单独剖析量化开销 |
| 客户端 token 到达间隔波动 | 用固定间隔模拟服务校准 | 服务端间隔与客户端 ITL 的分位数 |

## 6. 复现

参阅[仓库根目录运行命令](README.md)。归档环境为 RTX 4090、CUDA 12.1、PyTorch 2.3.0、Python 3.12、Transformers 4.51.3 和 FlashAttention 2.6.3。历史脚本依赖实验机的绝对路径，当前分支已经并入调度和 INT8 改动。

## 7. 已知边界

| 边界 | 说明 |
|---|---|
| int8 与 chunked prefill 互斥 | prefill 命中前缀要整块反量化（20 GiB→40 GiB OOM），本版直接 `raise`；两条 arm 都关 chunked prefill |
| int8 用 util=0.82 | scale 张量与 prefill 激活要余量，0.9 会 OOM；对 int8 是保守设置 |
| decode 慢 1.5× 未拆分 | 尚未分别测量反量化内核耗时和额外的启动开销 |
| P99 仍是小样本 | 68/256 请求的 P99 等于第 1/第 3 大值；用 520 请求与 3 次重复缓解，但不是根治 |
| 单卡单模型 | 没有 TP/多卡、没有第二个模型、没有 vLLM 横比 |
| 平台 | 所有 GPU 数据来自 RTX 4090（sm89）；4090 硬件支持 FP8，但上游 FP8 KV 的 Triton 转换路径要求 SM90，本实验因此改用 INT8；结论不能外推到 H100 |
