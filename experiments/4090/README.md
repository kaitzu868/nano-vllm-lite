# RTX 4090 上的调度与 KV Cache 实验

[项目首页](../../README.md) · [原始 JSON](data/raw/) · [汇总 CSV](data/summary.csv) · [实验设计](DESIGN.md)

测试使用单张 RTX 4090 24 GB、Qwen3-0.6B 和合成请求。先用 E1 找到首 token 延迟变化最大的预算区间，再用 E2 检查抢占是否随之减少，最后用 E3 观察扩充 KV 池的收益和代价。

## E1 · 首 token 要等多久

256 个请求同时提交，每个请求目标输出 512 token，每档各跑一次。传统调度优先处理 Prefill，单列为对照。

| 每步 Prefill 预算 | TTFT P99 | 输出吞吐（tok/s） | 请求平均步耗时 P99 |
|---|---:|---:|---:|
| [1,024](data/raw/budget_1024.json) | 20.81 s | 4,870 | 35.51 ms |
| [2,048](data/raw/budget_2048.json) | 3.17 s | 5,162 | 35.32 ms |
| [4,096](data/raw/budget_4096.json) | **2.48 s** | 5,097 | 35.66 ms |
| [8,192](data/raw/budget_8192.json) | 2.51 s | 5,034 | 36.45 ms |
| [传统调度](data/raw/budget_traditional.json) | 2.43 s | 4,943 | 32.89 ms |

混合调度下，4,096 的首 token 尾延迟最低，2,048 的输出吞吐最高。默认预算仍取 `chunk_size`（1,024）。

![各档 Prefill 预算下的延迟、吞吐与抢占次数](figs/fig1_budget_sweep.png)

## E2 · 等待缩短后还有抢占吗

| 预算 | 两轮原始记录 | 含 Prefill 的步数 | 抢占次数 | TTFT P99 中位数 | 有效吞吐中位数 |
|---|---|---:|---:|---:|---:|
| 1,024 | [第一轮](data/raw/ht_1024_r1.json) / [第二轮](data/raw/ht_1024_r2.json) | 203 / 200 | 86 / 86 | 20.20 s | 1,297 tok/s |
| 4,096 | [第一轮](data/raw/ht_4096_r1.json) / [第二轮](data/raw/ht_4096_r2.json) | 54 / 52 | 94 / 93 | 2.46 s | 2,401 tok/s |

长输出场景中，增大预算缩短了排队时间，仍有请求因 KV 空间不足被抢占。换成 512 短加 8 长的混合请求，两档预算都没有抢占，TTFT P99 中位数分别为 4.58 s 和 4.60 s。每档有 3 次独立启动，每次连续执行两遍，不能把 6 条记录都视为独立重复。详见[重复实验脚本](code/scripts/p0_suite.sh)。

## E3 · 扩充 KV 池的代价

两组都关闭 Chunked Prefill，最大序列长度为 2,048。BF16 采用 0.90 显存比例，INT8 采用 0.82，给缩放因子和激活留出空间。[容量记录](DESIGN.md)中每块 256 token，732 块对应 187,392 个槽位，1,383 块对应 354,048 个槽位。

| 配置 | 256 × 128 吞吐 | 256 × 512 吞吐 | 长输出抢占次数 | 长输出 TTFT P99 |
|---|---:|---:|---:|---:|
| BF16 [第一轮](data/raw/bf16_high_throughput_r1.json) / [第二轮](data/raw/bf16_high_throughput_r2.json) | 7,926 tok/s | 5,003 tok/s | 101 / 97 | 2.44 s |
| INT8 [第一轮](data/raw/int8_high_throughput_r1.json) / [第二轮](data/raw/int8_high_throughput_r2.json) | 5,687 tok/s | 6,020 tok/s | 0 / 0 | 2.78 s |

吞吐和延迟均取两轮中位数，变化率用未舍入数据计算。过载时 INT8 吞吐提高 20.3%，首 token 尾延迟上升。短输出时吞吐下降 28.2%。显存比例和前缀缓存设置也有差异，这组结果反映两套配置在各自负载下的表现。

![BF16 与 INT8 的容量、吞吐、步耗时与抢占次数](figs/fig2_int8_kv.png)

## 归档指标与当前版本

本页数字使用[历史压测器](code/engine/level1_service.py)。[当前压测器](../../benchmarks/level1_service.py)在输出 JSON 中标记 metrics_version 2，保存种子、到达率、预算、缓存格式、可用块数、显存比例和前缀缓存开关。新版本按实际输出计数，TPOT 包含等待与重算。显存分配也已计入 INT8 缩放因子和图回放的填充槽位。尚未在 RTX 4090 上重测。[方法变更](code/DEFECTS.md) · [实现细节](OUTLINE.md) · [优化取舍](NARRATIVE.md)

### 如何读归档指标

- [归档压测器](code/engine/level1_service.py)直接调用调度器和模型。TTFT 从提交计到首次产生输出。TPOT 取每个请求已有输出时参与的调度步耗时平均值，再跨请求取 P99。它不包含请求未被调度的等待时间。
- 有效吞吐（Goodput）用满足 TTFT ≤ 1 s 且平均步耗时 ≤ 50 ms 的请求所计输出 token 数除以总时长。归档脚本在已有输出的请求重算时可能重复计步，例如 E1 的平均输出略超 512。表格沿用原始计数。
- 输入长度在模块加载时随机生成，早于 `NANOVLLM_BENCH_SEED` 生效。各轮具体样本有差异。重复实验报告各轮 P99 的中位数，未合并请求样本。
- [客户端校准图](figs/fig3_p99_calibration.png)测量 SSE 到达间隔。5 ms 固定步长下，客户端 P50 为 5.12 ms，P99 为 6.10 ms。该偏差不能直接从引擎内 TTFT 扣除。

## 从仓库根目录复现

### 无 GPU 核验

只需 Python 标准库即可核对首页数字。第一条命令核对数据，后两条命令需要安装测试依赖和引擎的基础依赖。

```bash
python scripts/check_results.py
python -m pip install -e ".[dev]"
python -m pytest tests/ -m "not gpu"
```

### 无 GPU 时重建图表

```bash
python -m pip install matplotlib
python experiments/4090/build_figs.py
python scripts/build_readme_charts.py
```

[绘图脚本](build_figs.py)从归档 JSON 重建图 1、图 2 和 67 行 CSV，容量块数取自实验设计。中文图表需要微软雅黑或黑体。图 3 来自独立客户端实验，缺少外部校准图时保留仓库中的版本。

### 在 GPU 上重新测量

先按[首页](../../README.md)安装 GPU 依赖。下面的命令使用当前版本，固定合成输入和到达计划。历史数据未保留逐请求输入，无法逐条恢复。以下 Bash 命令将新数据写到独立目录。当前分支已包含实验改动，无需运行历史补丁脚本。

```bash
MODEL=/path/to/Qwen3-0.6B
OUT=$(mktemp -d)
echo "$OUT"
export NANOVLLM_BENCH_SEED=42
for budget in 1024 2048 4096 8192; do
  NANOVLLM_PREFILL_BUDGET=$budget python -m benchmarks.level1_service \
    --model "$MODEL" --scenarios mixed high_throughput --output "$OUT/budget_$budget.json"
done
python -m benchmarks.level1_service --model "$MODEL" --scenarios mixed high_throughput \
  --disable-chunked-prefill --output "$OUT/budget_traditional.json"

for run in 1 2; do
  for budget in 1024 4096; do
    NANOVLLM_PREFILL_BUDGET=$budget python -m benchmarks.level1_service \
      --model "$MODEL" --scenarios high_throughput --output "$OUT/ht_${budget}_r$run.json"
  done
  NANOVLLM_GPU_UTIL=0.90 python -m benchmarks.level1_service --model "$MODEL" \
    --max-model-len 2048 --disable-chunked-prefill --scenarios high_throughput \
    --output "$OUT/bf16_high_throughput_r$run.json"
  NANOVLLM_GPU_UTIL=0.82 python -m benchmarks.level1_service --model "$MODEL" \
    --max-model-len 2048 --disable-chunked-prefill --scenarios high_throughput \
    --enable-int8-kvcache --output "$OUT/int8_high_throughput_r$run.json"
done
```

压测 CLI 默认关闭 FP8。直接调用 `LLM` 时，INT8 实验需设置 `enable_int8_kvcache=True`、`enable_fp8_kvcache=False` 和 `enable_chunked_prefill=False`。[配置](../../nano_vllm/config.py)会自动关闭前缀复用。当前 [Attention](../../nano_vllm/layers/attention.py) 不支持在 Prefill 中回读 INT8 分页缓存。

[原始脚本](code/scripts/)和[源码快照](code/engine/)保留了历史环境与路径。另有[实验记录](NARRATIVE.md)和[实现与验证](OUTLINE.md)供追溯。
