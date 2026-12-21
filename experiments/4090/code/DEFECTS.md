# 缺陷清单：一份外部代码评审的逐条核对

> 触发：2025-12-05 收到一份外部 AI 评审（三张截图），指出压测器 `benchmarks/level1_service.py`
> 的三处缺陷。本文逐条核对：**哪条成立、影响哪些已发表数字、修了什么、没修什么**。
>
> 结论先行：**两条成立且是真的 bug，但都不影响已发表数字的结论方向；第三条成立且是我先发现的。
> 已写出可移植补丁 `patch_bench_fixes.py`，但没有把它打进 `code/engine/`（证物必须保持跑测时的样子）。**

| # | 评审的说法 | 核对结果 | 是否影响已发表数字 | 处理 |
|---|---|---|---|---|
| 1 | 泊松到达实现错误，且提交期引擎没跑 | **成立**（两个独立错误） | **不影响**：这条代码路径从未被执行 | 已写补丁 |
| 2 | `SCENARIOS` 里的 `random.randint` 在模块加载时求值 | **成立** | **有影响，可量化**：`high_throughput` 两条 arm 负载不同（±8%），但不足以解释 20–28% 的结论 | 已写补丁 |
| 3 | `ScenarioResult` 字段重复两遍 | **成立** | 无（dataclass 后者覆盖前者） | 已在 `MANIFEST.md` §5 记录 |

---

## 缺陷 1：泊松到达（成立，但从未被触发）

### 1a 到达时刻算错

```python
# level1_service.py:141-150
for idx, seq in enumerate(seqs):
    if request_rate > 0:
        delay = random.expovariate(request_rate) * idx      # ← 错
    else:
        delay = 0.0
    while time.perf_counter() - t_origin < delay:
        time.sleep(0.0005)
    metrics[seq.seq_id]["submit"] = time.perf_counter()
    scheduler.add(seq)
```

`expovariate(rate)` 给的是**平均间隔 1/rate 的随机间隔**，泊松过程的第 k 个到达时刻应当是
前 k 个间隔的**累积和**。写成 `× idx` 之后：

- 均值碰巧对（`E[delay_k] = k/rate`），所以"平均到达率"看起来没问题；
- 方差被放大 k 倍，且间隔随 k 线性增长 —— 它是一条"越来越稀疏的斜坡"，不是平稳过程。

实测（`bench_arrivals.py`，n=2000，rate=20/s）：正确实现的间隔变异系数 **1.015**（指数分布应为 1.0），
旧实现的间隔变异系数 **4351** —— 差三个数量级。

### 1b 提交与引擎循环不交错（这条更严重）

即便到达时刻算对了，`:141-150` 的提交循环也会**整体跑完**才进入 `:154` 的
`while not scheduler.is_finished()`。也就是：提交阶段引擎完全空转，所有请求先堆进
`scheduler.waiting`，然后引擎才开始处理 —— 引擎看到的不是"随时间陆续到达"，而是"一瞬间全到"。

### 为什么它不影响已发表数字

`request_rate` 在这条流水线上**没有任何入口**：

- CLI 没有 `--request-rate` 参数（`:275-291`：`--model` / `--max-model-len` / `--scenarios` /
  `--enable-fp8-kvcache` / `--enable-int8-kvcache` / `--disable-chunked-prefill` /
  `--enforce-eager` / `--output`）；
- 所有场景 dict 都不传 `request_rate`（默认 `0.0`）；
- `project/code/scripts/` 下 21 个脚本 grep `request-rate|request_rate|poisson|泊松` **零命中**。

所以 E1/E2/E3 全部跑的是闭环保留（`request_rate=0`，一次性全部提交），这条路径一次都没走。
**但代码是坏的，文档字符串还宣称支持它** —— 这是要修的。

### 修法（`patch_bench_fixes.py`）

1. 累积到达时刻：`t_k = t_{k-1} + Exp(rate)`（`_poisson_arrivals`）；
2. 提交与引擎循环交错：主循环改为 `while _pending or not scheduler.is_finished()`，
   每步开始前把已到期的请求 `add()` 进调度器；引擎空闲且无请求到期时小睡一下；
3. 顺手把 TTFT 的起算点改成**应当到达的时刻**（`t_origin + arrivals[i]`）而不是实际入队时刻 ——
   否则轮询延迟会把报文延迟藏掉，也就是评审提到的 coordinated omission。

纯函数版在 `bench_arrivals.py`，可本地单测（不需要 GPU）：

```
n=2000 rate=20: 平均间隔 50.820 ms (期望 50.000)
间隔变异系数 1.015 (指数分布期望 1.000)
旧实现 间隔变异系数 4351.136  → 旧版不是泊松
```

## 缺陷 2：场景输入长度在 import 时就算好了（成立，确有影响）

```python
# level1_service.py:248-260
"high_throughput": [
    dict(name="高吞吐-256并发",
         num_requests=256,
         input_lens=[random.randint(100, 512) for _ in range(256)],   # ← import 时求值
         output_len=128),
    ...
]
```

`SCENARIOS` 是模块级字典，导入即执行；而 `NANOVLLM_BENCH_SEED` 是在 `run()` 里
`random.seed(...)` 才生效 —— 对这两个列表**完全无效**。后果：`high_throughput` 场景的输入长度
每次进程启动都不同，且不受 seed 控制。

### 影响有多大（用实际数据量化）

从 `resume/measurements/p0/` 与 `resume/measurements/cap/` 的 JSON 里取出各 run 的 `avg_input_len`：

| 场景 | bf16/各预算实测 avg_input_len | 波动 |
|---|---|---|
| 高吞吐-256并发（短） | 296.3 / 305.3 / 305.8 / 307.0 / 311.1 / 315.1 / 315.9 / 319.4 | ±3.9% |
| 高吞吐-256并发长输出 | 536.6 / 537.0 / 550.7 / 556.1 / 557.4 / 562.1 / 570.9 / 579.1 | ±3.9% |

也就是说**两条 arm 跑的不是同一份负载**。逐对比看偏向哪边：

- E1（预算 1024 vs 4096，短）：4096 两条 arm 的输入比 1024 的短约 **3.5%** → 噪声**偏向 4096**，
  但结论是 +20% 吞吐，噪声解释不了；
- E1（长输出）：4096 的输入短约 **2.8%**，而 TTFT P99 从 20.3 s 降到 2.46 s（8×）——更解释不了；
- E3（bf16 vs int8，短）：int8 平均输入短 **0.8%**，结论 −28%；
- E3（bf16 vs int8，长输出）：int8 平均输入反而**长 1%**，结论 +20% —— 若按输入长度修正，真实增益更大。

**结论**：缺陷真实存在，误差棒应当更宽，但效应量（±4% 工作量）小于报告的 20–28%，
且没有系统性地制造结论方向。已发表数字可以用，但文档必须写明这一点（本文即为此）。

### 修法

场景里只写 `input_len_range=(100, 512)`，长度改为 `run()` 内按 seed 生成（`input_lens=None` 时）。
这样同一 seed 下两条 arm 拿到**逐条相同**的长度。

## 缺陷 3：`ScenarioResult` 重复字段（成立，早已发现）

5 行重复声明（`steps / prefill_steps / preempt_events / preempted_tokens / goodput_tps`），
根因是 `patch_p0.py` 的幂等守卫判的是 scheduler 里的 `MARK`，对 `level1_service.py` 永远为假，
重复执行就插两遍。**是我在建立复现链时先发现的**（见 `MANIFEST.md` §5），评审独立复现了同一结论，
可以算一次交叉验证。功能无影响（dataclass 后者覆盖前者），已修守卫，且 `code/engine/` 保留原样，
`verify_reproduce.py` 把这 5 行列为 `KNOWN` 白名单。

## 评审里我不采纳的部分

- 它说"AI 生成泊松到达时几乎总是写成先全部提交、后跑引擎"——描述对，但我们**在客户端那条链上没有这个问题**：
  `inference-infra-lab/bench/workload.py:74-76` 是 `t += rng.expovariate(qps) * 1000`（累积），
  `bench/runner.py:121-130` 是边睡边 `ex.submit(...)`，提交与处理天然交错（引擎是独立进程）。
  简历里写的"closed-loop 与 Poisson 两种到达模式"指的是客户端那条链，成立。
- 它没有说的一件事：`bench/metrics.py` 的 percentile 用**线性插值**，而引擎侧
  `level1_service.py:67-71` 用**整数索引**（`idx = min(int(len(arr)*p/100), len(arr)-1)`）。
  两边口径不同，跨链比较时必须先说明 —— 这是比它列的三条更容易在面试里被抓到的点。

## 变更与边界

- 新增 `code/tools/patch_bench_fixes.py`（幂等、可移植、`--selftest` 通过：语法 + 幂等 + 两处替换）；
- 新增 `code/tools/bench_arrivals.py`（纯函数，可单测）；
- **没有**把补丁打进 `code/engine/`：那是历史证据，改动它会让 `verify_reproduce.py` 的链 A/B 断裂；
- **没有**重跑实验：4090 实例已于 2025-11-05 22:31 关机。修复后的数字需要下次开机重测，
  预计 `high_throughput` 两条 arm 的差异会收敛，结论方向不变。
