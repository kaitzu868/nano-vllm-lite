# 讲解大纲 —— 从"这是一把尺子"讲到"量化只在瓶颈时赚钱"

> 用途：**照着这份大纲能把项目讲 3 分钟、15 分钟、45 分钟**。
> 每一节都给了「讲什么 / 为什么这么讲 / 关键数据 / 对应文件」。
> 数字口径：单次运行、3 次中位数、2 次中位数会分别标注，不要混用。

---

## 0. 电梯稿（30 秒，背下来）

> "我在单卡 4090 上把 nano-vLLM 这个教学级推理引擎的测量链路重建了一遍：
> 先造假引擎标定客户端误差（P50 +2.3%、P99 +22%，本质是 ~2 ms 加性偏差），
> 再用它定位到一个调度缺陷——chunked prefill 的每步预算是写死的 `chunk_size`=1024，
> 而传统分支是 16384，差 16 倍；把预算放到 4096 后，256 并发长输出的 TTFT P99 从 20.8 s 降到 2.5 s。
> 最后我自己写了 int8 KV（Triton decode kernel 内就地反量化），容量 1.89×，
> 过载场景抢占 101→0、吞吐 +20%，但非过载场景 −28%——量化的收益完全取决于 KV 是不是瓶颈。"

**为什么这么讲**：开头就把"我改了什么"换成"我怎么知道它错了"，这是 infra 岗和调包岗的分界线。

---

## 1. 背景：被测对象到底是个什么东西

### 1.1 它有多小
- `nano-vllm-lite` ≈ 1.2k 行，一个 `Scheduler` + 一个 `ModelRunner` + `Attention` 三层；
- 单卡、单进程、无 TP、无 continuous batching 之外的调度策略；
- 三个上游优化：融合算子（CUDA 扩展 + Triton）、Chunked Prefill、FP8 KV 的 Triton decode。

### 1.2 为什么它值得被"测"而不是被"用"
它已经有 PagedAttention / prefix cache / CUDA Graph，**功能是全的**，但配置与默认值没有经过服务级验证。
小实现的默认值往往是"作者机器上刚好没出事"，不是"最优"——这就是可被测量的空间。

### 1.3 上游文档给的是什么
`docs/07-benchmarks-5090.md`：融合算子 3.3–4.4×、FP8 KV 容量 2.0×（61→123 seqs）、chunked prefill ~1.0×。
**全是单点最优值，没有收益边界**。我要补的正是这一块。

**对应文件**：`README.md`、`DESIGN.md` §1

---

## 2. 系统全景：一个请求是怎么流过去的

这一节必须能在白板上画出来，否则后面所有优化都是"背结论"。

### 2.1 四步流水线
```
add_request → Scheduler.waiting
   ↓ 每步
schedule() → (scheduled_seqs, has_prefill)
   ↓
model_runner.call("run", seqs, has_prefill)      # 28 层 Qwen3-0.6B 前向
   ↓
postprocess(token_ids)                            # 追加 token / 判完成 / 释放 block
```

### 2.2 前向里的 KV 写入点
- `qkv_proj` 之后拿到 `k, v`（形状 `[T, 8 KV heads, 128]`）；
- `store_kvcache(k, v, k_cache, v_cache, slot_mapping)` 把这一步的 K/V **散射**进 paged cache；
- `slot_mapping` 是"逻辑位置 → 物理槽位"，由 `block_table` 算出：
  `slot = block_id × block_size + offset`（`block_size = 256`）。

### 2.3 PagedAttention 一句话
**把 KV Cache 当成操作系统的分页内存**：逻辑上连续的上下文，物理上由 `block_table` 指向任意块。
好处：按需分配（不用预留 max_len）、块级复用（prefix cache）、无外部碎片。
代价：attention 里要做一次间接寻址（`block_table[block_idx]`），所以 kernel 必须把寻址编进循环。

### 2.4 Chunked Prefill 一句话
把长 prefill 切成多步，**让 decode 不被一个大 prefill 堵住**；每步给 prefill 一个 token 预算。
所以"预算"这个参数直接决定：一步能推进多少 prefill、TTFT 多快、单步多长、TPOT 抖不抖。

**对应文件**：`code/engine/scheduler.py`、`code/engine/attention.py:302-368`、`code/engine/model_runner.py:174-196`

---

## 3. L0：先证明尺子是准的（这一节是全场最加分）

### 3.1 为什么要造假引擎
真引擎的步长本身是变量，测出来的误差无法归因。假引擎的步长**已知**（5 ms），
因此"客户端测出来的 P99"与"真实 P99"的差就是**测量链路自己的误差**。

### 3.2 三个失真源（按发现顺序）
| 现象 | 根因 | 修法 |
|---|---|---|
| ITL 出现 0.009 ms / 48 ms 双峰 | `requests.iter_lines(chunk_size=512)` 底层 `HTTPResponse.read(512)` 会攒够 512 B 才返回 | 换 `http.client` + `readline()`，逐行读 SSE |
| 每 N 个 token 聚成一批 | TCP Nagle 合包 | `TCP_NODELAY` + `Accept-Encoding: identity` |
| 设计 5 ms 实测 15.3 ms | Windows 默认调度粒度 15.6 ms，`sleep(0.005)` 实际睡 15 ms | `timeBeginPeriod(1)` + 尾部忙等（窗口 ≤ 0.5 ms，否则 mock 自己被 CPU 打满） |

### 3.3 校准结论（两个实验）
- **加性偏差**：8 种尾部形态下，客户端 P99 比服务端真实 P99 高 +17%～+39%，但**绝对差稳定在 ~2 ms**。
  真实尾 5 ms 时偏 +39%，40 ms 时只偏 +3%——所以"偏差百分比"没有意义，**要说加性常数**。
- **样本量**：尖峰 1% 的场景下，n=32/64/128/256/512 的 P99 估计最大/最小差 3.2–6.3×。
  为什么？`percentile` 用的是整数索引 `idx = int(n × p/100)`，n=68 时 p99 落在第 67 个元素——
  **本质是第二大值**；样本里有没有落进那个尖峰，决定你报 5 ms 还是 40 ms。
  要稳分辨比例 p 的尾部，需 `N ≥ 100/p`。

**怎么讲**：这一段的作用不是炫技，而是告诉面试官"我知道我的每个数字误差多大"。
绝大多数候选人的 P99 是黑盒，你的不是。

**对应文件**：`code/client/`（client / mock_server / calibrate_p99）、`figs/fig3_p99_calibration.png`

---

## 4. E1：预算扫描（项目的主结论）

### 4.1 假设从哪来
读 `scheduler.py` 时看到两段并列的代码：

```python
# _schedule_chunked() Phase 2      → 预算 = chunk_size（默认 1024）
prefill_budget = self.chunk_size
while self.waiting and len(scheduled_seqs) < self.max_num_seqs and prefill_budget > 0:
    seq.num_scheduled_tokens = min(uncomputed_tokens, prefill_budget)
    prefill_budget -= seq.num_scheduled_tokens        # 全局递减 ⇒ 每请求上限形同虚设

# _schedule_traditional()          → 预算 = max_num_batched_tokens（默认 16384）
remaining = self.max_num_batched_tokens - num_batched_tokens
```

两个分支的"每步能推进多少 prefill token"差 **16 倍**，而 chunked 分支的 Phase 1 又是 decode 严格优先
（`while running_seqs: seq.num_scheduled_tokens = 1`），于是：**并发越高，prefill 越饿**。

### 4.2 实验设计
- 变量：预算 1024 / 2048 / 4096 / 8192，对照 = 传统调度（16384）；
- 场景：混合（64 短 + 4 长）、256 并发、256 并发×长输出；
- 固定：Qwen3-0.6B、BF16、seed=42、max_model_len=4096。

### 4.3 数据（单次运行，`data/raw/budget_*.json`）
| 场景 | 1024 | 2048 | 4096 | 8192 | 传统 |
|---|---|---|---|---|---|
| 混合 TTFT P99 (ms) | 425.5 | 286.2 | **246.6** | 277.0 | 283.4 |
| 混合 吞吐 (tok/s) | 5256 | 5673 | **5890** | 5885 | 5600 |
| 256 并发 TTFT P99 | 2555.8 | 1576.1 | **1235.3** | 1372.3 | 1307.2 |
| 256 并发 吞吐 | 6858 | 8125 | **8520** | 8033 | 8013 |
| 长输出 TTFT P99 | **20815** | 3173.2 | **2481.7** | 2511.6 | 2429.4 |

### 4.4 怎么解释拐点在 4096
- 预算小 → 每步推进少 → 长 prompt 要很多步才轮到 → TTFT 爆；
- 预算大 → 单步变长 → decode 被夹在中间等 → **TPOT P99 上升**（27.74 → 30.57）；
- 而且大 prefill 一次占走 KV 块 → 抢占变多 → 吞吐回落。
**所以这不是"越大越好"，是一个双目标折中，4096 是这台机器这个模型上的折中点。**

**对应文件**：`figs/fig1_budget_sweep.png`、`code/tools/patch_knobs.py`

---

## 5. E2：把"为什么"钉死 —— 抢占计数 + goodput

### 5.1 E1 的两个软肋
1. 单次运行，P99 样本量只有 68/256；
2. 只报了吞吐和延迟，没报"多少请求真的达标"。

### 5.2 补什么
- Scheduler 里加计数器：`step_count / prefill_steps / preempt_count / preempted_tokens`；
- 场景扩到 520 请求；主场景 3 次重复取中位数（变异系数 2.71%）；
- 加 **goodput**：TTFT ≤ 1 s 且平均 TPOT ≤ 50 ms 的请求所产 token / 观测跨度。

### 5.3 核心数据
- 68 请求混合：TTFT P99 **412.7 → 238.7 ms（−42.2%）**，吞吐 5298 → 5781（+9.1%）；
- 256 并发：TTFT P99 2625 → 1412 ms，吞吐 6726 → 8070，goodput **2943 → 5942**；
- 256 并发长输出：TTFT P99 **20.3 s → 2.46 s（−88%）**，goodput **1297 → 2401（+85%）**，达标率 26% → 46%；
- **占抢 86（预算 1024）→ 94（预算 4096），几乎不变**。

### 5.4 一句话结论（背下来）
> **"抢占是容量约束，延迟是预算约束。"**
> 预算是把等待时间挪走，不是把计算变快——端到端 21.5 s → 20.9 s（−3%）就是证据。

**为什么这条值钱**：它解释了"为什么吞吐只涨 9% 而 P99 降 42%"——因为你优化的是**排队**，不是 FLOPs。

**对应文件**：`code/tools/patch_p0.py`、`data/raw/p0/*.json`、`DESIGN.md` §3 E2

---

## 6. E3：INT8 KV —— 自己写一个 kernel，然后诚实地说它不划算

### 6.1 动机：容量账
- 112 KiB/token × 256 并发 × 2048 上下文 ≈ **29.4 GiB**，池子只有 **20.0 GiB** → 缺 1.47×；
- 只要 KV 减半就能装下 → 抢占消失 → 这才是"容量类优化"的适用场景。

### 6.2 量化数学（30 秒讲完）
对称 per-token per-KV-head：
`s = max|x| / 127`，`q = round(x/s)` 夹到 [-127,127]，反量化 `x̂ = q · s`。
误差上界 `s/2 = max|x|/254`——相对于该 token 该 head 的最大分量，量化噪声 < 0.4%。
存储：每 token 每层 `2(K,V) × 8 heads × (128 B 数据 + 2 B scale) × 28 层 ≈ 57 KiB`（BF16 是 112 KiB）。

### 6.3 Decode kernel 里做了什么（这是唯一需要画图的部分）
1. 按 `block_table` 逐块取物理块号 → `slot = block × 256 + offset`；
2. 以 BLOCK_N=64 为一组，`load int8 → to(fp32) → × scale`（**就地反量化，不落地 bf16 副本**）；
3. 与 q 做点积 → `qk × softmax_scale`；
4. **online softmax**：`m_new = max(m_i, max(qk))`；`alpha = exp(m_i − m_new)`；
   `l_i = l_i·alpha + Σexp(qk − m_new)`；`acc = acc·alpha + p @ v`；
5. 最后 `acc / l_i`，cast 回 q 的 dtype。
   —— 一趟扫完，不需要把整条上下文物化到 HBM，这就是"分块 + online softmax"的意义。

### 6.4 A/B 结果（两条 arm 都关 chunked prefill，只差 KV 精度，各 2 次取中位数）
| | BF16 | INT8 |
|---|---|---|
| KV 池 | 732 blocks / 20.0 GiB | 1383 blocks / 18.9 GiB（**1.89×**） |
| 过载（256×512） | 抢占 101/97，5003 tok/s，goodput 1631 | **抢占 0/0，6020 tok/s（+20.3%），goodput 1999** |
| 非过载（256×128） | 7926 tok/s | 5687 tok/s（**−28.3%**） |
| 低时延 8 并发 | 1627/1566/674 | 1113/896/491（−32/−43/−27%） |
| TPOT P99 | 23.7 / 33.0 ms | 35.4 / 36.7 ms |

### 6.5 为什么非过载会亏
decode 单步从 4.9 ms 变 7.2–8.9 ms。两个可能成分：
① 我的 Triton kernel 不如 flash-attn（无 split-K、无 warp 特化）；
② 每层每步 `quantize_kv` 的 6 次 kernel launch（28 层 ≈ 168 次/步）。
**没有做 nsys 拆分，所以只能说"慢 1.5×"，不能说各占多少**——这句话一定要主动说。

### 6.6 结论句（背下来）
> **"KV 量化不是通用加速手段，它买的是把容量边界往外推；KV 装得下的时候，它只带来代价。**
> **这也解释了为什么上游在 5090 上 FP8 KV 容量 2× 但吞吐只有 0.15×。"**

**对应文件**：`code/engine/int8_kv.py`、`code/tools/patch_int8.py`、`figs/fig2_int8_kv.png`

---

## 7. 三张图怎么读（面试时可以直接投屏）

| 图 | 讲什么 | 一句话 |
|---|---|---|
| `fig1_budget_sweep.png` | (a) TTFT P99 (b) 吞吐 (c) TPOT P99 (d) 抢占次数 | "b 和 c 反向，所以 4096 是折中；d 几乎平，所以抢占归容量管" |
| `fig2_int8_kv.png` | (a) 容量 (b) 吞吐 (c) TPOT (d) 抢占 | "b 里两根柱子方向相反，这就是收益边界" |
| `fig3_p99_calibration.png` | 左：8 种尾部形态；右：5 档样本量 | "左图证明偏差是加性常数，右图证明小样本 P99 不可信" |

---

## 8. 三层讲法的时间分配

| 时长 | 讲什么 | 不要讲 |
|---|---|---|
| **3 分钟** | §0 电梯稿 + 一个数字（20.8 s → 2.5 s） + 一个反直觉（非过载 −28%） | 任何代码 |
| **15 分钟** | §2 系统全景（白板画流水线）→ §4 E1（讲代码那 6 行）→ §6.4 那张 A/B 表 | 校准实验、工程坑 |
| **45 分钟** | 加 §3 L0 校准、§5 抢占/goodput、§6.3 kernel 逐行 | 无 |

**白板上最值钱的那 30 秒**：
> "预算在循环里是**全局递减**的，所以 `min(uncomputed_tokens, prefill_budget)` 算出来的
> 单请求上限形同虚设——这个调度器里根本没有 per-request 的 chunk 语义，只有一个整步预算。"

---

## 9. 高频追问（15 条，附标准答案要点）

1. **"3.09× 的基线是什么？"** → eager 分离实现（非 torch.compile），且逐档非单调：1024/4096/16384/65536 = 3.55/1.29/2.35/3.09×。
2. **"为什么 4096 token 只有 1.29×？"** → 该档 tensor 已能打满 SM，eager 的 launch 开销被摊薄，融合只省一次 HBM 往返，理论上限 2×。
3. **"你的 kernel 还是上游的？"** → 融合算子是上游仓库自带（CUDA 扩展 + Triton），我做的是**逐档归因**和口径修正；int8 decode kernel 是我写的。
4. **"P99 可信吗？"** → 先答校准结论（~2 ms 加性偏差），再答样本量（N ≥ 100/p），最后说用 3 次重复 + 520 请求缓解。
5. **"为什么吞吐只涨 9%，P99 却降 42%？"** → 优化的是排队，不是 FLOPs；端到端 −3%。
6. **"int8 为什么不用 per-channel K + per-token V？"** → KIVI 的做法，精度更好但 kernel 要两套 scale 布局；下一步。
7. **"为什么 int8 必须关 prefix cache？"** → prefill 命中前缀要读 paged cache，当前是 `k_cache.to(q.dtype)` 整块反量化，20→40 GiB 直接 OOM；正解是 gather + 反量化的 varlen attention。
8. **"int8 和 chunked prefill 能一起用吗？"** → 本版不能，原因同上（任何 chunked prefill 都带 `block_tables`）。
9. **"为什么两条 arm 都关 chunked prefill？"** → 控制变量：让 KV 精度成为唯一差异；代价是丢掉了 E1 的收益，所以两组实验要分开看。
10. **"抢占为什么没随预算变？"** → 抢占由块数决定（29.4 GiB 需求 vs 20.0 GiB 池 = 1.47×），预算只改"谁先跑"。
11. **"goodput 的 SLO 怎么定的？"** → TTFT ≤ 1 s、平均 TPOT ≤ 50 ms，来自聊天/Agent 类交互的经验阈值；改阈值结论方向不变（可重算）。
12. **"为什么不用 vLLM / SGLang 做对比？"** → 单卡 0.6B 上它们的绝对性能不是重点，我想测的是"默认配置合不合理"；横比是 P3。
13. **"这优化能推广到别的模型吗？"** → 预算缺陷是调度器结构性的，与模型无关；但拐点位置与模型/卡有关，要在目标机器上重扫。
14. **"你最大的失误是什么？"** → 一开始直接采信上游文档的 3.3–4.4× 和 FP8 容量 2×，后来发现口径不同；应该先做 L0 校准。
15. **"如果重做一次？"** → 先写 benchmark 再读代码；样本量一次配够；nsys 从第一天就开。

---

## 10. 不足与下一步（主动说，别等问）

| 不足 | 影响 | 下一步 |
|---|---|---|
| P99 仍是小样本 | 68 请求的 P99 = 第 2 大值 | 样本量 500+、按输入长度分桶报 P99 |
| decode 慢 1.5× 未拆分 | 说不清是 kernel 还是 launch | nsys 时间线，先融 `quantize+store` |
| 无抢占计数于 int8 实验的独立验证 | 只在过载场景看到 0 | 加压到 512 并发复现抢占→清零 |
| 单卡单模型 | 结论不能外推 | Qwen3-8B（144 KiB/token）、H100、vLLM 横比 |
| 无 DRAM 侧证据 | 图 2 缺"物理层省了多少流量" | nsys/CUPTI 采 `dram__bytes_read` |

---

## 附：文件与章节对照

| 章节 | 文件 |
|---|---|
| §2 系统全景 | `code/engine/scheduler.py`、`attention.py:302-368`、`model_runner.py:174-196` |
| §3 校准 | `code/client/*`、`figs/fig3_p99_calibration.png` |
| §4 E1 | `code/tools/patch_knobs.py`、`data/raw/budget_*.json`、`figs/fig1_budget_sweep.png` |
| §5 E2 | `code/tools/patch_p0.py`、`data/raw/p0/` |
| §6 E3 | `code/engine/int8_kv.py`、`code/tools/patch_int8.py`、`data/raw/cap/`、`figs/fig2_int8_kv.png` |
| 全部数字 | `data/summary.csv`（67 行） |
| 面试长文 | `../resume/interview/scheduler-case.md`、`p0-calibration.md`、`p0-preempt.md`、`p1-int8-kv.md` |
