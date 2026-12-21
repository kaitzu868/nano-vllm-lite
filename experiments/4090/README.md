# 推理引擎优化 · 原始数据与代码包

> 一句话：在单卡 RTX 4090 上给 nano-vLLM 重建了一套**能自证准确**的压测链路，
> 用它定位了一个把 prefill 预算写死成 `chunk_size` 的调度缺陷（TTFT P99 −88%），
> 并自己实现了 INT8 KV Cache，给出"量化只在 KV 是瓶颈时才赚钱"的收益边界。

## 先看这三样

| 文件 | 是什么 |
|---|---|
| `figs/fig1_budget_sweep.png` | 五档预算是怎么把 TTFT P99 从 20.8 s 压到 2.5 s 的（4 panel） |
| `figs/fig2_int8_kv.png` | INT8 KV 的 A/B：容量 1.89×、过载抢占 101→0、非过载 −28% |
| `figs/fig3_p99_calibration.png` | 先证明尺子准不准：客户端 P99 的 ~2 ms 加性偏差与样本量抖动 |

## 目录

```
project/
├── README.md             ← 你在这里
├── DESIGN.md             ← 整体方案：分层、三个实验、代码地图、复现步骤、已知边界
├── build_figs.py         ← 从 raw JSON 一键重画全部图 + 生成 summary.csv
├── figs/                 三张图（160 dpi）
├── data/
│   ├── summary.csv       67 行 tidy 数据：实验 / arm / 场景 / TTFT / TPOT / 吞吐 / goodput / 抢占
│   └── raw/              36 个原始 JSON（引擎直接 dump，未经加工）
└── code/
    ├── engine/           被改过的引擎源码（scheduler / model_runner / attention / int8_kv / level1_service）
    ├── tools/            幂等补丁脚本 + kernel 数值测试 + 环境 hack
    ├── scripts/          GPU 机器上跑的实验脚本（预算扫描 / P0 / int8 A/B / flash-attn 构建）
    └── client/           零第三方依赖的压测客户端 + 假引擎（用来校准测量链路）
```

## 三个数字

- **TTFT P99 20.8 s → 2.5 s（−88%）**：把每步 prefill 预算从写死的 1024 放到 4096，
  仅 256 并发 × 长输出这种"prefill 饥饿"场景才吃得满。
- **抢占 101 → 0**：INT8 KV 把池子从 187 k token 推到 354 k，过载场景的抢占直接消失，吞吐 +20%。
- **非过载 −28%**：KV 装得下的时候，int8 只带来 decode 单步 1.5× 的代价——
  所以它不是通用加速手段，这是这套数据里最值钱的一句话。

## 复现

```bash
D:\python.exe project/build_figs.py     # 只依赖 matplotlib，从 data/raw 重画三张图 + summary.csv
```

GPU 实验的完整步骤见 `DESIGN.md` §6（打补丁 → 三组实验 → 出图）。
历史面试材料在 `../resume/interview/`：`scheduler-case.md`（源码级案例）、
`p0-calibration.md`、`p0-preempt.md`、`p1-int8-kv.md`、`system-review.md`。
