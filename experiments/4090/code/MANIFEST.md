# MANIFEST —— 这些代码是从哪来的、是不是真的跑过

> 结论先说：**`code/engine/`、`code/tools/`、`code/scripts/` 里的文件，是从 GPU 机器上拉回来的字节级副本**，
> 不是事后重写、也不是"示意代码"。下表给了 SHA-256，可以与 `resume/measurements/patches/cap_bundle/int8_bundle.tgz` 对照。

---

## 1. 出处与时间

| 项 | 值 |
|---|---|
| 机器 | AutoDL 容器，NVIDIA RTX 4090 24 GB（driver 595.71.05，sm_89） |
| 仓库路径 | `/root/autodl-tmp/work/nano-vllm-lite/` |
| 拉取方式 | 打完全部补丁、跑完全部实验后，`tar czf /root/int8_bundle.tgz` 打包下载 |
| 本地包 | `resume/measurements/patches/cap_bundle/int8_bundle.tgz`（22,443 B） |
| 实例状态 | 已关机（2025-11-05 22:31，ssh 退出码 255 表示连接被远端关闭） |

## 2. 字节级校验（10 个关键文件）

把本地 `project/code/` 里的文件与包里解出的同名文件做 SHA-256 对比，**全部一致**：

| 包内路径 | 本地路径 | 字节 | SHA-256 |
|---|---|---|---|
| `nano_vllm/layers/int8_kv.py` | `engine/int8_kv.py` | 6255 | `e0e266d97d9c6a8a2cb2ece211db0380d7b598a06d9a46c1bc8e97dc0995db38` |
| `nano_vllm/layers/attention.py` | `engine/attention.py` | 12958 | `ff61bf5395bc6f56b26118d0fccf56a29987aa08c60bae2fce4ad6b6b519fd11` |
| `nano_vllm/config.py` | `engine/config.py` | 2939 | `765a92f335a29d17b386b336ce2d3846468cf9f34495a4fbc252c45873205213` |
| `nano_vllm/engine/model_runner.py` | `engine/model_runner.py` | 18367 | `9fbb3d18e6ece63039c12cbca60f6647c7200dd92020a43a5226b11703b8826e` |
| `nano_vllm/engine/scheduler.py` | `engine/scheduler.py` | 9902 | `77e93268ff5a2583323524bb9bce8134b894e28dfe5644728e4866ceef832f18` |
| `benchmarks/level1_service.py` | `engine/level1_service.py` | 11730 | `f94e1c0eda8a95ed694c828042eb71e749402b1636c3f68ef3e56619cc1cccf9` |
| `root/test_int8.py` | `tools/test_int8.py` | 6186 | `72ada41a9a4b14ab059c10cad1a941b44c91c57ad78ac047ac213eaed38ca212` |
| `root/run_cap.sh` | `scripts/run_cap.sh` | 1442 | `c83c47e77024859c973dfc0c6c0a87de3fee7c13ecd8d25c428e9bfe2361a378` |
| `root/patch_int8.py` | `tools/patch_int8.py` | 10694 | `e49597cfa8e891cc1801185d321bc90d462708d3d3105e0818f5f2b79655551c` |
| `root/patch_util.py` | `tools/patch_util.py` | 681 | `38c61c7fedc9929079e2efdc3bcd752813b6b3db1d352296be01d4df9ce0cd8` |

> 复算命令（PowerShell）：
> ```powershell
> Get-FileHash project\code\engine\scheduler.py -Algorithm SHA256
> ```

## 3. 包里有什么（53 个文件 / 1.35 MB）

| 目录 | 数量 | 内容 | 是不是"真跑过的" |
|---|---|---|---|
| `code/engine/` | 6 | 打过补丁的引擎源码 + 压测器 | **是**，字节级副本 |
| `code/tools/` | 9 | 4 个补丁脚本、单测、可移植化、复现校验 | **是**，在服务器上执行过 |
| `code/scripts/` | 21 | 每次实验的 .sh + 2 个 py | **是**，nohup 跑的就是它们 |
| `code/client/` | 15 | 零依赖压测客户端、假引擎、配置 | **否**，在本地 Windows 跑（原在 `inference-infra-lab/`） |
| `code/upstream/` | 1 | 上游纯净快照 tar.gz（未打补丁，1.2 MB） | **是**，补丁的输入 |

## 4. 包里**没有**什么，以及为什么

| 缺失 | 大小 | 为什么没放 | 怎么补 |
|---|---|---|---|
| ~~上游仓库未改动的部分~~ | ~~约 1 MB~~ | **已补**：`code/upstream/nano-vllm-lite-upstream.tar.gz`（未打补丁的原始快照） | 无需补，直接解压 |
| `flash_attn_2_cuda*.so`（源码编译产物） | 311 MB | 机器相关二进制，不可移植 | `code/scripts/build_fa4.sh`（35 分钟） |
| 两个 CUDA 扩展 `.so` | 约 1 MB | 同上 | `python setup.py build_ext --inplace` |
| 原版文件备份 `*.i8bak` / `*.p0bak` | 约 40 KB | 有了上游快照 + 补丁脚本，原版可重建 | 解压 `code/upstream/` 即得原版 |
| 训练/压测日志 | 数十 KB | 结论已进 `data/`，日志只是过程 | — |

## 5. 复现链验证（这才是关键证据）

光说"这份是真的"没有意义。真正的验证是**从上游重新造一遍，看能不能造出同样的字节**：

```powershell
python project\code\tools\verify_reproduce.py
```

它做四件事：解压 `code/upstream/` 到临时目录 → 依次执行四个补丁脚本（用 `NVL_ROOT` 指向临时目录）
→ 与 `code/engine/` 逐文件比对 → 打印结果并返回退出码。

实测输出（2025-12-05）：

```
SAME     nano_vllm/config.py                    -> config.py
SAME     nano_vllm/engine/scheduler.py          -> scheduler.py
SAME     nano_vllm/engine/model_runner.py       -> model_runner.py
SAME     nano_vllm/layers/attention.py          -> attention.py
SAME     nano_vllm/layers/int8_kv.py            -> int8_kv.py
KNOWN    benchmarks/level1_service.py           -> level1_service.py  (多 5 行重复字段声明)

结论：5 个逐字节一致，1 个仅含已知残留，0 个异常
```

两处**故意的宽容**，都写进了脚本注释：

1. **换行符**：在 Windows 上重跑补丁脚本会把文件写成 CRLF，服务器上是 LF。比对前统一成 LF。
2. **5 行重复声明**：服务器上 `patch_p0.py` 被执行过两次，`ScenarioResult` 里多了 5 行重复字段
   （`steps / prefill_steps / preempt_events / preempted_tokens / goodput_tps`，dataclass 后者覆盖前者，无功能影响）。
   这是**已定位的 bug**：`patch_p0.py` 的幂等守卫检查 `MARK` 常量，而 `MARK` 只写进了 `scheduler.py`，
   `level1_service.py` 的守卫永远为假 → 重复执行就插两遍。**已在 `patch_p0.py` 修正为检查 `goodput_tps`。**

> 换句话说：`code/engine/` 是服务器上的原样（SHA 见 §2），而"上游 + 补丁"能重新造出它（差 5 行冗余声明）。
> 两条链都闭合，所以这些文件既**确实跑过**，也**不是事后手改的**。

## 6. 一个**必须承认**的复现漏洞

上游仓库是 **2025-11-04 从 `ghproxy.net` 下载的 main 分支 tarball**（`nano-vllm-lite` 的 `pyproject` 里版本号是 `0.4.0`），
**没有记录 git commit hash**（tarball 不含 `.git`）。

后果：如果上游 main 在这之后有破坏性改动，重跑可能行为不同。
影响评估：本项目的每条结论都依赖"当前这份代码的默认值"（`chunk_size=1024`、`max_num_batched_tokens=16384`），
而 `code/engine/config.py` 已经把当时的默认值固定在包里，可以作为对照基准。

修法（下次）：`git clone` + `git rev-parse HEAD` 记进 README，或直接用 `git archive` 下载。

## 7. 完整复现步骤

```bash
# 1. 上游（二选一：从包里解，或重新 clone）
tar xzf code/upstream/nano-vllm-lite-upstream.tar.gz && cd nano-vllm-lite
export NVL_ROOT=$PWD

# 2. 环境（Ubuntu 22.04 / CUDA 12.1 / torch 2.3.0 / Python 3.12）
bash <本包>/code/scripts/bootstrap.sh          # 装依赖 + 下模型
bash <本包>/code/scripts/build_fa4.sh          # 编译 flash-attn（约 35 min，MAX_JOBS=10）
bash <本包>/code/scripts/install_fa.sh         # 拷进 site-packages 并验证

# 3. 打补丁（幂等，可重复执行；路径由 NVL_ROOT 决定）
export NVL_INT8_SRC=<本包>/code/engine/int8_kv.py
python <本包>/code/tools/patch_knobs.py        # NANOVLLM_PREFILL_BUDGET 开关
python <本包>/code/tools/patch_p0.py           # 抢占/步数计数器 + goodput
python <本包>/code/tools/patch_util.py         # NANOVLLM_GPU_UTIL 开关
python <本包>/code/tools/patch_int8.py         # int8 KV

# 4. 跑实验
bash <本包>/code/scripts/sweep_budget.sh       # E1：预算扫描
bash <本包>/code/scripts/p0_suite.sh           # E2：样本量 + 抢占 + goodput
bash <本包>/code/scripts/run_cap.sh            # E3：int8 A/B

# 5. 本地出图
python project/build_figs.py

# 6. 自检：上游 + 补丁 是否等于 code/engine/
python <本包>/code/tools/verify_reproduce.py
```
