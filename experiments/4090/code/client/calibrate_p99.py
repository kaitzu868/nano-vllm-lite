"""P99 校准：用已知抖动的假引擎，量出「客户端测得的 P99 偏了多少」。

背景（为什么需要这个）：
  真机上我们只能看到客户端时间戳，没有服务端打点。于是所有 P99 结论都建立在
  「客户端测得准」这个未验证的假设上。而 5ms 定长 step 下，客户端 P99 实测 6.104ms
  比配置值偏了 +22%，P50 却只偏 2.3% —— 说明误差集中在尾部。

做法：
  假引擎自己记录「真实步长」序列并通过 /mock/stats 暴露（ground truth），
  客户端同时按 SSE 到达时刻算 ITL。两边各自的 P99 一比，偏差就是测量链路
  （socket 缓冲 + 线程调度 + 定时器）在尾部引入的误差。

两个实验：
  A. 抖动形态 × 幅度：uniform / gauss / spike 三种尾部来源下，偏差怎么变；
  B. 样本量：同一个抖动下，请求开 32/64/128/256/512 个 token 时，
     P99 估计值本身的离散程度 —— 证明「68 个请求报 P99 等于报最大值」。

用法：
  python -m bench.calibrate_p99 --out results/calib --repeat 5
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.request
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from bench.client import OpenAICompatClient  # noqa: E402
from bench.metrics import percentile  # noqa: E402

for _f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"):
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PORT = 18085
STEP_MS = 5.0

# (标签, 服务器参数)
JITTER_CONFIGS = [
    ("无抖动", {"jitter": 0.0}),
    ("均匀 ±10%", {"jitter": 0.10}),
    ("均匀 ±30%", {"jitter": 0.30}),
    ("均匀 ±50%", {"jitter": 0.50}),
    ("高斯 σ=10%", {"jitter": 0.20, "mode": "gauss"}),
    ("高斯 σ=20%", {"jitter": 0.40, "mode": "gauss"}),
    ("尖峰 1%×8", {"mode": "spike", "spike_rate": 0.01, "jitter": 0.05}),
    ("尖峰 5%×8", {"mode": "spike", "spike_rate": 0.05, "jitter": 0.05}),
]


class Mock:
    """假引擎进程 + /mock/stats 读取。"""

    def __init__(self, **kw) -> None:
        cmd = [sys.executable, "-m", "bench.mock_server",
               "--port", str(PORT), "--step-ms", str(STEP_MS), "--prefill-tps", "1e9"]
        for k, v in kw.items():
            if k == "mode":
                cmd += ["--jitter-mode", v]
            elif k == "spike_rate":
                cmd += ["--spike-rate", str(v)]
            else:
                cmd += [f"--{k.replace('_', '-')}", str(v)]
        self.proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        self._wait()

    def _wait(self) -> None:
        for _ in range(80):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=0.5)
                return
            except Exception:
                time.sleep(0.05)
        raise RuntimeError("mock server 没起来")

    def _get(self, path: str) -> Dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=5) as r:
            return json.loads(r.read())

    def reset(self) -> None:
        self._get("/mock/reset")

    def stats(self) -> Dict:
        return self._get("/mock/stats")

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def run_once(client: OpenAICompatClient, n_tokens: int) -> tuple[float, float]:
    """单次请求，返回 (客户端 ITL P99, 客户端 ITL P50)。"""
    r = client.generate(prompt=[1, 2, 3, 4], max_tokens=n_tokens)
    return percentile(r.itl_ms, 99), percentile(r.itl_ms, 50)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/calib")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--tokens", type=int, default=256)
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- 实验 A：抖动形态
    rows: List[Dict] = []
    for label, cfg in JITTER_CONFIGS:
        srv = Mock(**cfg)
        try:
            for _ in range(args.repeat):
                srv.reset()
                client = OpenAICompatClient(f"http://127.0.0.1:{PORT}", model="mock")
                cp99, cp50 = run_once(client, args.tokens)
                st = srv.stats()
                rows.append({
                    "label": label,
                    "client_p50": cp50, "client_p99": cp99,
                    "server_p50": st["p50_ms"], "server_p99": st["p99_ms"],
                    "server_max": st["max_ms"], "n": st["n"],
                })
        finally:
            srv.close()
        sel = [r for r in rows if r["label"] == label]
        m_p99 = statistics.median(r["client_p99"] for r in sel)
        s_p99 = statistics.median(r["server_p99"] for r in sel)
        print(f"{label:>12}  服务端P99 {s_p99:6.2f}ms  客户端P99 {m_p99:6.2f}ms  "
              f"偏差 {(m_p99 / s_p99 - 1) * 100:+5.1f}%")

    with open(out / "p99_calibration.csv", "w", encoding="utf-8") as f:
        f.write("label,client_p50,client_p99,server_p50,server_p99,server_max,n\n")
        for r in rows:
            f.write(f"{r['label']},{r['client_p50']:.4f},{r['client_p99']:.4f},"
                    f"{r['server_p50']:.4f},{r['server_p99']:.4f},{r['server_max']:.4f},{r['n']}\n")

    # ---------------- 实验 B：样本量
    sizes = [32, 64, 128, 256, 512]
    srv = Mock(mode="spike", spike_rate=0.01, jitter=0.05)
    try:
        est: Dict[int, List[float]] = {s: [] for s in sizes}
        truth: Dict[int, List[float]] = {s: [] for s in sizes}
        for n in sizes:
            for _ in range(10):
                srv.reset()
                client = OpenAICompatClient(f"http://127.0.0.1:{PORT}", model="mock")
                cp99, _ = run_once(client, n)
                st = srv.stats()
                est[n].append(cp99)
                truth[n].append(st["p99_ms"])
    finally:
        srv.close()

    print("\n样本量 → P99 估计的离散程度（尖峰 1%×8）")
    for n in sizes:
        e = est[n]
        print(f"  n={n:>4}  中位数 {statistics.median(e):6.2f}ms  "
              f"范围 [{min(e):6.2f}, {max(e):6.2f}]  极差 {max(e) - min(e):5.2f}ms  "
              f"最大/最小 = {max(e) / min(e):.2f}x")

    # ---------------- 画图
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.9))
    labels = [c[0] for c in JITTER_CONFIGS]
    x = list(range(len(labels)))
    cl = [statistics.median(r["client_p99"] for r in rows if r["label"] == lb) for lb in labels]
    sv = [statistics.median(r["server_p99"] for r in rows if r["label"] == lb) for lb in labels]
    w = 0.38
    axes[0].bar([i - w / 2 for i in x], sv, w, label="服务端真实 P99", color="#8FAADC")
    axes[0].bar([i + w / 2 for i in x], cl, w, label="客户端测得 P99", color="#C0504D")
    for i, (a, b) in enumerate(zip(sv, cl)):
        axes[0].text(i, max(a, b) + 1.2, f"{(b / a - 1) * 100:+.0f}%",
                     ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("ITL P99 (ms)")
    axes[0].set_title("不同尾部来源下 P99 的测量偏差", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_axisbelow(True)

    data = [est[n] for n in sizes]
    axes[1].boxplot(data, labels=[str(n) for n in sizes], widths=0.55)
    truth_mean = statistics.median(truth[sizes[0]])
    axes[1].axhline(truth_mean, ls="--", lw=1, color="#4F8A5B", label="服务端真实 P99")
    axes[1].set_xlabel("单次运行的 token 数（= ITL 样本量）")
    axes[1].set_ylabel("测得的 P99 (ms)")
    axes[1].set_title("样本量不足时 P99 估计的抖动（10 次重复）", fontsize=10)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_axisbelow(True)

    fig.suptitle(
        f"P99 校准：假引擎已知步长 {STEP_MS:.0f}ms，客户端逐 token 打时间戳（{args.repeat} 次重复取中位数）",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "p99_calibration.png", dpi=160)
    print(f"\nwrote {out / 'p99_calibration.png'}")


if __name__ == "__main__":
    main()
