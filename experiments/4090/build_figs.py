# -*- coding: utf-8 -*-
"""Run python experiments/4090/build_figs.py from the repo root.

Read archived JSON records, plot the budget and KV comparisons and write
data/summary.csv. Block counts come from DESIGN.md (E3). The optional
client calibration figure comes from a separate experiment.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import pathlib
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
HERE = pathlib.Path(__file__).resolve().parent
# prefer the self-contained copy, fall back to the live measurement tree
MEAS = HERE / "data" / "raw"
if not MEAS.exists():
    MEAS = ROOT / "resume" / "measurements"
FIGS = HERE / "figs"
DATA = HERE / "data"
FIGS.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

for _f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"):
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass
plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "axes.axisbelow": True,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.grid.axis": "y",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "text.color": "#18334B",
        "axes.labelcolor": "#415970",
        "xtick.color": "#415970",
        "ytick.color": "#415970",
        "grid.linewidth": 0.6,
        "font.size": 9,
        "axes.titlesize": 10,
        "figure.dpi": 150,
    }
)

C_MAIN = "#1564AB"
C_WARN = "#B44D23"
C_OK = "#008477"
C_GRAY = "#617489"
BUDGETS = ["1024", "2048", "4096", "8192", "传统调度"]
SCEN_SHORT = {"混合-64短+4长": "混合负载", "高吞吐-256并发": "256 并发", "高吞吐-256并发长输出": "256 并发·长输出"}


def find_glob(pattern: str) -> list[str]:
    """Both layouts (measurements/p0/*.json and data/raw/*.json) must work."""
    hits: list[str] = []
    for d in (MEAS, MEAS / "p0", MEAS / "cap"):
        hits += sorted(glob.glob(str(d / pattern)))
    return hits


def load(path: pathlib.Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def series(budget: dict[str, dict], scen: str, key: str) -> list[float]:
    return [budget[b][scen][key] for b in BUDGETS]


def med(rows: list[dict], scen: str, key: str) -> float:
    vals = [r[key] for r in rows if r["scenario"] == scen and key in r]
    return float(st.median(vals)) if vals else float("nan")


# --------------------------------------------------------------------------- fig 1
def fig1() -> None:
    budget = {b: {r["scenario"]: r for r in load(MEAS / f"budget_{b}.json")} for b in BUDGETS[:4]}
    budget["传统调度"] = {r["scenario"]: r for r in load(MEAS / "budget_traditional.json")}

    p0 = {}
    for tag in ("1024", "4096"):
        rows = []
        for f in find_glob(f"mixed_{tag}_r*.json") + find_glob(f"ht_{tag}_r*.json"):
            rows.extend(load(pathlib.Path(f)))
        p0[tag] = rows

    x = list(range(len(BUDGETS)))
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2))

    panels = [
        ("ttft_p99_ms", "TTFT P99 (ms)", "(a) 首 token 尾延迟 vs Prefill 预算", True),
        ("output_tps", "吞吐 (tok/s)", "(b) 吞吐 vs Prefill 预算", False),
        ("tpot_p99_ms", "TPOT P99 (ms)", "(c) 请求平均步耗时的 P99", False),
    ]
    for ax, (key, ylab, title, logy) in zip(axes.ravel()[:3], panels):
        for scen, style in zip(SCEN_SHORT, [("-", "o", C_MAIN), ("--", "s", C_WARN), ("-.", "^", C_OK)]):
            ys = series(budget, scen, key)
            ax.plot(x, ys, style[0], marker=style[1], color=style[2], ms=5, lw=1.6, label=SCEN_SHORT[scen])
        ax.axvspan(3.5, 4.5, color=C_GRAY, alpha=0.10, lw=0)
        ax.set_xticks(x)
        ax.set_xticklabels(["1024", "2048", "4096", "8192", "传统"], fontsize=8)
        ax.set_xlabel("每步 Prefill Token 预算", fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(title, fontsize=9.5, loc="left")
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=7, frameon=False)

    # (d) preemption: only the overload scenario preempts at all
    ax = axes[1][1]
    ht_long = [
        st.median([r["preempt_events"] for r in p0[t] if r["scenario"] == "高吞吐-256并发长输出"])
        for t in ("1024", "4096")
    ]
    ht_short = [
        st.median([r["preempt_events"] for r in p0[t] if r["scenario"] == "高吞吐-256并发"]) for t in ("1024", "4096")
    ]
    xs = [0, 1]
    ax.bar([i - 0.18 for i in xs], ht_long, width=0.34, color=C_WARN, label="256 并发·长输出（过载）")
    ax.bar([i + 0.18 for i in xs], ht_short, width=0.34, color=C_OK, label="256 并发（KV 够用）")
    for i, v in zip(xs, ht_long):
        ax.text(i - 0.18, v + 1.5, f"{v:g}", ha="center", fontsize=8)
    for i, v in zip(xs, ht_short):
        ax.text(i + 0.18, v + 1.5, f"{v:g}", ha="center", fontsize=8)
    ax.set_ylim(0, max(ht_long) * 1.35)
    ax.text(0.42, max(ht_long) * 0.10,
        "混合负载：0 次",
        ha="center",
        fontsize=8,
        color=C_GRAY,
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(["预算 1024", "预算 4096"], fontsize=8)
    ax.set_ylabel("抢占次数", fontsize=8)
    ax.set_title("(d) 增加预算后，长输出仍有抢占", fontsize=9.5, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    fig.suptitle(
        "Qwen3-0.6B  /  RTX 4090  ·  BF16     |     (a)–(c) 单次预算扫描     (d) 两轮重复的中位数",
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIGS / "fig1_budget_sweep.png"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


# --------------------------------------------------------------------------- fig 2
def fig2() -> None:
    cap = {}
    for arm in ("bf16", "int8"):
        rows = []
        for f in find_glob(f"{arm}_*.json"):
            rows.extend(load(pathlib.Path(f)))
        cap[arm] = rows

    bar_kw = dict(width=0.26)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.0))

    # (a) capacity
    ax = axes[0][0]
    toks = [732 * 256, 1383 * 256]
    ax.bar([0, 1], toks, color=[C_GRAY, C_MAIN], **bar_kw)
    for i, v in enumerate(toks):
        ax.text(i, v + 6000, f"{v/1000:,.0f}k token", ha="center", fontsize=8)
    ax.annotate(
        "1.89×",
        xy=(1, toks[1]),
        xytext=(0.5, toks[1] * 0.72),
        ha="center",
        fontsize=11,
        color=C_MAIN,
        arrowprops=dict(arrowstyle="->", color=C_MAIN, lw=1.2),
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["BF16\n732 blocks", "INT8\n1383 blocks"], fontsize=8)
    ax.set_ylim(0, max(toks) * 1.16)
    ax.set_ylabel("KV 池可容纳 token 数", fontsize=8)
    ax.set_title("(a) 每块 256 token，KV 池容量增至 1.89 倍", fontsize=9.5, loc="left")

    # (b) throughput, overload vs normal
    ax = axes[0][1]
    scen = ["高吞吐-256并发", "高吞吐-256并发长输出"]
    labels = ["256 并发（KV 够用）", "256 并发·长输出（过载）"]
    for i, s in enumerate(scen):
        vals = [med(cap["bf16"], s, "output_tps"), med(cap["int8"], s, "output_tps")]
        ax.bar([i - 0.17, i + 0.17], vals, color=[C_GRAY, C_MAIN], **bar_kw)
        for j, v in enumerate(vals):
            ax.text(i - 0.17 + j * 0.34, v + 120, f"{v:,.0f}", ha="center", fontsize=7.5)
        change = vals[1] / vals[0] - 1
        ax.text(i, max(vals) + 670, f"{change:+.1%}", ha="center", fontsize=9,
                color=C_OK if change > 0 else C_WARN)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.16)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("吞吐 (tok/s)", fontsize=8)
    ax.set_title("(b) 输出吞吐随负载变化", fontsize=9.5, loc="left")

    # (c) TPOT p99
    ax = axes[1][0]
    for i, s in enumerate(scen):
        vals = [med(cap["bf16"], s, "tpot_p99_ms"), med(cap["int8"], s, "tpot_p99_ms")]
        ax.bar([i - 0.17, i + 0.17], vals, color=[C_GRAY, C_MAIN], **bar_kw)
        for j, v in enumerate(vals):
            ax.text(i - 0.17 + j * 0.34, v + 0.8, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.11)
    ax.set_ylabel("TPOT P99 (ms)", fontsize=8)
    ax.set_title("(c) 两种负载下，INT8 的请求平均步耗时 P99 均上升", fontsize=9.5, loc="left")

    # (d) preemption
    ax = axes[1][1]
    v = [med(cap["bf16"], "高吞吐-256并发长输出", "preempt_events"), med(cap["int8"], "高吞吐-256并发长输出", "preempt_events")]
    ax.bar([0, 1], v, color=[C_WARN, C_OK], **bar_kw)
    ax.text(0, v[0] + 2, f"{v[0]:.0f} 次", ha="center", fontsize=9)
    ax.text(1, 2, "0 次", ha="center", fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["BF16", "INT8"], fontsize=8)
    ax.set_ylim(0, max(v) * 1.16)
    ax.set_ylabel("过载场景抢占次数", fontsize=8)
    ax.set_title("(d) 长输出负载下的抢占次数", fontsize=9.5, loc="left")

    fig.suptitle("RTX 4090  ·  传统调度     |     BF16 显存比例 0.90     INT8 显存比例 0.82     |     (b)–(d) 两轮中位数", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIGS / "fig2_int8_kv.png"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


# --------------------------------------------------------------------------- csv
def summary_csv() -> None:
    rows: list[dict] = []

    def add(exp, arm, path, rec):
        rows.append(
            {
                "experiment": exp,
                "arm": arm,
                "source": os.path.basename(path),
                "scenario": rec["scenario"],
                "num_requests": rec.get("num_requests"),
                "avg_input_len": round(rec.get("avg_input_len", 0), 1),
                "avg_output_len": round(rec.get("avg_output_len", 0), 1),
                "ttft_avg_ms": round(rec.get("ttft_avg_ms", 0), 2),
                "ttft_p99_ms": round(rec.get("ttft_p99_ms", 0), 2),
                "tpot_avg_ms": round(rec.get("tpot_avg_ms", 0), 2),
                "tpot_p99_ms": round(rec.get("tpot_p99_ms", 0), 2),
                "output_tps": round(rec.get("output_tps", 0), 1),
                "goodput_tps": round(rec.get("goodput_tps", 0), 1) if rec.get("goodput_tps") is not None else "",
                "preempt_events": rec.get("preempt_events", ""),
                "prefill_steps": rec.get("prefill_steps", ""),
                "steps": rec.get("steps", ""),
                "peak_mem_gb": round(rec.get("peak_mem_gb", 0), 2),
            }
        )

    for b in BUDGETS[:4]:
        p = MEAS / f"budget_{b}.json"
        for rec in load(p):
            add("E1 预算扫描", f"budget={b}", p, rec)
    p = MEAS / "budget_traditional.json"
    for rec in load(p):
        add("E1 预算扫描", "traditional", p, rec)

    for f in find_glob("mixed_*.json") + find_glob("ht_*.json"):
        tag = os.path.basename(f)[:-5]
        for rec in load(pathlib.Path(f)):
            add("E2 预算×重复", tag, pathlib.Path(f), rec)

    for f in find_glob("bf16_*.json") + find_glob("int8_*.json"):
        tag = os.path.basename(f)[:-5]
        for rec in load(pathlib.Path(f)):
            add("E3 int8 KV A/B", tag, pathlib.Path(f), rec)

    for f in sorted(glob.glob(str(MEAS / "lowlat_*.json"))):
        tag = os.path.basename(f)[:-5]
        for rec in load(pathlib.Path(f)):
            add("E4 低时延", tag, pathlib.Path(f), rec)

    out = DATA / "summary.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


def fig3() -> None:
    """The mock-engine calibration figure is produced by ../inference-infra-lab; copy it in."""
    import shutil

    src = ROOT / "inference-infra-lab" / "results" / "calib" / "p99_calibration.png"
    if not src.exists():
        print("keep archived fig3 (external calibration image unavailable)")
        return
    out = FIGS / "fig3_p99_calibration.png"
    shutil.copyfile(src, out)
    print("wrote", out)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    summary_csv()
