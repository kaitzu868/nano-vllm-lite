"""把 sweep 的 CSV 画成图：吞吐-并发曲线、尾延迟曲线、显存曲线、收益热力图。

用法：
  python -m bench.plot --csv results/sweep_baseline.csv results/sweep_fp8kv.csv --out results/figs
  python -m bench.plot --csv results/sweep_baseline.csv results/sweep_fp8kv.csv --out results/figs --heatmap-axis prompt_len_max
"""
from __future__ import annotations

import argparse
import os
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _load(paths: List[str]) -> pd.DataFrame:
    dfs = []
    for p in paths:
        d = pd.read_csv(p)
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def _line(df: pd.DataFrame, y: str, ylabel: str, out: str, logy: bool = False) -> None:
    """按 concurrency 画曲线。

    sweep 会在同一 concurrency 上铺多个 prompt 长度，所以先聚合：
    画中位数，候选轴上有差异时补一条 min~max 的带。
    """
    plt.figure(figsize=(7, 4.2))
    for variant, g in df.groupby("variant", sort=False):
        agg = g.groupby("concurrency")[y].agg(["min", "median", "max"]).sort_index()
        plt.plot(agg.index, agg["median"], marker="o", label=str(variant))
        if float((agg["max"] - agg["min"]).abs().max() or 0.0) > 1e-9:
            plt.fill_between(agg.index, agg["min"], agg["max"], alpha=0.18)
    plt.xlabel("concurrency")
    plt.ylabel(ylabel)
    if logy:
        plt.yscale("log")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()
    print(f"-> {out}")


def _heatmap(df: pd.DataFrame, axis_col: str, out: str, base_name: Optional[str] = None) -> None:
    """variant 相对 baseline 的吞吐提升比例，按 (concurrency × axis_col) 铺开。"""
    variants = list(df["variant"].unique())
    if len(variants) < 2:
        print("[skip] 只有一个 variant，画不了热力图")
        return
    base_name = str(base_name) if base_name else str(variants[0])
    others = [v for v in variants if v != base_name]
    new_name = str(others[-1])
    base = df[df["variant"] == base_name].set_index(["concurrency", axis_col])["output_tok_per_s"]
    new = df[df["variant"] == new_name].set_index(["concurrency", axis_col])["output_tok_per_s"]
    ratio = (new / base.reindex(new.index) - 1.0) * 100.0
    pivot = ratio.unstack(axis_col)
    pivot = pivot.sort_index()

    plt.figure(figsize=(7.5, 4.6))
    im = plt.imshow(pivot.values, aspect="auto", cmap="RdYlGn", origin="lower")
    plt.colorbar(im, label=f"throughput delta vs {base_name} (%)")
    plt.xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns])
    plt.yticks(range(len(pivot.index)), [str(i) for i in pivot.index])
    plt.xlabel(axis_col)
    plt.ylabel("concurrency")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                plt.text(j, i, f"{v:+.1f}%", ha="center", va="center", fontsize=9)
    plt.title(f"{new_name} vs {base_name}")
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()
    print(f"-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", default="results/figs")
    ap.add_argument("--heatmap-axis", default="prompt_len_max")
    ap.add_argument("--baseline", default=None, help="热力图的基准 variant（默认取第一个）")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = _load(args.csv)
    # 保证 baseline 在 groupby 时排第一（作分母）
    df["variant"] = df["variant"].astype(str)

    _line(df, "output_tok_per_s", "output tok/s", os.path.join(args.out, "throughput_vs_concurrency.png"))
    _line(df, "itl_p99_ms", "ITL p99 (ms)", os.path.join(args.out, "itl_p99_vs_concurrency.png"), logy=True)
    _line(df, "ttft_p99_ms", "TTFT p99 (ms)", os.path.join(args.out, "ttft_p99_vs_concurrency.png"), logy=True)
    if df["peak_mem_mb"].notna().any():
        _line(df, "peak_mem_mb", "peak GPU mem (MB)", os.path.join(args.out, "mem_vs_concurrency.png"))
    if args.heatmap_axis in df.columns:
        _heatmap(df, args.heatmap_axis, os.path.join(args.out, "speedup_heatmap.png"), args.baseline)


if __name__ == "__main__":
    main()
