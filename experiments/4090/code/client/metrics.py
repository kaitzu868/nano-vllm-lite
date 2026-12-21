"""统一指标定义：TTFT / ITL / 吞吐 / 分位数 / goodput，以及"前后对比表"生成。

所有口径在 README 里固定下来，避免出现"提升 37%"却说不清 benchmark 方法的情况。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Sequence


# ---------------------------------------------------------------- 基础统计

def percentile(xs: Sequence[float], p: float) -> float:
    """线性插值分位数，p 取 0~100。空列表返回 nan。"""
    if not xs:
        return float("nan")
    s = sorted(xs)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


# ---------------------------------------------------------------- 单请求记录

@dataclass
class RequestRecord:
    req_id: int
    arrival_ms: float          # 相对压测起点的计划到达时刻
    start_ms: float            # 实际发出时刻
    ttft_ms: float             # 首 token 延迟；失败时为 -1
    itl_ms: List[float]        # 相邻 token 间隔（不含首 token）
    latency_ms: float          # 端到端
    prompt_tokens: int
    output_tokens: int
    ok: bool = True
    error: str = ""

    def itl_p(self, p: float) -> float:
        return percentile(self.itl_ms, p) if self.itl_ms else float("nan")


# ---------------------------------------------------------------- SLO / 汇总

@dataclass
class SLO:
    """服务水平目标：用于计算 goodput，也用于讲"尾延迟治理"的故事。"""
    ttft_ms: float = 1000.0
    itl_ms: float = 50.0

    @staticmethod
    def from_dict(d: Optional[dict]) -> "SLO":
        d = d or {}
        return SLO(float(d.get("ttft_ms", 1000.0)), float(d.get("itl_ms", 50.0)))


def summarize(
    records: Sequence[RequestRecord],
    wall_s: float,
    slo: SLO,
    meta: Optional[dict] = None,
) -> Dict:
    """把逐请求记录压成一份可直接写简历 / 画图的 summary。"""
    ok = [r for r in records if r.ok]
    err = [r for r in records if not r.ok]

    ttft = [r.ttft_ms for r in ok]
    e2e = [r.latency_ms for r in ok]
    itl_all: List[float] = []
    for r in ok:
        itl_all.extend(r.itl_ms)

    out_tok = sum(r.output_tokens for r in ok)
    in_tok = sum(r.prompt_tokens for r in ok)

    # goodput：只统计同时满足 TTFT 与逐请求 ITL P99 的请求
    good_tok = 0
    for r in ok:
        if r.ttft_ms <= slo.ttft_ms and (r.itl_p(99) <= slo.itl_ms or not r.itl_ms):
            good_tok += r.output_tokens

    summary = {
        "meta": meta or {},
        "wall_s": round(float(wall_s), 3),
        "n_total": len(records),
        "n_ok": len(ok),
        "n_err": len(err),
        "error_rate": round(len(err) / max(1, len(records)), 4),
        # 吞吐
        "output_tok_per_s": round(out_tok / wall_s, 2) if wall_s > 0 else 0.0,
        "total_tok_per_s": round((out_tok + in_tok) / wall_s, 2) if wall_s > 0 else 0.0,
        "req_per_s": round(len(ok) / wall_s, 3) if wall_s > 0 else 0.0,
        "goodput_tok_per_s": round(good_tok / wall_s, 2) if wall_s > 0 else 0.0,
        # TTFT
        "ttft_p50_ms": round(percentile(ttft, 50), 2),
        "ttft_p90_ms": round(percentile(ttft, 90), 2),
        "ttft_p99_ms": round(percentile(ttft, 99), 2),
        # ITL
        "itl_p50_ms": round(percentile(itl_all, 50), 3),
        "itl_p90_ms": round(percentile(itl_all, 90), 3),
        "itl_p99_ms": round(percentile(itl_all, 99), 3),
        # 端到端
        "e2e_p50_ms": round(percentile(e2e, 50), 2),
        "e2e_p99_ms": round(percentile(e2e, 99), 2),
        # 负载特征
        "prompt_tokens_mean": round(mean([r.prompt_tokens for r in ok]), 1),
        "output_tokens_mean": round(mean([r.output_tokens for r in ok]), 1),
        "slo": asdict(slo),
    }
    if meta and "peak_mem_mb" in meta:
        summary["peak_mem_mb"] = meta["peak_mem_mb"]
    return summary


# ---------------------------------------------------------------- 打印 / 对比

def format_table(s: Dict) -> str:
    m = s.get("meta", {})
    head = f"variant={m.get('variant', '?')}  model={m.get('model', '?')}"
    rows = [
        ("requests", f"{s['n_ok']} ok / {s['n_err']} err"),
        ("wall", f"{s['wall_s']} s"),
        ("output tok/s", s["output_tok_per_s"]),
        ("total  tok/s", s["total_tok_per_s"]),
        ("goodput tok/s", s["goodput_tok_per_s"]),
        ("req/s", s["req_per_s"]),
        ("TTFT p50/p90/p99 ms", f"{s['ttft_p50_ms']} / {s['ttft_p90_ms']} / {s['ttft_p99_ms']}"),
        ("ITL  p50/p90/p99 ms", f"{s['itl_p50_ms']} / {s['itl_p90_ms']} / {s['itl_p99_ms']}"),
        ("e2e  p50/p99 ms", f"{s['e2e_p50_ms']} / {s['e2e_p99_ms']}"),
        ("prompt/out tokens", f"{s['prompt_tokens_mean']} / {s['output_tokens_mean']}"),
    ]
    if "peak_mem_mb" in s:
        rows.append(("peak GPU mem", f"{s['peak_mem_mb']} MB"))
    w = max(len(k) for k, _ in rows)
    body = "\n".join(f"  {k.ljust(w)} : {v}" for k, v in rows)
    return f"{head}\n{body}"


# (key, label, higher_is_better, is_pct)
DIFF_KEYS = [
    ("output_tok_per_s", "output tok/s", True, False),
    ("goodput_tok_per_s", "goodput tok/s", True, False),
    ("req_per_s", "req/s", True, False),
    ("ttft_p50_ms", "TTFT p50 (ms)", False, False),
    ("ttft_p99_ms", "TTFT p99 (ms)", False, False),
    ("itl_p50_ms", "ITL p50 (ms)", False, False),
    ("itl_p99_ms", "ITL p99 (ms)", False, False),
    ("e2e_p99_ms", "e2e p99 (ms)", False, False),
    ("peak_mem_mb", "peak mem (MB)", False, False),
]


def diff_table(base: Dict, new: Dict, base_name: str = "baseline", new_name: str = "optimized") -> str:
    """生成 before/after 对比表 —— 简历里的数字直接从这张表抄，保证可追溯。"""
    lines = [f"{'metric'.ljust(18)} {base_name:>14} {new_name:>14} {'delta':>10}"]
    lines.append("-" * 60)
    for key, label, higher_better, _ in DIFF_KEYS:
        if key not in base or key not in new:
            continue
        b, n = float(base[key]), float(new[key])
        if b == 0 or math.isnan(b) or math.isnan(n):
            delta = "n/a"
        else:
            pct = (n - b) / b * 100.0
            sign = "+" if pct >= 0 else ""
            better = (pct > 0) == higher_better
            delta = f"{sign}{pct:.1f}% {'ok' if better else 'BAD'}"
        lines.append(f"{label.ljust(18)} {b:>14.2f} {n:>14.2f} {delta:>10}")
    return "\n".join(lines)


def dump(summary: Dict, records: Sequence[RequestRecord], path: str) -> None:
    payload = {"summary": summary, "records": [asdict(r) for r in records]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_summary(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["summary"]
