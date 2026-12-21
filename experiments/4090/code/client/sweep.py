"""网格扫描：产出"收益热力图"的数据。

这是整份工程里最能做出差异化的东西 —— 原简历只报了一个点（256 并发），
而你要回答的是"在什么范围内成立、什么范围内失效"。

用法：
  python -m bench.sweep --config configs/sweep_example.json --out results/sweep.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import os
import sys
from typing import Any, Dict, List

from .runner import run_once
from .workload import Workload

WORKLOAD_FIELDS = set(Workload.__dataclass_fields__.keys())  # type: ignore[attr-defined]


def expand(axis: Dict[str, Any]) -> List[Dict[str, Any]]:
    keys = list(axis.keys())
    values = [axis[k] if isinstance(axis[k], list) else [axis[k]] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def apply_override(cfg: Dict, override: Dict[str, Any]) -> Dict:
    cfg = copy.deepcopy(cfg)
    for k, v in override.items():
        if k in WORKLOAD_FIELDS:
            cfg.setdefault("workload", {})[k] = v
        else:
            cfg[k] = v
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="sweep 配置（含 base / axis / variant）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--base-url", default=None, help="覆盖 base.engine.base_url")
    ap.add_argument("--variant", default=None, help="覆盖配置里的 variant 名")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        sc = json.load(f)

    base = sc["base"]
    if args.base_url:
        base.setdefault("engine", {})["base_url"] = args.base_url
    variant = args.variant or sc.get("variant", "unnamed")
    combos = expand(sc["axis"])
    print(f"[sweep] {len(combos)} 个组合, variant={variant}", file=sys.stderr)

    rows: List[Dict[str, Any]] = []
    for i, ov in enumerate(combos, 1):
        cfg = apply_override(base, ov)
        cfg["variant"] = variant
        print(f"[{i}/{len(combos)}] {ov}", file=sys.stderr)
        try:
            best = None
            for _ in range(max(1, args.repeat)):
                s, _rec = run_once(cfg)
                if best is None or s["output_tok_per_s"] > best["output_tok_per_s"]:
                    best = s
            row = {"variant": variant}
            row.update({k: v for k, v in ov.items()})
            for k in ("output_tok_per_s", "total_tok_per_s", "goodput_tok_per_s",
                      "req_per_s", "ttft_p50_ms", "ttft_p99_ms", "itl_p50_ms",
                      "itl_p99_ms", "e2e_p99_ms", "peak_mem_mb", "wall_s",
                      "n_ok", "n_err"):
                row[k] = best.get(k, "")
            rows.append(row)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {ov}: {e}", file=sys.stderr)
            row = {"variant": variant, **ov, "n_err": "FAILED", "error": str(e)[:200]}
            rows.append(row)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {args.out}  ({len(rows)} 行)")


if __name__ == "__main__":
    main()
