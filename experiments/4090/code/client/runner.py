"""压测主循环：closed-loop（固定并发）与 poisson（真实到达）两种模式。

用法：
  python -m bench.runner --config configs/baseline.json --out results/baseline.json
  python -m bench.runner --config configs/baseline.json --repeat 3 --no-records

产出：
  results/*.json  含 summary（直接抄进简历）与逐请求 records（可复查）
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

from .client import OpenAICompatClient
from .metrics import RequestRecord, SLO, diff_table, dump, format_table, summarize
from .workload import Workload, build


# ------------------------------------------------------------ GPU 显存采样

class MemSampler:
    """后台采样 nvidia-smi，拿峰值显存 —— "KV cache 容量翻倍"必须有这个数字支撑。"""

    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self.peak_mb = 0
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, timeout=5,
                ).decode().strip().splitlines()
                used = max(int(x.strip()) for x in out if x.strip())
                self.peak_mb = max(self.peak_mb, used)
            except Exception:
                return
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        try:
            subprocess.check_output(["nvidia-smi", "-L"], stderr=subprocess.DEVNULL, timeout=5)
        except Exception:
            print("[warn] 没有 nvidia-smi，跳过显存采样", file=sys.stderr)
            return
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self) -> Optional[int]:
        self._stop.set()
        if self._th:
            self._th.join(timeout=2)
        return self.peak_mb or None


# ------------------------------------------------------------ 单请求执行

def _one(client: OpenAICompatClient, req, t_base: float) -> RequestRecord:
    start = time.perf_counter()
    start_ms = (start - t_base) * 1000.0
    try:
        r = client.generate(req.prompt_ids, req.max_tokens)
        return RequestRecord(
            req_id=req.req_id, arrival_ms=req.arrival_ms, start_ms=start_ms,
            ttft_ms=r.ttft_ms, itl_ms=r.itl_ms, latency_ms=r.latency_ms,
            prompt_tokens=r.prompt_tokens or len(req.prompt_ids),
            output_tokens=r.output_tokens, ok=True,
        )
    except Exception as e:  # noqa: BLE001
        return RequestRecord(
            req_id=req.req_id, arrival_ms=req.arrival_ms, start_ms=start_ms,
            ttft_ms=-1.0, itl_ms=[], latency_ms=-1.0,
            prompt_tokens=len(req.prompt_ids), output_tokens=0,
            ok=False, error=str(e)[:200],
        )


# ------------------------------------------------------------ 一次完整运行

def run_once(cfg: Dict) -> Tuple[Dict, List[RequestRecord]]:
    w = Workload(**cfg["workload"])
    engine = cfg.get("engine", {})
    client = OpenAICompatClient(
        base_url=engine.get("base_url", "http://127.0.0.1:8000"),
        model=engine.get("model", "Qwen3-0.6B"),
        api_key=engine.get("api_key", "EMPTY"),
        path=engine.get("path", "/v1/completions"),
    )
    slo = SLO.from_dict(cfg.get("slo"))

    # warmup：不 warmup 的第一次请求会把 CUDA graph 捕获 / 编译时间算进去
    for r in build(Workload(num_requests=cfg.get("warmup", 4), seed=999,
                            prompt_len_min=64, prompt_len_max=64,
                            output_len_min=8, output_len_max=8))[: cfg.get("warmup", 4)]:
        try:
            client.generate(r.prompt_ids, r.max_tokens)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] warmup 失败: {e}", file=sys.stderr)
            break

    reqs = build(w)
    sampler = MemSampler()
    sampler.start()

    t_base = time.perf_counter()
    records: List[RequestRecord] = []

    if w.arrival == "poisson":
        max_inflight = int(cfg.get("max_inflight", max(64, w.concurrency * 4)))
        with ThreadPoolExecutor(max_workers=max_inflight) as ex:
            futures = []
            for r in reqs:
                wait = r.arrival_ms / 1000.0 - (time.perf_counter() - t_base)
                if wait > 0:
                    time.sleep(wait)
                futures.append(ex.submit(_one, client, r, t_base))
            records = [f.result() for f in as_completed(futures)]
    else:
        q: "queue.Queue" = queue.Queue()
        for r in reqs:
            q.put(r)

        def worker() -> List[RequestRecord]:
            out = []
            while True:
                try:
                    r = q.get_nowait()
                except queue.Empty:
                    return out
                out.append(_one(client, r, t_base))

        with ThreadPoolExecutor(max_workers=max(1, w.concurrency)) as ex:
            for part in ex.map(lambda _: worker(), range(max(1, w.concurrency))):
                records.extend(part)

    wall_s = time.perf_counter() - t_base
    peak = sampler.stop()

    meta = {
        "variant": cfg.get("variant", "unnamed"),
        "model": engine.get("model", "?"),
        "base_url": engine.get("base_url", "?"),
        "workload": w.to_dict(),
        "note": cfg.get("note", ""),
    }
    if peak:
        meta["peak_mem_mb"] = peak
    records.sort(key=lambda r: r.req_id)
    return summarize(records, wall_s, slo, meta), records


def run_with_repeat(cfg: Dict, repeat: int) -> Tuple[Dict, List[RequestRecord]]:
    """重复 N 次，按吞吐取中位数那一次 —— 单次结果波动 10% 很常见，别拿运气当结论。"""
    results = []
    for i in range(max(1, repeat)):
        print(f"[run {i + 1}/{repeat}] ...", file=sys.stderr)
        results.append(run_once(cfg))
    results.sort(key=lambda x: x[0]["output_tok_per_s"])
    best = results[len(results) // 2]
    if repeat > 1:
        tps = [r[0]["output_tok_per_s"] for r in results]
        best[0]["throughput_runs"] = tps
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--no-records", action="store_true", help="只存 summary，文件小得多")
    ap.add_argument("--baseline", default=None, help="给一个 baseline json，直接打印对比表")
    ap.add_argument("--base-url", default=None, help="覆盖 config 里的 engine.base_url")
    ap.add_argument("--model", default=None, help="覆盖 config 里的 engine.model")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if args.base_url or args.model:
        cfg.setdefault("engine", {})
        if args.base_url:
            cfg["engine"]["base_url"] = args.base_url
        if args.model:
            cfg["engine"]["model"] = args.model

    summary, records = run_with_repeat(cfg, args.repeat)
    print()
    print(format_table(summary))

    if args.baseline:
        with open(args.baseline, "r", encoding="utf-8") as f:
            base = json.load(f)["summary"]
        print()
        print(diff_table(base, summary, base["meta"].get("variant", "base"),
                         summary["meta"].get("variant", "new")))

    out = args.out or os.path.join("results", f"{summary['meta']['variant']}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    dump(summary, [] if args.no_records else records, out)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
