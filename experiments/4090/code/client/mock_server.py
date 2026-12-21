"""假引擎：没有 GPU 也能验证整套压测链路是否跑得通。

模拟内容：
  - prefill 延迟  ≈ prompt_tokens / prefill_tps
  - decode  延迟  ≈ 每 token step_ms（可加抖动）
  - --max-concurrent 相当于显存只够这么多并发，超出的请求排队（用来复现"抢占/排队"现象）

用法：
  python -m bench.mock_server --port 8000 --prefill-tps 20000 --step-ms 8
  python -m bench.mock_server --port 8000 --max-concurrent 8      # 人为制造排队
"""
from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

STATE: Dict[str, Any] = {
    "prefill_tps": 20000.0,
    "step_ms": 8.0,
    "jitter": 0.0,
    "jitter_mode": "uniform",  # uniform | gauss | spike
    "spike_rate": 0.01,
    "spike_factor": 8.0,
    "sema": None,
    "served": 0,
    "dts": [],  # 服务端真实步长（ground truth），用于校准客户端测得的 ITL
    "lock": threading.Lock(),
}


def _next_dt(step_s: float) -> float:
    """给出这一 token 的真实步长。

    三种抖动模式对应真实引擎里的三种尾部来源：
      uniform —— 一般的执行时间波动；
      gauss   —— 采样 / 内存分配等多次小随机量叠加（中心极限）；
      spike   —— 抢占重算、GC、page fault：绝大多数步很快，少数步极慢。
    """
    mode = STATE["jitter_mode"]
    j = float(STATE["jitter"])
    if mode == "spike":
        if random.random() < float(STATE["spike_rate"]):
            return step_s * float(STATE["spike_factor"]) * (1.0 + random.uniform(-j, j))
        return step_s * (1.0 + random.uniform(-j, j))
    if j <= 0:
        return step_s
    if mode == "gauss":
        return max(step_s * 0.1, random.gauss(step_s, step_s * j / 2.0))
    return step_s * (1.0 + random.uniform(-j, j))



def _enable_hi_res_timer() -> None:
    """Windows 默认调度粒度 15.6ms，time.sleep(5ms) 实际睡 15ms。

    不处理的话，用 mock 校准压测框架会看到"ITL 是配置值的 3 倍"，
    然后你会去怀疑客户端、怀疑引擎 —— 其实是操作系统。
    """
    if os.name != "nt":
        return
    try:
        import ctypes

        ctypes.windll.winmm.timeBeginPeriod(1)  # 进程级，进程退出自动恢复
    except Exception:
        pass


def _sleep_precise(dt: float) -> None:
    """先 sleep、最后一点点忙等，绕开调度粒度。

    忙等窗口要小：mock 每个连接一个线程，几十个线程同时空转会直接把 CPU 吃满，
    测出来的"高并发吞吐下降"其实是 mock 自己不行，不是引擎不行。
    """
    if dt <= 0:
        return
    spin = min(0.0005, dt * 0.25)
    if dt > spin:
        time.sleep(dt - spin)
    end = time.perf_counter() + spin
    while time.perf_counter() < end:
        pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    disable_nagle_algorithm = True  # 否则小 chunk 会被合并，压测出来的 ITL 是假的

    def log_message(self, fmt: str, *args: Any) -> None:  # 静音
        pass

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/health", "/v1/health", "/healthz"):
            self._json(200, {"status": "ok", "served": STATE["served"]})
        elif self.path == "/mock/stats":
            with STATE["lock"]:
                dts = list(STATE["dts"])
            if not dts:
                self._json(200, {"n": 0})
                return
            s = sorted(dts)
            def pct(p: float) -> float:
                k = max(0, min(len(s) - 1, int(round((len(s) - 1) * p))))
                return s[k] * 1000.0
            self._json(200, {
                "n": len(s),
                "mean_ms": sum(s) / len(s) * 1000.0,
                "p50_ms": pct(0.50),
                "p99_ms": pct(0.99),
                "max_ms": s[-1] * 1000.0,
            })
        elif self.path == "/mock/reset":
            with STATE["lock"]:
                STATE["dts"] = []
            self._json(200, {"reset": True})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "bad json"})
            return

        prompt = body.get("prompt")
        pt = len(prompt) if isinstance(prompt, list) else max(1, len(str(prompt).split()))
        max_tokens = int(body.get("max_tokens") or 16)
        stream = bool(body.get("stream"))

        sema = STATE["sema"]
        if sema is not None:
            sema.acquire()
        try:
            self._serve(pt, max_tokens, stream, body.get("model", "mock"))
        finally:
            if sema is not None:
                sema.release()

    def _serve(self, pt: int, max_tokens: int, stream: bool, model: str) -> None:
        prefill_s = pt / max(STATE["prefill_tps"], 1.0)
        step_s = STATE["step_ms"] / 1000.0
        jitter = float(STATE["jitter"])
        time.sleep(prefill_s)
        text = "".join("tok%d " % i for i in range(max_tokens))

        if not stream:
            _sleep_precise(step_s * max_tokens)
            with STATE["lock"]:
                STATE["served"] += 1
            self._json(200, {
                "id": "cmpl-mock", "object": "text_completion", "model": model,
                "choices": [{"index": 0, "text": text, "finish_reason": "length"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": max_tokens,
                          "total_tokens": pt + max_tokens},
            })
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            for i in range(max_tokens):
                chunk = {
                    "id": "cmpl-mock", "object": "text_completion", "model": model,
                    "choices": [{"index": 0, "text": "tok%d " % i, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                dt = _next_dt(step_s)
                with STATE["lock"]:
                    STATE["dts"].append(dt)
                _sleep_precise(dt)
            usage_chunk = {
                "id": "cmpl-mock", "object": "text_completion", "model": model,
                "choices": [],
                "usage": {"prompt_tokens": pt, "completion_tokens": max_tokens,
                          "total_tokens": pt + max_tokens},
            }
            self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with STATE["lock"]:
                STATE["served"] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--prefill-tps", type=float, default=20000.0, help="prefill 吞吐（token/s）")
    ap.add_argument("--step-ms", type=float, default=8.0, help="每个 decode token 的耗时")
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--jitter-mode", choices=["uniform", "gauss", "spike"], default="uniform")
    ap.add_argument("--spike-rate", type=float, default=0.01, help="spike 模式下每步被拉长的概率")
    ap.add_argument("--spike-factor", type=float, default=8.0, help="spike 步长放大倍数")
    ap.add_argument("--max-concurrent", type=int, default=0, help="0 表示不限制")
    args = ap.parse_args()

    STATE["prefill_tps"] = args.prefill_tps
    STATE["step_ms"] = args.step_ms
    STATE["jitter"] = args.jitter
    STATE["jitter_mode"] = args.jitter_mode
    STATE["spike_rate"] = args.spike_rate
    STATE["spike_factor"] = args.spike_factor
    _enable_hi_res_timer()
    if args.max_concurrent:
        STATE["sema"] = threading.BoundedSemaphore(args.max_concurrent)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    print(f"mock engine on http://127.0.0.1:{args.port}  "
          f"prefill={args.prefill_tps} tok/s  step={args.step_ms} ms  "
          f"max_concurrent={args.max_concurrent or 'inf'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
