"""OpenAI 兼容接口客户端（vLLM / SGLang / nano-vllm 自建 server 通用）。

只用标准库：压测客户端的每一次多余拷贝、每一层缓冲，都会变成 ITL 曲线上
看不见的误差。这里刻意不用 requests / aiohttp。

三个关键设计（每一条都对应一个"会测错"的坑）：

1. 用 http.client 的 readline() 逐行读 SSE。
   坑：requests 的 resp.iter_lines() 默认 chunk_size=512，底层是
   HTTPResponse.read(512)，而 read(amt) 会一直阻塞到攒够 512 字节才返回。
   实测一次吐出 3~6 个 token，ITL 分布被彻底扭曲（p50=0.009ms、p90=48ms，
   看起来像"引擎很稳"，其实是客户端在攒包）。readline() 只等一个 \\n，
   才是真正的"逐 token 到达"。
2. TCP_NODELAY。不关 Nagle，服务端连续 write 的小包会被内核合并。
3. prompt 直接传 token id 数组 + ignore_eos=True。
   长度精确可控（不受 tokenizer 影响），且每个变体都生成满 max_tokens，
   否则"输出长度不同"会污染吞吐对比。
"""
from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlsplit


class _NoNagleHTTPConnection(http.client.HTTPConnection):
    """建连后立刻关掉 Nagle。"""

    def connect(self) -> None:  # noqa: D102
        super().connect()
        assert self.sock is not None
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _NoNagleHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:  # noqa: D102
        super().connect()
        assert self.sock is not None
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


@dataclass
class GenResult:
    ttft_ms: float
    itl_ms: List[float]
    prompt_tokens: int
    output_tokens: int
    latency_ms: float
    text: str = ""


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        model: str = "Qwen3-0.6B",
        api_key: str = "EMPTY",
        path: str = "/v1/completions",
        timeout_s: float = 900.0,
    ) -> None:
        u = urlsplit(base_url)
        if u.scheme not in ("http", "https"):
            raise ValueError(f"base_url 需要 http(s):// 前缀，收到 {base_url!r}")
        self._https = u.scheme == "https"
        self._host = u.hostname or "127.0.0.1"
        self._port = u.port or (443 if self._https else 80)
        self._path = path
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._local = threading.local()
        self._n_conn = 0

    # ---------------------------------------------------------------- 连接

    def _conn(self) -> http.client.HTTPConnection:
        """每个线程一条长连接：避免连接池锁争用污染 ITL。"""
        c = getattr(self._local, "conn", None)
        if c is None:
            cls = _NoNagleHTTPSConnection if self._https else _NoNagleHTTPConnection
            c = cls(self._host, self._port, timeout=self.timeout_s)
            self._local.conn = c
            self._n_conn += 1
        return c

    def _reset(self) -> None:
        c = getattr(self._local, "conn", None)
        if c is not None:
            try:
                c.close()
            except Exception:
                pass
        self._local.conn = None

    def _request(self, payload: Dict[str, Any]) -> http.client.HTTPResponse:
        body = json.dumps(payload, separators=(",", ":")).encode()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream",
            "Accept-Encoding": "identity",  # 压缩会让"到达时刻"晚一拍
        }
        last_exc: Optional[BaseException] = None
        for attempt in range(2):
            conn = self._conn()
            try:
                conn.request("POST", self._path, body=body, headers=headers)
                return conn.getresponse()
            except (http.client.HTTPException, OSError) as exc:
                # 长连接被对端关掉（keep-alive 超时 / server 重启）时重连一次
                last_exc = exc
                self._reset()
                if attempt == 1:
                    break
        raise RuntimeError(f"请求失败：{last_exc}")

    def _new_request(self) -> None:
        self._reset()

    # ---------------------------------------------------------------- 主入口

    def generate(
        self,
        prompt: Union[str, List[int]],
        max_tokens: int,
        stream: bool = True,
        temperature: float = 0.0,
        ignore_eos: bool = True,
        extra: Optional[Dict[str, Any]] = None,
    ) -> GenResult:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": temperature,
            "ignore_eos": ignore_eos,
        }
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        if extra:
            payload.update(extra)

        t0 = time.perf_counter()
        resp = self._request(payload)
        if resp.status != 200:
            try:
                detail = resp.read()[:300].decode("utf-8", "replace")
            except Exception:
                detail = ""
            raise RuntimeError(f"HTTP {resp.status}: {detail}")

        if not stream:
            raw = resp.read()
            t1 = time.perf_counter()
            obj = json.loads(raw)
            usage = obj.get("usage") or {}
            text = ""
            try:
                text = obj["choices"][0].get("text", "") or ""
            except (KeyError, IndexError):
                pass
            return GenResult(
                ttft_ms=(t1 - t0) * 1000.0,
                itl_ms=[],
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
                latency_ms=(t1 - t0) * 1000.0,
                text=text,
            )

        stamps: List[float] = []
        pieces: List[str] = []
        usage: Dict[str, Any] = {}
        while True:
            line = resp.readline()  # 只等到一个换行，不攒包
            if not line:
                break
            ts = time.perf_counter()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("usage"), dict) and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            piece = ch.get("text")
            if piece is None:  # chat 接口
                delta = ch.get("delta") or {}
                piece = delta.get("content")
            if piece:
                stamps.append(ts)
                pieces.append(piece)
        t1 = time.perf_counter()

        # 把响应读干净，否则这条连接不能复用（也避免对端 RST）
        try:
            resp.read()
        except Exception:
            self._reset()

        if not stamps:
            raise RuntimeError("没有收到任何 token chunk")

        ttft = (stamps[0] - t0) * 1000.0
        itl = [(stamps[i] - stamps[i - 1]) * 1000.0 for i in range(1, len(stamps))]
        return GenResult(
            ttft_ms=ttft,
            itl_ms=itl,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", len(stamps))),
            latency_ms=(t1 - t0) * 1000.0,
            text="".join(pieces),
        )

    def health(self) -> bool:
        try:
            conn = self._conn()
            conn.request("GET", "/health")
            r = conn.getresponse()
            r.read()
            return r.status < 500
        except Exception:
            self._reset()
            return False
