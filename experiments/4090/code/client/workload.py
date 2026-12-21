"""负载发生器。

设计要点（也是简历里"自建压测框架"那句话的含金量所在）：
1. 输入/输出长度分布可配 —— 固定长度测不出 chunked prefill 的收益，必须长短混合。
2. 到达模式区分 closed-loop（固定并发，测吞吐上限）和 poisson（真实线上，测尾延迟）。
3. shared_prefix_tokens —— 用同一段前缀喂所有请求，专门测前缀缓存命中率。
4. 直接产出 token id，避免不同 tokenizer 导致实际长度漂移（这是"数字不可复现"的头号原因）。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, asdict
from typing import List, Optional


@dataclass
class Workload:
    num_requests: int = 128
    prompt_len_min: int = 128
    prompt_len_max: int = 512
    output_len_min: int = 64
    output_len_max: int = 256
    prompt_dist: str = "uniform"     # uniform | lognormal | bimodal
    output_dist: str = "uniform"     # uniform | lognormal
    arrival: str = "closed"          # closed | poisson
    concurrency: int = 32            # closed-loop 时的并发数
    qps: float = 4.0                 # poisson 时的到达率
    shared_prefix_tokens: int = 0     # >0 时所有请求共享同一段前缀
    vocab_size: int = 1500
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Req:
    req_id: int
    prompt_ids: List[int]
    max_tokens: int
    arrival_ms: float
    shared_prefix_len: int = 0


def _sample_len(rng: random.Random, lo: int, hi: int, dist: str) -> int:
    if hi <= lo:
        return lo
    if dist == "lognormal":
        # 以区间中点为均值构造对数正态，再夹到 [lo, hi]
        mid = (lo + hi) / 2.0
        sigma = 0.6
        mu = math.log(max(1.0, mid)) - sigma * sigma / 2
        v = int(rng.lognormvariate(mu, sigma))
        return max(lo, min(hi, v))
    if dist == "bimodal":
        # 70% 短请求 + 30% 长请求：专门用来压 chunked prefill / 抢占逻辑
        if rng.random() < 0.7:
            return rng.randint(lo, max(lo, lo + (hi - lo) // 5))
        return rng.randint(max(lo, hi - (hi - lo) // 3), hi)
    return rng.randint(lo, hi)


def build(w: Workload) -> List[Req]:
    rng = random.Random(w.seed)
    shared = [rng.randrange(w.vocab_size) for _ in range(w.shared_prefix_tokens)]
    reqs: List[Req] = []
    t = 0.0
    for i in range(w.num_requests):
        plen = _sample_len(rng, w.prompt_len_min, w.prompt_len_max, w.prompt_dist)
        olen = _sample_len(rng, w.output_len_min, w.output_len_max, w.output_dist)
        body_len = max(1, plen - len(shared))
        ids = shared + [rng.randrange(w.vocab_size) for _ in range(body_len)]
        if w.arrival == "poisson":
            t += rng.expovariate(max(w.qps, 1e-6)) * 1000.0
            arrival = t
        else:
            arrival = 0.0
        reqs.append(Req(i, ids, olen, arrival, shared_prefix_len=len(shared)))
    return reqs


def estimate_kv_bytes(w: Workload, num_layers: int, num_kv_heads: int, head_dim: int,
                      dtype_bytes: int = 2) -> float:
    """估算满负载 KV 占用，用来解释"为什么 256 并发能把 24G 卡吃满"。

    0.6B (28 层, 8 KV head, head_dim 128, fp16) => 112 KB/token
    """
    per_tok = 2 * num_layers * num_kv_heads * head_dim * dtype_bytes
    avg_ctx = (w.prompt_len_min + w.prompt_len_max) / 2 + (w.output_len_min + w.output_len_max) / 2
    total_tokens = w.num_requests * avg_ctx
    return per_tok * total_tokens / (1024 ** 2)
