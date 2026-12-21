# -*- coding: utf-8 -*-
"""泊松到达的正确实现（纯函数，不依赖 torch，可本地单测）。

为什么单独抽出来：原实现有两处错误（见 `project/code/DEFECTS.md` 缺陷 1），
而这两处都藏在"看起来很像"的循环里 —— 抽成纯函数之后可以直接对分布做断言，
不必上 GPU。

术语：`arrivals[k]` 是第 k 个请求的**累积**到达时刻（秒，从 t_origin 起算）。
"""
from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple


def poisson_arrivals(n: int, rate: float, rng: Optional[random.Random] = None) -> List[float]:
    """返回 n 个请求的累积到达时刻（秒），相邻间隔服从 Exp(rate)。

    correct: t_k = t_{k-1} + Exp(rate)     <- 本函数，方差 ~ k/rate²
    wrong  : t_k = Exp(rate) * k           <- 旧实现，方差被放大 k 倍

    两者均值相同（都是 k/rate），所以"平均到达率"看上去是对的，
    只有把到达时间分布画出来、或让请求在到达过程里就开始处理，才会露馅。
    """
    if n <= 0:
        return []
    if rate <= 0:
        raise ValueError("rate 必须 > 0；闭环保留请走 request_rate=0 的分支")
    draw = rng.expovariate if rng is not None else random.expovariate
    out: List[float] = []
    t = 0.0
    for _ in range(n):
        t += draw(rate)
        out.append(t)
    return out


def due_count(arrivals: Sequence[float], now: float, cursor: int) -> int:
    """`arrivals` 升序、`cursor` 为下一个未提交下标；返回已到期但未提交的个数。"""
    n = len(arrivals)
    j = cursor
    while j < n and arrivals[j] <= now:
        j += 1
    return j - cursor


def admission_plan(
    arrivals: Sequence[float], step_times: Sequence[float]
) -> Tuple[List[List[int]], int]:
    """模拟"每步开始前提交已到期请求"的时序，纯离线复算。

    返回 `(plan, leftover)`：`plan[i]` 是第 i 个引擎步开始前应提交的请求下标，
    `leftover` 是跑完这些步之后仍然没到期的请求数（>0 说明还得继续循环）。
    """
    plan: List[List[int]] = []
    cursor = 0
    t = 0.0
    for dt in step_times:
        k = due_count(arrivals, t, cursor)
        plan.append(list(range(cursor, cursor + k)))
        cursor += k
        t += dt
    return plan, len(arrivals) - cursor
