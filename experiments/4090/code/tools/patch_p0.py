# -*- coding: utf-8 -*-
"""P0 补丁（幂等）：抢占计数 + 更大样本的场景 + goodput。

跑之前备份原文件到 *.p0bak。重复执行只会替换标记块，不会叠加。
"""
from __future__ import annotations

import os

import pathlib
import re
import shutil

ROOT = pathlib.Path(os.environ.get("NVL_ROOT", "/root/autodl-tmp/work/nano-vllm-lite"))
SCHED = ROOT / "nano_vllm/engine/scheduler.py"
L1 = ROOT / "benchmarks/level1_service.py"

MARK = "# --- P0 instrumentation ---"


def backup(p: pathlib.Path) -> None:
    bak = p.with_suffix(p.suffix + ".p0bak")
    if not bak.exists():
        shutil.copy2(p, bak)


def patch_scheduler() -> None:
    backup(SCHED)
    s = SCHED.read_text(encoding="utf-8")
    if MARK in s:
        print("scheduler.py 已打过补丁，跳过")
        return

    # 1) 计数器
    anchor = "        self.waiting: deque[Sequence] = deque()\n"
    assert anchor in s, "找不到 waiting 初始化锚点"
    counters = (
        f"        {MARK}\n"
        "        self.step_count = 0\n"
        "        self.prefill_steps = 0\n"
        "        self.preempt_count = 0\n"
        "        self.preempted_tokens = 0\n"
        "        self.prefill_tokens = 0\n"
        "        self.decode_tokens = 0\n"
    )
    s = s.replace(anchor, counters + anchor, 1)

    # 2) schedule() 入口计数
    sched_anchor = "        if self.enable_chunked_prefill:\n            return self._schedule_chunked()"
    assert sched_anchor in s
    s = s.replace(
        sched_anchor,
        "        self.step_count += 1\n" + sched_anchor,
        1,
    )

    # 3) preempt() 计数：抢掉多少已经算过的 token（= 白算的量）
    pre_anchor = "        seq.status = SequenceStatus.WAITING\n        seq.is_prefill = True\n"
    assert pre_anchor in s, "找不到 preempt 锚点"
    s = s.replace(
        pre_anchor,
        "        self.preempt_count += 1\n"
        "        self.preempted_tokens += seq.num_cached_tokens\n" + pre_anchor,
        1,
    )

    # 4) 每步结束后累计 prefill / decode token 数（postprocess 里 num_scheduled_tokens 还没清零）
    post_anchor = "        for seq, token_id in zip(seqs, token_ids):\n"
    assert post_anchor in s
    s = s.replace(
        post_anchor,
        "        for seq in seqs:\n"
        "            if seq.is_prefill:\n"
        "                self.prefill_tokens += seq.num_scheduled_tokens\n"
        "            else:\n"
        "                self.decode_tokens += seq.num_scheduled_tokens\n"
        "        if any(seq.is_prefill for seq in seqs):\n"
        "            self.prefill_steps += 1\n\n" + post_anchor,
        1,
    )
    SCHED.write_text(s, encoding="utf-8")
    print("scheduler.py 已打补丁")


def patch_level1() -> None:
    backup(L1)
    s = L1.read_text(encoding="utf-8")
    if "goodput_tps" in s:
        print("level1_service.py 已打过补丁，跳过")
        return

    # 1) 结果字段
    anchor = "    peak_mem_gb: float = 0\n"
    assert anchor in s
    s = s.replace(
        anchor,
        anchor
        + "    steps: int = 0\n"
        "    prefill_steps: int = 0\n"
        "    preempt_events: int = 0\n"
        "    preempted_tokens: int = 0\n"
        "    goodput_tps: float = 0\n",
        1,
    )

    # 2) 场景：520 请求的混合负载（P99 样本量 >= 500）
    sc_anchor = '        dict(name="混合-64短+4长", num_requests=68, input_lens=[128] * 64 + [2048] * 4, output_len=128),\n'
    assert sc_anchor in s
    s = s.replace(
        sc_anchor,
        sc_anchor
        + '        dict(name="混合-512短+8长", num_requests=520,\n'
        '             input_lens=[128] * 512 + [2048] * 8, output_len=128),\n',
        1,
    )

    L1.write_text(s, encoding="utf-8")
    print("level1_service.py: 字段与场景已加")


def patch_level1_result() -> None:
    """在 run() 里补 goodput 计算，并把计数器接进返回值。"""
    s = L1.read_text(encoding="utf-8")
    if "scheduler.preempt_count" in s:
        print("run() 结果已接好，跳过")
        return

    span_anchor = "        span = max(m[\"end\"] for m in metrics.values() if m[\"end\"]) - t_origin\n"
    assert span_anchor in s, "找不到 span 行"
    goodput_code = span_anchor + (
        "        # P0: goodput —— 同时满足 TTFT<1s 与平均 TPOT<50ms 的请求所贡献的 token/s\n"
        "        _good_tokens = 0\n"
        "        for seq in seqs:\n"
        "            m = metrics[seq.seq_id]\n"
        "            if m[\"first\"] is None or m[\"end\"] is None or not m[\"tok_times\"]:\n"
        "                continue\n"
        "            _ttft = (m[\"first\"] - m[\"submit\"]) * 1000\n"
        "            _tpot = sum(m[\"tok_times\"]) / len(m[\"tok_times\"]) * 1000\n"
        "            if _ttft <= 1000.0 and _tpot <= 50.0:\n"
        "                _good_tokens += m[\"n_tok\"]\n"
        "        _goodput_tps = _good_tokens / span\n"
    )
    s = s.replace(span_anchor, goodput_code, 1)

    m = re.search(r"(\n        result = ScenarioResult\((?:.|\n)*?\n        \)\n)", s)
    assert m, "找不到 result = ScenarioResult 块"
    block = m.group(1)
    extra = (
        "            steps=scheduler.step_count,\n"
        "            prefill_steps=scheduler.prefill_steps,\n"
        "            preempt_events=scheduler.preempt_count,\n"
        "            preempted_tokens=scheduler.preempted_tokens,\n"
        "            goodput_tps=_goodput_tps,\n"
    )
    new_block = block.replace("        )\n", extra + "        )\n", 1)
    s = s.replace(block, new_block, 1)
    L1.write_text(s, encoding="utf-8")
    print("run() 的 goodput 与计数器已接好")


if __name__ == "__main__":
    patch_scheduler()
    patch_level1()
    patch_level1_result()
