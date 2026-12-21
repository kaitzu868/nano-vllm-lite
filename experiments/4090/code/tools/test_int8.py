#!/usr/bin/env python3
"""int8 KV 的两级验证。

Part 1（数值）：随机 KV -> 量化入池 -> 用 Triton kernel 做 decode attention，
               与"先在 torch 里反量化再算"的参考实现逐元素对比。
Part 2（端到端）：同一 prompt 分别用 bf16 / int8 引擎做贪心生成，比较前 32 个 token。
"""
from __future__ import annotations

import math
import sys

import torch

sys.path.insert(0, "/root/autodl-tmp/work/nano-vllm-lite")

from nano_vllm.layers.int8_kv import (  # noqa: E402
    custom_int8_decode_attention,
    store_kvcache_int8,
)

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)

BATCH, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 3, 16, 8, 128
BLOCK_SIZE, NUM_BLOCKS = 256, 8
CONTEXT_LENS = [1, 40, 300]
dev = "cuda"


def part1() -> None:
    print("=" * 60)
    print("Part 1: kernel vs 参考实现（同一份量化数据）")

    k_cache = torch.zeros(NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.int8, device=dev)
    v_cache = torch.zeros_like(k_cache)
    k_scale = torch.zeros(NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, dtype=torch.float16, device=dev)
    v_scale = torch.zeros_like(k_scale)

    max_blocks = NUM_BLOCKS
    block_tables = torch.stack(
        [torch.randperm(NUM_BLOCKS, device=dev)[:max_blocks] for _ in range(BATCH)]
    ).to(torch.int32)

    # 把每条序列的 KV 用 store_kvcache_int8 写进池子（模拟 decode 前已经写好的状态）
    for b, ctx_len in enumerate(CONTEXT_LENS):
        k = torch.randn(ctx_len, NUM_KV_HEADS, HEAD_DIM, device=dev, dtype=torch.float16)
        v = torch.randn(ctx_len, NUM_KV_HEADS, HEAD_DIM, device=dev, dtype=torch.float16)
        slots = []
        for pos in range(ctx_len):
            blk = block_tables[b, pos // BLOCK_SIZE].item()
            slots.append(blk * BLOCK_SIZE + pos % BLOCK_SIZE)
        store_kvcache_int8(
            k, v, k_cache, v_cache, k_scale, v_scale,
            torch.tensor(slots, dtype=torch.int64, device=dev),
        )

    q = torch.randn(BATCH, NUM_HEADS, HEAD_DIM, device=dev, dtype=torch.float16)
    ctx_lens = torch.tensor(CONTEXT_LENS, dtype=torch.int32, device=dev)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    got = custom_int8_decode_attention(
        q, k_cache, v_cache, k_scale, v_scale, block_tables, ctx_lens, scale,
        block_size=BLOCK_SIZE,
    )

    # 参考实现：把用到的 slot 反量化出来，用 torch 算完整 softmax
    ref = torch.zeros_like(q, dtype=torch.float32)
    kd = k_cache.view(-1, NUM_KV_HEADS * HEAD_DIM).float()
    vd = v_cache.view(-1, NUM_KV_HEADS * HEAD_DIM).float()
    ks = k_scale.view(-1, NUM_KV_HEADS).float()
    vs = v_scale.view(-1, NUM_KV_HEADS).float()
    for b, ctx_len in enumerate(CONTEXT_LENS):
        slots = torch.tensor(
            [block_tables[b, p // BLOCK_SIZE].item() * BLOCK_SIZE + p % BLOCK_SIZE for p in range(ctx_len)],
            dtype=torch.int64, device=dev,
        )
        k_all = (kd[slots].view(ctx_len, NUM_KV_HEADS, HEAD_DIM) * ks[slots][:, :, None]).float()
        v_all = (vd[slots].view(ctx_len, NUM_KV_HEADS, HEAD_DIM) * vs[slots][:, :, None]).float()
        for h in range(NUM_HEADS):
            kvh = h // (NUM_HEADS // NUM_KV_HEADS)
            qh = q[b, h].float()
            logits = (k_all[:, kvh, :] @ qh) * scale
            p = torch.softmax(logits, dim=0)
            ref[b, h] = p @ v_all[:, kvh, :]

    got_f = got.float()
    denom = ref.abs().mean().clamp_min(1e-6)
    max_abs = (got_f - ref).abs().max().item()
    rel = max_abs / denom.item()
    print(f"  参考输出量级 mean|ref| = {denom.item():.4f}")
    print(f"  最大绝对误差 = {max_abs:.5f}   相对误差 = {rel:.2%}")
    cos = torch.nn.functional.cosine_similarity(got_f.flatten(), ref.flatten(), dim=0).item()
    print(f"  余弦相似度 = {cos:.6f}")
    assert cos > 0.999, "kernel 与参考实现不一致"
    print("  PASS")


def part2() -> None:
    print("=" * 60)
    print("Part 2: 端到端贪心生成，bf16 vs int8")
    from benchmarks.level1_service import ServiceBenchmark
    from nano_vllm.engine.scheduler import Scheduler
    from nano_vllm.engine.sequence import Sequence
    from nano_vllm.sampling_params import SamplingParams

    model = "/root/autodl-tmp/work/models/Qwen3-0.6B"
    prompt = list(range(1000, 1128))  # 直接给 token id，避开 tokenizer

    def generate_greedy(bench, prompt_tokens, max_tokens=32):
        scheduler = Scheduler(bench.config)
        # 引擎不支持 temperature=0（greedy），用 1e-5 近似 argmax
        sp = SamplingParams(temperature=1e-5, max_tokens=max_tokens, ignore_eos=True)
        seq = Sequence(list(prompt_tokens), sp)
        scheduler.add(seq)
        while not scheduler.is_finished():
            scheduled, has_prefill = scheduler.schedule()
            token_ids = bench.model_runner.call("run", scheduled, has_prefill)
            scheduler.postprocess(scheduled, token_ids)
        return list(seq.completion_token_ids)

    outs = {}
    for name, kwargs in [
        ("bf16", dict(enable_fp8_kvcache=False)),
        ("int8", dict(enable_fp8_kvcache=False, enable_int8_kvcache=True)),
    ]:
        bench = ServiceBenchmark(model, max_model_len=2048, enable_chunked_prefill=True, **kwargs)
        args = bench.config
        print(
            f"  {name:>4} init: blocks={args.num_kvcache_blocks} "
            f"pool={args.num_kvcache_blocks * args.kvcache_block_size * 2 * 28 * 8 * 128 * (1 if name == 'int8' else 2) / 2**30:.2f} GiB "
            f"prefix_cache={args.enable_prefix_caching}"
        )
        tokens = generate_greedy(bench, prompt)
        outs[name] = tokens
        print(f"  {name:>4}: {tokens}")
        del bench
        torch.cuda.empty_cache()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    same = sum(a == b for a, b in zip(outs["bf16"], outs["int8"]))
    print(f"  前 32 token 一致数 = {same}/32")
    assert same >= 28, "int8 生成质量退化过多"


if __name__ == "__main__":
    part1()
    if "--with-e2e" in sys.argv:
        part2()
    else:
        print("（跳过 Part 2，加 --with-e2e 运行）")
