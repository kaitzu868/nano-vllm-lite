"""INT8 KV Cache：写入量化 + 融合反量化的 paged decode attention。

为什么是 int8 而不是 fp8：
  仓库自带的 FP8 KV 路径在 sm89 上直接崩（Triton 的 fp8 类型转换要求 sm90），
  而 int8 的转换在任何架构上都有原生指令。容量账完全一样：112 KiB/token → 56 KiB/token，
  2048 上下文的最大并发从 91 涨到 ~182。

设计（与 KIVI / KVQuant 的取舍一致）：
  - 对称量化，零点固定为 0：`q = round(x / s)`，`s = max|x| / 127`；
  - 粒度取 per-token-per-kv_head（动态，不需要校准集，对分布漂移不敏感）；
  - scale 单独存成 fp16，按 slot 索引，跟 KV 一起按页管理；
  - decode 时在 kernel 里就地反量化（不落回 bf16 中间张量，否则白省带宽）。

已知限制：
  - 不支持 prefix cache 回放（那条路径要先把整块 KV 反量化回 bf16，
    20 GiB 池子会直接涨到 40 GiB 而 OOM）。用 int8 时必须关掉 prefix caching。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def int8_paged_attention_decode_kernel(
    out_ptr,
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    block_tables_ptr,
    context_lens_ptr,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    max_num_blocks: tl.constexpr,
    BLOCK_N: tl.constexpr,
    scale: tl.constexpr,
):
    """Paged decode attention，KV 以 int8 存储、在寄存器里反量化。

    Grid: (batch, num_heads)
    每个 program 负责一条序列的一个 head，按 block 流式读取 KV，
    online softmax 边算边归并 —— 全程不落地 bf16 的 KV 副本。
    """
    seq_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    num_heads_per_kv = num_heads // num_kv_heads
    kv_head_idx = head_idx // num_heads_per_kv

    context_len = tl.load(context_lens_ptr + seq_idx)
    D = num_kv_heads * head_dim

    dim_offsets = tl.arange(0, head_dim)
    q_offset = seq_idx * num_heads * head_dim + head_idx * head_dim
    q = tl.load(q_ptr + q_offset + dim_offsets).to(tl.float32)

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([head_dim], dtype=tl.float32)

    for block_idx in range(max_num_blocks):
        block_start = block_idx * block_size
        block_valid = block_start < context_len
        physical_block = tl.load(
            block_tables_ptr + seq_idx * max_num_blocks + block_idx,
            mask=block_valid,
            other=0,
        )
        for sub in range(0, block_size, BLOCK_N):
            offs = block_start + sub + tl.arange(0, BLOCK_N)
            valid = offs < context_len
            slot = physical_block * block_size + sub + tl.arange(0, BLOCK_N)

            k_ptrs = k_cache_ptr + slot[:, None] * D + kv_head_idx * head_dim + dim_offsets[None, :]
            k = tl.load(k_ptrs, mask=valid[:, None], other=0).to(tl.float32)
            k_scale = tl.load(
                k_scale_ptr + slot * num_kv_heads + kv_head_idx, mask=valid, other=0.0
            ).to(tl.float32)
            k = k * k_scale[:, None]

            qk = tl.sum(q[None, :] * k, axis=1) * scale
            qk = tl.where(valid, qk, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = v_cache_ptr + slot[:, None] * D + kv_head_idx * head_dim + dim_offsets[None, :]
            v = tl.load(v_ptrs, mask=valid[:, None], other=0).to(tl.float32)
            v_scale = tl.load(
                v_scale_ptr + slot * num_kv_heads + kv_head_idx, mask=valid, other=0.0
            ).to(tl.float32)
            v = v * v_scale[:, None]

            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

    out = acc / tl.maximum(l_i, 1e-10)
    tl.store(
        out_ptr + seq_idx * num_heads * head_dim + head_idx * head_dim + dim_offsets,
        out.to(q_ptr.dtype.element_ty),
    )


def quantize_kv(k: torch.Tensor, v: torch.Tensor):
    """对称 per-token per-head 量化，返回 (int8 k, int8 v, fp16 k_scale, fp16 v_scale)。"""
    kf = k.float()
    vf = v.float()
    k_scale = (kf.abs().amax(dim=-1) / 127.0).clamp_(min=1e-8)
    v_scale = (vf.abs().amax(dim=-1) / 127.0).clamp_(min=1e-8)
    kq = (kf / k_scale[..., None]).round_().clamp_(-127, 127).to(torch.int8)
    vq = (vf / v_scale[..., None]).round_().clamp_(-127, 127).to(torch.int8)
    return kq, vq, k_scale.half(), v_scale.half()


def store_kvcache_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """把本步的 K/V 量化后写进 paged cache。"""
    num_tokens, num_heads, head_dim = key.shape
    kq, vq, ks, vs = quantize_kv(key, value)
    slot_mapping = slot_mapping.long()
    k_cache.view(-1, num_heads * head_dim).index_copy_(0, slot_mapping, kq.view(num_tokens, -1))
    v_cache.view(-1, num_heads * head_dim).index_copy_(0, slot_mapping, vq.view(num_tokens, -1))
    k_scale.view(-1, num_heads).index_copy_(0, slot_mapping, ks)
    v_scale.view(-1, num_heads).index_copy_(0, slot_mapping, vs)


def custom_int8_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
    block_size: int,
    BLOCK_N: int = 64,
) -> torch.Tensor:
    batch_size, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    max_num_blocks = block_tables.shape[1]

    out = torch.empty_like(q)
    int8_paged_attention_decode_kernel[(batch_size, num_heads)](
        out,
        q,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        block_tables,
        context_lens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        max_num_blocks=max_num_blocks,
        BLOCK_N=BLOCK_N,
        scale=scale,
    )
    return out
