"""KV capacity and graph reuse checks. Only the Triton parity test needs CUDA."""

from types import SimpleNamespace

import pytest
import torch

from nano_vllm.engine.model_runner import ModelRunner, kv_cache_layout
from nano_vllm.utils.context import reset_context


@pytest.mark.parametrize(
    "mode,bytes_per_token,spare",
    [("bf16", 114688, 0), ("fp8", 57344, 0), ("int8", 58240, 2)],
)
def test_page_capacity(mode, bytes_per_token, spare):
    hf = SimpleNamespace(
        num_hidden_layers=28,
        num_key_value_heads=8,
        hidden_size=1024,
        num_attention_heads=16,
        head_dim=128,
        torch_dtype=torch.bfloat16,
    )
    cfg = SimpleNamespace(
        hf_config=hf,
        kvcache_block_size=256,
        max_num_seqs=512,
        enable_int8_kvcache=mode == "int8",
        enable_fp8_kvcache=mode == "fp8",
        enforce_eager=False,
    )
    page = 256 * bytes_per_token
    assert kv_cache_layout(cfg, 100 * page - 1, 1) == (99, 99 - spare)
    assert kv_cache_layout(cfg, 50 * page, 2) == (100, 100 - spare)
    with pytest.raises(ValueError, match="Insufficient"):
        kv_cache_layout(cfg, spare * page, 1)
    cfg.enforce_eager = True
    assert kv_cache_layout(cfg, page, 1) == (1, 1)


@pytest.mark.parametrize("padding", [torch.full((4,), -1), torch.arange(512, 516)])
def test_smaller_replay_cannot_overwrite_old_slots(padding):
    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(enforce_eager=False)
    runner.model = SimpleNamespace(compute_logits=lambda x: x)
    runner.graphs = {4: SimpleNamespace(replay=lambda: None)}
    runner.graph_hidden = {4: torch.zeros(4, 8)}
    runner.graph_padding_slots = padding
    static = {
        key: torch.zeros(4, dtype=torch.long) for key in ("input_ids", "positions", "slot_mapping", "context_lens")
    }
    static["block_tables"] = torch.zeros(4, 1, dtype=torch.long)
    runner.graph_vars = {4: static}
    try:
        for n in [4, 3]:
            runner.input_ids = runner.positions = torch.arange(n)
            runner.decode_slot_mapping = torch.arange(10, 10 + n)
            runner.decode_context_lens = torch.full((n,), 11)
            runner.decode_block_tables = torch.ones(n, 1, dtype=torch.long)
            assert runner.run_model(False).shape == (n, 8)
        assert static["slot_mapping"].tolist() == [10, 11, 12, padding[-1].item()]
        assert static["context_lens"].tolist() == [11, 11, 11, 1]
        assert static["block_tables"][-1, 0] == 0
    finally:
        reset_context()


@pytest.mark.gpu
def test_int8_paged_decode_matches_dequantized_reference():
    """Compare with the same stored INT8 data, including a non-contiguous page boundary."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from nano_vllm.layers.int8_kv import custom_int8_decode_attention, store_kvcache_int8

    lengths = [1, 255, 256, 257]
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(42)
    q = torch.randn(4, 4, 128, device=device, dtype=torch.float16, generator=gen)
    kv = torch.empty(2, 5, 256, 2, 128, device=device, dtype=torch.int8)
    scales = torch.empty(2, 5, 256, 2, device=device, dtype=torch.float16)
    values = torch.randn(2, 1280, 2, 128, device=device, dtype=q.dtype, generator=gen)
    slots = torch.randperm(1280, device=device, generator=gen)
    store_kvcache_int8(*values, *kv, *scales, slots)
    restored = kv.float() * scales.float().unsqueeze(-1)
    torch.testing.assert_close(restored.flatten(1, 2)[:, slots], values.float(), rtol=0.001, atol=0.025)
    tables = torch.tensor([[1, -1], [2, -1], [3, -1], [4, 0]], device=device, dtype=torch.int32)
    actual = custom_int8_decode_attention(
        q, *kv, *scales, tables, torch.tensor(lengths, device=device, dtype=torch.int32), 128**-0.5, 256
    )
    for i, length in enumerate(lengths):
        pages = tables[i, : (length + 255) // 256].long()
        k, v = restored[:, pages].flatten(1, 2)[:, :length].repeat_interleave(2, dim=2)
        weights = (torch.einsum("hd,thd->ht", q[i].float(), k) * 128**-0.5).softmax(-1)
        expected = torch.einsum("ht,thd->hd", weights, v)
        torch.testing.assert_close(actual[i].float(), expected, rtol=0.002, atol=0.001)
