#!/usr/bin/env python3
"""把 int8 KV Cache 接线进 nano-vllm-lite。

四处改动（全部幂等，改前备份 *.i8bak）：
  1. 安装 nano_vllm/layers/int8_kv.py（kernel + 量化/反量化入口）
  2. config.py           : 新增 enable_int8_kvcache，并强制关闭 prefix caching
  3. model_runner.py     : int8 走 1 byte/element，额外分配 fp16 scale 张量并逐层注入
  4. layers/attention.py : 写入走 quantize、decode 走 int8 kernel、prefill 加守卫
  5. benchmarks/level1_service.py : ServiceBenchmark 暴露 enable_int8_kvcache
"""
from __future__ import annotations

import os

import pathlib
import shutil

ROOT = pathlib.Path(os.environ.get("NVL_ROOT", "/root/autodl-tmp/work/nano-vllm-lite"))
LAYER = ROOT / "nano_vllm" / "layers" / "int8_kv.py"
LOCAL = pathlib.Path(os.environ.get("NVL_INT8_SRC", "/root/int8_kv.py"))


def backup(path: pathlib.Path) -> None:
    bak = path.with_suffix(path.suffix + ".i8bak")
    if not bak.exists():
        shutil.copy2(path, bak)


def patch(path: pathlib.Path, old: str, new: str, *, count: int = 1) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"  [skip] {path.name}: 已打过补丁")
        return
    assert text.count(old) == count, f"{path.name}: 锚点出现 {text.count(old)} 次（期望 {count}）"
    backup(path)
    path.write_text(text.replace(old, new, count), encoding="utf-8")
    print(f"  [ok]   {path.name}")


# ---------------------------------------------------------------- 1. 安装模块
def install_module() -> None:
    assert LOCAL.exists(), "先上传 int8_kv.py 到 /root/int8_kv.py"
    LAYER.write_text(LOCAL.read_text(encoding="utf-8"), encoding="utf-8")
    print("  [ok]   layers/int8_kv.py 已安装")


# ---------------------------------------------------------------- 2. config
def patch_config() -> None:
    cfg = ROOT / "nano_vllm" / "config.py"
    patch(
        cfg,
        "    enable_fp8_kvcache: bool = True\n    enable_prefix_caching: bool = True\n",
        "    enable_fp8_kvcache: bool = True\n"
        "    enable_int8_kvcache: bool = False\n"
        "    enable_prefix_caching: bool = True\n",
    )
    patch(
        cfg,
        '        assert self.kvcache_block_size % 256 == 0, "block_size 必须是 256 的倍数"\n',
        '        assert self.kvcache_block_size % 256 == 0, "block_size 必须是 256 的倍数"\n'
        "        # int8 路径不支持 prefix cache 回放（那条路要先把整块 KV 反量化回 bf16）\n"
        "        if self.enable_int8_kvcache:\n"
        "            assert not self.enable_fp8_kvcache, \"int8 与 fp8 KV 不能同时开\"\n"
        "            self.enable_prefix_caching = False\n",
    )


# ---------------------------------------------------------------- 3. model_runner
def patch_model_runner() -> None:
    mr = ROOT / "nano_vllm" / "engine" / "model_runner.py"
    patch(
        mr,
        "        # FP8: 1 byte/element; FP16: 2 bytes/element\n"
        "        bytes_per_element = 1 if self.config.enable_fp8_kvcache else 2\n",
        "        # FP8 / INT8: 1 byte/element; BF16: 2 bytes/element\n"
        "        quantized = self.config.enable_fp8_kvcache or self.config.enable_int8_kvcache\n"
        "        bytes_per_element = 1 if quantized else 2\n",
    )
    patch(
        mr,
        "        cache_dtype = torch.float8_e4m3fn if self.config.enable_fp8_kvcache else hf_config.torch_dtype\n",
        "        if self.config.enable_int8_kvcache:\n"
        "            cache_dtype = torch.int8\n"
        "        elif self.config.enable_fp8_kvcache:\n"
        "            cache_dtype = torch.float8_e4m3fn\n"
        "        else:\n"
        "            cache_dtype = hf_config.torch_dtype\n",
    )
    # 在往各层注入 cache 之前，额外分配 per-slot scale 并一起注入
    patch(
        mr,
        "        # 将 KV cache 切片分配给每个 Attention 模块\n"
        "        from nano_vllm.layers.attention import Attention\n\n"
        "        layer_idx = 0\n"
        "        for module in self.model.modules():\n"
        "            if isinstance(module, Attention):\n"
        "                module.k_cache = kv_cache[0, layer_idx]\n"
        "                module.v_cache = kv_cache[1, layer_idx]\n"
        "                layer_idx += 1\n",
        "        # INT8 的量化 scale：与 KV 同构地按 (block, slot, kv_head) 索引，存 fp16\n"
        "        if self.config.enable_int8_kvcache:\n"
        "            kv_scale = torch.ones(\n"
        "                2,\n"
        "                num_layers,\n"
        "                self.config.num_kvcache_blocks,\n"
        "                block_size,\n"
        "                num_kv_heads,\n"
        "                dtype=torch.float16,\n"
        "                device='cuda',\n"
        "            )\n"
        "        else:\n"
        "            kv_scale = None\n\n"
        "        # 将 KV cache 切片分配给每个 Attention 模块\n"
        "        from nano_vllm.layers.attention import Attention\n\n"
        "        layer_idx = 0\n"
        "        for module in self.model.modules():\n"
        "            if isinstance(module, Attention):\n"
        "                module.k_cache = kv_cache[0, layer_idx]\n"
        "                module.v_cache = kv_cache[1, layer_idx]\n"
        "                if kv_scale is not None:\n"
        "                    module.k_scale = kv_scale[0, layer_idx]\n"
        "                    module.v_scale = kv_scale[1, layer_idx]\n"
        "                layer_idx += 1\n",
    )


# ---------------------------------------------------------------- 4. attention
def patch_attention() -> None:
    att = ROOT / "nano_vllm" / "layers" / "attention.py"
    patch(
        att,
        "        self.k_cache = torch.empty(0)\n        self.v_cache = torch.empty(0)\n",
        "        self.k_cache = torch.empty(0)\n"
        "        self.v_cache = torch.empty(0)\n"
        "        self.k_scale = torch.empty(0)\n"
        "        self.v_scale = torch.empty(0)\n",
    )
    patch(
        att,
        '    @property\n    def fp8_enabled(self) -> bool:\n'
        '        """当前 KV cache 是否为 FP8 格式"""\n'
        "        return self.k_cache.numel() > 0 and self.k_cache.dtype == torch.float8_e4m3fn\n",
        '    @property\n    def fp8_enabled(self) -> bool:\n'
        '        """当前 KV cache 是否为 FP8 格式"""\n'
        "        return self.k_cache.numel() > 0 and self.k_cache.dtype == torch.float8_e4m3fn\n\n"
        "    @property\n    def int8_enabled(self) -> bool:\n"
        '        """当前 KV cache 是否为 INT8 格式（对称 per-token per-head 量化）"""\n'
        "        return self.k_cache.numel() > 0 and self.k_cache.dtype == torch.int8\n",
    )
    patch(
        att,
        "        if self.k_cache.numel() > 0:\n"
        "            store_kvcache(k, v, self.k_cache, self.v_cache, ctx.slot_mapping, fp8_enabled=self.fp8_enabled)\n",
        "        if self.k_cache.numel() > 0:\n"
        "            if self.int8_enabled:\n"
        "                from nano_vllm.layers.int8_kv import store_kvcache_int8\n\n"
        "                store_kvcache_int8(\n"
        "                    k, v, self.k_cache, self.v_cache,\n"
        "                    self.k_scale, self.v_scale, ctx.slot_mapping,\n"
        "                )\n"
        "            else:\n"
        "                store_kvcache(k, v, self.k_cache, self.v_cache, ctx.slot_mapping, fp8_enabled=self.fp8_enabled)\n",
    )
    # prefill 守卫：int8 下 prefix cache 已经强制关闭，这里只是防止配置被绕开
    patch(
        att,
        "        if ctx.block_tables is not None:\n"
        "            # Prefix cache 命中：使用 paged KV cache\n"
        "            if self.fp8_enabled:\n",
        "        if ctx.block_tables is not None:\n"
        "            # Prefix cache 命中：使用 paged KV cache\n"
        "            if self.int8_enabled:\n"
        '                raise RuntimeError("int8 KV 不支持 prefix cache 回放（会把整块 cache 反量化成 bf16）")\n'
        "            if self.fp8_enabled:\n",
    )
    patch(
        att,
        "        if self.fp8_enabled:\n"
        "            out = custom_fp8_decode_attention(\n",
        "        if self.int8_enabled:\n"
        "            from nano_vllm.layers.int8_kv import custom_int8_decode_attention\n\n"
        "            return custom_int8_decode_attention(\n"
        "                q,\n"
        "                self.k_cache,\n"
        "                self.v_cache,\n"
        "                self.k_scale,\n"
        "                self.v_scale,\n"
        "                ctx.block_tables,\n"
        "                ctx.context_lens,\n"
        "                self.scale,\n"
        "                block_size=self.k_cache.shape[1],\n"
        "            )\n"
        "        if self.fp8_enabled:\n"
        "            out = custom_fp8_decode_attention(\n",
    )


# ---------------------------------------------------------------- 5. benchmark
def patch_benchmark() -> None:
    l1 = ROOT / "benchmarks" / "level1_service.py"
    text = l1.read_text(encoding="utf-8")
    if "enable_int8_kvcache" in text:
        print("  [skip] level1_service.py: 已打过补丁")
        return
    backup(l1)
    text = text.replace(
        "        enable_fp8_kvcache: bool = False,",
        "        enable_fp8_kvcache: bool = False,\n        enable_int8_kvcache: bool = False,",
        1,
    )
    text = text.replace(
        "            enable_fp8_kvcache=enable_fp8_kvcache,",
        "            enable_fp8_kvcache=enable_fp8_kvcache,\n            enable_int8_kvcache=enable_int8_kvcache,",
        1,
    )
    text = text.replace(
        '    parser.add_argument("--enable-fp8-kvcache", action="store_true")',
        '    parser.add_argument("--enable-fp8-kvcache", action="store_true")\n'
        '    parser.add_argument("--enable-int8-kvcache", action="store_true")',
        1,
    )
    text = text.replace(
        "        enable_fp8_kvcache=args.enable_fp8_kvcache,",
        "        enable_fp8_kvcache=args.enable_fp8_kvcache,\n"
        "        enable_int8_kvcache=args.enable_int8_kvcache,",
        1,
    )
    l1.write_text(text, encoding="utf-8")
    print("  [ok]   level1_service.py")


def main() -> None:
    print("安装 int8 KV 补丁 ->", ROOT)
    install_module()
    patch_config()
    patch_model_runner()
    patch_attention()
    patch_benchmark()
    print("完成。跑之前确认 Config 里 enable_prefix_caching 已被强制关闭。")


if __name__ == "__main__":
    main()
