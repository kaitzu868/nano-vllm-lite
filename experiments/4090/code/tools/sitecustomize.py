import os
import sys

# torch 2.3 的 Dynamo 不支持 Python 3.12；本机是 3.12 + torch 2.3.0+cu121。
# 设 NANOVLLM_FLAT_COMPILE=1 时把 torch.compile 降级为恒等装饰器（即 eager），
# 让引擎能跑起来。仅影响 "torch.compile 基线" 这一列，不影响 CUDA 融合 kernel。
if os.environ.get("NANOVLLM_FLAT_COMPILE") == "1" and sys.version_info >= (3, 12):
    try:
        import torch

        _orig = getattr(torch, "compile", None)
        if _orig is not None and not getattr(_orig, "_nv_flat", False):

            def _flat_compile(fn=None, **kwargs):
                if callable(fn):
                    return fn
                return lambda f: f

            _flat_compile._nv_flat = True
            torch.compile = _flat_compile
            torch._dynamo = getattr(torch, "_dynamo", None)
    except Exception:
        pass
