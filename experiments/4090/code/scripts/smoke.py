"""冒烟测试：用 L1 压测器最小的一个场景，确认引擎能跑通并输出时间指标。"""
import os
import sys
import time

import torch

sys.path.insert(0, "/root/autodl-tmp/work/nano-vllm-lite")

from benchmarks.level1_service import ServiceBenchmark  # noqa: E402
from nano_vllm.kernels import is_cuda_kernels_available  # noqa: E402

MODEL = "/root/autodl-tmp/work/models/Qwen3-0.6B"

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA kernels available:", is_cuda_kernels_available())
print("torch:", torch.__version__)

t0 = time.perf_counter()
bench = ServiceBenchmark(MODEL, max_model_len=2048, enable_chunked_prefill=True, enable_fp8_kvcache=False)
print(f"[init] {time.perf_counter() - t0:.1f}s, "
      f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

r = bench.run(name="smoke", num_requests=8, input_lens=[128] * 8, output_len=32)
print("\n--- smoke 结果 ---")
for k, v in r.__dict__.items():
    print(f"  {k:18s} {v}")
