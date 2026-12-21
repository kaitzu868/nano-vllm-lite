"""算子级微基准：自己算带宽，不依赖仓库里那套（可疑的）GB/s 公式。

对照：eager 两算子（add + rmsnorm） vs 手写融合 kernel。
带宽口径统一为「读 x、读 residual、写 residual、写 y」= 4 × N × H × 2 字节。
"""
import statistics
import sys

import torch

sys.path.insert(0, "/root/autodl-tmp/work/nano-vllm-lite")
from nano_vllm.kernels import apply_add_rmsnorm, is_cuda_kernels_available  # noqa: E402

DEV = "cuda"
DT = torch.float16
H = 1024
EPS = 1e-6
PEAK_GBS = 1008.0  # RTX 4090 标称峰值带宽


def eager_add_rmsnorm(x, residual, weight):
    r = residual + x
    var = r.float().pow(2).mean(-1, keepdim=True)
    y = (r * torch.rsqrt(var + EPS)).to(DT) * weight
    return y, r


def timed(fn, iters=50, warmup=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    print("CUDA kernels available:", is_cuda_kernels_available(), "| GPU:", torch.cuda.get_device_name(0))
    print(f"hidden={H} 峰值带宽假设={PEAK_GBS} GB/s\n")
    print(f"{'tokens':>8} {'eager ms':>9} {'fused ms':>9} {'加速':>7} "
          f"{'eager GB/s':>11} {'fused GB/s':>11} {'roofline':>9}")
    print("-" * 74)

    for N in (1024, 4096, 16384, 65536):
        x = torch.randn(N, H, dtype=DT, device=DEV) * 0.01
        res = torch.randn(N, H, dtype=DT, device=DEV) * 0.01
        w = torch.randn(H, dtype=DT, device=DEV)

        t_eager = timed(lambda: eager_add_rmsnorm(x, res, w))
        t_fused = timed(lambda: apply_add_rmsnorm(x, res, w, EPS))

        nbytes = 4 * N * H * 2
        gbs_eager = nbytes / (t_eager * 1e6)
        gbs_fused = nbytes / (t_fused * 1e6)
        print(f"{N:>8} {t_eager:>9.3f} {t_fused:>9.3f} {t_eager / t_fused:>6.2f}x "
              f"{gbs_eager:>11.0f} {gbs_fused:>11.0f} {100 * gbs_fused / PEAK_GBS:>8.1f}%")

    print("\n口径：eager = residual+x 后 rmsnorm（多算子、多次 HBM 往返）；"
          "fused = 单 kernel 内完成 add+rmsnorm。")


if __name__ == "__main__":
    main()
