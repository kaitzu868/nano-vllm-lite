set -u
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
export NANOVLLM_FLAT_COMPILE=1
P=/root/miniconda3/bin/python
SP=/root/miniconda3/lib/python3.12/site-packages
SRC=/root/fa_dl/flash_attn-2.6.3

echo "=== 安装 flash_attn 到 site-packages ==="
rm -rf "$SP/flash_attn"
cp -r "$SRC/flash_attn" "$SP/flash_attn"
cp -f "$SRC"/flash_attn_2_cuda*.so "$SP/"
ls -la "$SP"/flash_attn_2_cuda*.so
ls "$SP/flash_attn" | head -12

echo
echo "=== 1) 导入检查 ==="
$P - <<'PY'
import torch, flash_attn, flash_attn_2_cuda
print("torch", torch.__version__, "| flash_attn", flash_attn.__version__)
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
print("import ok")
PY

echo
echo "=== 2) sm89 上跑真 kernel（GQA + varlen + kvcache） ==="
$P - <<'PY'
import torch
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

torch.manual_seed(0)
dev = "cuda"
T, HQ, HKV, D = 16, 4, 2, 64
q = torch.randn(T, HQ, D, dtype=torch.float16, device=dev)
k = torch.randn(T, HKV, D, dtype=torch.float16, device=dev)
v = torch.randn(T, HKV, D, dtype=torch.float16, device=dev)
cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
out = flash_attn_varlen_func(q, k, v, cu, cu, T, T, causal=True)
print("varlen ok:", tuple(out.shape), out.dtype, "mean_abs=%.4f" % out.abs().mean().item())

q2 = torch.randn(2, 2, HQ, D, dtype=torch.float16, device=dev)
k2 = torch.randn(2, 8, HKV, D, dtype=torch.float16, device=dev)
v2 = torch.randn(2, 8, HKV, D, dtype=torch.float16, device=dev)
o2 = flash_attn_with_kvcache(q2, k2, v2, causal=True)
print("kvcache ok:", tuple(o2.shape), "mean_abs=%.4f" % o2.abs().mean().item())
print("GPU:", torch.cuda.get_device_name(0), "| cc", torch.cuda.get_device_capability(0))
PY
