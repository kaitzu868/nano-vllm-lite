set -u
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
export NANOVLLM_FLAT_COMPILE=1
P=/root/miniconda3/bin/python
SP=/root/miniconda3/lib/python3.12/site-packages
cd /root/autodl-tmp/work/nano-vllm-lite || exit 1
M=/root/autodl-tmp/work/models/Qwen3-0.6B
OUT=/root/autodl-tmp/out
mkdir -p "$OUT"

echo "=== A/B：禁用融合 kernel（回退 eager） $(date +%H:%M:%S) ==="
mv "$SP"/fused_add_rmsnorm*.so /root/fused_add_rmsnorm.so.bak
$P -c "import sys; sys.path.insert(0,'.'); from nano_vllm.kernels import is_cuda_kernels_available as f; print('kernels available =', f())"

$P -m benchmarks.bench 1 --model "$M" --scenarios low_latency mixed \
   --output "$OUT/l1_nokernel.json" 2>&1 | tail -14

echo "=== 恢复 kernel $(date +%H:%M:%S) ==="
mv /root/fused_add_rmsnorm.so.bak "$SP"/fused_add_rmsnorm.cpython-312-x86_64-linux-gnu.so
$P -c "import sys; sys.path.insert(0,'.'); from nano_vllm.kernels import is_cuda_kernels_available as f; print('kernels available =', f())"
echo "=== DONE $(date +%H:%M:%S) ==="
