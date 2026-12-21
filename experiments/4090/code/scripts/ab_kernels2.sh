set -u
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
export NANOVLLM_FLAT_COMPILE=1
P=/root/miniconda3/bin/python
SP=/root/miniconda3/lib/python3.12/site-packages
REPO=/root/autodl-tmp/work/nano-vllm-lite
cd "$REPO" || exit 1
M=/root/autodl-tmp/work/models/Qwen3-0.6B
OUT=/root/autodl-tmp/out
mkdir -p "$OUT"

echo "=== 移动两处 .so（repo 根目录 + site-packages） $(date +%H:%M:%S) ==="
mkdir -p /root/so_bak
for f in "$REPO"/fused_add_rmsnorm*.so "$REPO"/fused_rope_cuda*.so "$SP"/fused_add_rmsnorm*.so "$SP"/fused_rope_cuda*.so; do
  [ -e "$f" ] && mv "$f" /root/so_bak/ && echo "moved $f"
done

$P -c "import sys; sys.path.insert(0,'$REPO'); from nano_vllm.kernels import is_cuda_kernels_available as f; print('kernels available =', f())"

echo "=== 无 kernel（eager fallback）跑 L1 ==="
$P -m benchmarks.bench 1 --model "$M" --scenarios low_latency mixed \
   --output "$OUT/l1_nokernel.json" 2>&1 | tail -12

echo "=== 恢复 .so $(date +%H:%M:%S) ==="
for f in /root/so_bak/fused_add_rmsnorm*.so /root/so_bak/fused_rope_cuda*.so; do
  [ -e "$f" ] && cp -f "$f" "$SP"/ && cp -f "$f" "$REPO"/ && echo "restored $(basename $f)"
done
$P -c "import sys; sys.path.insert(0,'$REPO'); from nano_vllm.kernels import is_cuda_kernels_available as f; print('kernels available =', f())"
echo "=== DONE $(date +%H:%M:%S) ==="
