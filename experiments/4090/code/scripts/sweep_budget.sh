set -u
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
export NANOVLLM_FLAT_COMPILE=1
export NANOVLLM_BENCH_SEED=42
P=/root/miniconda3/bin/python
REPO=/root/autodl-tmp/work/nano-vllm-lite
cd "$REPO" || exit 1
M=/root/autodl-tmp/work/models/Qwen3-0.6B
OUT=/root/autodl-tmp/out
mkdir -p "$OUT"

for B in 1024 2048 4096 8192; do
  echo "########## prefill_budget=$B  $(date +%H:%M:%S) ##########"
  NANOVLLM_PREFILL_BUDGET=$B $P -m benchmarks.bench 1 --model "$M" \
     --scenarios mixed high_throughput --output "$OUT/budget_$B.json" 2>&1 | tail -9
done

echo "########## 对比：传统调度（chunked off） ########## $(date +%H:%M:%S)"
$P -m benchmarks.bench 1 --model "$M" --scenarios mixed high_throughput \
   --disable-chunked-prefill --output "$OUT/budget_traditional.json" 2>&1 | tail -9

echo "=== DONE $(date +%H:%M:%S) ==="
