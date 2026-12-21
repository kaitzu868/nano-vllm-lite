set -u
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
export NANOVLLM_FLAT_COMPILE=1
export NANOVLLM_BENCH_SEED=42
P=/root/miniconda3/bin/python
REPO=/root/autodl-tmp/work/nano-vllm-lite
cd "$REPO" || exit 1
M=/root/autodl-tmp/work/models/Qwen3-0.6B
OUT=/root/autodl-tmp/out

for B in 1024 4096; do
  echo "########## 低时延场景 prefill_budget=$B  $(date +%H:%M:%S) ##########"
  NANOVLLM_PREFILL_BUDGET=$B $P -m benchmarks.bench 1 --model "$M" \
     --scenarios low_latency --output "$OUT/lowlat_$B.json" 2>&1 | tail -8
done
echo "=== DONE $(date +%H:%M:%S) ==="
