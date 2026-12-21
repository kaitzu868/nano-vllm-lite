set -u
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
export NANOVLLM_FLAT_COMPILE=1
export NANOVLLM_BENCH_SEED=42
P=/root/miniconda3/bin/python
REPO=/root/autodl-tmp/work/nano-vllm-lite
cd "$REPO" || exit 1
M=/root/autodl-tmp/work/models/Qwen3-0.6B
OUT=/root/autodl-tmp/out

for R in 1 2 3; do
  for B in 1024 4096; do
    echo "---- repeat=$R budget=$B ----"
    NANOVLLM_PREFILL_BUDGET=$B $P -m benchmarks.bench 1 --model "$M" \
       --scenarios mixed --output "$OUT/rep_${B}_$R.json" 2>&1 | grep -E "^混合"
  done
done
echo "=== DONE $(date +%H:%M:%S) ==="
