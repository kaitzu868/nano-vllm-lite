set -u
export NANOVLLM_FLAT_COMPILE=1
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
P=/root/miniconda3/bin/python
cd /root/autodl-tmp/work/nano-vllm-lite || exit 1
M=/root/autodl-tmp/work/models/Qwen3-0.6B
OUT=/root/autodl-tmp/out
mkdir -p "$OUT"

echo "########## L2 显存分布 ########## $(date +%H:%M:%S)"
$P -m benchmarks.bench 2 --model "$M" --max-model-len 2048 --mode memory_footprint \
   2>&1 | tee "$OUT/l2_footprint.txt" | tail -30

echo "########## L2 KV 容量（fp16 vs fp8） ########## $(date +%H:%M:%S)"
$P -m benchmarks.bench 2 --model "$M" --max-model-len 2048 --mode kv_capacity \
   2>&1 | tee "$OUT/l2_kv_capacity.txt" | tail -30

echo "########## L3 带宽对拍（fused Add+RMSNorm） ########## $(date +%H:%M:%S)"
$P -m benchmarks.bench 3 --model "$M" --tool bandwidth --input-len 128 --output-len 32 --num-prompts 8 \
   2>&1 | tee "$OUT/l3_bandwidth.txt" | tail -40

echo "########## DONE ########## $(date +%H:%M:%S)"
