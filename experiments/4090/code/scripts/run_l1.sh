set -u
export NANOVLLM_FLAT_COMPILE=1
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
P=/root/miniconda3/bin/python
cd /root/autodl-tmp/work/nano-vllm-lite || exit 1
M=/root/autodl-tmp/work/models/Qwen3-0.6B
OUT=/root/autodl-tmp/out
mkdir -p "$OUT"

echo "########## 0) 冒烟 ########## $(date +%H:%M:%S)"
$P /root/smoke.py 2>&1 | tail -25
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "smoke 退出码非 0，中止"; exit 1; fi

echo "########## 1) L1 基线（chunked on, fp16 kv） ########## $(date +%H:%M:%S)"
$P -m benchmarks.bench 1 --model "$M" --scenarios low_latency mixed \
   --output "$OUT/l1_chunked_on.json" 2>&1 | tail -30

echo "########## 2) L1 chunked off 对照 ########## $(date +%H:%M:%S)"
$P -m benchmarks.bench 1 --model "$M" --scenarios low_latency mixed --disable-chunked-prefill \
   --output "$OUT/l1_chunked_off.json" 2>&1 | tail -30

echo "########## 3) 高吞吐 256 并发（chunked on / off） ########## $(date +%H:%M:%S)"
$P -m benchmarks.bench 1 --model "$M" --scenarios high_throughput \
   --output "$OUT/l1_ht_on.json" 2>&1 | tail -20
$P -m benchmarks.bench 1 --model "$M" --scenarios high_throughput --disable-chunked-prefill \
   --output "$OUT/l1_ht_off.json" 2>&1 | tail -20

echo "########## 4) FP8 KV 端到端 ########## $(date +%H:%M:%S)"
$P -m benchmarks.bench 1 --model "$M" --scenarios mixed --enable-fp8-kvcache \
   --output "$OUT/l1_fp8kv.json" 2>&1 | tail -25

echo "########## DONE ########## $(date +%H:%M:%S)"
