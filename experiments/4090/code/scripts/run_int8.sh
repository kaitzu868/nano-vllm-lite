#!/bin/bash
# int8 KV 鐨勭鍒扮閲嶈窇锛氫笌 bf16 鍚屼竴鎵瑰満鏅€佸悓涓€棰勭畻銆佸悓涓€ seed銆?set -u
cd /root/autodl-tmp/work/nano-vllm-lite || exit 1
export NANOVLLM_FLAT_COMPILE=1
export NANOVLLM_BENCH_SEED=42
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH

OUT=/root/autodl-tmp/out/int8
mkdir -p "$OUT"
M=/root/autodl-tmp/work/models/Qwen3-0.6B
PY=/root/miniconda3/bin/python

run () {  # run <tag> <budget> <scenario> <rep>
  local tag=$1 budget=$2 scen=$3 rep=$4
  local base="$OUT/${tag}_${scen}_b${budget}_r${rep}"
  echo "=== ${tag} | ${scen} | budget=${budget} | rep=${rep}"
  NANOVLLM_PREFILL_BUDGET=$budget $PY -m benchmarks.level1_service \
      --model "$M" --max-model-len 2048 \
      --scenarios "$scen" \
      --enable-int8-kvcache \
      --output "${base}.json" \
      > "${base}.log" 2>&1
  local rc=$?
  echo "  exit=${rc} -> $(tail -1 "${base}.log")"
}

run int8 4096 mixed 1
run int8 4096 mixed 2
run int8 4096 mixed 3
run int8 4096 high_throughput 1
run int8 4096 high_throughput 2
run int8 4096 low_latency 1
echo "ALL DONE"
