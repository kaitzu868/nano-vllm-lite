#!/bin/bash
# int8 KV 容量实验：两条 arm 都用传统调度（chunked prefill 关闭），只差 KV 精度。
# 原因：chunked prefill 的 prefill 路径要读 paged cache，int8 下需要 gather+反量化的
# varlen attention，本版没实现；传统调度下 prefill 不读 cache，两条 arm 可比。
set -u
cd /root/autodl-tmp/work/nano-vllm-lite || exit 1
export NANOVLLM_FLAT_COMPILE=1
export NANOVLLM_BENCH_SEED=42
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
export NANOVLLM_PREFILL_BUDGET=2048

OUT=/root/autodl-tmp/out/cap
mkdir -p "$OUT"
M=/root/autodl-tmp/work/models/Qwen3-0.6B
PY=/root/miniconda3/bin/python

run () {  # run <arm> <util> <scenario> <rep> [extra...]
  local arm=$1 util=$2 scen=$3 rep=$4
  shift 4
  local base="$OUT/${arm}_${scen}_r${rep}"
  echo "=== ${arm} | ${scen} | rep=${rep} | util=${util} | $*"
  NANOVLLM_GPU_UTIL=$util $PY -m benchmarks.level1_service \
      --model "$M" --max-model-len 2048 \
      --scenarios "$scen" \
      --disable-chunked-prefill \
      "$@" \
      --output "${base}.json" > "${base}.log" 2>&1
  local rc=$?
  echo "  exit=${rc} -> $(tail -1 "${base}.log")"
}

for rep in 1 2; do
  run bf16 0.90 high_throughput $rep
  run int8 0.82 high_throughput $rep --enable-int8-kvcache
done
run bf16 0.90 mixed 1
run int8 0.82 mixed 1 --enable-int8-kvcache
run bf16 0.90 low_latency 1
run int8 0.82 low_latency 1 --enable-int8-kvcache
echo "ALL DONE"
