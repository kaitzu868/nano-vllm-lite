#!/bin/bash
# P0 正式测量：样本量 520 的混合负载 + 会触发抢占的长输出场景，两个预算档各跑 3 次
set -e
export PATH=/root/miniconda3/bin:$PATH
export NANOVLLM_FLAT_COMPILE=1
export NANOVLLM_BENCH_SEED=42
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/work/nano-vllm-lite
MODEL=/root/autodl-tmp/work/models/Qwen3-0.6B
OUT=/root/autodl-tmp/out/p0
mkdir -p $OUT

# 1) 去重：patch 跑了两遍，混合场景被插入了两次
$PY - <<'PY'
import re, pathlib
p = pathlib.Path("/root/autodl-tmp/work/nano-vllm-lite/benchmarks/level1_service.py")
s = p.read_text(encoding="utf-8")
block = ('        dict(name="混合-512短+8长", num_requests=520,\n'
         '             input_lens=[128] * 512 + [2048] * 8, output_len=128),\n')
n = s.count(block)
if n > 1:
    s = s.replace(block, "", n - 1)
    p.write_text(s, encoding="utf-8")
print("duplicate scenario blocks removed:", n - 1)
PY

for budget in 1024 4096; do
  for rep in 1 2 3; do
    NANOVLLM_PREFILL_BUDGET=$budget $PY -m benchmarks.level1_service \
        --model $MODEL --scenarios mixed mixed \
        --output $OUT/mixed_${budget}_r${rep}.json > $OUT/mixed_${budget}_r${rep}.log 2>&1
    echo "done mixed budget=$budget rep=$rep"
  done
done

for budget in 1024 4096; do
  for rep in 1 2; do
    NANOVLLM_PREFILL_BUDGET=$budget $PY -m benchmarks.level1_service \
        --model $MODEL --scenarios high_throughput \
        --output $OUT/ht_${budget}_r${rep}.json > $OUT/ht_${budget}_r${rep}.log 2>&1
    echo "done ht budget=$budget rep=$rep"
  done
done

echo "ALL DONE"
