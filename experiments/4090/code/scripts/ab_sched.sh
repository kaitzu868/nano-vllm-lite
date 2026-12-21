set -u
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
export NANOVLLM_FLAT_COMPILE=1
P=/root/miniconda3/bin/python
REPO=/root/autodl-tmp/work/nano-vllm-lite
cd "$REPO" || exit 1
M=/root/autodl-tmp/work/models/Qwen3-0.6B
OUT=/root/autodl-tmp/out
S="$REPO/nano_vllm/engine/scheduler.py"
mkdir -p "$OUT"

cp -f "$S" /root/scheduler_orig.py
echo "已备份原调度器 -> /root/scheduler_orig.py"

echo "############ A) 原调度器：mixed + 256并发 ############ $(date +%H:%M:%S)"
$P -m benchmarks.bench 1 --model "$M" --scenarios mixed high_throughput \
   --output "$OUT/sched_orig.json" 2>&1 | tail -10

echo "############ B) 修复调度器 ############ $(date +%H:%M:%S)"
cp -f /root/scheduler_fixed.py "$S"
$P -m benchmarks.bench 1 --model "$M" --scenarios mixed high_throughput \
   --output "$OUT/sched_fixed.json" 2>&1 | tail -10

echo "############ 恢复原调度器 $(date +%H:%M:%S) ############"
cp -f /root/scheduler_orig.py "$S"
echo "=== DONE $(date +%H:%M:%S) ==="
