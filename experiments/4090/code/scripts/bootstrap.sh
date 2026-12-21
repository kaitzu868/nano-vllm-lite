#!/usr/bin/env bash
# 远程 GPU 机器：环境探测 / 依赖安装 / 模型下载
#
#   bash bootstrap.sh probe    # 只探测，不装任何东西（默认）
#   bash bootstrap.sh setup    # 补齐缺失依赖 + 下载模型 + 克隆仓库
#
# 设计原则：幂等；每步失败不中断整体；不碰已经装好的 torch（除非缺）。
set -uo pipefail

WORK="${WORK:-$HOME/work}"
MODE="${1:-probe}"
LOG="$WORK/bootstrap.log"
mkdir -p "$WORK"
exec > >(tee -a "$LOG") 2>&1

say() { printf '\n=== %s ===\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

say "0. 机器信息"
date
uname -a
(have nvidia-smi && nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap \
  --format=csv,noheader) || echo "!! 没有 nvidia-smi"
echo "磁盘:"; df -h / | tail -1
echo "内存:"; free -g | head -2

say "1. Python 与深度学习栈"
have python || echo "!! 没有 python"
python -V 2>&1 || true
python - <<'PY' 2>&1 || true
import importlib, sys
print("python", sys.version.split()[0])
for name in ("torch", "triton", "transformers", "flash_attn", "vllm", "triton_kernels"):
    try:
        m = importlib.import_module(name)
        print(f"{name:12s} {getattr(m, '__version__', '?'):20s} {getattr(m, '__file__', '')}")
    except Exception as e:
        print(f"{name:12s} MISSING  ({type(e).__name__}: {e})")
try:
    import torch
    print("torch.cuda.is_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("device:", p.name, "sm", f"{p.major}{p.minor}", "vram GB", round(p.total_memory / 2**30, 1))
except Exception as e:
    print("torch probe failed:", e)
PY
(have nvcc && nvcc --version | tail -2) || echo "!! 没有 nvcc（装 flash-attn 会需要）"

say "2. 磁盘与网络（下载速度很关键）"
timeout 20 curl -sI https://www.modelscope.cn/api/v1/models/Qwen/Qwen3-0.6B \
  | head -3 || echo "!! modelscope 不可达"

if [ "$MODE" = "probe" ]; then
  say "探测结束。加 setup 参数才会安装/下载。"
  exit 0
fi

say "3. 补齐 Python 依赖"
pip install -q --upgrade pip 2>&1 | tail -2
# 只装缺的，torch 不主动升级（升了会把镜像自带的 CUDA 配套搞坏）
python - <<'PY' || pip install -q modelscope huggingface_hub "transformers>=4.51.0" 2>&1 | tail -5
import importlib
missing = [n for n in ("modelscope", "huggingface_hub", "transformers") if not importlib.util.find_spec(n)]
print("missing:", missing)
raise SystemExit(0 if not missing else 1)
PY

say "4. 克隆参考实现"
cd "$WORK"
for repo in GeeeekExplorer/nano-vllm pzsacc/nano-vllm-lite; do
  d="$(basename "$repo")"
  if [ -d "$d/.git" ]; then
    echo "skip $d (已存在)"; (cd "$d" && git log -1 --format='  %h %s')
  else
    git clone --depth 1 "https://github.com/$repo.git" "$d" || echo "!! clone $repo 失败"
  fi
done

say "5. 下载模型（Qwen3-0.6B）"
MODEL_DIR="$WORK/models/Qwen3-0.6B"
if [ -f "$MODEL_DIR/config.json" ]; then
  echo "skip 模型已存在"
else
  python - <<PY || echo "!! 模型下载失败，可换 huggingface-cli 或手动上传"
from modelscope import snapshot_download
p = snapshot_download("Qwen/Qwen3-0.6B", local_dir="$MODEL_DIR")
print("downloaded to", p)
PY
fi
du -sh "$MODEL_DIR" 2>/dev/null || true

say "6. 结果"
echo "WORK=$WORK"
ls -la "$WORK"
echo "日志: $LOG"
