set -u
P=/root/miniconda3/bin/python
export CUDA_HOME=/usr/local/cuda-12.1
export PATH=$CUDA_HOME/bin:$PATH
W=/root/autodl-tmp/work

echo "=== [1/4] 基础依赖 ==="
$P -m pip install -q ninja modelscope 2>&1 | tail -3
$P -m pip install -q "triton==2.3.0" transformers safetensors xxhash tqdm 2>&1 | tail -5
$P -c "import torch, triton, transformers; print('torch', torch.__version__, 'triton', triton.__version__, 'tf', transformers.__version__)"

echo "=== [2/4] 编译 nano-vllm-lite 的 CUDA 扩展 ==="
cd "$W/nano-vllm-lite"
$P -m pip install -e . --no-build-isolation 2>&1 | tail -25

echo "=== [3/4] 验证 CUDA 扩展 ==="
$P -c "import fused_add_rmsnorm, fused_rope_cuda; print('cuda ext OK')" 2>&1 | tail -5

echo "=== [4/4] 下载 Qwen3-0.6B ==="
MODEL=$W/models/Qwen3-0.6B
mkdir -p "$W/models"
if [ -f "$MODEL/config.json" ]; then
  echo "模型已存在"
else
  $P - <<PY
from modelscope import snapshot_download
p = snapshot_download("Qwen/Qwen3-0.6B", local_dir="$MODEL")
print("downloaded:", p)
PY
fi
du -sh "$MODEL" 2>/dev/null
ls "$MODEL" 2>/dev/null

echo "=== DONE ==="
