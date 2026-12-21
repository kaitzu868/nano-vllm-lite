#!/bin/bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
/root/miniconda3/bin/python - <<'PY'
import torch, triton, flash_attn
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("triton", triton.__version__, "flash_attn", flash_attn.__version__)
PY
ls /root/autodl-tmp/work/
du -sh /root/autodl-tmp/work/models/Qwen3-0.6B 2>/dev/null
