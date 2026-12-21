import os
import re
import sys

p = os.environ.get("NVL_ROOT", "/root/autodl-tmp/work/nano-vllm-lite") + "/nano_vllm/config.py"
src = open(p, encoding="utf-8").read()

if "NANOVLLM_GPU_UTIL" in src:
    print("[skip] already patched")
    sys.exit(0)

new, n = re.subn(
    r"gpu_memory_utilization: float = 0\.9",
    'gpu_memory_utilization: float = float(os.environ.get("NANOVLLM_GPU_UTIL", "0.9"))',
    src,
)
if n != 1:
    print(f"[fail] matched {n} times")
    sys.exit(1)
if "import os" not in new.split("class ")[0]:
    new = new.replace("import dataclasses", "import dataclasses\nimport os", 1)
open(p, "w", encoding="utf-8").write(new)
print("[ok] config.py gpu_memory_utilization now reads NANOVLLM_GPU_UTIL")
