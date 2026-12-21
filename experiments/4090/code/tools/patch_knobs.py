import os
"""在远端仓库打两个实验开关补丁（幂等，可重复执行）。

1) scheduler.py：把「每步全局 prefill token 预算」从 chunk_size 里拆出来，
   用环境变量 NANOVLLM_PREFILL_BUDGET 控制（默认保持原行为 = chunk_size）。
2) level1_service.py：支持 NANOVLLM_BENCH_SEED，固定随机输入长度，保证可复现。
"""
import io
import re
import sys

REPO = os.environ.get("NVL_ROOT", "/root/autodl-tmp/work/nano-vllm-lite")
SCHED = f"{REPO}/nano_vllm/engine/scheduler.py"
L1 = f"{REPO}/benchmarks/level1_service.py"


def patch_scheduler():
    s = io.open(SCHED, encoding="utf-8").read()
    if "NANOVLLM_PREFILL_BUDGET" in s:
        print("scheduler: 已打过补丁，跳过")
        return
    # 1) 顶部补 import os
    if "\nimport os\n" not in s:
        s = s.replace("from collections import deque", "import os\nfrom collections import deque", 1)
    # 2) __init__ 里增加全局预算字段
    anchor = "        self.enable_chunked_prefill = config.enable_chunked_prefill\n"
    assert anchor in s, "找不到 enable_chunked_prefill 初始化行"
    s = s.replace(
        anchor,
        anchor
        + "        # 实验开关：每步全局 prefill token 预算（与单请求 chunk_size 解耦）\n"
        + "        self.prefill_budget_global = int(\n"
        + '            os.environ.get("NANOVLLM_PREFILL_BUDGET", str(self.chunk_size))\n'
        + "        )\n",
        1,
    )
    # 3) Phase 2 预算改为可调
    old = "        prefill_budget = self.chunk_size\n"
    assert old in s, "找不到 prefill_budget = self.chunk_size"
    s = s.replace(old, "        prefill_budget = self.prefill_budget_global\n", 1)
    io.open(SCHED, "w", encoding="utf-8").write(s)
    print("scheduler: 补丁完成")


def patch_l1():
    s = io.open(L1, encoding="utf-8").read()
    if "NANOVLLM_BENCH_SEED" in s:
        print("level1: 已打过补丁，跳过")
        return
    if "\nimport os\n" not in s:
        s = s.replace("import random", "import os\nimport random", 1)
    anchor = '        scheduler = Scheduler(self.config)\n'
    assert anchor in s, "找不到 scheduler = Scheduler(self.config)"
    s = s.replace(
        anchor,
        '        _seed = os.environ.get("NANOVLLM_BENCH_SEED")\n'
        "        if _seed:\n"
        "            random.seed(int(_seed))\n"
        + anchor,
        1,
    )
    io.open(L1, "w", encoding="utf-8").write(s)
    print("level1: 补丁完成")


if __name__ == "__main__":
    patch_scheduler()
    patch_l1()
    sys.exit(0)
