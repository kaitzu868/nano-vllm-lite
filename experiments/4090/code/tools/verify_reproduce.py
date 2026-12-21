# -*- coding: utf-8 -*-
"""端到端复现校验：

    上游纯净快照（code/upstream/nano-vllm-lite-upstream.tar.gz）
        + 四个补丁脚本（code/tools/patch_*.py）
        == code/engine/ 里的文件（＝真跑出数据的那些，SHA 见 MANIFEST.md）

比较口径说明（两处故意的宽容，都在下面白名单里打印出来）：
  * **换行符**：补丁脚本在 Windows 上重跑会把文件写成 CRLF，服务器上是 LF。
    比较前统一成 LF，不算差异。
  * **重复声明**：服务器上 patch_p0.py 被执行过两次，`ScenarioResult` 里
    因此多了 5 行重复的字段声明（dataclass 后者覆盖前者，无功能影响）。
    该差异被列为"已知残留"，脚本会打印出来但不算失败。

任一处**白名单之外**的不一致都会打印行级 diff 并返回非零退出码。
"""
from __future__ import annotations

import difflib
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
CODE = HERE.parent
ENGINE = CODE / "engine"
TOOLS = CODE / "tools"
TARBALL = CODE / "upstream" / "nano-vllm-lite-upstream.tar.gz"

TARGETS = {
    "nano_vllm/config.py": "config.py",
    "nano_vllm/engine/scheduler.py": "scheduler.py",
    "nano_vllm/engine/model_runner.py": "model_runner.py",
    "nano_vllm/layers/attention.py": "attention.py",
    "nano_vllm/layers/int8_kv.py": "int8_kv.py",
    "benchmarks/level1_service.py": "level1_service.py",
}
ORDER = ["patch_knobs.py", "patch_p0.py", "patch_util.py", "patch_int8.py"]

# 已知残留：服务器上补丁跑了两遍造成的重复字段声明
DUP_BLOCK = (
    "    steps: int = 0\n"
    "    prefill_steps: int = 0\n"
    "    preempt_events: int = 0\n"
    "    preempted_tokens: int = 0\n"
    "    goodput_tps: float = 0\n"
)


def lines(path: pathlib.Path) -> list[str]:
    """读成行列表，统一 LF（CRLF 差异不算差异）。"""
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")


def main() -> int:
    if not TARBALL.exists():
        print(f"缺少上游快照：{TARBALL}", file=sys.stderr)
        return 2

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="nvl_verify_"))
    try:
        with tarfile.open(TARBALL) as tar:
            tar.extractall(tmp)
        root = tmp / "nano-vllm-lite"
        print(f"上游解包 -> {root}")

        env = dict(os.environ)
        env.update(
            NVL_ROOT=str(root),
            NVL_INT8_SRC=str(ENGINE / "int8_kv.py"),
            PYTHONIOENCODING="utf-8",
        )
        for script in ORDER:
            print(f"\n>>> {script}")
            proc = subprocess.run(
                [sys.executable, str(TOOLS / script)],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            print(proc.stdout.rstrip() or "(no output)")
            if proc.returncode != 0:
                print(proc.stderr.rstrip(), file=sys.stderr)
                return 1

        print("\n=== 逐文件比对（上游 + 补丁 vs code/engine/）===")
        unexpected = 0
        known = 0
        for rel, flat in TARGETS.items():
            got = root / rel
            want = ENGINE / flat
            if not got.exists():
                print(f"MISSING  {rel}")
                unexpected += 1
                continue

            a, b = lines(got), lines(want)
            if a == b:
                print(f"SAME     {rel:<38} -> {flat}")
                continue

            # 已知残留：engine 侧多出的一整块重复声明
            joined_b = "\n".join(b)
            if flat == "level1_service.py" and joined_b.count(DUP_BLOCK) == 2:
                stripped = joined_b.replace(DUP_BLOCK, "", 1).split("\n")
                if stripped == a:
                    print(f"KNOWN    {rel:<38} -> {flat}  (多 5 行重复字段声明)")
                    known += 1
                    continue

            unexpected += 1
            print(f"DIFF     {rel:<38} -> {flat}")
            for line in list(difflib.unified_diff(a, b, "patched", "engine", lineterm="", n=1))[:40]:
                print("   " + line)

        print(f"\n结论：{len(TARGETS) - unexpected - known} 个逐字节一致"
              f"，{known} 个仅含已知残留，{unexpected} 个异常")
        return 0 if unexpected == 0 else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
