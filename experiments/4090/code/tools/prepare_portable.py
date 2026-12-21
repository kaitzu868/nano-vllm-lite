# -*- coding: utf-8 -*-
"""把补丁脚本改成可移植（路径来自环境变量），并把上游纯净快照打进 code/upstream/。

用法：
    python project/code/tools/prepare_portable.py

幂等：已经改过的会跳过。
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent.parent            # project/
WORKSPACE = PROJECT.parent
UPSTREAM_LOCAL = WORKSPACE / "remote" / "repos" / "nano-vllm-lite"
TARBALL = HERE.parent / "upstream" / "nano-vllm-lite-upstream.tar.gz"

ROOT_DEFAULT = "/root/autodl-tmp/work/nano-vllm-lite"

SUBS = {
    "patch_int8.py": [
        (
            'ROOT = pathlib.Path("/root/autodl-tmp/work/nano-vllm-lite")',
            'ROOT = pathlib.Path(os.environ.get("NVL_ROOT", "/root/autodl-tmp/work/nano-vllm-lite"))',
        ),
        (
            'LOCAL = pathlib.Path("/root/int8_kv.py")',
            'LOCAL = pathlib.Path(os.environ.get("NVL_INT8_SRC", "/root/int8_kv.py"))',
        ),
    ],
    "patch_p0.py": [
        (
            'ROOT = pathlib.Path("/root/autodl-tmp/work/nano-vllm-lite")',
            'ROOT = pathlib.Path(os.environ.get("NVL_ROOT", "/root/autodl-tmp/work/nano-vllm-lite"))',
        ),
    ],
    "patch_knobs.py": [
        (
            'REPO = "/root/autodl-tmp/work/nano-vllm-lite"',
            'REPO = os.environ.get("NVL_ROOT", "/root/autodl-tmp/work/nano-vllm-lite")',
        ),
    ],
    "patch_util.py": [
        (
            'p = "/root/autodl-tmp/work/nano-vllm-lite/nano_vllm/config.py"',
            'p = os.environ.get("NVL_ROOT", "/root/autodl-tmp/work/nano-vllm-lite") + "/nano_vllm/config.py"',
        ),
    ],
}


def ensure_import_os(path: pathlib.Path) -> None:
    text = path.read_text(encoding="utf-8")
    if "\nimport os\n" in text or text.startswith("import os\n"):
        return
    # 插在最后一个 import 之前的位置并不重要，只要有 os 且不破坏语法
    if "from __future__ import annotations\n" in text:
        text = text.replace(
            "from __future__ import annotations\n",
            "from __future__ import annotations\n\nimport os\n",
            1,
        )
    else:
        text = "import os\n" + text
    path.write_text(text, encoding="utf-8")
    print(f"  + import os  -> {path.name}")


def copy_missing() -> None:
    for name in ("patch_p0.py", "patch_knobs.py"):
        src = WORKSPACE / "remote" / name
        dst = HERE / name
        if dst.exists():
            print(f"  = already here: {name}")
            continue
        shutil.copy2(src, dst)
        print(f"  + copied {src} -> {dst}")


def make_portable() -> None:
    for name, pairs in SUBS.items():
        path = HERE / name
        text = path.read_text(encoding="utf-8")
        changed = False
        for old, new in pairs:
            if new in text:
                continue
            assert text.count(old) == 1, f"{name}: 锚点 {old!r} 出现 {text.count(old)} 次"
            text = text.replace(old, new, 1)
            changed = True
        if changed:
            path.write_text(text, encoding="utf-8")
            print(f"  [ok] portable: {name}")
        else:
            print(f"  [skip] already portable: {name}")
        ensure_import_os(path)


def build_tarball() -> None:
    TARBALL.parent.mkdir(parents=True, exist_ok=True)
    if TARBALL.exists():
        print(f"  = tarball exists: {TARBALL.name} ({TARBALL.stat().st_size} B)")
        return
    if not UPSTREAM_LOCAL.exists():
        print(f"  ! upstream copy missing: {UPSTREAM_LOCAL}", file=sys.stderr)
        return
    with tarfile.open(TARBALL, "w:gz") as tar:
        for p in sorted(UPSTREAM_LOCAL.rglob("*")):
            if "__pycache__" in p.parts or p.suffix in (".pyc", ".i8bak", ".p0bak"):
                continue
            tar.add(p, arcname=str(pathlib.Path("nano-vllm-lite") / p.relative_to(UPSTREAM_LOCAL)))
    print(f"  + tarball: {TARBALL.name} ({TARBALL.stat().st_size} B)")


def main() -> None:
    print("[1] 补上缺失的补丁脚本")
    copy_missing()
    print("[2] 改为可移植（NVL_ROOT / NVL_INT8_SRC）")
    make_portable()
    print("[3] 打包上游纯净快照")
    build_tarball()


if __name__ == "__main__":
    main()
