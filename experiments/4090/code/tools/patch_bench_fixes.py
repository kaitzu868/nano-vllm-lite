# -*- coding: utf-8 -*-
"""修复压测器 `benchmarks/level1_service.py` 的两处缺陷（幂等、可移植）。

缺陷 1（泊松到达是错的）：
  a) `delay = random.expovariate(rate) * idx` 不是累积到达时刻；
  b) 提交循环整体跑完才进引擎循环 → 提交期引擎空转，引擎侧看到的是"一瞬间全到"。
  修法：累积到达时刻 + 提交与引擎循环交错（每步开始前提交已到期的请求）。

缺陷 2（场景输入长度在 import 时求值）：
  `SCENARIOS` 里的 `random.randint(...)` 在模块导入时执行，`NANOVLLM_BENCH_SEED`
  在 `run()` 里才生效 → 这两组长度不可复现，且两条 arm 各自独立抽签。
  修法：scenario 里只写 `input_len_range`，长度在 `run()` 内按 seed 生成。

用法（服务器上，仓库根目录）：
    NVL_ROOT=/root/autodl-tmp/work/nano-vllm-lite python patch_bench_fixes.py
本地只做语法与幂等自检：
    python patch_bench_fixes.py --selftest
"""
from __future__ import annotations

import os
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("NVL_ROOT", "/root/autodl-tmp/work/nano-vllm-lite")).expanduser()
TARGET = ROOT / "benchmarks" / "level1_service.py"
MARK = "# --- bench fixes (poisson arrivals + lazy scenario lengths) ---"

HELPER = '''
{mark}
def _poisson_arrivals(n: int, rate: float) -> list:
    """累积到达时刻（秒）：相邻间隔 ~ Exp(rate)。"""
    out, t = [], 0.0
    for _ in range(n):
        t += random.expovariate(rate)
        out.append(t)
    return out


def _due_count(arrivals: list, now: float, cursor: int) -> int:
    j, n = cursor, len(arrivals)
    while j < n and arrivals[j] <= now:
        j += 1
    return j - cursor

'''.format(mark=MARK)

EDITS = [
    # ---- 缺陷 2：签名加 input_len_range，长度改为 None 时在 run() 内生成
    (
        """        input_lens: list[int],
        output_len: int,
        prefix_ratio: float = 0.0,
        request_rate: float = 0.0,
    ) -> ScenarioResult:
        \"\"\"运行单个场景

        Args:
            request_rate: >0 时按泊松到达提交请求（模拟在线流量）, 0=全部同时提交
        \"\"\"
        print(""",
        """        input_lens: list[int] | None,
        output_len: int,
        prefix_ratio: float = 0.0,
        request_rate: float = 0.0,
        input_len_range: tuple | None = None,
    ) -> ScenarioResult:
        \"\"\"运行单个场景

        Args:
            request_rate: >0 时按泊松到达提交请求（模拟在线流量）, 0=全部同时提交
            input_len_range: input_lens 为 None 时用它按 seed 生成长度
        \"\"\"
        _seed_env = os.environ.get("NANOVLLM_BENCH_SEED")
        if _seed_env:
            random.seed(int(_seed_env))
        if input_lens is None:
            # 缺陷 2 修复：长度在 run() 内生成，受 NANOVLLM_BENCH_SEED 控制
            _lo, _hi = input_len_range or (100, 512)
            input_lens = [random.randint(_lo, _hi) for _ in range(num_requests)]
        print(""",
    ),
    # ---- 缺陷 1：提交循环 → 累积到达 + 交错提交
    (
        """        t_origin = time.perf_counter()
        for idx, seq in enumerate(seqs):
            if request_rate > 0:
                # 指数分布间隔 = 泊松过程
                delay = random.expovariate(request_rate) * idx
            else:
                delay = 0.0
            while time.perf_counter() - t_origin < delay:
                time.sleep(0.0005)
            metrics[seq.seq_id]["submit"] = time.perf_counter()
            scheduler.add(seq)

        # 引擎循环 + 记时
        n_steps = 0
        while not scheduler.is_finished():
            step_start = time.perf_counter()""",
        """        t_origin = time.perf_counter()
        # 缺陷 1 修复：累积到达时刻，提交与引擎循环交错进行
        arrivals = _poisson_arrivals(len(seqs), request_rate) if request_rate > 0 else None
        _pending = list(enumerate(seqs))

        def _admit(now: float) -> int:
            n = 0
            while _pending and (arrivals is None or arrivals[_pending[0][0]] <= now):
                _i, _s = _pending.pop(0)
                # TTFT 从"应当到达的时刻"起算，避免 coordinated omission
                metrics[_s.seq_id]["submit"] = (
                    t_origin + arrivals[_i] if arrivals is not None else time.perf_counter()
                )
                scheduler.add(_s)
                n += 1
            return n

        # 引擎循环 + 记时
        n_steps = 0
        while _pending or not scheduler.is_finished():
            _now = time.perf_counter() - t_origin
            if _admit(_now) == 0 and scheduler.is_finished():
                # 引擎空闲、下一个请求还没到：小睡到它的到达时刻（最多 2ms 一探）
                _t_next = arrivals[_pending[0][0]]
                time.sleep(max(0.0, min(0.002, _t_next - _now)))
                continue
            step_start = time.perf_counter()""",
    ),
    # ---- 缺陷 2：两个场景改为惰性长度
    (
        """            num_requests=256,
            input_lens=[random.randint(100, 512) for _ in range(256)],
            output_len=128,""",
        """            num_requests=256,
            input_lens=None,
            input_len_range=(100, 512),
            output_len=128,""",
    ),
    (
        """            num_requests=256,
            input_lens=[random.randint(100, 1024) for _ in range(256)],
            output_len=512,""",
        """            num_requests=256,
            input_lens=None,
            input_len_range=(100, 1024),
            output_len=512,""",
    ),
    # ---- 场景 kwargs 透传 input_len_range
    (
        """        for sc in SCENARIOS[name]:
            results.append(bench.run(**sc))""",
        """        for sc in SCENARIOS[name]:
            results.append(bench.run(**sc))""",
    ),
]


def apply(src: str, target: Path = TARGET) -> str:
    if MARK in src:
        print("[skip] 已打过补丁")
        return src
    if "class ServiceBenchmark:" not in src:
        raise SystemExit(f"[fail] {target} 里找不到 class ServiceBenchmark")
    src = src.replace("class ServiceBenchmark:", HELPER.lstrip("\n") + "class ServiceBenchmark:", 1)
    for i, (old, new) in enumerate(EDITS, 1):
        if old == new:
            continue
        if src.count(old) != 1:
            raise SystemExit(f"[fail] 第 {i} 处锚点命中 {src.count(old)} 次（应为 1），中止不改动")
        src = src.replace(old, new, 1)
    return src


def _write(path: Path, text: str) -> None:
    """按 LF 写回（py3.9 的 Path.write_text 没有 newline 参数）。"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _selftest_source() -> Path:
    """selftest 用哪一个文件：优先 NVL_ROOT，其次仓库里随包附带的证物副本。"""
    if TARGET.exists():
        return TARGET
    local = Path(__file__).resolve().parents[1] / "engine" / "level1_service.py"
    if local.exists():
        return local
    raise SystemExit(f"[fail] selftest 找不到源文件：{TARGET} 与 {local}")


def main() -> None:
    if "--selftest" in sys.argv:
        # 在临时副本上打补丁并编译，验证语法与幂等
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "benchmarks").mkdir()
            tmp = root / "benchmarks" / "level1_service.py"
            shutil.copy(_selftest_source(), tmp)
            src = tmp.read_text(encoding="utf-8")
            out = apply(src, tmp)
            _write(tmp, out)
            py_compile.compile(str(tmp), doraise=True)
            again = apply(out, tmp)
            assert again == out, "幂等性被破坏"
            assert "expovariate(request_rate) * idx" not in out
            assert "input_lens=None" in out
            assert "_poisson_arrivals" in out
            print("[ok] selftest: 语法通过、幂等、两处缺陷均已替换")
        return

    if not TARGET.exists():
        raise SystemExit(f"[fail] 找不到 {TARGET}，用 NVL_ROOT 指定仓库根目录")
    src = TARGET.read_text(encoding="utf-8")
    out = apply(src)
    if out == src:
        return
    shutil.copy(TARGET, str(TARGET) + ".bfbak")
    _write(TARGET, out)
    py_compile.compile(str(TARGET), doraise=True)
    print(f"[ok] 已修补 {TARGET}（备份 {TARGET.name}.bfbak）")


if __name__ == "__main__":
    main()
