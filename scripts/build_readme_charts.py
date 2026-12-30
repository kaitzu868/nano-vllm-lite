"""Build the bilingual README figures from the archived RTX 4090 runs.

Run python scripts/build_readme_charts.py with matplotlib and a CJK font.
"""

import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "experiments/4090/data/raw"
OUT = ROOT / "docs/charts"
NAVY, INK, MUTED = "#1E3767", "#1C2941", "#495B74"
BLUE, GREEN, GOLD, PURPLE = "#296CC0", "#087957", "#AE510B", "#6941BC"
WIDTH = 1400


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name, en):
    path = OUT / (name + ("_en" if en else "") + ".png")
    ax.figure.savefig(path, dpi=160, facecolor="white")
    plt.close(ax.figure)
    print(path.relative_to(ROOT))


def text(ax, x, y, label, size=15, color=INK, bold=False, align="center"):
    ax.text(x, y, label, ha=align, va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.45)


def box(ax, x, y, w, h, edge, fill="white", dashed=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=17",
        edgecolor=edge, facecolor=fill, linewidth=1.8,
        linestyle=(0, (5, 3)) if dashed else "solid",
    ))


def architecture(en):
    ax = canvas(570)
    title = "Qwen3-0.6B inference on a single GPU" if en else "Qwen3-0.6B 单卡推理架构"
    text(ax, 700, 38, title, 23, NAVY, True)
    box(ax, 18, 81, 462, 466, "#71839A", "#F8FAFC", True)
    box(ax, 736, 81, 646, 466, NAVY, "#EFF6FF")
    text(ax, 249, 117, "CPU  ·  Request scheduling" if en else "CPU  ·  请求调度", 18, NAVY, True)
    text(ax, 1059, 117, "GPU  ·  RTX 4090  24 GB", 18, NAVY, True)

    def module(x, y, w, h, color, fill, heading, body):
        box(ax, x, y, w, h, color, fill)
        text(ax, x + w / 2, y + 32, heading, 16, color, True)
        text(ax, x + w / 2, y + h / 2 + 23, body, 14)

    module(40, 153, 418, 169, GREEN, "#ECFDF5",
           "Scheduler" if en else "调度器  Scheduler",
           "Batch and streaming requests\nDecode first in chunked mode\nShared prefill budget per step" if en else
           "接收批量与流式请求\n混合调度优先处理解码请求\n等待队列共享每步预填充预算")
    module(40, 350, 418, 126, GOLD, "#FFFBEB",
           "Block manager" if en else "KV 块管理  BlockManager",
           "Map logical to physical blocks\nReclaim blocks on preemption" if en else
           "维护逻辑块到物理块的映射\n抢占时回收缓存块")
    module(758, 153, 602, 169, BLUE, "white",
           "Qwen3 execution" if en else "模型执行  ModelRunner",
           "Prefill with variable-length attention\nDecode with paged KV and optional CUDA Graphs\nSample the next token" if en else
           "预填充使用变长注意力\n解码读取分页 KV，可回放 CUDA Graph\n采样下一个 token")
    module(758, 350, 292, 126, BLUE, "white",
           "BF16 KV" if en else "BF16 缓存",
           "FlashAttention\nPaged KV reads" if en else "FlashAttention\n按页读取 KV")
    module(1068, 350, 292, 126, PURPLE, "#F8F5FF",
           "INT8 KV" if en else "INT8 缓存",
           "Per-token head scales\nTriton dequantization" if en else "逐 token、逐头缩放\nTriton 内核中反量化")
    text(ax, 249, 511, "Update request state" if en else "更新请求状态", 15, NAVY, True)
    text(ax, 1059, 511, "Sampled token IDs" if en else "采样结果", 15, NAVY, True)

    for y, label, color, start, end in [
        (247, "Tokens + positions" if en else "输入 token 与位置", GREEN, 458, 739),
        (425, "Block tables + slots" if en else "页表与写入位置", GOLD, 458, 739),
        (520, "Next token" if en else "返回 token", NAVY, 758, 458),
    ]:
        text(ax, 608, y - 24, label, 14, color, True)
        ax.annotate("", xy=(end, y), xytext=(start, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.4, mutation_scale=18))
    save(ax, "fig1_system_architecture", en)


def record(stem):
    rows = json.loads((RAW / f"{stem}.json").read_text(encoding="utf-8"))
    return {row["scenario"]: row for row in rows}


def benchmarks(en):
    ax = canvas(426)
    long = "高吞吐-256并发长输出"
    text(ax, 700, 35, "Qwen3-0.6B  ·  RTX 4090  ·  " +
         ("256 concurrent requests" if en else "256 个并发请求"), 21, NAVY, True)
    for x in (18, 712):
        box(ax, x, 76, 670, 328, "#D8E2EF", "#F8FAFD")
    text(ax, 353, 114, "P99 time to first token (s)" if en else "首 token 延迟 P99（秒）", 17, NAVY, True)
    text(ax, 1047, 114, "Output throughput (tok/s)" if en else "输出吞吐（tok/s）", 17, NAVY, True)
    text(ax, 353, 150, "Prefill budget  ·  512 output tokens" if en else
         "每步预填充预算  ·  输出 512 token", 14, MUTED)
    text(ax, 1047, 150, "KV precision by output length (tokens)" if en else
         "每请求输出 128 或 512 token", 14, MUTED)

    def bar(x, y, width, color):
        ax.barh(y, width, height=21, left=x, color=color)

    budgets = [1024, 2048, 4096, 8192]
    times = [record(f"budget_{n}")[long]["ttft_p99_ms"] / 1000 for n in budgets]
    for i, (n, value) in enumerate(zip(budgets, times)):
        y = 200 + i * 42
        color = GREEN if value == min(times) else BLUE
        text(ax, 132, y, f"{n:,}", 15, INK, align="right")
        width = 405 * value / max(times)
        bar(157, y, width, color)
        text(ax, 170 + width, y, f"{value:.2f}", 15, color, True, "left")

    rows = {k: [record(f"{k}_high_throughput_r{i}") for i in (1, 2)] for k in ("bf16", "int8")}
    values = [(length, k, median(r[scenario]["output_tps"] for r in runs))
              for length, scenario in [(128, "高吞吐-256并发"), (512, long)]
              for k, runs in rows.items()]
    scale = 355 / max(v for _, _, v in values)
    for i, (length, mode, value) in enumerate(values):
        y = 200 + i * 42
        color = BLUE if mode == "bf16" else PURPLE
        if i % 2 == 0:
            text(ax, 767, y + 21, str(length), 16, NAVY, True)
        text(ax, 882, y, mode.upper(), 14, INK, align="right")
        bar(900, y, value * scale, color)
        text(ax, 913 + value * scale, y, f"{value:,.0f}", 15, color, True, "left")
    ax.plot([733, 1360], [263, 263], color="#D8E2EF", lw=1)
    text(ax, 353, 373, "Chunked prefill  ·  One run per budget" if en else
         "分块预填充  ·  每档运行一次", 13, MUTED)
    text(ax, 1047, 373, "Chunked prefill off  ·  Two-run medians" if en else
         "关闭分块预填充  ·  两轮中位数", 13, MUTED)
    save(ax, "fig2_benchmarks", en)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    names = font_manager.get_font_names()
    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei"]
    zh_font = next((name for name in fonts if name in names), None)
    if not zh_font:
        raise SystemExit("Install a Chinese font such as Noto Sans CJK SC.")
    for english in (False, True):
        with plt.rc_context({"font.family": "DejaVu Sans" if english else zh_font}):
            architecture(english)
            benchmarks(english)
