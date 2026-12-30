"""Recompute the public RTX 4090 claims from the original JSON. Standard library only."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "experiments/4090/data/raw"
SHORT = "高吞吐-256并发"
LONG = SHORT + "长输出"


def read(stem, scenario=LONG):
    path = RAW / f"{stem}.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in records if r["scenario"] == scenario]
    if len(rows) != 1 or rows[0]["num_requests"] != 256:
        raise ValueError(f"Expected one 256-request row for {scenario} in {path}")
    return rows[0]


def paired(stem, scenario, key):
    return median(read(f"{stem}_r{i}", scenario)[key] for i in (1, 2))


def verify(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")
    print(f"OK  {label}: {actual}")


def main():
    times = [read(f"budget_{b}")["ttft_p99_ms"] / 1000 for b in (1024, 2048, 4096, 8192)]
    verify("P99 TTFT (s)", [round(t, 2) for t in times], [20.81, 3.17, 2.48, 2.51])
    verify("P99 change (%)", round(100 * (times[2] / times[0] - 1), 1), -88.1)
    verify(
        "Repeated P99 (s)",
        [round(paired(f"ht_{b}", LONG, "ttft_p99_ms") / 1000, 2) for b in (1024, 4096)],
        [20.20, 2.46],
    )

    for scenario, length, rates, change, events in [
        (LONG, 512, [5003, 6020], 20.3, [99, 0]),
        (SHORT, 128, [7926, 5687], -28.2, [0, 0]),
    ]:
        stems = ["bf16_high_throughput", "int8_high_throughput"]
        for stem in stems:
            for i in (1, 2):
                if read(f"{stem}_r{i}", scenario)["avg_output_len"] != length:
                    raise ValueError(f"Output length mismatch in {stem}_r{i}")
        values = [paired(s, scenario, "output_tps") for s in stems]
        verify(f"{length} tokens, BF16 vs INT8 (tok/s)", list(map(round, values)), rates)
        verify("Throughput change (%)", round(100 * (values[1] / values[0] - 1), 1), change)
        verify("Preemptions", [paired(s, scenario, "preempt_events") for s in stems], events)

    # A comparison of configurations, not a controlled estimate of kernel speed.
    lengths = [read(f"{s}_high_throughput_r{i}")["avg_input_len"] for s in ("bf16", "int8") for i in (1, 2)]
    print(
        f"Archived long-output runs used different mean input lengths: {min(lengths):.1f} to {max(lengths):.1f} tokens."
    )


if __name__ == "__main__":
    main()
