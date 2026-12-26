"""Recompute per-run metrics and paired changes from the published steps."""

import csv
import math
from pathlib import Path
from statistics import median


with Path(__file__).with_name("steps.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 2 * 4 * 2 * 12
for precision, dtype in (("fp32", "torch.float32"), ("bf16", "torch.bfloat16")):
    runs = {"before": [], "after": []}
    changes = []
    for i in range(1, 5):
        for arm, results in runs.items():
            data = [r for r in rows if (r["precision"], r["pair"], r["arm"]) == (precision, str(i), arm)]
            assert [int(r["step"]) for r in data] == list(range(1, 13))
            for r in data:
                assert r["dtype"] == r["head_weight"] == dtype
                assert r["source_weight"] == "torch.bfloat16"
                assert (int(r["cce_calls"]), int(r["dense_calls"])) == (1, 0)
                assert (int(r["input_tokens"]), float(r["target_tokens"])) == (512, 384)
                assert all(math.isfinite(float(r[k])) for k in ("seconds", "loss", "grad_norm"))
                assert float(r["seconds"]) > 0
            measured = data[2:]
            seconds = [float(r["seconds"]) for r in measured]
            results.append({
                "input_tokens/s": 5120 / sum(seconds),
                "target_tokens/s": 3840 / sum(seconds),
                "median_step_s": median(seconds),
                "allocated_MiB": max(int(r["peak_allocated_bytes"]) for r in measured) / 2**20,
                "reserved_MiB": max(int(r["peak_reserved_bytes"]) for r in measured) / 2**20,
            })
        changes.append(100 * (runs["after"][-1]["input_tokens/s"] / runs["before"][-1]["input_tokens/s"] - 1))
    for arm, results in runs.items():
        print(precision, arm, {k: round(median(r[k] for r in results), 6) for k in results[0]})
    print("Paired throughput changes (%)", [round(d, 3) for d in changes], "median", round(median(changes), 3))


with Path(__file__).with_name("alternate.csv").open(newline="") as f:
    paired = list(csv.DictReader(f))

assert len(paired) == 336
for precision in ("fp32", "bf16"):
    times = {"A": [], "B": []}
    block_deltas = []
    for sequence in ("ABBA", "BAAB"):
        data = [r for r in paired if r["precision"] == precision and r["sequence"] == sequence]
        assert [int(r["step"]) for r in data] == list(range(1, 85))
        assert "".join(r["arm"] for r in data) == sequence * 21
        for start in range(4, 84, 4):
            block = data[start:start + 4]
            sums = {}
            for arm, values in times.items():
                samples = [float(r["seconds"]) for r in block if r["arm"] == arm]
                assert len(samples) == 2 and all(math.isfinite(t) and t > 0 for t in samples)
                values.extend(samples)
                sums[arm] = sum(samples)
            block_deltas.append(100 * (sums["A"] / sums["B"] - 1))
    rates = {arm: 512 * len(t) / sum(t) for arm, t in times.items()}
    print(precision, "alternating tokens/s", rates, "pooled change (%)", 100 * (rates["B"] / rates["A"] - 1))
    print("Median block change (%)", median(block_deltas), "positive blocks", sum(x > 0 for x in block_deltas))
