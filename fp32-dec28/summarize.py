"""Recompute Trainer throughput and process memory using only the CSV files."""
import csv
import math
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent


def read(name, count):
    with (root / name).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count
    for row in rows:
        assert int(row["inputs"]) == 512 and float(row["target_tokens"]) == 384
        assert all(math.isfinite(float(row[k])) for k in ("seconds", "grad_norm", "loss"))
        assert float(row["seconds"]) > 0
        assert row["precision"] == "fp32" and row["cce_dtype"] == "torch.float32"
    return rows


def rate(rows):
    return sum(int(row["inputs"]) for row in rows) / sum(float(row["seconds"]) for row in rows)


def change(a, b):
    return 100 * (b / a - 1)


steps = read("steps.csv", 48)
for prec in ("fp32",):
    results = {}
    for version in ("before", "after"):
        runs = [[r for r in steps if r["pair"] == str(i) and r["precision"] == prec
                 and r["arm"] == version and int(r["step"]) > 2] for i in range(1, 3)]
        assert all(len(r) == 10 for r in runs)
        rates = list(map(rate, runs))
        results[version] = rates
        peaks = [max(int(r["peak_" + key + "_bytes"]) for run in runs for r in run) / 2**20
                 for key in ("allocated", "reserved")]
        print(prec, version, "rates", [round(x, 2) for x in rates],
              "median", round(st.median(rates), 2), "peak MiB", peaks)
    a, b = results.values()
    print("Change in medians %", round(change(st.median(a), st.median(b)), 2),
          "paired changes %", [round(change(x, y), 2) for x, y in zip(a, b)])
