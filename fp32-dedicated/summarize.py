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
        if row["precision"] == "fp32":
            assert row["cce_dtype"] == "torch.float32" and int(row["bf16_parameters"]) == 0
    return rows


def rate(rows):
    return sum(int(row["inputs"]) for row in rows) / sum(float(row["seconds"]) for row in rows)


def change(a, b):
    return 100 * (b / a - 1)


steps = read("steps.csv", 192)
for prec in ("fp32", "bf16"):
    results = {}
    for version in ("before", "after"):
        runs = [[r for r in steps if r["pair"] == str(i) and r["precision"] == prec
                 and r["arm"] == version and int(r["step"]) > 2] for i in range(1, 5)]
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

alt = read("alternate.csv", 168)
pool = []
blocks = []
for seq in ("ABBA", "BAAB"):
    rs = [r for r in alt if r["pair"] == seq and int(r["step"]) > 4]
    assert len(rs) == 80 and "".join(r["arm"] for r in rs) == seq * 20
    pool.extend(rs)
    for i in range(0, 80, 4):
        blocks.append(change(*(rate([r for r in rs[i:i+4] if r["arm"] == v]) for v in "AB")))
    a, b = (rate([r for r in rs if r["arm"] == v]) for v in "AB")
    print(seq, round(a, 2), round(b, 2), round(change(a, b), 2), "%")
a, b = (rate([r for r in pool if r["arm"] == v]) for v in "AB")
print("Pooled", round(a, 2), round(b, 2), round(change(a, b), 2), "%",
      "median block %", round(st.median(blocks), 2), "faster blocks", sum(x > 0 for x in blocks))
