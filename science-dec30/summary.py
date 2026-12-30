"""Recompute per-run steady throughput, loss differences and all-step peaks."""
import csv
import statistics
from pathlib import Path

rows = list(csv.DictReader(Path(__file__).with_name("steps.csv").open()))
groups = {}
for row in rows:
    groups.setdefault(row["arm"], []).append(row)
rates = {}
for name, seq in groups.items():
    if name.startswith("resume"):
        continue
    ref = groups["bfnew1" if name.startswith("bf") else "new1"]
    assert len(seq) == len(ref) == 12
    assert [r["batch_sha256"] for r in seq] == [r["batch_sha256"] for r in ref]
    rate = sum(int(r["inputs"]) for r in seq[2:]) / sum(float(r["seconds"]) for r in seq[2:])
    label = name.rstrip("0123456789")
    rates.setdefault(label, []).append(rate)
    delta = max(abs(float(r["loss"]) - float(t["loss"])) for r, t in zip(seq, ref))
    print(name, round(rate, 2), max(int(r["peak_allocated_bytes"]) for r in seq),
          max(int(r["peak_reserved_bytes"]) for r in seq), delta)
for label, values in rates.items():
    candidate = "bfnew" if label.startswith("bf") else "new"
    print(label, statistics.median(values), 100*(statistics.median(rates[candidate])/statistics.median(values)-1))
