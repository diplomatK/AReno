"""Audit before/after evidence without a GPU."""
import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
old = root.parent / "bf16-dec27"


def rows(directory, name):
    with (directory / name).open() as f:
        return list(csv.DictReader(f))


before = rows(old, "candidate.csv")
after = rows(root, "candidate.csv")
assert len(before) == len(after) == 372
for a, b in zip(before, after):
    assert list(a.values())[:7] == list(b.values())[:7]
for dtype, limit in [("torch.float32", 1e-4), ("torch.bfloat16", .02)]:
    for suite in ("wide", "shift"):
        for arm, values in (("before", before), ("after", after)):
            items = [x for x in values if x["dtype"] == dtype and x["suite"] == suite]
            assert len(items) == (126 if suite == "wide" else 60)
            errors = [(float(x["dx_rel"]), float(x["dw_rel"]), float(x["logp_abs"])) for x in items]
            assert all(math.isfinite(y) for row in errors for y in row)
            passed = sum(max(dx, dw) <= limit for dx, dw, _ in errors)
            print(dtype, suite, arm, passed, list(map(max, zip(*errors))))
            if arm == "after":
                assert passed == len(items) and max(e[2] for e in errors) <= 1e-5
matrix = json.loads((root / "matrix.json").read_text())
assert len(matrix) == 10 and all(r["pass_lp"] and r["pass_hidden_grad"] and r["pass_weight_grad"] for r in matrix)
for d in (old, root):
    trials = [r for r in rows(d, "analytic.csv") if r["dtype"] == "torch.float32"]
    assert len(trials) == 126
    print(d.name, "max relative dW error vs closed form", max(float(x["cce_dw_rel"]) for x in trials))

def fp32(folder):
    return [x for x in rows(folder, "analytic.csv") if x["dtype"] == "torch.float32"]


pairs = list(zip(fp32(old), fp32(root)))
for a, b in pairs:
    assert all(a[k] == b[k] for k in ("label", "gap", "vocab"))
outside = [(a, b) for a, b in pairs if max(float(a["dx_rel"]), float(a["dw_rel"])) > 1e-4]
print("dW farther from closed form among previous failures",
      sum(float(a["cce_dw_rel"]) < float(b["cce_dw_rel"]) for a, b in outside), "of", len(outside))
for data in (fp32(old), fp32(root)):
    print("mean relative dW error vs closed form", sum(float(x["cce_dw_rel"]) for x in data) / len(data))
