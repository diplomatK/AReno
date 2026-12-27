"""Recompute gradient pass counts. No absolute or epsilon floor."""
import csv
import itertools
import math
from pathlib import Path

root = Path(__file__).resolve().parent
for name in ("before", "candidate"):
    with (root / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 372
    for dtype, limit in (("torch.bfloat16", .02), ("torch.float32", .0001)):
        for suite in ("shift", "wide"):
            sample = [r for r in rows if r["dtype"] == dtype and r["suite"] == suite]
            keys = [tuple(int(r[k]) for k in ("vocab", "label", "shift", "gap", "repeat"))
                    for r in sample]
            if suite == "shift":
                expected = itertools.product([129], [0, 128], [0, 32, -32], [12], range(10))
            else:
                expected = ((v, t, 0, g, 0) for v in (32768, 65536, 151936)
                            for t in (0, 8192, v - 1) for g in range(12, 26))
            assert sorted(keys) == sorted(expected)
            for r in sample:
                for grad in ("dx", "dw"):
                    rel = float(r[grad + "_abs"]) / float(r[grad + "_norm"])
                    assert math.isfinite(rel) and rel == float(r[grad + "_rel"])
                assert math.isfinite(float(r["logp_abs"]))
            passed = sum(max(float(r["dx_rel"]), float(r["dw_rel"])) <= limit for r in sample)
            peaks = {k: max(float(r[k]) for r in sample) for k in ("logp_abs", "dx_rel", "dw_rel")}
            print(name, dtype, suite, f"{passed}/{len(sample)}", peaks)
