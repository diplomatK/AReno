"""Pair each closed-form trial with the matching published wide case."""
import csv
import math
from pathlib import Path

root = Path(__file__).resolve().parent


def select(name, dtype):
    with (root / name).open() as f:
        rows = [r for r in csv.DictReader(f)
                if r["dtype"] == dtype and r.get("suite", "wide") == "wide"]
    by_key = {(r["vocab"], r["label"], r["gap"]): r for r in rows}
    assert len(rows) == len(by_key) == 126
    return by_key


for dtype, tol in (("torch.float32", 1e-4), ("torch.bfloat16", 2e-2)):
    control = select("analytic.csv", dtype)
    main = select("candidate.csv", dtype)
    assert main.keys() == control.keys()
    for k, row in control.items():
        for grad in ("dx_rel", "dw_rel"):
            assert math.isclose(float(row[grad]), float(main[k][grad]), abs_tol=1e-12)
    failures = [r for r in control.values() if max(float(r["dx_rel"]), float(r["dw_rel"])) > tol]
    print(dtype, len(failures), "outside dense tolerance")
    for grad in ("dx_rel", "dw_rel"):
        print(grad, "closer to closed form among failures",
              sum(float(r["cce_" + grad]) < float(r["dense_" + grad]) for r in failures))
        for op in ("cce_", "dense_"):
            values = [float(r[op + grad]) for r in control.values()]
            assert all(math.isfinite(x) for x in values)
            print(op + grad, "max vs closed form", max(values))
