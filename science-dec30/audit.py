"""Offline checks of exported measurements, without weights or CUDA."""
import csv
import json
import math
from pathlib import Path

root = Path(__file__).parent


def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))


assert read("edges.csv") == read("../fp32-dec28/candidate.csv")
matrix = json.loads((root/"matrix.json").read_text())
assert len(matrix) == 10 and all(r["pass_lp"] and r["pass_hidden_grad"] and r["pass_weight_grad"] for r in matrix)
cases = read("edges.csv")
for dtype, lim, lp in (("torch.float32", 1e-4, 1e-5), ("torch.bfloat16", .02, .01)):
    rows = [r for r in cases if r["dtype"] == dtype]
    assert len(rows) == 186
    assert all(float(r["logp_abs"]) <= lp and max(float(r[k]) for k in ("dx_rel","dw_rel")) <= lim for r in rows)
audit = json.loads((root/"audit.json").read_text())
assert all(r["finite_tensors"] == 392 and r["foreign_samples"] == 0 for r in audit)
assert next(r for r in audit if r["run"] == "resume1")["changed"] == 392
steps = read("steps.csv")
assert len(steps) == 12*(len(audit)-1)+2
assert all(float(r["target_tokens"]) == 384 and int(r["inputs"]) == 512 for r in steps)
assert all(math.isfinite(float(r[k])) for r in steps for k in ("loss","grad_norm","seconds"))
assert len({r["batch_sha256"] for r in steps}) == 14
paired = read("paired.csv")
assert len(paired) == 168
a, b = [[r for r in paired if r["run"] == "new"+s] for s in ("ABBA","BAAB")]
assert [r["batch_sha256"] for r in a] == [r["batch_sha256"] for r in b]
for seq, records in (("ABBA", a), ("BAAB", b)):
    assert "".join(r["arm"] for r in records) == seq*21
    vals = [20480/sum(float(r["seconds"]) for r in records[4:] if r["arm"] == arm) for arm in "AB"]
    print(seq, vals, "change %", 100*(vals[1]/vals[0]-1))
probes = read("triggers.csv")
print("trigger totals", [sum(int(row[k]) for row in probes) for k in probes[0]])
