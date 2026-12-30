"""Verify Trainer outputs on CPU and export steps without host identifiers."""
import ast
import csv
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def collect(folder, version):
    path = folder / version
    precision = "bf16" if version.startswith("bf") else "fp32"
    dense = "dense" in version
    sequence = version.removeprefix("new")
    mixed = sequence in ("ABBA", "BAAB")
    n = 84 if mixed else 2 if version.startswith("resume") else 12
    log = (path / "trainer.log").read_text()
    assert "stage=save_checkpoint_end" in log and f"step={n} stage=max_steps_reached" in log
    stats = [ast.literal_eval(line.split("train_stats=", 1)[1])
             for line in log.splitlines() if "train_stats=" in line]
    measurements = [json.loads(line) for line in (path / "worker.jsonl").read_text().splitlines()]
    assert len(stats) == len(measurements) == n, path
    samples = [line.split() for line in (path / "samples").read_text().splitlines()]
    assert all(len(row) in (1, 3) for row in samples), path
    active = [int(row[1].strip(",")) for row in samples if len(row) == 3]
    assert active and set(active) == {m["worker_pid"] for m in measurements} == {active[0]}, path
    ckpt = path / "checkpoints" / f"step_{n:06d}" / "adapter_model.safetensors"
    tensors = load_file(ckpt, device="cpu")
    assert tensors and all(torch.isfinite(t).all() for t in tensors.values())
    dtype = "torch.float32" if precision == "fp32" else "torch.bfloat16"
    records = []
    for step, (s, m) in enumerate(zip(stats, measurements), 1):
        if mixed:
            assert m["call"] == step and m["arm"] == sequence[(step-1)%4]
        assert s["adapter_version"] == step
        assert s["sft_target_tokens"] == 384 and m["input_tokens"] == 512
        assert m["cce_calls"] == int(not dense) and m["dense_calls"] == int(dense)
        if not dense:
            assert m["dtype"] == m["head_weight"] == dtype
        counts = m["parameter_counts"]
        assert counts[dtype] > 500_000_000
        if precision == "fp32":
            assert set(counts) == {dtype}
        for key in ("loss", "grad_norm", "policy_train_wall_time_s"):
            assert math.isfinite(s[key])
        assert s["policy_train_wall_time_s"] > 0
        records.append(dict(
            run=version, precision=precision, batch_sha256=m["sha256"], step=step,
            arm=m.get("arm", version), seconds=s["policy_train_wall_time_s"],
            loss=s["loss"], grad_norm=s["grad_norm"], target_tokens=s["sft_target_tokens"],
            inputs=m["input_tokens"], worker_seconds=m["worker_seconds"],
            peak_allocated_bytes=m["peak_allocated_bytes"],
            peak_reserved_bytes=m["peak_reserved_bytes"], dtype=dtype,
            fp32_parameters=counts.get("torch.float32", 0),
            bf16_parameters=counts.get("torch.bfloat16", 0),
        ))
    audit = dict(run=path.name, samples=len(samples), worker_samples=len(active),
                 foreign_samples=0, finite_tensors=len(tensors))
    if n == 2:
        assert f"RELOADED {len(tensors)}" in log
        old = load_file(folder / "new1/checkpoints/step_000012/adapter_model.safetensors")
        assert old.keys() == tensors.keys()
        audit["changed"] = sum(not torch.equal(old[k], tensors[k]) for k in old)
        assert audit["changed"] > 0
    return records, audit, tensors


def export_mixed(root):
    with (root/"paired.csv").open("w", newline="") as out:
        for seq in ("ABBA", "BAAB"):
            records, audit, _ = collect(root, "new"+seq)
            print(audit)
            if seq == "ABBA":
                writer = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(records)
    log = (root/"newprobe/trainer.log").read_text()
    probes = [line.split()[1:] for line in log.splitlines() if line.startswith("TRIGGER ")]
    assert len(probes) == 12
    with (root/"triggers.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["rows", "flagged", "blocks", "replayed"])
        writer.writerows(probes)


root = Path(sys.argv[1])
if sys.argv[2] == "paired":
    export_mixed(root)
    sys.exit(0)
runs = {}
audits = []
for arm in sys.argv[2:]:
    rows, audit, tensors = collect(root, arm)
    runs[arm] = rows
    audits.append(audit)
    if arm == "new1":
        reference = tensors
    if arm.startswith("old"):
        print(arm, "adapter max delta", max(float((tensors[k]-reference[k]).abs().max()) for k in tensors))
    warm = rows[2:] or rows
    print(arm, round(512*len(warm)/sum(r["seconds"] for r in warm), 2),
          max(r["peak_allocated_bytes"] for r in rows), rows[-1]["loss"], audit)
    if not arm.startswith("resume"):
        assert [r["batch_sha256"] for r in rows] == [r["batch_sha256"] for r in runs["new1"]]
assert len({r["batch_sha256"] for r in runs["new1"] + runs["resume1"]}) == 14
with (root/"steps.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for seq in runs.values():
        writer.writerows(seq)
(root/"audit.json").write_text(json.dumps(audits, indent=2)+"\n")
