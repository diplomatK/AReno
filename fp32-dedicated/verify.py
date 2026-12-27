"""Verify Trainer outputs on CPU and export steps without host identifiers."""
import ast
import csv
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def collect(folder, precision, pair, version):
    path = folder / f"{precision}-{pair}-{version}"
    alt = pair in ("ABBA", "BAAB")
    n = 84 if alt else 12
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
        assert s["adapter_version"] == step
        assert s["sft_target_tokens"] == 384 and m["input_tokens"] == 512
        assert m["cce_calls"] == 1 and m["dense_calls"] == 0
        assert m["dtype"] == m["head_weight"] == dtype
        counts = m["parameter_counts"]
        assert counts[dtype] > 500_000_000
        if precision == "fp32":
            assert set(counts) == {dtype}
        if alt:
            assert m["call"] == step and m["arm"] == pair[(step-1) % 4]
        for key in ("loss", "grad_norm", "policy_train_wall_time_s"):
            assert math.isfinite(s[key])
        assert s["policy_train_wall_time_s"] > 0
        records.append(dict(
            precision=precision, pair=pair, step=step,
            arm=m.get("arm", version), seconds=s["policy_train_wall_time_s"],
            loss=s["loss"], grad_norm=s["grad_norm"], target_tokens=s["sft_target_tokens"],
            inputs=m["input_tokens"], worker_seconds=m["worker_seconds"],
            peak_allocated_bytes=m["peak_allocated_bytes"],
            peak_reserved_bytes=m["peak_reserved_bytes"], cce_dtype=dtype,
            fp32_parameters=counts.get("torch.float32", 0),
            bf16_parameters=counts.get("torch.bfloat16", 0),
        ))
    audit = dict(run=path.name, samples=len(samples), worker_samples=len(active),
                 foreign_samples=0, finite_tensors=len(tensors))
    return records, audit, tensors


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    alt = len(sys.argv) == 3 and sys.argv[2] == "alternate"
    steps, checks = [], []
    if alt:
        for seq in ("ABBA", "BAAB"):
            rows, audit, _ = collect(root, "fp32", seq, "after")
            steps.extend(rows)
            checks.append(audit)
    else:
        for precision in ("fp32", "bf16"):
            for i in range(1, 5):
                a, ac, ta = collect(root, precision, i, "before")
                b, bc, tb = collect(root, precision, i, "after")
                assert ta.keys() == tb.keys()
                delta = max((ta[k].float() - tb[k].float()).abs().max().item() for k in ta)
                loss_delta = max(abs(x["loss"] - y["loss"]) for x, y in zip(a, b))
                print(precision, i, "loss delta", loss_delta, "adapter delta", delta)
                for audit in (ac, bc):
                    audit.update(pair_max_loss_diff=loss_delta, pair_max_adapter_diff=delta)
                steps.extend(a + b)
                checks.extend([ac, bc])
    prefix = "alternate" if alt else "steps"
    write(root / f"{prefix}.csv", steps)
    write(root / f"{prefix}-checks.csv", checks)
    print("Verified", len(checks), "runs,", len(steps), "updates.")
