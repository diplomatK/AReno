from pathlib import Path
import ast
import hashlib
import json
import math
import statistics
import sys

import torch
from safetensors.torch import load_file

root = Path(sys.argv[1])
metrics = {"warmup_steps": 2, "measured_steps": 10, "seed": 71, "batch": 2, "context": 256,
           "dtype": "bf16", "model": "Qwen/Qwen3-0.6B",
           "model_revision": "09b42cad3d112e832108974449ccb5e8e0f5b5d1",
           "commit": "476b6393efabe0bbb6a26c119cc3b2fc7d49c712", "paths": {}}
weights = {}
for path, count in (("dense", 12), ("cce", 12), ("resume", 1)):
    run = root / path
    log = (run / "trainer.log").read_text(encoding="utf-8")
    stats = [ast.literal_eval(line.split("train_stats=", 1)[1]) for line in log.splitlines() if "train_stats=" in line]
    raw = [json.loads(line) for line in (run / "worker.jsonl").read_text().splitlines()]
    assert len(raw) == count == len(stats), (path, len(raw), len(stats))
    assert [row["adapter_version"] for row in stats] == list(range(1, count + 1))
    assert all(math.isfinite(row["loss"]) for row in stats)
    assert f"step={count} stage=max_steps_reached" in log and "stage=save_checkpoint_end" in log
    expected = "dense" if path == "dense" else "cce"
    other = "cce" if expected == "dense" else "dense"
    assert all(row[f"{expected}_calls"] > 0 and row[f"{other}_calls"] == 0 for row in raw)
    ckpt = run / "checkpoints" / f"step_{count:06d}" / "adapter_model.safetensors"
    weights[path] = load_file(ckpt, device="cpu")
    assert weights[path] and all(bool(torch.isfinite(t).all()) for t in weights[path].values())
    record = {"losses": [row["loss"] for row in stats], "steps": count,
              "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()}
    if count == 12:
        timed = stats[2:]
        observed = raw[2:]
        step = [row["policy_train_wall_time_s"] for row in timed]
        record.update({"step_time_s_median": statistics.median(step), "step_time_s_min": min(step),
                       "step_time_s_max": max(step), "input_tokens_per_s": 512 * len(step) / sum(step),
                       "target_tokens_per_s": sum(row["sft_target_tokens"] for row in timed) / sum(step),
                       "peak_allocated_MiB": max(row["peak_allocated_bytes"] for row in observed) / 2**20,
                       "peak_reserved_MiB": max(row["peak_reserved_bytes"] for row in observed) / 2**20})
    metrics["paths"][path] = record
assert (root / "cce/checkpoints/step_000012").as_posix() in "".join((root / "resume/trainer.log").read_text().split())
assert weights["cce"].keys() == weights["resume"].keys()
metrics["resume_updated_tensors"] = sum(not torch.equal(v, weights["resume"][k]) for k, v in weights["cce"].items())
assert metrics["resume_updated_tensors"] > 0
metrics["maximum_step_loss_abs_diff"] = max(abs(a-b) for a,b in zip(metrics["paths"]["dense"]["losses"],metrics["paths"]["cce"]["losses"]))
(root / "full-trainer-summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
for key, val in metrics["paths"].items():
    print(key, "steps", val["steps"], {k:v for k,v in val.items() if "_MiB" in k or k.endswith("_median") or k.endswith("tokens_per_s")})
print("resume_updated_tensors", metrics["resume_updated_tensors"], "maximum_step_loss_abs_diff", metrics["maximum_step_loss_abs_diff"])
