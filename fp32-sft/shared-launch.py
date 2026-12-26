from pathlib import Path
import json
import os
import time

import torch
from areno.cli import dashboard_registry
from areno.cli.main import main
from areno.engine import training
from areno.accel import cce as cce_impl

if os.environ.get("SFT_TIMING_MODE") == "alternate":
    import alternate

original_op = cce_impl.cut_logprobs


def observed_op(hidden, weight, *args, **kwargs):
    assert hidden.dtype == weight.dtype
    calls["effective"] = str(weight.dtype)
    return original_op(hidden, weight, *args, **kwargs)


cce_impl.cut_logprobs = observed_op

manager_train = training.TrainingManager.train
cut_logprobs = training.packed_cut_logprobs
dense_logprobs = training.packed_next_token_logprobs
calls = {"cce": 0, "dense": 0}


def observe_cce(*args, **kwargs):
    calls["cce"] += 1
    if os.environ["CHECK_DTYPE"] == "torch.float32":
        # Experimental head-only precision switch. packed_cut_logprobs
        # casts the head weight to match the hidden states.
        args = (args[0].float(), *args[1:])
    calls["dtype"] = str(args[0].dtype)
    calls["tokens"] = args[1].numel()
    calls["weight_dtype"] = str(args[3].weight.dtype)
    assert calls["dtype"] == os.environ["CHECK_DTYPE"], calls
    return cut_logprobs(*args, **kwargs)


def observe_dense(*args, **kwargs):
    calls["dense"] += 1
    return dense_logprobs(*args, **kwargs)


def measured_train(self, payload):
    device = self.worker.device
    if device.type != "cuda":
        return manager_train(self, payload)
    if not getattr(self, "_pr_memory_fraction_set", False):
        torch.cuda.set_per_process_memory_fraction(0.145, device=device)
        self._pr_memory_fraction_set = True
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = calls.copy()
    started = time.perf_counter()
    result = manager_train(self, payload)
    torch.cuda.synchronize(device)
    row = {
        "dtype": calls["dtype"],
        "head_weight": calls["effective"], "source_weight": calls["weight_dtype"],
        "input_tokens": calls["tokens"],
        "rank": int(self.worker._rank),
        "worker_seconds": time.perf_counter() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "cce_calls": calls["cce"] - before["cce"],
        "dense_calls": calls["dense"] - before["dense"],
    }
    if os.environ.get("SFT_TIMING_MODE") == "alternate":
        row.update(arm=alternate.selected, call=alternate.index)
    with Path(os.environ["ARENO_PR_WORKER_LOG"]).open("a", encoding="utf-8") as output:
        output.write(json.dumps(row) + "\n")
    return result


training.packed_cut_logprobs = observe_cce
training.packed_next_token_logprobs = observe_dense
training.TrainingManager.train = measured_train
dashboard_registry.GLOBAL_REGISTRY_FILE = Path.cwd() / "dashboard-jobs.json"

if __name__ == "__main__":
    torch.manual_seed(71)
    main()
