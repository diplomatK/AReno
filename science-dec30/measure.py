from pathlib import Path
import hashlib
import json
import os
import time

import torch
from areno.cli import dashboard_registry
from areno.cli.main import main
from areno.engine import training

if os.getenv("SEQUENCE"):
    import alternate

manager_train = training.TrainingManager.train
cut_logprobs = training.packed_cut_logprobs
dense_logprobs = training.packed_next_token_logprobs
calls = {"cce": 0, "dense": 0}


def observe_cce(*args, **kwargs):
    calls["batch"] = args[1].detach()
    calls["cce"] += 1
    calls["dtype"] = str(args[0].dtype)
    calls["tokens"] = args[1].numel()
    calls["weight_dtype"] = str(args[3].weight.dtype)
    assert calls["dtype"] == os.environ["CHECK_DTYPE"], calls
    return cut_logprobs(*args, **kwargs)


def observe_dense(fn):
    def wrapper(*args, **kwargs):
        calls["dense"] += 1
        calls["batch"] = args[1].detach()
        calls["tokens"] = args[1].numel()
        calls["dtype"] = str(args[0].dtype)
        calls["weight_dtype"] = None
        return fn(*args, **kwargs)
    return wrapper


def verify_reload(worker):
    from safetensors.torch import load_file
    from areno.adapters.peft import _key

    old = load_file(os.environ["VERIFY_RELOAD"] + "/adapter_model.safetensors", device="cpu")
    seen = set()
    for name, slot in worker.adapter_registry.slots.items():
        for side in ("A", "B"):
            key = _key(name, side)
            assert torch.equal(getattr(slot, "lora_" + side).detach().float().cpu(), old[key].float()), key
            seen.add(key)
    assert seen == set(old) and seen
    print("RELOADED", len(seen), flush=True)


def measured_train(self, payload):
    device = self.worker.device
    if device.type != "cuda":
        return manager_train(self, payload)
    if not getattr(self, "_pr_memory_fraction_set", False):
        torch.cuda.set_per_process_memory_fraction(0.33, device=device)
        if os.getenv("VERIFY_RELOAD"):
            verify_reload(self.worker)
        counts = {}
        for p in self.worker.model.parameters():
            key = str(p.dtype)
            counts[key] = counts.get(key, 0) + p.numel()
        assert counts.get(os.environ["CHECK_DTYPE"], 0) > 500_000_000, counts
        if os.environ["CHECK_DTYPE"] == "torch.float32":
            assert set(counts) == {"torch.float32"}, counts
        self._pr_counts = counts
        self._pr_memory_fraction_set = True
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = calls.copy()
    started = time.perf_counter()
    result = manager_train(self, payload)
    torch.cuda.synchronize(device)
    row = {
        "dtype": calls["dtype"],
        "head_weight": calls["weight_dtype"],
        "input_tokens": calls["tokens"],
        "rank": int(self.worker._rank),
        "parameter_counts": self._pr_counts,
        "worker_pid": os.getpid(),
        "worker_seconds": time.perf_counter() - started,
        "sha256": hashlib.sha256(calls.pop("batch").cpu().numpy().tobytes()).hexdigest(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "cce_calls": calls["cce"] - before["cce"],
        "dense_calls": calls["dense"] - before["dense"],
    }
    if os.getenv("SEQUENCE"):
        row.update(arm=alternate.selected, call=alternate.index)
    with Path(os.environ["ARENO_PR_WORKER_LOG"]).open("a", encoding="utf-8") as output:
        output.write(json.dumps(row) + "\n")
    return result


training.packed_cut_logprobs = observe_cce
training.packed_next_token_logprobs = observe_dense(dense_logprobs)
training.packed_next_token_logprobs_from_hidden = observe_dense(training.packed_next_token_logprobs_from_hidden)
training.TrainingManager.train = measured_train
dashboard_registry.GLOBAL_REGISTRY_FILE = Path.cwd() / "dashboard-jobs.json"

if __name__ == "__main__":
    torch.manual_seed(71)
    main()
