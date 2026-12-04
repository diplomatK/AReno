"""Check CUDA allocator traces for a full T-by-V buffer, with a dense control."""

import json
from pathlib import Path
import sys

import torch

from areno.accel.cce import cut_logprobs
from compare import build
from reference import selected_logprob


def measure(operation, hidden, weight, labels, full_logits_bytes):
    hidden.grad = None
    weight.grad = None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.memory._record_memory_history(enabled="all", context=None, max_entries=20000)
    try:
        operation(hidden, weight, labels).sum().backward()
        torch.cuda.synchronize()
        trace = torch.cuda.memory._snapshot()["device_traces"][0]
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)
    allocs = [entry["size"] for entry in trace if entry["action"] == "alloc"]
    assert 0 < len(allocs) < 20000
    return {
        "allocations_recorded": len(allocs),
        "largest_allocation_bytes": max(allocs),
        "full_logits_size_or_larger": sorted(size for size in allocs if size >= full_logits_bytes),
    }


torch.set_float32_matmul_precision("highest")
torch.cuda.set_per_process_memory_fraction(0.28)
results = []
for vocab in (32768, 65536):
    hidden, weight, labels = build(4096, 1024, vocab, torch.bfloat16, seed=71)
    hidden.requires_grad_(True)
    weight.requires_grad_(True)
    full_logits_bytes = len(hidden) * vocab * hidden.element_size()
    cce = measure(cut_logprobs, hidden, weight, labels, full_logits_bytes)
    dense = measure(selected_logprob, hidden, weight, labels, full_logits_bytes)
    assert not cce["full_logits_size_or_larger"], cce
    assert dense["full_logits_size_or_larger"], dense
    results.append({"tokens": len(hidden), "hidden": 1024, "vocab": vocab,
                    "dtype": str(hidden.dtype), "full_logits_bytes": full_logits_bytes,
                    "cce": cce, "dense": dense})
Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")
for row in results:
    print(row["vocab"], row["full_logits_bytes"], row["cce"]["largest_allocation_bytes"],
          row["dense"]["largest_allocation_bytes"], "PASS")
