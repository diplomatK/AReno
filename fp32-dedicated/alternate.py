"""Paired timing diagnostic. Import this before calling the public Trainer."""
import os
import sys
from pathlib import Path

from areno.accel import cce as current

# Prefix a copy of the old modules with a unique package to keep both
# Triton kernels available to autograd in the same worker.
sys.path.insert(0, str(Path(os.environ["OLD_MODULE_ROOT"])))
from old_cce import cut_logprobs as old_op

new_op = current.cut_logprobs
sequence = os.environ["SEQUENCE"]
assert sequence in ("ABBA", "BAAB")
index = 0
selected = None


def dispatch(*args, **kwargs):
    global index, selected
    selected = sequence[index % 4]
    index += 1
    return (old_op if selected == "A" else new_op)(*args, **kwargs)


current.cut_logprobs = dispatch
