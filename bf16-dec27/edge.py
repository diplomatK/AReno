"""Check selected log probabilities and gradients against a dense projection."""
import csv
import sys

import torch
import torch.nn.functional as F

from areno.accel.cce import cut_logprobs


def measure(x, w, label, scale):
    x.requires_grad_()
    w.requires_grad_()
    y = torch.tensor([label], device=x.device)
    ref = F.linear(x, w).float().log_softmax(-1)[:, label]
    got = cut_logprobs(x, w, y)
    g = torch.full_like(ref, scale)
    expected = torch.autograd.grad(ref, (x, w), g)
    actual = torch.autograd.grad(got, (x, w), g)
    row = [abs(ref.item() - got.item())]
    for a, b in zip(actual, expected):
        err = (a.double() - b.double()).norm().item()
        norm = b.double().norm().item()
        row.extend([err, norm, err / norm if norm else (0 if not err else float("inf"))])
    return row


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(0.25)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("suite dtype vocab label shift gap repeat logp_abs dx_abs dx_norm dx_rel dw_abs dw_norm dw_rel".split())
    for dtype in (torch.bfloat16, torch.float32):
        kw = dict(device="cuda", dtype=dtype)
        for target in (0, 128):
            for shift in (0, 32, -32):
                for i in range(10):
                    x = torch.ones(1, 1, **kw)
                    w = torch.full((129, 1), shift - 32, **kw)
                    w[127 if target == 128 else 128] = shift - 12
                    w[target] = shift
                    out.writerow(["shift", dtype, 129, target, shift, 12, i, *measure(x, w, target, 1.)])
        for vocab in (32768, 65536, 151936):
            for target in (0, 8192, vocab - 1):
                for gap in range(12, 26):
                    x = torch.zeros(1, 64, **kw)
                    w = torch.zeros(vocab, 64, **kw)
                    x[0, 0] = 1.
                    w[target, 0] = gap
                    out.writerow(["wide", dtype, vocab, target, 0, gap, 0, *measure(x, w, target, -1/64)])
