"""Independent closed-form control for the sparse wide cases in edge.py."""
import csv
import math
import sys

import torch
import torch.nn.functional as F

from areno.accel.cce import cut_logprobs


def compare(dtype, v, t, gap):
    x = torch.zeros(1, 64, dtype=dtype, device="cuda")
    w = x.new_zeros((v, 64))
    x[0, 0] = 1
    w[t, 0] = gap
    x.requires_grad_()
    w.requires_grad_()
    y = torch.tensor([t], device=x.device)
    dense = F.linear(x, w).float().log_softmax(-1)[:, t]
    tiled = cut_logprobs(x, w, y)
    # Only one nonzero feature. All nontarget classes have the same probability.
    tail = math.exp(-gap) * (v - 1)
    off = math.exp(-gap) / (64 * (1 + tail))
    on = -(v - 1) * off
    dw = torch.zeros_like(w, dtype=torch.float64)
    dw[:, 0] = off
    dw[t, 0] = on
    dx = torch.zeros_like(x, dtype=torch.float64)
    dx[0, 0] = gap * on
    row = [str(dtype), v, t, gap]
    grads = []
    for lp in (dense, tiled):
        gx, gw = torch.autograd.grad(-lp.sum() / 64, (x, w))
        grads.append((gx.double(), gw.double()))
        row.extend([abs(lp.item() + math.log1p(tail)),
                    ((gx.double() - dx).norm() / dx.norm()).item(),
                    ((gw.double() - dw).norm() / dw.norm()).item()])
    for a, b in zip(*grads):
        row.append(((a - b).norm() / a.norm()).item())
    return row


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(0.20)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("dtype vocab label gap dense_lp_abs dense_dx_rel dense_dw_rel cce_lp_abs cce_dx_rel cce_dw_rel dx_rel dw_rel".split())
    for dtype in (torch.float32, torch.bfloat16):
        for v in (32768, 65536, 151936):
            for target in (0, 8192, v - 1):
                for gap in range(12, 26):
                    out.writerow(compare(dtype, v, target, gap))
