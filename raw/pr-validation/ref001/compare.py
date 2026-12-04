"""REF-001: compare the candidate CCE kernel against the independent reference.

Runs on CUDA (the candidate validates device and dtypes explicitly).
Each case computes, for both paths:

  * per-token selected log-probability
  * d(sum(logprob))/d(hidden)      -- input gradient
  * d(sum(logprob))/d(weight)      -- FULL output-layer gradient (vocab x hidden)

and reports max-abs-diff, relative L2, and peak allocated memory.

Usage:
  python experiments/ref001/compare.py --quick
  python experiments/ref001/compare.py            # full matrix
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference as ref  # noqa: E402

from areno.accel.cce import cut_logprobs  # noqa: E402


def build(tokens, hidden, vocab, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    h = torch.randn(tokens, hidden, generator=g, dtype=torch.float32)
    w = torch.randn(vocab, hidden, generator=g, dtype=torch.float32) * 0.02
    labels = torch.randint(0, vocab, (tokens,), generator=g, dtype=torch.int64)
    dev = "cuda"
    return (
        h.to(dev, dtype),
        w.to(dev, dtype),
        labels.to(dev),
    )


def run_candidate(hidden, weight, labels, softcap):
    hidden = hidden.detach().clone().requires_grad_(True)
    weight = weight.detach().clone().requires_grad_(True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    logprob = cut_logprobs(hidden, weight, labels, softcap=softcap)
    loss = -logprob.sum()
    loss.backward()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated()
    out = (
        logprob.detach().float().clone(),
        hidden.grad.detach().float().clone(),
        weight.grad.detach().float().clone(),
        loss.item(),
        peak,
        dt,
    )
    del hidden, weight, logprob, loss
    torch.cuda.empty_cache()
    return out


def run_reference(hidden, weight, labels, softcap):
    hidden = hidden.detach().clone().requires_grad_(True)
    weight = weight.detach().clone().requires_grad_(True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    logprob = ref.selected_logprob(hidden, weight, labels, softcap=softcap)
    loss = -logprob.sum()
    loss.backward()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated()
    out = (
        logprob.detach().float().clone(),
        hidden.grad.detach().float().clone(),
        weight.grad.detach().float().clone(),
        loss.item(),
        peak,
        dt,
    )
    del hidden, weight, logprob, loss
    torch.cuda.empty_cache()
    return out


def thresholds(dtype):
    if dtype == torch.float32:
        return dict(lp_atol=1e-5, lp_rtol=1e-5, grad=1e-4)
    return dict(lp_atol=1e-2, lp_rtol=1e-2, grad=2e-2)


def one_case(tokens, hidden_dim, vocab, dtype, softcap, seed=0):
    th = thresholds(dtype)
    h, w, labels = build(tokens, hidden_dim, vocab, dtype, seed)

    lp_c, dh_c, dw_c, loss_c, peak_c, dt_c = run_candidate(h, w, labels, softcap)
    lp_r, dh_r, dw_r, loss_r, peak_r, dt_r = run_reference(h, w, labels, softcap)

    lp_diff = ref.abs_diff(lp_c, lp_r)
    lp_ok = ref.allclose_report(lp_c, lp_r, th["lp_atol"], th["lp_rtol"])
    loss_rel = abs(loss_c - loss_r) / (abs(loss_r) + 1e-12)
    dh_rel = ref.rel_l2(dh_c, dh_r)
    dw_rel = ref.rel_l2(dw_c, dw_r)

    return {
        "case": f"t{tokens} h{hidden_dim} v{vocab} {str(dtype).split('.')[-1]} cap{softcap}",
        "tokens": tokens,
        "hidden": hidden_dim,
        "vocab": vocab,
        "dtype": str(dtype).split(".")[-1],
        "softcap": softcap,
        "lp_max_abs_diff": lp_diff,
        "lp_allclose": lp_ok,
        "loss_candidate": loss_c,
        "loss_reference": loss_r,
        "loss_rel_err": loss_rel,
        "hidden_grad_rel_l2": dh_rel,
        "weight_grad_rel_l2": dw_rel,
        "peak_candidate_MiB": peak_c / 1024**2,
        "peak_reference_MiB": peak_r / 1024**2,
        "peak_ratio": peak_c / peak_r if peak_r else 0.0,
        "time_candidate_ms": dt_c * 1000,
        "time_reference_ms": dt_r * 1000,
        "pass_lp": lp_ok,
        "pass_hidden_grad": dh_rel <= th["grad"],
        "pass_weight_grad": dw_rel <= th["grad"],
        "thresholds": th,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sanity matrix")
    ap.add_argument("--out", default="reports/ref001_results.json")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available; the candidate implementation requires it.")
        return 1

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.quick:
        cases = [
            (1, 128, 1024, torch.float32, 0.0),
            (7, 128, 1024, torch.float32, 0.0),
            (64, 256, 4096, torch.float32, 0.0),
            (64, 256, 4096, torch.float32, 30.0),
        ]
    else:
        cases = [
            (1, 128, 1024, torch.float32, 0.0),
            (7, 128, 1024, torch.float32, 0.0),
            (64, 256, 4096, torch.float32, 0.0),
            (64, 256, 4096, torch.float32, 30.0),
            (1024, 1024, 32768, torch.float32, 0.0),
            (4096, 1024, 32768, torch.float32, 0.0),
            (4096, 1024, 65536, torch.float32, 0.0),
            (64, 256, 4096, torch.bfloat16, 0.0),
            (1024, 1024, 32768, torch.bfloat16, 0.0),
            (4096, 1024, 32768, torch.bfloat16, 0.0),
        ]

    rows = []
    for tokens, hd, vocab, dtype, cap in cases:
        print(f"\n=== {tokens}x{hd} vocab={vocab} {dtype} softcap={cap} ===", flush=True)
        row = one_case(tokens, hd, vocab, dtype, cap)
        rows.append(row)
        print(
            f"  lp_max_abs={row['lp_max_abs_diff']:.3e} allclose={row['lp_allclose']}"
            f"  dh_rel={row['hidden_grad_rel_l2']:.3e}  dw_rel={row['weight_grad_rel_l2']:.3e}"
            f"  peak={row['peak_candidate_MiB']:.0f}/{row['peak_reference_MiB']:.0f} MiB"
            f"  ratio={row['peak_ratio']:.3f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print("\n==== SUMMARY ====")
    print(f"{'case':38} {'lp_diff':>10} {'dh_rel':>10} {'dw_rel':>10} {'peakRatio':>10} {'PASS':>6}")
    all_pass = True
    for r in rows:
        ok = r["pass_lp"] and r["pass_hidden_grad"] and r["pass_weight_grad"]
        all_pass &= ok
        print(
            f"{r['case']:38} {r['lp_max_abs_diff']:10.2e} {r['hidden_grad_rel_l2']:10.2e}"
            f" {r['weight_grad_rel_l2']:10.2e} {r['peak_ratio']:10.3f} {str(ok):>6}"
        )
    print(f"\nALL PASS: {all_pass}")
    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
