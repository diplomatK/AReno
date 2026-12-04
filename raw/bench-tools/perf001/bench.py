"""PERF-001: head-only and synthetic full-loss-step memory/time measurements.

Two suites, deliberately kept separate:
  S1 head-only  -- cut_logprobs vs materialized reference, forward+backward only.
  S2 loss-step  -- packed hidden + response mask + token-mean + one optimizer step.

Neither is a full Trainer run. See messages/2026-10-28_dsh_perf001_kickoff.md.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ref001"))
import reference as ref  # noqa: E402

from areno.accel.cce import cut_logprobs  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def env_info(commit: str):
    props = torch.cuda.get_device_properties(0)
    try:
        import triton

        triton_v = triton.__version__
    except Exception:
        triton_v = "n/a"
    return {
        "commit": commit,
        "device": props.name,
        "total_mem_MiB": round(props.total_memory / 1024**2),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton_v,
        "dtype_note": "fp32/bf16 as labelled",
    }


def measure(fn, warmup: int = 2, iters: int = 10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "warmup": warmup,
        "iters": iters,
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "peak_alloc_MiB": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 1024**2,
        "per_iter_ms": [round(t, 3) for t in times],
    }


# ---------------------------------------------------------------- S1

def s1_config(tokens, hidden, vocab, dtype_name):
    dtype = DTYPES[dtype_name]
    torch.manual_seed(0)
    h = (torch.randn(tokens, hidden, device="cuda") * 0.3).to(dtype).requires_grad_(True)
    w = (torch.randn(vocab, hidden, device="cuda") * 0.02).to(dtype).requires_grad_(True)
    labels = torch.randint(0, vocab, (tokens,), device="cuda")

    def once(path):
        def run():
            h.grad = None
            w.grad = None
            lp = cut_logprobs(h, w, labels) if path == "cce" else ref.selected_logprob(h, w, labels)
            lp.sum().backward()

        return run

    return once


# ---------------------------------------------------------------- S2

def s2_config(tokens, hidden, vocab, dtype_name):
    # Keep S1 head-only probes runnable from a source snapshot that does not
    # include the Trainer/common metric module. S2 is the only suite that
    # needs the loss helper, so import it at the point of use.
    from areno.api.backend.cuda.losses import sft_loss_fn

    dtype = DTYPES[dtype_name]
    torch.manual_seed(0)
    h = (torch.randn(tokens, hidden, device="cuda") * 0.3).to(dtype).requires_grad_(True)
    w = (torch.randn(vocab, hidden, device="cuda") * 0.02).to(dtype).requires_grad_(True)
    labels = torch.randint(0, vocab, (tokens,), device="cuda")
    mask = (torch.rand(tokens, device="cuda") < 0.66).to(dtype)
    total = int(mask.sum().item())
    pack = {"packed_response_mask": mask, "_sft_total_target_tokens": max(total, 1), "_sft_grad_scale": 1}

    def once(path):
        opt = torch.optim.AdamW([w], lr=1e-4)

        def run():
            opt.zero_grad(set_to_none=True)
            lp = cut_logprobs(h, w, labels) if path == "cce" else ref.selected_logprob(h, w, labels)
            loss, _ = sft_loss_fn(pack, lp)
            (loss / max(pack["_sft_grad_scale"], 1)).backward()
            opt.step()

        return run

    return once, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["s1", "s2", "both"], default="both")
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--out", default="reports/performance_results.json")
    ap.add_argument(
        "--results-jsonl",
        default="reports/performance_checkpoint.jsonl",
        help="append-only checkpoint; finished configs are skipped on restart",
    )
    ap.add_argument(
        "--max-vocab",
        type=int,
        default=0,
        help="skip configs with vocab above this value (0 = no limit). Use 32768 to avoid the "
        "vocab=65536 workload that reproducibly powers the machine off.",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="run at most N NEW configs in this invocation (0 = no limit). Use 1 to probe a "
        "single heavy config without committing to the whole suite.",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="ignore the checkpoint's already-done set (used for repeatability runs, "
        "which must measure the same config several times).",
    )
    ap.add_argument(
        "--only-key",
        default="",
        help="run only the config whose key is exactly this, e.g. "
        "'S1-head|4096|1024|65536|bf16'.",
    )
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA unavailable")
        return 1

    done = set()
    if os.path.exists(args.results_jsonl):
        with open(args.results_jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done.add(f"{r['suite']}|{r['tokens']}|{r['hidden']}|{r['vocab']}|{r['dtype']}")
                except Exception:
                    pass
    print(f"resume: {len(done)} config(s) already done", flush=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    info = env_info(args.commit)
    print("env:", json.dumps(info, ensure_ascii=False))

    # Ordered light -> heavy: the heaviest fp32/vocab=65536 config runs last so a
    # crash costs the least work (checkpointing also lets us resume).
    s1_cases = [
        (1024, 1024, 32768, "fp32"),
        (4096, 1024, 32768, "bf16"),
        (4096, 1024, 65536, "bf16"),
        (4096, 1024, 32768, "fp32"),
        (4096, 1024, 65536, "fp32"),
    ]
    s2_cases = [
        (4096, 1024, 32768, "fp32"),
        (4096, 1024, 65536, "fp32"),
        (4096, 1024, 32768, "bf16"),
        (4096, 1024, 65536, "bf16"),
    ]

    ran = [0]  # NEW configs started in this invocation, for --limit

    def run_suite(tag, cases, builder, with_total=False):
        for tokens, hidden, vocab, dt in cases:
            key = f"{tag}|{tokens}|{hidden}|{vocab}|{dt}"
            if args.max_vocab and vocab > args.max_vocab:
                print(f"\n=== skip (vocab {vocab} > --max-vocab {args.max_vocab}): {key} ===", flush=True)
                continue
            if args.only_key and key != args.only_key:
                continue
            if key in done and not args.force:
                print(f"\n=== skip (already done): {key} ===", flush=True)
                continue
            if args.limit and ran[0] >= args.limit:
                print(f"\n=== skip (limit {args.limit} reached): {key} ===", flush=True)
                continue
            ran[0] += 1
            label = f"{tag} t{tokens} h{hidden} v{vocab} {dt}"
            print(f"\n=== {label} ===", flush=True)
            res = {"suite": tag, "tokens": tokens, "hidden": hidden, "vocab": vocab, "dtype": dt}
            try:
                built = builder(tokens, hidden, vocab, dt)
                if with_total:
                    once, total = built
                    res["target_tokens"] = total
                else:
                    once = built
                for path in ("cce", "ref"):
                    torch.cuda.empty_cache()
                    m = measure(once(path))
                    res[path] = m
                    print(
                        f"  {path:4s} median={m['median_ms']:8.2f} ms  "
                        f"alloc={m['peak_alloc_MiB']:8.1f} MiB  reserved={m['peak_reserved_MiB']:8.1f} MiB",
                        flush=True,
                    )
                res["alloc_ratio_cce_over_ref"] = res["cce"]["peak_alloc_MiB"] / res["ref"]["peak_alloc_MiB"]
                res["time_ratio_cce_over_ref"] = res["cce"]["median_ms"] / res["ref"]["median_ms"]
                print(
                    f"  ratio alloc={res['alloc_ratio_cce_over_ref']:.3f}  time={res['time_ratio_cce_over_ref']:.3f}",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError as e:
                res["error"] = f"OOM: {str(e)[:200]}"
                print("  OOM -> skipped", flush=True)
                torch.cuda.empty_cache()
            except Exception as e:
                res["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                print(f"  ERROR: {res['error']}", flush=True)
                torch.cuda.empty_cache()
            rows.append(res)
            try:
                os.makedirs(os.path.dirname(args.results_jsonl) or ".", exist_ok=True)
                with open(args.results_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            except Exception as e:
                print(f"  checkpoint write failed: {e}", flush=True)

    if args.suite in ("s1", "both"):
        run_suite("S1-head", s1_cases, s1_config)
    if args.suite in ("s2", "both"):
        run_suite("S2-step", s2_cases, s2_config, with_total=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"env": info, "rows": rows}, f, indent=2, ensure_ascii=False)
    print(f"\nwrote {args.out} ({len(rows)} configs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

