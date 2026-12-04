"""Independent materialized-logits reference for CCE validation (REF-001).

Design constraints (see messages/2026-10-28_dsh_ref001_kickoff.md):
  * imports only torch -- no AReno modules, so it shares no code path with the
    implementation under test;
  * logits are materialized as a full [tokens, vocab] tensor on purpose; this is
    the *baseline*, not a production path;
  * gradients come from autograd on the materialized graph, not from a
    hand-derived formula.

`match_rounding=True` reproduces the dtype round-trips that the Triton kernel
performs (projection -> input dtype -> fp32, and the same around softcap), so a
comparison isolates kernel logic from dtype-rounding noise instead of conflating
the two.
"""

from __future__ import annotations

import torch


def materialized_logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    softcap: float = 0.0,
    match_rounding: bool = True,
) -> torch.Tensor:
    """Return the full [tokens, vocab] logits tensor computed in fp32."""

    dtype = hidden.dtype
    # Upcast before the matmul: the reference should represent the exact product,
    # not a low-precision one.
    logits = hidden.float() @ weight.float().t()

    if softcap > 0:
        if match_rounding:
            raw = logits.to(dtype).float()
            scaled = (raw / softcap).to(dtype).float()
            tanh = torch.tanh(scaled).to(dtype).float()
            logits = (softcap * tanh).to(dtype).float()
        else:
            logits = softcap * torch.tanh(logits / softcap)

    if match_rounding:
        logits = logits.to(dtype).float()
    return logits


def selected_logprob(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    softcap: float = 0.0,
    match_rounding: bool = True,
) -> torch.Tensor:
    """Per-token selected log-probability via a full materialized softmax."""

    logits = materialized_logits(hidden, weight, softcap, match_rounding)
    return torch.log_softmax(logits, dim=-1).gather(-1, labels[:, None]).squeeze(-1)


def loss_from_logprob(logprob: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Turn per-token log-probs into a scalar loss the way a trainer would."""

    if reduction == "mean":
        return -logprob.mean()
    if reduction == "sum":
        return -logprob.sum()
    raise ValueError(f"unsupported reduction: {reduction}")


# ---- comparison metrics -------------------------------------------------


def abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def rel_l2(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    """Relative L2 error ||a-b|| / ||b||; the metric the issue specifies for grads."""

    a = a.float()
    b = b.float()
    return ((a - b).norm() / (b.norm() + eps)).item()


def allclose_report(a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> bool:
    return bool(torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol))
