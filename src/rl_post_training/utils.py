"""Small tensor helpers shared by losses and advantage estimators."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """Mean of ``values`` over positions where ``mask`` is non-zero."""
    mask = mask.to(dtype=values.dtype)
    if dim is None:
        denom = mask.sum().clamp_min(1.0)
        return (values * mask).sum() / denom
    denom = mask.sum(dim=dim).clamp_min(1.0)
    return (values * mask).sum(dim=dim) / denom


def masked_sum(values: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum(dim=dim)


def sequence_logprob(
    token_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    average: bool = False,
) -> torch.Tensor:
    """Reduce per-token logprobs to a per-sequence scalar. [B, T] -> [B]."""
    if average:
        return masked_mean(token_logprobs, loss_mask, dim=-1)
    return masked_sum(token_logprobs, loss_mask, dim=-1)


def importance_ratio(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
) -> torch.Tensor:
    """π / μ = exp(log π − log μ), with mild clamping for numerical stability."""
    return torch.exp((logprobs - old_logprobs).clamp(-20.0, 20.0))


def approx_kl(
    logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """Schulman approx KL: exp(δ) − δ − 1 with δ = log π_ref − log π."""
    delta = (ref_logprobs - logprobs).clamp(-20.0, 20.0)
    per_token = torch.exp(delta) - delta - 1.0
    return masked_mean(per_token, loss_mask)


def soft_clamp(x: torch.Tensor, low: float | None, high: float | None) -> torch.Tensor:
    """Optional two-sided clamp used by DAPO-style clip-higher / clip-lower."""
    if low is not None:
        x = torch.maximum(x, torch.full_like(x, low))
    if high is not None:
        x = torch.minimum(x, torch.full_like(x, high))
    return x


def binary_cross_entropy_with_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, labels, reduction="mean")
