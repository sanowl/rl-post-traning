"""Algorithm base types and shared loss builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from rl_post_training.kernels import fused_clipped_surrogate
from rl_post_training.types import OnPolicyBatch
from rl_post_training.utils import approx_kl, importance_ratio, masked_mean


@dataclass
class AlgorithmOutput:
    """Scalar loss plus telemetry for logging."""

    loss: torch.Tensor
    metrics: dict[str, float | int | str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"loss": self.loss, **self.metrics}


def _expand_advantages(advantages: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if advantages.ndim == 1:
        advantages = advantages.unsqueeze(-1)
    if advantages.shape[-1] == 1 and like.shape[-1] > 1:
        advantages = advantages.expand_as(like)
    return advantages.to(dtype=like.dtype)


def clipped_surrogate_loss(
    batch: OnPolicyBatch,
    *,
    clip_eps_low: float = 0.2,
    clip_eps_high: float | None = None,
    kl_coef: float = 0.0,
    aggregate: str = "token",
    use_triton_kernel: bool | None = None,
) -> AlgorithmOutput:
    """PPO-style clipped importance-sampling surrogate (token level by default).

    Uses a fused Triton kernel on CUDA when available (see ``RLPT_USE_TRITON``).
    If ``clip_eps_high`` differs from ``clip_eps_low``, this is DAPO clip-higher.
    """
    if clip_eps_high is None:
        clip_eps_high = clip_eps_low

    if aggregate == "token":
        fused = fused_clipped_surrogate(
            batch.logprobs,
            batch.old_logprobs,
            batch.advantages,
            batch.loss_mask,
            clip_eps_low=clip_eps_low,
            clip_eps_high=clip_eps_high,
            use_triton_kernel=use_triton_kernel,
        )
        pg_loss = fused.loss
        metrics: dict[str, float | int | str] = {
            "pg_loss": float(pg_loss.detach()),
            "ratio_mean": float(fused.ratio_mean.detach()),
            "clip_frac": float(fused.clip_frac.detach()),
            "advantage_mean": float(fused.advantage_mean.detach()),
            "kernel": fused.backend,
        }
    elif aggregate == "sequence":
        # Sequence aggregation stays on the eager path (rarely used).
        advantages = _expand_advantages(batch.advantages, batch.logprobs)
        ratio = importance_ratio(batch.logprobs, batch.old_logprobs)
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high) * advantages
        per_token = -torch.min(unclipped, clipped)
        seq = masked_mean(per_token, batch.loss_mask, dim=-1)
        pg_loss = seq.mean()
        metrics = {
            "pg_loss": float(pg_loss.detach()),
            "ratio_mean": float(masked_mean(ratio, batch.loss_mask).detach()),
            "clip_frac": float(
                masked_mean(
                    ((ratio < 1.0 - clip_eps_low) | (ratio > 1.0 + clip_eps_high)).float(),
                    batch.loss_mask,
                ).detach()
            ),
            "advantage_mean": float(masked_mean(advantages, batch.loss_mask).detach()),
            "kernel": "eager",
        }
    else:
        raise ValueError(f"Unknown aggregate={aggregate!r}")

    loss = pg_loss
    if kl_coef > 0.0:
        if batch.ref_logprobs is None:
            raise ValueError("kl_coef > 0 requires batch.ref_logprobs")
        kl = approx_kl(batch.logprobs, batch.ref_logprobs, batch.loss_mask)
        loss = loss + kl_coef * kl
        metrics["kl"] = float(kl.detach())

    return AlgorithmOutput(loss=loss, metrics=metrics)


def reinforce_loss(
    batch: OnPolicyBatch,
    *,
    kl_coef: float = 0.0,
    use_importance_sampling: bool = True,
) -> AlgorithmOutput:
    """Vanilla REINFORCE / RLOO policy-gradient term (optionally off-policy corrected)."""
    advantages = _expand_advantages(batch.advantages, batch.logprobs)
    if use_importance_sampling:
        ratio = importance_ratio(batch.logprobs, batch.old_logprobs)
        per_token = -(ratio.detach() * batch.logprobs * advantages)
        metrics_ratio = float(masked_mean(ratio, batch.loss_mask).detach())
    else:
        per_token = -(batch.logprobs * advantages)
        metrics_ratio = 1.0

    pg_loss = masked_mean(per_token, batch.loss_mask)
    metrics: dict[str, float | int | str] = {
        "pg_loss": float(pg_loss.detach()),
        "ratio_mean": metrics_ratio,
        "advantage_mean": float(masked_mean(advantages, batch.loss_mask).detach()),
    }

    loss = pg_loss
    if kl_coef > 0.0:
        if batch.ref_logprobs is None:
            raise ValueError("kl_coef > 0 requires batch.ref_logprobs")
        kl = approx_kl(batch.logprobs, batch.ref_logprobs, batch.loss_mask)
        loss = loss + kl_coef * kl
        metrics["kl"] = float(kl.detach())

    return AlgorithmOutput(loss=loss, metrics=metrics)
