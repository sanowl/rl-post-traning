"""DAPO-style policy optimization (asymmetric clip + token-level PG).

Based on ideas from "DAPO: An Open-Source LLM Reinforcement Learning System
at Scale" — clip-higher, remove KL by default, and (optionally) soft
overlong punishment handled upstream in the reward.
"""

from __future__ import annotations

from rl_post_training.algorithms.base import AlgorithmOutput, clipped_surrogate_loss
from rl_post_training.types import OnPolicyBatch


def dapo_loss(
    batch: OnPolicyBatch,
    *,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.28,
    kl_coef: float = 0.0,
    use_triton_kernel: bool | None = None,
) -> AlgorithmOutput:
    """DAPO clipped surrogate with asymmetric ε_high > ε_low ("clip-higher").

    Raising the upper clip bound lets low-probability but high-advantage tokens
    keep more gradient, which helps exploration on hard reasoning tasks.
    """
    out = clipped_surrogate_loss(
        batch,
        clip_eps_low=clip_eps_low,
        clip_eps_high=clip_eps_high,
        kl_coef=kl_coef,
        aggregate="token",
        use_triton_kernel=use_triton_kernel,
    )
    out.metrics["algorithm"] = "dapo"
    out.metrics["clip_eps_low"] = clip_eps_low
    out.metrics["clip_eps_high"] = clip_eps_high
    return out
