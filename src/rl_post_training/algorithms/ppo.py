"""Classic Proximal Policy Optimization (Schulman et al., 2017) for LLM post-training."""

from __future__ import annotations

from rl_post_training.algorithms.base import AlgorithmOutput, clipped_surrogate_loss
from rl_post_training.types import OnPolicyBatch


def ppo_loss(
    batch: OnPolicyBatch,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    use_triton_kernel: bool | None = None,
) -> AlgorithmOutput:
    """Token-level PPO clipped surrogate objective.

    Expects GAE (or similar) advantages in ``batch.advantages``. When a critic
    is unavailable, callers often substitute group-relative or whitened rewards.
    """
    out = clipped_surrogate_loss(
        batch,
        clip_eps_low=clip_eps,
        clip_eps_high=clip_eps,
        kl_coef=kl_coef,
        aggregate="token",
        use_triton_kernel=use_triton_kernel,
    )
    out.metrics["algorithm"] = "ppo"
    return out
