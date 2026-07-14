"""Group Relative Policy Optimization (DeepSeek-Math / DeepSeek-R1)."""

from __future__ import annotations

from rl_post_training.algorithms.base import AlgorithmOutput, clipped_surrogate_loss
from rl_post_training.types import OnPolicyBatch


def grpo_loss(
    batch: OnPolicyBatch,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    use_triton_kernel: bool | None = None,
) -> AlgorithmOutput:
    """GRPO: PPO-style clipped surrogate with group-relative advantages.

    Advantages should already be computed via :func:`grpo_advantages` (per-group
    z-score of rewards) and broadcast to tokens. GRPO typically omits a learned
    critic and uses a small KL coefficient toward a reference policy.
    """
    out = clipped_surrogate_loss(
        batch,
        clip_eps_low=clip_eps,
        clip_eps_high=clip_eps,
        kl_coef=kl_coef,
        aggregate="token",
        use_triton_kernel=use_triton_kernel,
    )
    out.metrics["algorithm"] = "grpo"
    return out
