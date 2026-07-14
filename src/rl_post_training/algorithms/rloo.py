"""REINFORCE Leave-One-Out (RLOO) policy gradient."""

from __future__ import annotations

from rl_post_training.algorithms.base import AlgorithmOutput, reinforce_loss
from rl_post_training.types import OnPolicyBatch


def rloo_loss(
    batch: OnPolicyBatch,
    *,
    kl_coef: float = 0.0,
    use_importance_sampling: bool = True,
) -> AlgorithmOutput:
    """RLOO: REINFORCE with leave-one-out baseline advantages.

    Compute advantages with :func:`rloo_advantages` first. Unlike PPO/GRPO,
    there is no ratio clipping — only an optional detached IS correction for
    mild off-policyness.
    """
    out = reinforce_loss(
        batch,
        kl_coef=kl_coef,
        use_importance_sampling=use_importance_sampling,
    )
    out.metrics["algorithm"] = "rloo"
    return out
