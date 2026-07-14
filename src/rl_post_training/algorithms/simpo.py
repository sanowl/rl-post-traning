"""Simple Preference Optimization (SimPO) — Meng et al., 2024.

Reference-free preference learning with a target reward margin and
length-normalized log-likelihoods.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rl_post_training.algorithms.base import AlgorithmOutput
from rl_post_training.types import PreferenceBatch


def _length_normalize(
    logps: torch.Tensor,
    lengths: torch.Tensor | None,
) -> torch.Tensor:
    if lengths is None:
        return logps
    return logps / lengths.clamp_min(1).to(dtype=logps.dtype)


def simpo_loss(
    batch: PreferenceBatch,
    *,
    beta: float = 2.0,
    gamma: float = 1.0,
) -> AlgorithmOutput:
    """SimPO loss with target margin ``γ``.

        L = −E[ log σ( β/|y_w| log π(y_w|x) − β/|y_l| log π(y_l|x) − γ ) ]

    No reference model is required. Pass completion lengths for proper
    length normalization (strongly recommended).
    """
    chosen = _length_normalize(batch.policy_chosen_logps, batch.chosen_lengths)
    rejected = _length_normalize(batch.policy_rejected_logps, batch.rejected_lengths)

    logits = beta * (chosen - rejected) - gamma
    loss = -F.logsigmoid(logits).mean()

    return AlgorithmOutput(
        loss=loss,
        metrics={
            "algorithm": "simpo",
            "loss": float(loss.detach()),
            "reward_margin": float((chosen - rejected).mean().detach()),
            "accuracy": float((logits > 0).float().mean().detach()),
            "gamma": gamma,
            "beta": beta,
        },
    )
