"""Direct Preference Optimization (Rafailov et al., 2023)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rl_post_training.algorithms.base import AlgorithmOutput
from rl_post_training.types import PreferenceBatch


def dpo_loss(
    batch: PreferenceBatch,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> AlgorithmOutput:
    """DPO preference loss.

        L = −E[ log σ( β ( log(π_θ(y_w|x)/π_ref(y_w|x))
                          − log(π_θ(y_l|x)/π_ref(y_l|x)) ) ) ]

    ``policy_*_logps`` / ``ref_*_logps`` should be *summed* token log-probs
    of the completion (prompt tokens excluded).
    """
    if batch.ref_chosen_logps is None or batch.ref_rejected_logps is None:
        raise ValueError("DPO requires ref_chosen_logps and ref_rejected_logps")

    pi_logratios = batch.policy_chosen_logps - batch.policy_rejected_logps
    ref_logratios = batch.ref_chosen_logps - batch.ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)

    if label_smoothing > 0.0:
        # Conservative DPO / cDPO
        losses = (
            -F.logsigmoid(logits) * (1.0 - label_smoothing)
            - F.logsigmoid(-logits) * label_smoothing
        )
    else:
        losses = -F.logsigmoid(logits)

    loss = losses.mean()
    chosen_rewards = beta * (batch.policy_chosen_logps - batch.ref_chosen_logps).detach()
    rejected_rewards = beta * (batch.policy_rejected_logps - batch.ref_rejected_logps).detach()

    return AlgorithmOutput(
        loss=loss,
        metrics={
            "algorithm": "dpo",
            "loss": float(loss.detach()),
            "reward_margin": float((chosen_rewards - rejected_rewards).mean()),
            "chosen_reward": float(chosen_rewards.mean()),
            "rejected_reward": float(rejected_rewards.mean()),
            "accuracy": float((logits > 0).float().mean().detach()),
        },
    )
