"""Odds Ratio Preference Optimization (ORPO) — Hong et al., 2024.

Combines a supervised NLL term on the chosen response with an odds-ratio
penalty that pushes probability mass away from the rejected response —
no reference model required.
"""

from __future__ import annotations

import torch.nn.functional as F

from rl_post_training.algorithms.base import AlgorithmOutput
from rl_post_training.types import PreferenceBatch


def orpo_loss(
    batch: PreferenceBatch,
    *,
    beta: float = 0.1,
) -> AlgorithmOutput:
    """ORPO loss.

        L = L_SFT(y_w) − λ · log σ( log odds_θ(y_w) − log odds_θ(y_l) )

    where odds = π / (1 − π). With sequence log-probs we use the log-odds
    ratio ``log π(y_w) − log π(y_l)`` as the practical surrogate used in
    open-source ORPO trainers (TRL / Axolotl), and ``L_SFT ≈ −log π(y_w)``.
    """
    # SFT term on chosen completions (negative log-likelihood).
    sft_loss = -batch.policy_chosen_logps.mean()

    # Log odds ratio. Using log π as a monotone proxy for log-odds when
    # π is the sequence probability (standard ORPO open-source practice).
    log_odds = batch.policy_chosen_logps - batch.policy_rejected_logps
    # Numerically stable: log_odds − softplus(log_odds) = −softplus(−log_odds)
    # but the paper uses log σ(log_odds). We match TRL:
    #   ratio = log_odds − log(1 − sigmoid(log_odds)...) simplified to:
    odds_ratio_loss = -F.logsigmoid(log_odds).mean()

    loss = sft_loss + beta * odds_ratio_loss

    return AlgorithmOutput(
        loss=loss,
        metrics={
            "algorithm": "orpo",
            "loss": float(loss.detach()),
            "sft_loss": float(sft_loss.detach()),
            "odds_ratio_loss": float(odds_ratio_loss.detach()),
            "log_odds_mean": float(log_odds.mean().detach()),
            "accuracy": float((log_odds > 0).float().mean().detach()),
            "beta": beta,
        },
    )
