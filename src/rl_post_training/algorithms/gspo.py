"""Group Sequence Policy Optimization (GSPO) — sequence-level importance sampling.

Paper: "Group Sequence Policy Optimization" (Qwen / Alibaba, 2025).
Instead of token-level ratios, GSPO applies a length-normalized sequence ratio
and clips at the sequence level, which stabilizes long-CoT training.
"""

from __future__ import annotations

import torch

from rl_post_training.algorithms.base import AlgorithmOutput, _expand_advantages
from rl_post_training.types import OnPolicyBatch
from rl_post_training.utils import approx_kl, masked_mean, sequence_logprob


def gspo_loss(
    batch: OnPolicyBatch,
    *,
    clip_eps: float = 0.0003,
    kl_coef: float = 0.0,
) -> AlgorithmOutput:
    """GSPO with length-normalized sequence importance ratios.

    For sequence i of length |y_i|:

        s_i(θ) = exp( (1/|y_i|) * Σ_t (log π_θ − log μ)_t )

    Then clip ``s_i`` and multiply by the sequence advantage (mean over tokens
    of the provided advantages, or the first column if advantages are [B, 1]).
    """
    advantages = _expand_advantages(batch.advantages, batch.logprobs)
    # Sequence-level advantage: mean over valid tokens.
    seq_adv = masked_mean(advantages, batch.loss_mask, dim=-1)  # [B]

    # Length-normalized log importance ratio.
    delta = batch.logprobs - batch.old_logprobs
    seq_log_ratio = masked_mean(delta, batch.loss_mask, dim=-1)  # [B]
    seq_ratio = torch.exp(seq_log_ratio.clamp(-20.0, 20.0))

    unclipped = seq_ratio * seq_adv
    clipped = torch.clamp(seq_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * seq_adv
    pg_loss = -torch.min(unclipped, clipped).mean()

    metrics: dict[str, float | int | str] = {
        "algorithm": "gspo",
        "pg_loss": float(pg_loss.detach()),
        "seq_ratio_mean": float(seq_ratio.mean().detach()),
        "clip_frac": float(
            ((seq_ratio < 1.0 - clip_eps) | (seq_ratio > 1.0 + clip_eps)).float().mean().detach()
        ),
        "seq_advantage_mean": float(seq_adv.mean().detach()),
        "seq_logprob_mean": float(
            sequence_logprob(batch.logprobs, batch.loss_mask, average=True).mean().detach()
        ),
    }

    loss = pg_loss
    if kl_coef > 0.0:
        if batch.ref_logprobs is None:
            raise ValueError("kl_coef > 0 requires batch.ref_logprobs")
        kl = approx_kl(batch.logprobs, batch.ref_logprobs, batch.loss_mask)
        loss = loss + kl_coef * kl
        metrics["kl"] = float(kl.detach())

    return AlgorithmOutput(loss=loss, metrics=metrics)
