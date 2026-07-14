"""Advantage estimators used by on-policy RL post-training methods."""

from __future__ import annotations

import torch

from rl_post_training.types import AdvantageInputs

__all__ = ["grpo_advantages", "rloo_advantages", "whiten_advantages", "reshape_rewards"]


def reshape_rewards(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Ensure rewards are shaped ``[num_prompts, group_size]``."""
    if rewards.ndim == 2:
        if rewards.shape[1] != group_size:
            raise ValueError(
                f"rewards second dim {rewards.shape[1]} != group_size {group_size}"
            )
        return rewards
    if rewards.ndim != 1:
        raise ValueError(f"rewards must be 1D or 2D, got shape {tuple(rewards.shape)}")
    if rewards.numel() % group_size != 0:
        raise ValueError(
            f"flat rewards length {rewards.numel()} not divisible by group_size {group_size}"
        )
    return rewards.view(-1, group_size)


def grpo_advantages(inputs: AdvantageInputs) -> torch.Tensor:
    """Group-relative advantages (DeepSeek GRPO / R1 style).

    For each prompt group, standardize rewards:

        A_i = (r_i − mean(r)) / (std(r) + eps)

    Returns a flat tensor ``[num_prompts * group_size]``.
    """
    rewards = reshape_rewards(inputs.rewards, inputs.group_size).to(dtype=torch.float32)
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    advantages = (rewards - mean) / (std + inputs.eps)
    return advantages.reshape(-1)


def rloo_advantages(inputs: AdvantageInputs) -> torch.Tensor:
    """REINFORCE Leave-One-Out baseline (Kool et al. / OpenRLHF).

    For each sample i in a group of size G:

        A_i = r_i − mean_{j ≠ i}(r_j)

    which equals ``G / (G − 1) * (r_i − mean(r))``.
    """
    rewards = reshape_rewards(inputs.rewards, inputs.group_size).to(dtype=torch.float32)
    g = inputs.group_size
    if g < 2:
        raise ValueError("RLOO requires group_size >= 2")
    mean = rewards.mean(dim=-1, keepdim=True)
    advantages = (g / (g - 1.0)) * (rewards - mean)
    return advantages.reshape(-1)


def whiten_advantages(
    advantages: torch.Tensor,
    *,
    eps: float = 1e-8,
    shift_mean: bool = True,
) -> torch.Tensor:
    """Batch-level whitening (common in PPO implementations)."""
    advantages = advantages.to(dtype=torch.float32)
    mean = advantages.mean()
    std = advantages.std(unbiased=False)
    whitened = (advantages - mean) / (std + eps) if shift_mean else advantages / (std + eps)
    return whitened
