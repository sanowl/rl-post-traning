"""Shared batch / tensor containers for RL post-training losses."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class OnPolicyBatch:
    """Token-level tensors for on-policy / group RL methods (GRPO, GSPO, PPO, ...).

    Shapes use ``B`` = batch (often ``num_prompts * group_size``), ``T`` = sequence length.
    """

    # Per-token log π_θ(a_t | s_t) under the *current* (trainer) policy. [B, T]
    logprobs: torch.Tensor
    # Per-token log μ(a_t | s_t) under the *behavior* / inference policy. [B, T]
    old_logprobs: torch.Tensor
    # Per-token (or broadcast) advantages. [B, T] or [B, 1]
    advantages: torch.Tensor
    # 1 for completion tokens that contribute to the loss, else 0. [B, T]
    loss_mask: torch.Tensor
    # Optional per-token log π_ref for KL. [B, T]
    ref_logprobs: torch.Tensor | None = None
    # Optional metadata
    group_size: int | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.logprobs.shape != self.old_logprobs.shape:
            raise ValueError(
                f"logprobs {tuple(self.logprobs.shape)} != "
                f"old_logprobs {tuple(self.old_logprobs.shape)}"
            )
        if self.loss_mask.shape != self.logprobs.shape:
            raise ValueError(
                f"loss_mask {tuple(self.loss_mask.shape)} != "
                f"logprobs {tuple(self.logprobs.shape)}"
            )


@dataclass
class PreferenceBatch:
    """Paired (chosen, rejected) tensors for preference methods (DPO, SimPO, ORPO)."""

    # Policy log-probs of the *chosen* completion (sum or mean over tokens). [B]
    policy_chosen_logps: torch.Tensor
    # Policy log-probs of the *rejected* completion. [B]
    policy_rejected_logps: torch.Tensor
    # Reference model log-probs (required for DPO; optional for SimPO/ORPO). [B]
    ref_chosen_logps: torch.Tensor | None = None
    ref_rejected_logps: torch.Tensor | None = None
    # Token counts for length-normalized objectives. [B]
    chosen_lengths: torch.Tensor | None = None
    rejected_lengths: torch.Tensor | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class AdvantageInputs:
    """Scalar rewards for a group of rollouts per prompt, used by advantage estimators."""

    # Rewards shaped [num_prompts, group_size] (or flat [B] with group_size set).
    rewards: torch.Tensor
    group_size: int
    eps: float = 1e-8
