"""Group Sequence Policy Optimization (GSPO) — sequence-level importance sampling.

Paper: "Group Sequence Policy Optimization" (Qwen / Alibaba, 2025).
Instead of token-level ratios, GSPO applies a length-normalized sequence ratio
and clips at the sequence level, which stabilizes long-CoT training.
"""

from __future__ import annotations

from rl_post_training.algorithms.base import AlgorithmOutput
from rl_post_training.kernels import fused_gspo
from rl_post_training.types import OnPolicyBatch
from rl_post_training.utils import approx_kl


def gspo_loss(
    batch: OnPolicyBatch,
    *,
    clip_eps: float = 0.0003,
    kl_coef: float = 0.0,
    use_triton_kernel: bool | None = None,
) -> AlgorithmOutput:
    """GSPO with length-normalized sequence importance ratios.

    For sequence i of length |y_i|:

        s_i(θ) = exp( (1/|y_i|) * Σ_t (log π_θ − log μ)_t )

    Then clip ``s_i`` and multiply by the sequence advantage.
    Uses a fused Triton reduction on CUDA when available.
    """
    fused = fused_gspo(
        batch.logprobs,
        batch.old_logprobs,
        batch.advantages,
        batch.loss_mask,
        clip_eps=clip_eps,
        use_triton_kernel=use_triton_kernel,
    )

    metrics: dict[str, float | int | str] = {
        "algorithm": "gspo",
        "pg_loss": float(fused.loss.detach()),
        "seq_ratio_mean": float(fused.seq_ratio_mean.detach()),
        "clip_frac": float(fused.clip_frac.detach()),
        "seq_advantage_mean": float(fused.seq_advantage_mean.detach()),
        "kernel": fused.backend,
    }

    loss = fused.loss
    if kl_coef > 0.0:
        if batch.ref_logprobs is None:
            raise ValueError("kl_coef > 0 requires batch.ref_logprobs")
        kl = approx_kl(batch.logprobs, batch.ref_logprobs, batch.loss_mask)
        loss = loss + kl_coef * kl
        metrics["kl"] = float(kl.detach())

    return AlgorithmOutput(loss=loss, metrics=metrics)
