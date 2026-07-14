"""Fused Triton / eager kernels for RL post-training losses."""

from __future__ import annotations

from rl_post_training.kernels.clipped_surrogate import (
    ClippedSurrogateOutput,
    fused_clipped_surrogate,
)
from rl_post_training.kernels.gspo import GSPOKernelOutput, fused_gspo
from rl_post_training.kernels.backend import triton_available, use_triton

__all__ = [
    "ClippedSurrogateOutput",
    "GSPOKernelOutput",
    "fused_clipped_surrogate",
    "fused_gspo",
    "triton_available",
    "use_triton",
]
