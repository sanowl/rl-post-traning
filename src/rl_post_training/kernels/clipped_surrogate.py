"""Fused PPO / GRPO / DAPO clipped-surrogate kernel (eager + Triton)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_post_training.kernels.backend import use_triton

_TRITON_MOD = None


def _triton():
    global _TRITON_MOD
    if _TRITON_MOD is None:
        import triton
        import triton.language as tl

        _TRITON_MOD = (triton, tl)
    return _TRITON_MOD


@dataclass
class ClippedSurrogateOutput:
    loss: torch.Tensor
    ratio_mean: torch.Tensor
    clip_frac: torch.Tensor
    advantage_mean: torch.Tensor
    backend: str


def _broadcast_advantages(advantages: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if advantages.ndim == 1:
        advantages = advantages.unsqueeze(-1)
    if advantages.shape[-1] == 1 and like.shape[-1] > 1:
        advantages = advantages.expand_as(like)
    return advantages.to(dtype=like.dtype)


def eager_clipped_surrogate(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    clip_eps_low: float,
    clip_eps_high: float,
) -> ClippedSurrogateOutput:
    """Reference PyTorch implementation (matches the original multi-op path)."""
    advantages = _broadcast_advantages(advantages, logprobs)
    mask = loss_mask.to(dtype=logprobs.dtype)
    denom = mask.sum().clamp_min(1.0)

    ratio = torch.exp((logprobs - old_logprobs).clamp(-20.0, 20.0))
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high) * advantages
    per_token = -torch.min(unclipped, clipped)

    loss = (per_token * mask).sum() / denom
    ratio_mean = (ratio * mask).sum() / denom
    clip_frac = (
        (((ratio < 1.0 - clip_eps_low) | (ratio > 1.0 + clip_eps_high)).to(mask.dtype) * mask).sum()
        / denom
    )
    advantage_mean = (advantages * mask).sum() / denom

    return ClippedSurrogateOutput(
        loss=loss,
        ratio_mean=ratio_mean,
        clip_frac=clip_frac,
        advantage_mean=advantage_mean,
        backend="eager",
    )


# Lazily built Triton kernels (created once on first CUDA call).
_FWD = None
_BWD = None


def _get_kernels():
    global _FWD, _BWD
    if _FWD is not None:
        return _FWD, _BWD

    triton, tl = _triton()

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_T": 64}, num_warps=2),
            triton.Config({"BLOCK_T": 128}, num_warps=4),
            triton.Config({"BLOCK_T": 256}, num_warps=4),
            triton.Config({"BLOCK_T": 512}, num_warps=8),
        ],
        key=["T"],
    )
    @triton.jit
    def fwd_kernel(
        logp_ptr,
        old_ptr,
        adv_ptr,
        mask_ptr,
        ratio_ptr,
        active_ptr,
        row_loss_ptr,
        row_mask_ptr,
        row_ratio_ptr,
        row_clip_ptr,
        row_adv_ptr,
        T,
        stride_b,
        clip_lo,
        clip_hi,
        BLOCK_T: tl.constexpr,
    ):
        b = tl.program_id(0)
        row_off = b * stride_b

        acc_loss = 0.0
        acc_mask = 0.0
        acc_ratio = 0.0
        acc_clip = 0.0
        acc_adv = 0.0

        for t0 in range(0, T, BLOCK_T):
            offs = t0 + tl.arange(0, BLOCK_T)
            in_bounds = offs < T
            ptrs = row_off + offs

            logp = tl.load(logp_ptr + ptrs, mask=in_bounds, other=0.0).to(tl.float32)
            old = tl.load(old_ptr + ptrs, mask=in_bounds, other=0.0).to(tl.float32)
            adv = tl.load(adv_ptr + ptrs, mask=in_bounds, other=0.0).to(tl.float32)
            m = tl.load(mask_ptr + ptrs, mask=in_bounds, other=0.0).to(tl.float32)

            delta = logp - old
            delta = tl.minimum(tl.maximum(delta, -20.0), 20.0)
            ratio = tl.exp(delta)

            lo = 1.0 - clip_lo
            hi = 1.0 + clip_hi
            ratio_clamped = tl.minimum(tl.maximum(ratio, lo), hi)
            unclipped = ratio * adv
            clipped = ratio_clamped * adv
            use_unclipped = unclipped <= clipped
            surrogate = tl.where(use_unclipped, unclipped, clipped)
            per_token = -surrogate

            is_clipped = ((ratio < lo) | (ratio > hi)).to(tl.float32)
            active = use_unclipped.to(tl.float32)

            tl.store(ratio_ptr + ptrs, ratio, mask=in_bounds)
            tl.store(active_ptr + ptrs, active, mask=in_bounds)

            acc_loss += tl.sum(tl.where(in_bounds, per_token * m, 0.0))
            acc_mask += tl.sum(tl.where(in_bounds, m, 0.0))
            acc_ratio += tl.sum(tl.where(in_bounds, ratio * m, 0.0))
            acc_clip += tl.sum(tl.where(in_bounds, is_clipped * m, 0.0))
            acc_adv += tl.sum(tl.where(in_bounds, adv * m, 0.0))

        tl.store(row_loss_ptr + b, acc_loss)
        tl.store(row_mask_ptr + b, acc_mask)
        tl.store(row_ratio_ptr + b, acc_ratio)
        tl.store(row_clip_ptr + b, acc_clip)
        tl.store(row_adv_ptr + b, acc_adv)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_T": 128}, num_warps=4),
            triton.Config({"BLOCK_T": 256}, num_warps=4),
            triton.Config({"BLOCK_T": 512}, num_warps=8),
        ],
        key=["T"],
    )
    @triton.jit
    def bwd_kernel(
        ratio_ptr,
        active_ptr,
        adv_ptr,
        mask_ptr,
        grad_logp_ptr,
        T,
        stride_b,
        scale,
        BLOCK_T: tl.constexpr,
    ):
        b = tl.program_id(0)
        row_off = b * stride_b
        for t0 in range(0, T, BLOCK_T):
            offs = t0 + tl.arange(0, BLOCK_T)
            in_bounds = offs < T
            ptrs = row_off + offs

            ratio = tl.load(ratio_ptr + ptrs, mask=in_bounds, other=0.0)
            active = tl.load(active_ptr + ptrs, mask=in_bounds, other=0.0)
            adv = tl.load(adv_ptr + ptrs, mask=in_bounds, other=0.0)
            m = tl.load(mask_ptr + ptrs, mask=in_bounds, other=0.0)

            g = -active * adv * ratio * m * scale
            tl.store(grad_logp_ptr + ptrs, g, mask=in_bounds)

    _FWD, _BWD = fwd_kernel, bwd_kernel
    return _FWD, _BWD


class _FusedClippedSurrogate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        loss_mask: torch.Tensor,
        clip_eps_low: float,
        clip_eps_high: float,
    ):
        fwd_kernel, _ = _get_kernels()
        assert logprobs.is_cuda and logprobs.ndim == 2
        B, T = logprobs.shape
        device = logprobs.device

        row_loss = torch.empty(B, device=device, dtype=torch.float32)
        row_mask = torch.empty(B, device=device, dtype=torch.float32)
        row_ratio = torch.empty(B, device=device, dtype=torch.float32)
        row_clip = torch.empty(B, device=device, dtype=torch.float32)
        row_adv = torch.empty(B, device=device, dtype=torch.float32)
        ratio_out = torch.empty_like(logprobs, dtype=torch.float32)
        active_out = torch.empty_like(logprobs, dtype=torch.float32)

        fwd_kernel[B,](
            logprobs,
            old_logprobs,
            advantages,
            loss_mask,
            ratio_out,
            active_out,
            row_loss,
            row_mask,
            row_ratio,
            row_clip,
            row_adv,
            T,
            logprobs.stride(0),
            float(clip_eps_low),
            float(clip_eps_high),
        )

        mask_sum = row_mask.sum().clamp_min(1.0)
        loss = (row_loss.sum() / mask_sum).to(dtype=logprobs.dtype)
        ratio_mean = row_ratio.sum() / mask_sum
        clip_frac = row_clip.sum() / mask_sum
        advantage_mean = row_adv.sum() / mask_sum

        ctx.save_for_backward(ratio_out, active_out, advantages, loss_mask, mask_sum)
        return loss, ratio_mean.detach(), clip_frac.detach(), advantage_mean.detach()

    @staticmethod
    def backward(ctx, grad_loss, grad_ratio_mean, grad_clip_frac, grad_advantage_mean):
        del grad_ratio_mean, grad_clip_frac, grad_advantage_mean
        _, bwd_kernel = _get_kernels()
        ratio, active, advantages, loss_mask, mask_sum = ctx.saved_tensors
        B, T = ratio.shape

        if grad_loss is None:
            return None, None, None, None, None, None

        grad_logprobs = torch.zeros(B, T, device=ratio.device, dtype=torch.float32)
        scale = float(grad_loss.to(dtype=torch.float32) / mask_sum)

        bwd_kernel[B,](
            ratio,
            active,
            advantages,
            loss_mask,
            grad_logprobs,
            T,
            ratio.stride(0),
            scale,
        )
        return grad_logprobs.to(dtype=advantages.dtype), None, None, None, None, None


def _triton_clipped_surrogate(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    clip_eps_low: float,
    clip_eps_high: float,
) -> ClippedSurrogateOutput:
    advantages = _broadcast_advantages(advantages, logprobs)
    loss, ratio_mean, clip_frac, advantage_mean = _FusedClippedSurrogate.apply(
        logprobs.contiguous(),
        old_logprobs.contiguous(),
        advantages.contiguous(),
        loss_mask.to(dtype=logprobs.dtype).contiguous(),
        float(clip_eps_low),
        float(clip_eps_high),
    )
    return ClippedSurrogateOutput(
        loss=loss,
        ratio_mean=ratio_mean,
        clip_frac=clip_frac,
        advantage_mean=advantage_mean,
        backend="triton",
    )


def fused_clipped_surrogate(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    clip_eps_low: float = 0.2,
    clip_eps_high: float | None = None,
    use_triton_kernel: bool | None = None,
) -> ClippedSurrogateOutput:
    """Fused clipped surrogate used by PPO / GRPO / DAPO.

    Parameters
    ----------
    use_triton_kernel:
        ``True``/``False`` force a backend; ``None`` auto-selects (see ``RLPT_USE_TRITON``).
    """
    if clip_eps_high is None:
        clip_eps_high = clip_eps_low

    if (
        use_triton(use_triton_kernel)
        and logprobs.is_cuda
        and logprobs.is_floating_point()
        and logprobs.ndim == 2
    ):
        return _triton_clipped_surrogate(
            logprobs,
            old_logprobs,
            advantages,
            loss_mask,
            clip_eps_low=clip_eps_low,
            clip_eps_high=clip_eps_high,
        )

    return eager_clipped_surrogate(
        logprobs,
        old_logprobs,
        advantages,
        loss_mask,
        clip_eps_low=clip_eps_low,
        clip_eps_high=clip_eps_high,
    )
