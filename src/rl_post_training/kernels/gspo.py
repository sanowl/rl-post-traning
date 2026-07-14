"""Fused GSPO sequence-level importance-sampling kernel (eager + Triton)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_post_training.kernels.backend import use_triton

_TRITON_MOD = None
_FWD = None
_BWD = None


def _triton():
    global _TRITON_MOD
    if _TRITON_MOD is None:
        import triton
        import triton.language as tl

        _TRITON_MOD = (triton, tl)
    return _TRITON_MOD


@dataclass
class GSPOKernelOutput:
    loss: torch.Tensor
    seq_ratio_mean: torch.Tensor
    clip_frac: torch.Tensor
    seq_advantage_mean: torch.Tensor
    backend: str


def _broadcast_advantages(advantages: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if advantages.ndim == 1:
        advantages = advantages.unsqueeze(-1)
    if advantages.shape[-1] == 1 and like.shape[-1] > 1:
        advantages = advantages.expand_as(like)
    return advantages.to(dtype=like.dtype)


def eager_gspo(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    clip_eps: float,
) -> GSPOKernelOutput:
    """Reference PyTorch GSPO (sequence-level ratio + clip)."""
    advantages = _broadcast_advantages(advantages, logprobs)
    mask = loss_mask.to(dtype=logprobs.dtype)
    token_count = mask.sum(dim=-1).clamp_min(1.0)

    delta = logprobs - old_logprobs
    seq_log_ratio = (delta * mask).sum(dim=-1) / token_count
    seq_ratio = torch.exp(seq_log_ratio.clamp(-20.0, 20.0))
    seq_adv = (advantages * mask).sum(dim=-1) / token_count

    unclipped = seq_ratio * seq_adv
    clipped = torch.clamp(seq_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * seq_adv
    loss = -torch.min(unclipped, clipped).mean()

    return GSPOKernelOutput(
        loss=loss,
        seq_ratio_mean=seq_ratio.mean().detach(),
        clip_frac=((seq_ratio < 1.0 - clip_eps) | (seq_ratio > 1.0 + clip_eps))
        .float()
        .mean()
        .detach(),
        seq_advantage_mean=seq_adv.mean().detach(),
        backend="eager",
    )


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
        seq_log_ratio_ptr,
        seq_adv_ptr,
        seq_mask_ptr,
        T,
        stride_b,
        BLOCK_T: tl.constexpr,
    ):
        b = tl.program_id(0)
        row_off = b * stride_b
        acc_delta = 0.0
        acc_adv = 0.0
        acc_mask = 0.0

        for t0 in range(0, T, BLOCK_T):
            offs = t0 + tl.arange(0, BLOCK_T)
            in_bounds = offs < T
            ptrs = row_off + offs

            logp = tl.load(logp_ptr + ptrs, mask=in_bounds, other=0.0).to(tl.float32)
            old = tl.load(old_ptr + ptrs, mask=in_bounds, other=0.0).to(tl.float32)
            adv = tl.load(adv_ptr + ptrs, mask=in_bounds, other=0.0).to(tl.float32)
            m = tl.load(mask_ptr + ptrs, mask=in_bounds, other=0.0).to(tl.float32)

            delta = logp - old
            acc_delta += tl.sum(tl.where(in_bounds, delta * m, 0.0))
            acc_adv += tl.sum(tl.where(in_bounds, adv * m, 0.0))
            acc_mask += tl.sum(tl.where(in_bounds, m, 0.0))

        tl.store(seq_log_ratio_ptr + b, acc_delta)
        tl.store(seq_adv_ptr + b, acc_adv)
        tl.store(seq_mask_ptr + b, acc_mask)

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
        mask_ptr,
        seq_mask_ptr,
        d_seq_log_ratio_ptr,
        grad_logp_ptr,
        T,
        stride_b,
        BLOCK_T: tl.constexpr,
    ):
        b = tl.program_id(0)
        row_off = b * stride_b
        count = tl.load(seq_mask_ptr + b)
        count = tl.maximum(count, 1.0)
        d_seq = tl.load(d_seq_log_ratio_ptr + b)
        scale = d_seq / count

        for t0 in range(0, T, BLOCK_T):
            offs = t0 + tl.arange(0, BLOCK_T)
            in_bounds = offs < T
            ptrs = row_off + offs
            m = tl.load(mask_ptr + ptrs, mask=in_bounds, other=0.0)
            g = scale * m
            tl.store(grad_logp_ptr + ptrs, g, mask=in_bounds)

    _FWD, _BWD = fwd_kernel, bwd_kernel
    return _FWD, _BWD


class _FusedGSPO(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        loss_mask: torch.Tensor,
        clip_eps: float,
    ):
        fwd_kernel, _ = _get_kernels()
        B, T = logprobs.shape
        device = logprobs.device

        sum_delta = torch.empty(B, device=device, dtype=torch.float32)
        sum_adv = torch.empty(B, device=device, dtype=torch.float32)
        sum_mask = torch.empty(B, device=device, dtype=torch.float32)

        fwd_kernel[B,](
            logprobs,
            old_logprobs,
            advantages,
            loss_mask,
            sum_delta,
            sum_adv,
            sum_mask,
            T,
            logprobs.stride(0),
        )

        token_count = sum_mask.clamp_min(1.0)
        seq_log_ratio = sum_delta / token_count
        seq_adv = sum_adv / token_count
        seq_ratio = torch.exp(seq_log_ratio.clamp(-20.0, 20.0))

        lo = 1.0 - clip_eps
        hi = 1.0 + clip_eps
        ratio_clamped = seq_ratio.clamp(lo, hi)
        unclipped = seq_ratio * seq_adv
        clipped = ratio_clamped * seq_adv
        use_unclipped = unclipped <= clipped
        surrogate = torch.where(use_unclipped, unclipped, clipped)
        loss = -surrogate.mean()

        # Active gate for backward: d(-s)/d(seq_ratio) when unclipped = -seq_adv
        active = use_unclipped.to(dtype=torch.float32)

        ctx.save_for_backward(seq_ratio, seq_adv, active, sum_mask, loss_mask)
        ctx.clip_eps = clip_eps
        ctx.B = B

        seq_ratio_mean = seq_ratio.mean().detach()
        clip_frac = ((seq_ratio < lo) | (seq_ratio > hi)).float().mean().detach()
        seq_advantage_mean = seq_adv.mean().detach()
        return (
            loss.to(dtype=logprobs.dtype),
            seq_ratio_mean,
            clip_frac,
            seq_advantage_mean,
        )

    @staticmethod
    def backward(ctx, grad_loss, grad_ratio_mean, grad_clip_frac, grad_adv_mean):
        del grad_ratio_mean, grad_clip_frac, grad_adv_mean
        _, bwd_kernel = _get_kernels()
        seq_ratio, seq_adv, active, sum_mask, loss_mask = ctx.saved_tensors
        B, T = loss_mask.shape

        if grad_loss is None:
            return None, None, None, None, None

        # loss = -mean(surrogate); surrogate = seq_ratio * seq_adv when active
        # d(loss)/d(seq_ratio_i) = -active_i * seq_adv_i / B * grad_loss
        d_seq_ratio = -active * seq_adv * (grad_loss.to(dtype=torch.float32) / float(B))
        # seq_ratio = exp(clamp(seq_log_ratio)); ignore clamp kink (measure-zero)
        d_seq_log_ratio = d_seq_ratio * seq_ratio

        grad_logprobs = torch.zeros(B, T, device=loss_mask.device, dtype=torch.float32)
        bwd_kernel[B,](
            loss_mask,
            sum_mask,
            d_seq_log_ratio.contiguous(),
            grad_logprobs,
            T,
            loss_mask.stride(0),
        )
        return grad_logprobs.to(dtype=seq_adv.dtype), None, None, None, None


def _triton_gspo(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    clip_eps: float,
) -> GSPOKernelOutput:
    advantages = _broadcast_advantages(advantages, logprobs)
    loss, seq_ratio_mean, clip_frac, seq_advantage_mean = _FusedGSPO.apply(
        logprobs.contiguous(),
        old_logprobs.contiguous(),
        advantages.contiguous(),
        loss_mask.to(dtype=logprobs.dtype).contiguous(),
        float(clip_eps),
    )
    return GSPOKernelOutput(
        loss=loss,
        seq_ratio_mean=seq_ratio_mean,
        clip_frac=clip_frac,
        seq_advantage_mean=seq_advantage_mean,
        backend="triton",
    )


def fused_gspo(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    clip_eps: float = 0.0003,
    use_triton_kernel: bool | None = None,
) -> GSPOKernelOutput:
    """Fused GSPO sequence-level clipped surrogate."""
    if (
        use_triton(use_triton_kernel)
        and logprobs.is_cuda
        and logprobs.is_floating_point()
        and logprobs.ndim == 2
    ):
        return _triton_gspo(
            logprobs,
            old_logprobs,
            advantages,
            loss_mask,
            clip_eps=clip_eps,
        )

    return eager_gspo(
        logprobs,
        old_logprobs,
        advantages,
        loss_mask,
        clip_eps=clip_eps,
    )
