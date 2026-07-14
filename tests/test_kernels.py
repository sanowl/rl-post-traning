"""Correctness tests for fused clipped-surrogate and GSPO kernels."""

from __future__ import annotations

import pytest
import torch

from rl_post_training.kernels.backend import triton_available
from rl_post_training.kernels.clipped_surrogate import (
    eager_clipped_surrogate,
    fused_clipped_surrogate,
)
from rl_post_training.kernels.gspo import eager_gspo, fused_gspo


def _make_inputs(B: int = 4, T: int = 128, seed: int = 0, device: str = "cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    logprobs = torch.randn(B, T, generator=g) * 0.5 - 1.0
    old = logprobs + torch.randn(B, T, generator=g) * 0.05
    advantages = torch.randn(B, T, generator=g)
    # Mix of positive / negative advantages and some masked prompt tokens.
    mask = torch.ones(B, T)
    mask[:, :8] = 0
    if device != "cpu":
        logprobs = logprobs.to(device)
        old = old.to(device)
        advantages = advantages.to(device)
        mask = mask.to(device)
    logprobs = logprobs.detach().requires_grad_(True)
    return logprobs, old.detach(), advantages.detach(), mask


def test_eager_clipped_surrogate_matches_handwritten():
    logprobs, old, adv, mask = _make_inputs()
    out = eager_clipped_surrogate(
        logprobs, old, adv, mask, clip_eps_low=0.2, clip_eps_high=0.28
    )
    # Handwritten reference
    ratio = torch.exp((logprobs - old).clamp(-20, 20))
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 0.8, 1.28) * adv
    per_token = -torch.min(unclipped, clipped)
    denom = mask.sum().clamp_min(1)
    expected = (per_token * mask).sum() / denom
    assert torch.allclose(out.loss, expected, rtol=1e-5, atol=1e-6)
    out.loss.backward()
    assert logprobs.grad is not None and logprobs.grad.abs().sum() > 0


def test_fused_dispatch_cpu_is_eager():
    logprobs, old, adv, mask = _make_inputs()
    out = fused_clipped_surrogate(
        logprobs, old, adv, mask, clip_eps_low=0.2, clip_eps_high=0.2, use_triton_kernel=True
    )
    # No CUDA → must fall back
    assert out.backend == "eager"


def test_eager_gspo_backward():
    logprobs, old, adv, mask = _make_inputs(B=6, T=64)
    out = eager_gspo(logprobs, old, adv, mask, clip_eps=3e-4)
    out.loss.backward()
    assert logprobs.grad is not None


@pytest.mark.skipif(not triton_available(), reason="Triton+CUDA not available")
def test_triton_clipped_surrogate_matches_eager():
    device = "cuda"
    logprobs, old, adv, mask = _make_inputs(B=8, T=256, device=device)
    logprobs_e = logprobs.detach().clone().requires_grad_(True)
    logprobs_t = logprobs.detach().clone().requires_grad_(True)

    eager = eager_clipped_surrogate(
        logprobs_e, old, adv, mask, clip_eps_low=0.2, clip_eps_high=0.28
    )
    trit = fused_clipped_surrogate(
        logprobs_t,
        old,
        adv,
        mask,
        clip_eps_low=0.2,
        clip_eps_high=0.28,
        use_triton_kernel=True,
    )
    assert trit.backend == "triton"
    assert torch.allclose(eager.loss, trit.loss, rtol=1e-4, atol=1e-5)
    assert torch.allclose(eager.ratio_mean, trit.ratio_mean, rtol=1e-4, atol=1e-5)
    assert torch.allclose(eager.clip_frac, trit.clip_frac, rtol=1e-4, atol=1e-5)

    eager.loss.backward()
    trit.loss.backward()
    assert torch.allclose(logprobs_e.grad, logprobs_t.grad, rtol=1e-3, atol=1e-4)


@pytest.mark.skipif(not triton_available(), reason="Triton+CUDA not available")
def test_triton_gspo_matches_eager():
    device = "cuda"
    logprobs, old, adv, mask = _make_inputs(B=8, T=512, device=device)
    logprobs_e = logprobs.detach().clone().requires_grad_(True)
    logprobs_t = logprobs.detach().clone().requires_grad_(True)

    eager = eager_gspo(logprobs_e, old, adv, mask, clip_eps=3e-4)
    trit = fused_gspo(
        logprobs_t, old, adv, mask, clip_eps=3e-4, use_triton_kernel=True
    )
    assert trit.backend == "triton"
    assert torch.allclose(eager.loss, trit.loss, rtol=1e-4, atol=1e-5)

    eager.loss.backward()
    trit.loss.backward()
    assert torch.allclose(logprobs_e.grad, logprobs_t.grad, rtol=1e-3, atol=1e-4)
