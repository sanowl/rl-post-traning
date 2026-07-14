"""Tests for advantage estimators."""

import torch

from rl_post_training.advantages import grpo_advantages, rloo_advantages, whiten_advantages
from rl_post_training.types import AdvantageInputs


def test_grpo_advantages_zero_mean_unit_std():
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0], [10.0, 10.0, 10.0, 14.0]])
    adv = grpo_advantages(AdvantageInputs(rewards=rewards, group_size=4))
    assert adv.shape == (8,)
    g0 = adv[:4]
    assert torch.allclose(g0.mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(g0.std(unbiased=False), torch.tensor(1.0), atol=1e-5)


def test_rloo_leave_one_out():
    rewards = torch.tensor([[1.0, 3.0, 5.0]])
    adv = rloo_advantages(AdvantageInputs(rewards=rewards, group_size=3))
    # A_i = 1.5 * (r_i - mean); mean=3 → [-3, 0, 3]
    expected = torch.tensor([-3.0, 0.0, 3.0])
    assert torch.allclose(adv, expected, atol=1e-5)


def test_whiten():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    w = whiten_advantages(x)
    assert torch.allclose(w.mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(w.std(unbiased=False), torch.tensor(1.0), atol=1e-5)
