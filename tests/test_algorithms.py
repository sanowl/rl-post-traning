"""Tests for on-policy and preference RL losses."""

import torch

from rl_post_training import (
    AdvantageInputs,
    OnPolicyBatch,
    PreferenceBatch,
    dapo_loss,
    dpo_loss,
    get_algorithm,
    grpo_advantages,
    grpo_loss,
    gspo_loss,
    list_algorithms,
    orpo_loss,
    ppo_loss,
    rloo_advantages,
    rloo_loss,
    simpo_loss,
)


def _on_policy(group_size: int = 4, seq_len: int = 8) -> OnPolicyBatch:
    torch.manual_seed(42)
    b = group_size * 2
    logprobs = torch.randn(b, seq_len, requires_grad=True)
    old = logprobs.detach() + 0.01 * torch.randn(b, seq_len)
    rewards = torch.arange(b, dtype=torch.float32).view(-1, group_size)
    adv = grpo_advantages(AdvantageInputs(rewards=rewards, group_size=group_size))
    mask = torch.ones(b, seq_len)
    return OnPolicyBatch(
        logprobs=logprobs,
        old_logprobs=old,
        advantages=adv,
        loss_mask=mask,
        ref_logprobs=logprobs.detach(),
        group_size=group_size,
    )


def _preference() -> PreferenceBatch:
    torch.manual_seed(7)
    chosen = torch.randn(16, requires_grad=True) - 4
    rejected = chosen.detach() - 1.5
    return PreferenceBatch(
        policy_chosen_logps=chosen,
        policy_rejected_logps=rejected,
        ref_chosen_logps=chosen.detach() - 0.2,
        ref_rejected_logps=rejected.detach() - 0.1,
        chosen_lengths=torch.full((16,), 20.0),
        rejected_lengths=torch.full((16,), 18.0),
    )


def test_list_algorithms():
    names = list_algorithms()
    assert set(names) >= {"grpo", "gspo", "dapo", "ppo", "rloo", "dpo", "simpo", "orpo"}


def test_grpo_backward():
    batch = _on_policy()
    out = grpo_loss(batch, clip_eps=0.2, kl_coef=0.01)
    assert out.loss.ndim == 0
    out.loss.backward()
    assert batch.logprobs.grad is not None
    assert out.metrics["algorithm"] == "grpo"


def test_gspo_sequence_ratio():
    batch = _on_policy()
    out = gspo_loss(batch, clip_eps=3e-4)
    out.loss.backward()
    assert out.metrics["algorithm"] == "gspo"
    assert "seq_ratio_mean" in out.metrics


def test_dapo_asymmetric_clip():
    batch = _on_policy()
    out = dapo_loss(batch, clip_eps_low=0.2, clip_eps_high=0.28)
    assert out.metrics["clip_eps_high"] == 0.28
    out.loss.backward()


def test_ppo_and_rloo():
    batch = _on_policy()
    assert ppo_loss(batch).loss.isfinite()
    rloo_batch = OnPolicyBatch(
        logprobs=batch.logprobs,
        old_logprobs=batch.old_logprobs,
        advantages=rloo_advantages(
            AdvantageInputs(rewards=torch.randn(2, 4), group_size=4)
        ),
        loss_mask=batch.loss_mask,
        ref_logprobs=batch.ref_logprobs,
        group_size=4,
    )
    out = rloo_loss(rloo_batch)
    out.loss.backward()
    assert out.metrics["algorithm"] == "rloo"


def test_dpo_prefers_chosen():
    batch = _preference()
    out = dpo_loss(batch, beta=0.1)
    assert out.metrics["accuracy"] >= 0.5
    out.loss.backward()


def test_simpo_and_orpo_no_ref():
    batch = _preference()
    sim = simpo_loss(batch, beta=2.0, gamma=1.0)
    orp = orpo_loss(batch, beta=0.1)
    assert sim.loss.isfinite() and orp.loss.isfinite()
    (sim.loss + orp.loss).backward()


def test_registry_dispatch():
    batch = _on_policy()
    pref = _preference()
    for name in ("grpo", "gspo", "dapo", "ppo"):
        out = get_algorithm(name)(batch)
        assert out.loss.isfinite()
    for name in ("dpo", "simpo", "orpo"):
        out = get_algorithm(name)(pref)
        assert out.loss.isfinite()
