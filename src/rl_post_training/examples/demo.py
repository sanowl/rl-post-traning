"""Tiny smoke-demo that runs every registered algorithm on synthetic tensors."""

from __future__ import annotations

import torch

from rl_post_training import (
    AdvantageInputs,
    OnPolicyBatch,
    PreferenceBatch,
    get_algorithm,
    grpo_advantages,
    list_algorithms,
    rloo_advantages,
)


def _fake_on_policy(batch_size: int = 8, seq_len: int = 16, group_size: int = 4) -> OnPolicyBatch:
    torch.manual_seed(0)
    logprobs = torch.randn(batch_size, seq_len) * 0.1 - 1.0
    old_logprobs = logprobs.detach() + torch.randn_like(logprobs) * 0.02
    rewards = torch.randn(batch_size // group_size, group_size)
    adv = grpo_advantages(AdvantageInputs(rewards=rewards, group_size=group_size))
    mask = torch.ones(batch_size, seq_len)
    mask[:, :2] = 0  # pretend first 2 tokens are prompt
    return OnPolicyBatch(
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        advantages=adv,
        loss_mask=mask,
        ref_logprobs=logprobs.detach() - 0.05,
        group_size=group_size,
    )


def _fake_preference(batch_size: int = 8) -> PreferenceBatch:
    torch.manual_seed(1)
    chosen = torch.randn(batch_size) - 5.0
    rejected = chosen - torch.rand(batch_size) * 2.0
    lengths_c = torch.randint(8, 32, (batch_size,))
    lengths_r = torch.randint(8, 32, (batch_size,))
    return PreferenceBatch(
        policy_chosen_logps=chosen,
        policy_rejected_logps=rejected,
        ref_chosen_logps=chosen - 0.1,
        ref_rejected_logps=rejected - 0.05,
        chosen_lengths=lengths_c.float(),
        rejected_lengths=lengths_r.float(),
    )


def main() -> None:
    print("Registered algorithms:", ", ".join(list_algorithms()))
    on_policy = _fake_on_policy()
    # RLOO wants leave-one-out advantages
    rloo_batch = OnPolicyBatch(
        logprobs=on_policy.logprobs,
        old_logprobs=on_policy.old_logprobs,
        advantages=rloo_advantages(
            AdvantageInputs(
                rewards=torch.randn(2, 4),
                group_size=4,
            )
        ),
        loss_mask=on_policy.loss_mask,
        ref_logprobs=on_policy.ref_logprobs,
        group_size=4,
    )
    preference = _fake_preference()

    for name in list_algorithms():
        fn = get_algorithm(name)
        if name in {"dpo", "simpo", "orpo"}:
            out = fn(preference)
        elif name == "rloo":
            out = fn(rloo_batch)
        elif name == "dapo":
            out = fn(on_policy, clip_eps_low=0.2, clip_eps_high=0.28)
        elif name == "gspo":
            out = fn(on_policy, clip_eps=3e-4)
        else:
            out = fn(on_policy)
        print(f"{name:6s}  loss={float(out.loss): .4f}  metrics={ {k: out.metrics[k] for k in list(out.metrics)[:3]} }")


if __name__ == "__main__":
    main()
