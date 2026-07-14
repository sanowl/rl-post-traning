# RL Post-Training

A small, focused library of **modern RL post-training objectives** for language models. Drop these losses into your own trainer (HF Trainer, custom loop, verl, OpenRLHF, …).

## Algorithms

| Name | Family | Needs ref model? | Notes |
|------|--------|------------------|-------|
| **GRPO** | On-policy / group | Optional KL | Group-relative z-score advantages + PPO clip (DeepSeek-R1 style) |
| **GSPO** | On-policy / group | Optional KL | Sequence-level length-normalized IS + clip (Qwen) |
| **DAPO** | On-policy / group | Optional | Asymmetric clip-higher (ε_high > ε_low) |
| **PPO** | On-policy | Optional KL | Classic token-level clipped surrogate |
| **RLOO** | On-policy / group | Optional KL | REINFORCE with leave-one-out baseline |
| **DPO** | Preference | Yes | Direct preference optimization |
| **SimPO** | Preference | No | Length-normalized margin objective |
| **ORPO** | Preference | No | SFT + odds-ratio preference term |

## Install

```bash
pip install -e ".[dev]"
```

## Quick start

```python
import torch
from rl_post_training import (
    AdvantageInputs,
    OnPolicyBatch,
    grpo_advantages,
    grpo_loss,
    get_algorithm,
)

# 4 rollouts per prompt, 2 prompts
rewards = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.2, 0.8, 0.1, 0.9]])
advantages = grpo_advantages(AdvantageInputs(rewards=rewards, group_size=4))

B, T = 8, 128
batch = OnPolicyBatch(
    logprobs=policy_logprobs,       # [B, T] from current model
    old_logprobs=behavior_logprobs, # [B, T] from sampler
    advantages=advantages,          # [B] — broadcast over tokens
    loss_mask=completion_mask,      # [B, T]
    ref_logprobs=ref_logprobs,      # optional, for KL
    group_size=4,
)

out = grpo_loss(batch, clip_eps=0.2, kl_coef=0.0)
out.loss.backward()
print(out.metrics)

# Or dispatch by name
loss_fn = get_algorithm("gspo")
out = loss_fn(batch, clip_eps=3e-4)
```

Preference methods take a `PreferenceBatch`:

```python
from rl_post_training import PreferenceBatch, dpo_loss, simpo_loss

batch = PreferenceBatch(
    policy_chosen_logps=chosen_sum_logp,      # [B]
    policy_rejected_logps=rejected_sum_logp,  # [B]
    ref_chosen_logps=ref_chosen_sum_logp,     # required for DPO
    ref_rejected_logps=ref_rejected_sum_logp,
    chosen_lengths=chosen_lens,               # for SimPO
    rejected_lengths=rejected_lens,
)

out = dpo_loss(batch, beta=0.1)
# or: simpo_loss(batch, beta=2.0, gamma=1.0)
```

## Demo

```bash
python -m rl_post_training.examples.demo
# or after install:
rlpt-demo
```

## Kernels

GRPO / PPO / DAPO and GSPO use **fused kernels** for the clipped-surrogate hot path:

| Kernel | What it fuses |
|--------|----------------|
| `fused_clipped_surrogate` | `exp(Δlogπ)` → asymmetric clip → `min` → masked mean (+ backward) |
| `fused_gspo` | masked sequence reduce of `Δlogπ` / advantages → seq ratio → clip → loss |

- **CUDA + Triton**: used automatically when available
- **CPU / no Triton**: eager PyTorch fallback (bit-close reference)
- Force with `use_triton_kernel=True/False` or env `RLPT_USE_TRITON=0|1`

```bash
pip install -e ".[dev,kernels]"   # kernels extra is a no-op on macOS
python -m rl_post_training.examples.bench_kernels --b 32 --t 4096
```

## Layout

```
src/rl_post_training/
  advantages/          # GRPO / RLOO / whitening
  algorithms/          # loss functions
  kernels/             # fused Triton + eager fallbacks
  registry.py          # get_algorithm("grpo")
  types.py             # OnPolicyBatch, PreferenceBatch
tests/
```

## Design notes

- **Loss-only**: no generation loop, no distributed trainer — plug into whatever stack you already use.
- **Explicit tensors**: you pass log-probs, masks, and advantages; the library does not hide a forward pass.
- **Group methods** assume rewards are shaped `[num_prompts, group_size]` (or flat with `group_size` set).

## Tests

```bash
pytest -q
```

## References

- Shao et al., *DeepSeekMath* (GRPO)
- Zheng et al., *Group Sequence Policy Optimization* (GSPO)
- Yu et al., *DAPO*
- Schulman et al., *PPO*
- Ahmadian et al. / Kool et al., RLOO / leave-one-out baselines
- Rafailov et al., *DPO*
- Meng et al., *SimPO*
- Hong et al., *ORPO*
