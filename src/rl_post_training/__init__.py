"""RL post-training algorithms for language models.

Implements modern preference and on-policy RL objectives used to
post-train LLMs: GRPO, GSPO, DAPO, PPO, RLOO, DPO, SimPO, and ORPO.
"""

from rl_post_training.advantages import (
    grpo_advantages,
    rloo_advantages,
    whiten_advantages,
)
from rl_post_training.algorithms import (
    AlgorithmOutput,
    dapo_loss,
    dpo_loss,
    grpo_loss,
    gspo_loss,
    orpo_loss,
    ppo_loss,
    rloo_loss,
    simpo_loss,
)
from rl_post_training.registry import ALGORITHMS, get_algorithm, list_algorithms
from rl_post_training.types import (
    AdvantageInputs,
    OnPolicyBatch,
    PreferenceBatch,
)

__all__ = [
    "ALGORITHMS",
    "AdvantageInputs",
    "AlgorithmOutput",
    "OnPolicyBatch",
    "PreferenceBatch",
    "dapo_loss",
    "dpo_loss",
    "get_algorithm",
    "grpo_advantages",
    "grpo_loss",
    "gspo_loss",
    "list_algorithms",
    "orpo_loss",
    "ppo_loss",
    "rloo_advantages",
    "rloo_loss",
    "simpo_loss",
    "whiten_advantages",
]

__version__ = "0.1.0"
