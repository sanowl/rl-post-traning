"""Algorithm registry for lookup by name."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rl_post_training.algorithms import (
    dapo_loss,
    dpo_loss,
    grpo_loss,
    gspo_loss,
    orpo_loss,
    ppo_loss,
    rloo_loss,
    simpo_loss,
)

ALGORITHMS: dict[str, Callable[..., Any]] = {
    # On-policy / group RL
    "grpo": grpo_loss,
    "gspo": gspo_loss,
    "dapo": dapo_loss,
    "ppo": ppo_loss,
    "rloo": rloo_loss,
    # Preference optimization
    "dpo": dpo_loss,
    "simpo": simpo_loss,
    "orpo": orpo_loss,
}

# Family tags for docs / tooling
ON_POLICY = ("grpo", "gspo", "dapo", "ppo", "rloo")
PREFERENCE = ("dpo", "simpo", "orpo")


def get_algorithm(name: str) -> Callable[..., Any]:
    key = name.lower().strip()
    if key not in ALGORITHMS:
        known = ", ".join(sorted(ALGORITHMS))
        raise KeyError(f"Unknown algorithm {name!r}. Choose from: {known}")
    return ALGORITHMS[key]


def list_algorithms() -> list[str]:
    return sorted(ALGORITHMS)
