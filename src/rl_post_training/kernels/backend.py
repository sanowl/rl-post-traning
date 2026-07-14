"""Backend selection for fused kernels."""

from __future__ import annotations

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def triton_available() -> bool:
    """True when Triton imports cleanly and a CUDA device is visible."""
    try:
        import torch
        import triton  # noqa: F401
    except Exception:
        return False
    return torch.cuda.is_available()


def use_triton(requested: bool | None = None) -> bool:
    """Resolve whether to run the Triton path.

    Priority:
      1. Explicit ``requested`` argument
      2. ``RLPT_USE_TRITON`` env (``0``/``1``/``true``/``false``)
      3. Auto: on when Triton + CUDA are available
    """
    if requested is not None:
        return bool(requested) and triton_available()

    env = os.environ.get("RLPT_USE_TRITON")
    if env is not None:
        return env.strip().lower() in {"1", "true", "yes", "on"} and triton_available()

    return triton_available()
