"""Micro-benchmark: eager vs Triton fused kernels.

Usage:
  python -m rl_post_training.examples.bench_kernels
  python -m rl_post_training.examples.bench_kernels --b 16 --t 8192 --iters 50
"""

from __future__ import annotations

import argparse
import time

import torch

from rl_post_training.kernels import fused_clipped_surrogate, fused_gspo, triton_available


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _time_loop(make_out, iters: int, device: str, warmup: int = 5) -> tuple[float, str]:
    times: list[float] = []
    backend = "unknown"
    for i in range(warmup + iters):
        _sync(device)
        t0 = time.perf_counter()
        out = make_out()
        out.loss.backward()
        _sync(device)
        backend = out.backend
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000.0)
    return sum(times) / len(times), backend


def main() -> None:
    p = argparse.ArgumentParser(description="Bench fused RL loss kernels")
    p.add_argument("--b", type=int, default=32)
    p.add_argument("--t", type=int, default=4096)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = args.device
    print(f"device={device}  B={args.b}  T={args.t}  triton_available={triton_available()}")

    g = torch.Generator(device="cpu").manual_seed(0)
    base_logp = torch.randn(args.b, args.t, generator=g) * 0.3 - 1.0
    old = (base_logp + torch.randn(args.b, args.t, generator=g) * 0.02).to(device)
    adv = torch.randn(args.b, args.t, generator=g).to(device)
    mask = torch.ones(args.b, args.t, device=device)
    mask[:, :16] = 0

    def fresh_logp() -> torch.Tensor:
        return base_logp.to(device).detach().requires_grad_(True)

    def bench_clipped(use_triton_kernel: bool) -> tuple[float, str]:
        def make_out():
            return fused_clipped_surrogate(
                fresh_logp(),
                old,
                adv,
                mask,
                clip_eps_low=0.2,
                clip_eps_high=0.28,
                use_triton_kernel=use_triton_kernel,
            )

        return _time_loop(make_out, args.iters, device)

    def bench_gspo(use_triton_kernel: bool) -> tuple[float, str]:
        def make_out():
            return fused_gspo(
                fresh_logp(),
                old,
                adv,
                mask,
                clip_eps=3e-4,
                use_triton_kernel=use_triton_kernel,
            )

        return _time_loop(make_out, args.iters, device)

    for name, runner in (("clipped_surrogate", bench_clipped), ("gspo", bench_gspo)):
        eager_ms, eager_backend = runner(False)
        print(f"{name:20s}  eager  ({eager_backend}): {eager_ms:8.3f} ms/iter")
        if device.startswith("cuda") and triton_available():
            trit_ms, trit_backend = runner(True)
            speedup = eager_ms / max(trit_ms, 1e-9)
            print(
                f"{name:20s}  triton ({trit_backend}): {trit_ms:8.3f} ms/iter  "
                f"({speedup:.2f}x vs eager)"
            )
        else:
            print(f"{name:20s}  triton: skipped (no CUDA/triton)")


if __name__ == "__main__":
    main()
