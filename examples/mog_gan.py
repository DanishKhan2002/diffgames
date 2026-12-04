#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 12:45:07 2026

@author: danish
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffgames import (
    ConsensusOptimization,
    Extragradient,
    OGDA,
    SGA,
    SimGDA,
)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def get_mode_centers(
    n_modes: int = 8,
    radius: float = 2.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * math.pi, n_modes + 1, device=device)[:-1]
    return torch.stack([radius * torch.cos(angles), radius * torch.sin(angles)], dim=1)


def sample_mog(
    batch_size: int,
    centers: torch.Tensor,
    std: float = 0.05,
) -> torch.Tensor:
    idx = torch.randint(0, centers.size(0), (batch_size,), device=centers.device)
    noise = torch.randn(batch_size, 2, device=centers.device) * std
    return centers[idx] + noise


class Generator(nn.Module):
    def __init__(self, latent_dim: int = 16, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def gan_objective(
    gen: nn.Module,
    disc: nn.Module,
    real: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Minimax GAN objective: min_G max_D E[log(sig(D(real)))] + E[log(1 - sig(D(G(z))))]."""
    fake = gen(z)
    real_term = -F.softplus(-disc(real)).mean()
    fake_term = -F.softplus(disc(fake)).mean()
    return real_term + fake_term


@torch.no_grad()
def evaluate_samples(
    samples: torch.Tensor,
    centers: torch.Tensor,
    std: float = 0.05,
) -> dict[str, float]:
    if not torch.isfinite(samples).all() or samples.abs().max().item() > 1e3:
        return {
            "modes": 0.0,
            "hq_ratio": 0.0,
            "sym_dist": float("inf"),
        }

    dists = torch.cdist(samples, centers)  # shape: (N, n_modes)
    min_dist_per_sample, nearest_mode = dists.min(dim=1)

    threshold = 4.0 * std
    is_hq = min_dist_per_sample <= threshold
    hq_ratio = is_hq.float().mean().item()

    min_count = max(1, int(0.02 * samples.size(0)))
    covered_modes = 0
    for m in range(centers.size(0)):
        count_m = ((nearest_mode == m) & is_hq).sum().item()
        if count_m >= min_count:
            covered_modes += 1

    precision_dist = min_dist_per_sample.mean().item()
    recall_dist = dists.min(dim=0).values.mean().item()
    sym_dist = 0.5 * (precision_dist + recall_dist)

    return {
        "modes": float(covered_modes),
        "hq_ratio": hq_ratio,
        "sym_dist": sym_dist,
    }


def train_mog_gan(
    opt_cls,
    opt_kwargs: dict,
    steps: int,
    batch_size: int,
    latent_dim: int,
    hidden_dim: int,
    eval_every: int,
    seed: int,
    device: torch.device,
) -> dict:
    # Fix seed before model creation and data sampling so every optimizer
    # starts from identical weights and sees identical mini-batches.
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    centers = get_mode_centers(device=device)
    gen = Generator(latent_dim=latent_dim, hidden_dim=hidden_dim).to(device)
    disc = Discriminator(hidden_dim=hidden_dim).to(device)
    opt = opt_cls(gen.parameters(), disc.parameters(), **opt_kwargs)

    eval_z = torch.randn(2000, latent_dim, device=device)

    history_steps: list[int] = []
    history_sym_dist: list[float] = []
    diverged = False

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        # Sample batch and latent noise OUTSIDE closure so Extragradient
        # evaluates both points on the exact same mini-batch.
        real = sample_mog(batch_size, centers)
        z = torch.randn(batch_size, latent_dim, device=device)

        loss = opt.step(lambda: gan_objective(gen, disc, real, z))

        if not torch.isfinite(loss):
            diverged = True
            break

        if step == 1 or step % eval_every == 0 or step == steps:
            with torch.no_grad():
                fake_eval = gen(eval_z)
            metrics = evaluate_samples(fake_eval, centers)
            history_steps.append(step)
            history_sym_dist.append(metrics["sym_dist"])

    elapsed = time.perf_counter() - t0

    with torch.no_grad():
        final_samples = gen(eval_z)
    final_metrics = evaluate_samples(final_samples, centers)
    if diverged:
        final_metrics = {"modes": 0.0, "hq_ratio": 0.0, "sym_dist": float("inf")}

    return {
        "samples": final_samples.cpu().numpy(),
        "metrics": final_metrics,
        "history_steps": history_steps,
        "history_sym_dist": history_sym_dist,
        "diverged": diverged,
        "elapsed": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2D Mixture-of-Gaussians GAN benchmark for diffgames optimizers."
    )
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Running 2D MoG GAN benchmark on {device} ({args.steps} steps)...")

    configs = {
    "SimGDA": (SimGDA, {"lr": 0.05}),
    "Extragradient": (Extragradient, {"lr": 0.05}),
    "OGDA": (OGDA, {"lr": 0.05}),
    "Consensus": (ConsensusOptimization, {"lr": 0.05, "gamma": 0.1}),
    "SGA": (SGA, {"lr": 0.05, "lam": 0.2}),
    }
    centers_np = get_mode_centers(device="cpu").numpy()
    results = {}

    for name, (opt_cls, opt_kwargs) in configs.items():
        res = train_mog_gan(
            opt_cls=opt_cls,
            opt_kwargs=opt_kwargs,
            steps=args.steps,
            batch_size=args.batch_size,
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            eval_every=args.eval_every,
            seed=args.seed,
            device=device,
        )
        results[name] = res
        m = res["metrics"]
        print(
            f"  {name:<15} | modes: {int(m['modes'])}/8 | "
            f"HQ: {m['hq_ratio'] * 100:5.1f}% | "
            f"sym_dist: {m['sym_dist']:.3f} | "
            f"time: {res['elapsed']:.1f}s"
        )

    # Plot 2x3 figure: 5 scatter plots + 1 convergence curve panel
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes_flat = axes.ravel()

    for idx, (name, res) in enumerate(results.items()):
        ax = axes_flat[idx]
        ax.scatter(
            centers_np[:, 0],
            centers_np[:, 1],
            color="crimson",
            marker="x",
            s=80,
            linewidths=2.0,
            zorder=5,
            label="Target modes",
        )

        if res["diverged"] or not np.isfinite(res["samples"]).all():
            ax.text(
                0.0,
                0.0,
                "Diverged",
                ha="center",
                va="center",
                fontsize=14,
                color="crimson",
                fontweight="bold",
            )
        else:
            pts = res["samples"]
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=8,
                alpha=0.35,
                color="royalblue",
                edgecolors="none",
            )

        m = res["metrics"]
        ax.set_title(f"{name} ({int(m['modes'])}/8 modes, HQ {m['hq_ratio'] * 100:.0f}%)")
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

    # 6th panel: symmetric distance over iterations
    ax_conv = axes_flat[5]
    for name, res in results.items():
        if res["history_steps"]:
            ax_conv.plot(
                res["history_steps"],
                res["history_sym_dist"],
                label=name,
                linewidth=1.8,
            )
    ax_conv.set_title("Symmetric Mode Distance (Lower is Better)")
    ax_conv.set_xlabel("Step")
    ax_conv.set_ylabel("Distance")
    ax_conv.grid(True, alpha=0.3)
    ax_conv.legend(frameon=False, fontsize=9)
    ax_conv.set_yscale("log")
    ax_conv.set_ylim(0.03, 3.0)

    fig.suptitle(
        f"2D Mixture-of-Gaussians GAN ({args.steps} steps, nn.Module)",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = ASSETS_DIR / "mog_gan.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"\nSaved figure to {out_path}\n")

    # Print Markdown summary table
    print("| Optimizer | Modes Covered | High-Quality Samples | Symmetric Distance | Time (s) |")
    print("|---|---|---|---|---|")
    for name, res in results.items():
        m = res["metrics"]
        dist_str = "diverged" if not np.isfinite(m["sym_dist"]) else f"{m['sym_dist']:.3f}"
        print(
            f"| {name} | {int(m['modes'])} / 8 | "
            f"{m['hq_ratio'] * 100:.1f}% | {dist_str} | {res['elapsed']:.1f} |"
        )


if __name__ == "__main__":
    main()