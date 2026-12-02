#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 12:22:04 2026

@author: danish
"""

from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from diffgames.games import BilinearGame, QuadraticGame, DiracGAN, Forsaken
from diffgames.optim import (
    SimGDA,
    Extragradient,
    OGDA,
    ConsensusOptimization,
    SGA,
    HamiltonianGD,
)

ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(exist_ok=True)


def run_trajectory(game, opt_name: str, x0: float, y0: float, lr: float, steps: int):
    x = torch.tensor([x0], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([y0], dtype=torch.float32, requires_grad=True)

    if opt_name == "SimGDA":
        opt = SimGDA([x], [y], lr=lr)
        mode = "first"
    elif opt_name == "Extragradient":
        opt = Extragradient([x], [y], lr=lr)
        mode = "eg"
    elif opt_name == "OGDA":
        opt = OGDA([x], [y], lr=lr)
        mode = "first"
    elif opt_name == "Consensus":
        opt = ConsensusOptimization([x], [y], lr=lr, gamma=0.5)
        mode = "second"
    elif opt_name == "SGA":
        opt = SGA([x], [y], lr=lr, lam=0.5)
        mode = "second"
    elif opt_name == "HamiltonianGD":
        opt = HamiltonianGD([x], [y], lr=lr)
        mode = "second"
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    traj = [(x.item(), y.item())]

    for _ in range(steps):
        if mode == "first":
            opt.zero_grad()
            game(x, y).backward()
            opt.step()
        elif mode == "eg":
            opt.zero_grad()
            game(x, y).backward()
            opt.extrapolation()
            opt.zero_grad()
            game(x, y).backward()
            opt.step()
        else:
            opt.step(game(x, y))

        xv, yv = x.item(), y.item()
        if not (np.isfinite(xv) and np.isfinite(yv)) or max(abs(xv), abs(yv)) > 10.0:
            break
        traj.append((xv, yv))

    return np.array(traj)


def main():
    benchmarks = [
        {
            "name": "BilinearGame",
            "game": BilinearGame(),
            "start": (1.0, 1.0),
            "eq": (0.0, 0.0),
            "lr": 0.1,
            "steps": 250,
            "lim": (-1.8, 1.8),
        },
        {
            "name": "QuadraticGame (mu=0.5)",
            "game": QuadraticGame(mu=0.5),
            "start": (1.0, 1.0),
            "eq": (0.0, 0.0),
            "lr": 0.1,
            "steps": 250,
            "lim": (-1.5, 1.5),
        },
        {
            "name": "DiracGAN",
            "game": DiracGAN(),
            "start": (1.0, 1.0),
            "eq": (0.0, 0.0),
            "lr": 0.2,
            "steps": 300,
            "lim": (-1.8, 1.8),
        },
        {
            "name": "Forsaken",
            "game": Forsaken(),
            "start": (0.5, 0.5),
            "eq": (0.07803, 0.41193),
            "lr": 0.05,
            "steps": 500,
            "lim": (-1.2, 1.2),
        },
    ]

    optimizers = [
        "SimGDA",
        "Extragradient",
        "OGDA",
        "Consensus",
        "SGA",
        "HamiltonianGD",
    ]

    fig_phase, axes_phase = plt.subplots(2, 2, figsize=(11, 10))
    fig_conv, axes_conv = plt.subplots(2, 2, figsize=(11, 8))

    results = {}

    for idx, cfg in enumerate(benchmarks):
        ax_p = axes_phase[idx // 2, idx % 2]
        ax_c = axes_conv[idx // 2, idx % 2]
        eq = np.array(cfg["eq"])
        results[cfg["name"]] = {}

        for opt_name in optimizers:
            traj = run_trajectory(
                cfg["game"],
                opt_name,
                cfg["start"][0],
                cfg["start"][1],
                cfg["lr"],
                cfg["steps"],
            )
            dists = np.linalg.norm(traj - eq, axis=1)
            final_dist = dists[-1] if len(traj) == cfg["steps"] + 1 else float("inf")
            results[cfg["name"]][opt_name] = final_dist

            ax_p.plot(traj[:, 0], traj[:, 1], label=opt_name, linewidth=1.6, alpha=0.9)
            ax_c.semilogy(
                np.maximum(dists, 1e-12), label=opt_name, linewidth=1.6, alpha=0.9
            )

        ax_p.scatter(*cfg["start"], color="black", s=35, zorder=5, label="Start")
        ax_p.scatter(*eq, color="red", marker="*", s=110, zorder=6, label="Nash Eq.")
        ax_p.set_title(cfg["name"])
        ax_p.set_xlabel("x")
        ax_p.set_ylabel("y")
        ax_p.set_xlim(cfg["lim"])
        ax_p.set_ylim(cfg["lim"])
        ax_p.grid(True, alpha=0.3)

        ax_c.set_title(cfg["name"])
        ax_c.set_xlabel("Iteration")
        ax_c.set_ylabel(r"$\|(x_k, y_k) - (x^*, y^*)\|_2$")
        ax_c.grid(True, alpha=0.3)

    handles, labels = axes_phase[0, 0].get_legend_handles_labels()
    fig_phase.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig_phase.suptitle("Phase Portraits of Differentiable Game Optimizers", fontsize=14)
    fig_phase.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig_phase.savefig(ASSETS_DIR / "phase_portraits.png", dpi=200)

    handles_c, labels_c = axes_conv[0, 0].get_legend_handles_labels()
    fig_conv.legend(handles_c, labels_c, loc="lower center", ncol=3, frameon=False)
    fig_conv.suptitle("Distance to Nash Equilibrium (Log Scale)", fontsize=14)
    fig_conv.tight_layout(rect=[0, 0.07, 1, 0.96])
    fig_conv.savefig(ASSETS_DIR / "convergence.png", dpi=200)

    # Печатаем Markdown-таблицу результатов
    header = "| Optimizer | " + " | ".join(cfg["name"] for cfg in benchmarks) + " |"
    sep = "|---" * (len(benchmarks) + 1) + "|"
    print(header)
    print(sep)
    for opt_name in optimizers:
        row = []
        for cfg in benchmarks:
            val = results[cfg["name"]][opt_name]
            row.append("diverged" if not np.isfinite(val) else f"{val:.2e}")
        print(f"| {opt_name} | " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()