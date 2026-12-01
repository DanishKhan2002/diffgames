import matplotlib.pyplot as plt
import torch
from diffgames import ConsensusOptimization, Extragradient, OGDA, SimGDA
from diffgames.games import BilinearGame


def run_trajectory(game, optimizer_cls, steps=60, lr=0.2, **kwargs):
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = optimizer_cls([x], [y], lr=lr, **kwargs)

    xs = [x.item()]
    ys = [y.item()]

    for _ in range(steps):
        if isinstance(opt, ConsensusOptimization):
            loss = game(x, y)
            opt.step(loss)
        else:
            opt.zero_grad()
            game(x, y).backward()

            if hasattr(opt, "extrapolation"):
                opt.extrapolation()
                opt.zero_grad()
                game(x, y).backward()

            opt.step()

        xs.append(x.item())
        ys.append(y.item())

    return xs, ys


game = BilinearGame()
gda_x, gda_y = run_trajectory(game, SimGDA, steps=40, lr=0.2)
eg_x, eg_y = run_trajectory(game, Extragradient, steps=100, lr=0.2)
ogda_x, ogda_y = run_trajectory(game, OGDA, steps=100, lr=0.2)
co_x, co_y = run_trajectory(game, ConsensusOptimization, steps=100, lr=0.2, gamma=0.5)

plt.figure(figsize=(7, 7))
plt.plot(gda_x, gda_y, label="SimGDA", color="crimson", alpha=0.8)
plt.plot(eg_x, eg_y, label="Extragradient", color="royalblue", linewidth=2)
plt.plot(ogda_x, ogda_y, label="OGDA", color="darkorange", linestyle="--", linewidth=2)
plt.plot(co_x, co_y, label="Consensus Optimization", color="seagreen", linewidth=2)

plt.scatter([1.0], [1.0], color="black", s=60, zorder=5, label="Start (1, 1)")
plt.scatter([0.0], [0.0], color="green", marker="*", s=180, zorder=5, label="Nash Equilibrium (0, 0)")

plt.axhline(0, color="gray", linestyle="--", linewidth=0.5)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.5)
plt.xlim(-3.5, 3.5)
plt.ylim(-3.5, 3.5)
plt.xlabel("x (player 1)")
plt.ylabel("y (player 2)")
plt.title("Phase Portrait: f(x, y) = x · y")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig("phase_portrait.png", dpi=150, bbox_inches="tight")
print("Saved phase_portrait.png")