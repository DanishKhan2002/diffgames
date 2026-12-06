# User Guide

## The `step(closure)` Contract

All optimizers in `diffgames` inherit from `GameOptimizer` and share a single calling convention:

```python
loss = optimizer.step(closure)
```

Three rules to keep in mind:

1. **Forward pass only inside `closure()`.** Do not call `loss.backward()` inside `closure()`. First-order optimizers use `torch.autograd.grad(..., create_graph=False)`, while second-order optimizers need the computation graph intact (`create_graph=True`) to differentiate gradients a second time.
2. **Sample mini-batches outside `closure()`.** Multi-evaluation methods such as `Extragradient` invoke `closure()` twice per step (at the current point and at the extrapolated midpoint). Sampling data and latent noise outside `closure()` ensures both evaluations see the exact same mini-batch.
3. **Detached return value.** `step()` returns `loss.detach()`, so storing losses in a list for logging will not retain computation graphs in memory.

## Training `torch.nn.Module` Models (GAN Example)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffgames import SGA

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

gen = nn.Sequential(
    nn.Linear(16, 64),
    nn.Tanh(),
    nn.Linear(64, 2),
).to(device)

disc = nn.Sequential(
    nn.Linear(2, 64),
    nn.Tanh(),
    nn.Linear(64, 1),
).to(device)

opt = SGA(gen.parameters(), disc.parameters(), lr=0.05, lam=0.2)

for step in range(200):
    real = torch.randn(128, 2, device=device)
    z = torch.randn(128, 16, device=device)

    def closure():
        fake = gen(z)
        real_term = -F.softplus(-disc(real)).mean()
        fake_term = -F.softplus(disc(fake)).mean()
        return real_term + fake_term

    loss = opt.step(closure)
```

> **Tip for second-order methods:** Smooth activations such as `nn.Tanh`, `nn.ELU`, or `nn.SiLU` provide non-zero second derivatives, whereas `nn.ReLU` has zero second derivative almost everywhere.

## Frozen and Unused Parameters

`GameOptimizer` filters out parameters with `requires_grad=False` and safely handles parameters unused in `loss`. You can freeze layers mid-training without changing the optimization loop.

## Choosing an Optimizer

| Optimizer | Order | Extra Cost | Best Use Case |
|---|---|---|---|
| `SimGDA` | 1st | Baseline | Simple baseline (often cycles or diverges in zero-sum games) |
| `Extragradient` | 1st | 2 forward/backward passes | Stable first-order baseline on smooth deterministic or low-noise games |
| `OGDA` | 1st | 1 extra gradient buffer | Fast first-order stabilization with low per-step overhead |
| `ConsensusOptimization` | 2nd | 1 Jacobian-vector product | Strong damping near equilibria; sensitive to large `gamma` on non-convex nets |
| `SGA` | 2nd | 2 Jacobian-vector products | Suppresses rotational dynamics cleanly; strong performance on GAN benchmarks |
| `HamiltonianGD` | 2nd | 1 Jacobian-vector product | Fast convergence on analytical games with unique stationary points |

## Writing a Custom Optimizer

Subclass `GameOptimizer` and implement `step(self, closure)`:

```python
from collections.abc import Callable
import torch
from torch import Tensor
from diffgames import GameOptimizer


class CustomGDA(GameOptimizer):
    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        loss = self._eval_closure(closure)
        grads_x, grads_y = self._compute_grads(loss, create_graph=False)

        with torch.no_grad():
            for p, g in zip(self.params_x, grads_x):
                if g is not None:
                    p.add_(g, alpha=-self.lr)
            for p, g in zip(self.params_y, grads_y):
                if g is not None:
                    p.add_(g, alpha=self.lr)

        return loss.detach()
```
