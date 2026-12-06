# diffgames

Gradient-based optimization algorithms for continuous two-player zero-sum differentiable games in PyTorch:

$$\min_{x} \max_{y} f(x, y)$$

`diffgames` provides a unified `step(closure)` interface for both first-order and second-order game optimizers. It works out of the box with arbitrary `torch.nn.Module` architectures, frozen parameters, `float64` precision, and CPU/GPU devices. Second-order methods compute Jacobian-vector products via `torch.autograd.grad` in $O(N)$ memory without materializing full Jacobian matrices.

## Installation

```bash
pip install diffgames
```

For development, tests, and reproducing benchmark figures:

```bash
git clone [https://github.com/DanishKhan2002/diffgames.git](https://github.com/DanishKhan2002/diffgames.git)
cd diffgames
pip install -e ".[dev,examples]"
```

## Quick Start

```python
import torch
from diffgames import DiracGAN, SGA

game = DiracGAN()
x = torch.tensor([1.0], requires_grad=True)
y = torch.tensor([1.0], requires_grad=True)

opt = SGA([x], [y], lr=0.2, lam=0.5)

for _ in range(200):
    loss = opt.step(lambda: game(x, y))

print(x.item(), y.item())
```

## What's Included

- **First-order optimizers:** `SimGDA`, `Extragradient`, `OGDA`
- **Second-order optimizers:** `ConsensusOptimization`, `SGA`, `HamiltonianGD`
- **Analytical benchmark games:** `BilinearGame`, `QuadraticGame`, `DiracGAN`, `Forsaken`
- **Extensible base classes:** `GameOptimizer` and `ZeroSumGame`
