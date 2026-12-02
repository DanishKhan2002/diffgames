# diffgames

[![Tests](https://github.com/DanishKhan2002/diffgames/actions/workflows/tests.yml/badge.svg)](https://github.com/DanishKhan2002/diffgames/actions/workflows/tests.yml)
[![PyPI version](https://img.shields.io/pypi/v/diffgames.svg)](https://pypi.org/project/diffgames/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Gradient-based optimization algorithms for continuous two-player zero-sum differentiable games (`min_x max_y f(x, y)`) in PyTorch.

## Installation

```bash
pip install diffgames
```

## Implemented Optimizers

Available in `diffgames.optim`:

**First-order methods:**
- `SimGDA`: Simultaneous Gradient Descent-Ascent
- `Extragradient`: Korpelevich Extragradient (EG)
- `OGDA`: Optimistic Gradient Descent-Ascent

**Second-order methods:**
- `ConsensusOptimization`: Consensus Optimization (Mescheder et al., 2017)
- `SGA`: Symplectic Gradient Adjustment (Balduzzi et al., 2018)
- `HamiltonianGD`: Hamiltonian Gradient Descent (Balduzzi et al., 2018; Abernethy et al., 2021)

## Benchmark Games

Available in `diffgames.games`:
- `BilinearGame`: `f(x, y) = x^T A y`
- `QuadraticGame`: `f(x, y) = (mu / 2) ||x||^2 + x^T A y - (mu / 2) ||y||^2`
- `DiracGAN`: `f(x, y) = -softplus(x^T y) - log(2)` (Mescheder et al., 2018)
- `Forsaken`: non-convex-non-concave 2D game with a spurious attracting limit cycle (Hsieh et al., 2021)

## Quick Start

```python
import torch
from diffgames.games import DiracGAN
from diffgames.optim import SGA

game = DiracGAN()
x = torch.tensor([1.0], requires_grad=True)
y = torch.tensor([1.0], requires_grad=True)

opt = SGA([x], [y], lr=0.2, lam=0.5)

for _ in range(200):
    opt.step(game(x, y))

print(x.item(), y.item())
```

## Benchmarks

Final Euclidean distance to the Nash equilibrium (`python examples/benchmark_all.py`):

| Optimizer | BilinearGame | QuadraticGame (mu=0.5) | DiracGAN | Forsaken |
|---|---|---|---|---|
| SimGDA | 4.91e+00 | 1.51e-05 | 2.87e+00 | 1.10e+00 |
| Extragradient | 4.08e-01 | 1.64e-06 | 3.27e-01 | 1.40e+00 |
| OGDA | 4.02e-01 | 1.66e-06 | 3.20e-01 | 1.40e+00 |
| Consensus | 1.51e-05 | 7.54e-13 | 3.40e-03 | 5.04e-06 |
| SGA | 1.51e-05 | 1.22e-11 | 3.37e-03 | 5.94e-06 |
| HamiltonianGD | 5.14e-12 | 4.49e-15 | 1.57e-07 | 1.93e-05 |

![Phase Portraits](https://raw.githubusercontent.com/DanishKhan2002/diffgames/main/assets/phase_portraits.png)

![Convergence Curves](https://raw.githubusercontent.com/DanishKhan2002/diffgames/main/assets/convergence.png)

## License

MIT License. See [LICENSE](LICENSE) for details.