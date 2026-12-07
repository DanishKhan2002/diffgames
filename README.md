# diffgames

[![Tests](https://github.com/DanishKhan2002/diffgames/actions/workflows/tests.yml/badge.svg)](https://github.com/DanishKhan2002/diffgames/actions/workflows/tests.yml)
[![Docs](https://github.com/DanishKhan2002/diffgames/actions/workflows/docs.yml/badge.svg)](https://danishkhan2002.github.io/diffgames/)
[![PyPI version](https://img.shields.io/pypi/v/diffgames.svg)](https://pypi.org/project/diffgames/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Gradient-based optimization algorithms for continuous two-player zero-sum differentiable games (`min_x max_y f(x, y)`) in PyTorch.

Standard first-order gradient descent-ascent (`SimGDA`) often cycles or diverges in min-max optimization due to rotational dynamics. `diffgames` provides a clean, unified `step(closure)` interface for both first-order and second-order game optimizers, supporting arbitrary `torch.nn.Module` architectures, frozen parameters, and CPU/GPU devices. Second-order methods compute Jacobian-vector products via `torch.autograd.grad` in $O(N)$ memory without materializing full Jacobian matrices.

**Documentation:** https://danishkhan2002.github.io/diffgames/
## Installation

```bash
pip install diffgames
```

For development, running tests, or reproducing benchmark figures from source:

```bash
git clone https://github.com/DanishKhan2002/diffgames.git
cd diffgames
pip install -e ".[dev,examples]"
```

## Implemented Optimizers

All optimizers inherit from `GameOptimizer` and share a unified `step(closure)` API (importable directly from `diffgames` or `diffgames.optim`):

**First-order methods:**
- `SimGDA`: Simultaneous Gradient Descent-Ascent
- `Extragradient`: Korpelevich Extragradient (EG)
- `OGDA`: Optimistic Gradient Descent-Ascent

**Second-order methods:**
- `ConsensusOptimization`: Consensus Optimization (Mescheder et al., 2017)
- `SGA`: Symplectic Gradient Adjustment (Balduzzi et al., 2018)
- `HamiltonianGD`: Hamiltonian Gradient Descent (Balduzzi et al., 2018; Abernethy et al., 2021)

## Benchmark Games

Available in `diffgames` and `diffgames.games`:
- `BilinearGame`: `f(x, y) = x^T A y`
- `QuadraticGame`: `f(x, y) = (mu / 2) ||x||^2 + x^T A y - (mu / 2) ||y||^2`
- `DiracGAN`: `f(x, y) = -softplus(x^T y) - log(2)` (Mescheder et al., 2018)
- `Forsaken`: non-convex-non-concave 2D game with a spurious attracting limit cycle (Hsieh et al., 2021)

## Quick Start

### 1. Analytical 2D Game

All optimizers follow the same `step(closure)` contract, so switching between first-order and second-order methods requires changing a single line:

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

### 2. Neural Network Min-Max Training (`torch.nn.Module`)

`closure()` must perform **only the forward pass** and return a scalar loss tensor without calling `.backward()`. For stochastic mini-batch training, sample data and latent noise outside `closure()` so multi-evaluation methods such as `Extragradient` evaluate both points on the same mini-batch:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffgames import SGA

gen = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 2))
disc = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 1))

opt = SGA(gen.parameters(), disc.parameters(), lr=0.05, lam=0.2)

for step in range(100):
    real = torch.randn(128, 2)
    z = torch.randn(128, 16)

    def closure():
        fake = gen(z)
        return -F.softplus(-disc(real)).mean() - F.softplus(disc(fake)).mean()

    loss = opt.step(closure)
```

### Extending `diffgames`

To implement a custom optimizer, subclass `diffgames.GameOptimizer` and override `step(self, closure)`. Helper methods for parameter validation, frozen-parameter-safe gradient computation (`_compute_grads`), and second-order differentiation (`_half_squared_norm`, `_compute_second_order_grads`) are provided out of the box.

## Benchmarks

### Analytical Two-Player Games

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

### 2D Mixture-of-Gaussians GAN (`torch.nn.Module`)

Training two-layer `Tanh` MLP Generator and Discriminator networks on an 8-mode Gaussian ring (`python examples/mog_gan.py`, `lr=0.05`, 6000 steps, shared seed and mini-batch sequence):

| Optimizer | Modes Covered | High-Quality Samples | Symmetric Distance | Time (s, CPU) |
|---|---|---|---|---|
| SimGDA | 6 / 8 | 63.3% | 0.132 | 8.0 |
| Extragradient | 3 / 8 | 30.1% | 0.164 | 9.3 |
| OGDA | 8 / 8 | 79.1% | 0.091 | 4.9 |
| Consensus | 6 / 8 | 78.0% | 0.082 | 13.3 |
| SGA | 8 / 8 | 83.7% | 0.070 | 12.1 |

Second-order regularization (`SGA`, `Consensus`) damps the late-stage oscillations visible in first-order methods, with `SGA` achieving the highest mode quality (`8/8` modes, `83.7%` HQ, `0.070` symmetric distance), while `OGDA` offers a strong first-order speed-accuracy trade-off (`8/8` modes in ~2.5x less wall-clock time).

![2D MoG GAN Benchmark](https://raw.githubusercontent.com/DanishKhan2002/diffgames/main/assets/mog_gan.png)

## Running Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## Contributing & Support

Bug reports, feature requests, and pull requests are welcome via [GitHub Issues](https://github.com/DanishKhan2002/diffgames/issues). Please see [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and contribution guidelines, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community standards.

## License

MIT License. See [LICENSE](LICENSE) for details.