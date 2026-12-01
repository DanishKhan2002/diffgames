# diffgames

[![Tests](https://github.com/DanishKhan2002/diffgames/actions/workflows/tests.yml/badge.svg)](https://github.com/DanishKhan2002/diffgames/actions/workflows/tests.yml)
[![PyPI version](https://img.shields.io/pypi/v/diffgames.svg)](https://pypi.org/project/diffgames/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Gradient-based optimization algorithms for continuous two-player zero-sum differentiable games (`min_x max_y f(x, y)`) in PyTorch.


![Phase Portrait](phase_portrait.png)

## Implemented Algorithms

| Algorithm | Class | Order | Gradient Evals / Step | Bilinear Convergence | Reference |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Simultaneous GDA | `SimGDA` | 1st | 1 | Diverges | — |
| Extragradient | `Extragradient` | 1st | 2 | Converges | Korpelevich (1976) |
| Optimistic GDA | `OGDA` | 1st | 1 | Converges | Daskalakis et al. (2018) |
| Consensus Optimization | `ConsensusOptimization` | 2nd | 1 (+ JVP) | Converges | Mescheder et al. (2017) |

## Benchmark Games

Available in `diffgames.games`:
- `BilinearGame`: $f(x, y) = x^\top A y$
- `QuadraticGame`: $f(x, y) = \frac{\mu}{2}\Vert{}x\Vert{}^2 + x^\top A y - \frac{\mu}{2}\Vert{}y\Vert{}^2$

## Installation

Install from PyPI:

```bash
pip install diffgames
```

Or install from source for development:

```bash
git clone [https://github.com/DanishKhan2002/diffgames.git](https://github.com/DanishKhan2002/diffgames.git)
cd diffgames
pip install -e .
```
## Quick Start

```python
import torch
from diffgames import OGDA
from diffgames.games import BilinearGame

game = BilinearGame()
x = torch.tensor([1.0], requires_grad=True)
y = torch.tensor([1.0], requires_grad=True)

opt = OGDA([x], [y], lr=0.2)

for _ in range(100):
    opt.zero_grad()
    loss = game(x, y)
    loss.backward()
    opt.step()

print(f"x={x.item():.4f}, y={y.item():.4f}")
```

For second-order methods (`ConsensusOptimization`), pass the scalar loss directly to `step()`:

```python
from diffgames import ConsensusOptimization

opt = ConsensusOptimization([x], [y], lr=0.2, gamma=0.5)
for _ in range(100):
    loss = game(x, y)
    opt.step(loss)
```

## Tests and Examples

Run the test suite:

```bash
pytest
```

Regenerate the phase portrait:

```bash
python examples/phase_portrait.py
```

## References

- G. M. Korpelevich, *The extragradient method for finding saddle points and other problems*, Ekonomika i Matematicheskie Metody, 1976.
- L. Mescheder, S. Nowozin, A. Geiger, *The Numerics of GANs*, NeurIPS 2017.
- C. Daskalakis, A. Ilyas, V. Syrgkanis, H. Zeng, *Training GANs with Optimism*, ICLR 2018.