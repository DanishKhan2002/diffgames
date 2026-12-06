# Benchmarks

All benchmark figures can be reproduced after installing example dependencies (`pip install -e ".[examples]"`).

## Analytical Two-Player Games

Run:

```bash
python examples/benchmark_all.py
```

Final Euclidean distance to the Nash equilibrium:

| Optimizer | BilinearGame | QuadraticGame ($\mu=0.5$) | DiracGAN | Forsaken |
|---|---|---|---|---|
| SimGDA | 4.91e+00 | 1.51e-05 | 2.87e+00 | 1.10e+00 |
| Extragradient | 4.08e-01 | 1.64e-06 | 3.27e-01 | 1.40e+00 |
| OGDA | 4.02e-01 | 1.66e-06 | 3.20e-01 | 1.40e+00 |
| Consensus | 1.51e-05 | 7.54e-13 | 3.40e-03 | 5.04e-06 |
| SGA | 1.51e-05 | 1.22e-11 | 3.37e-03 | 5.94e-06 |
| HamiltonianGD | 5.14e-12 | 4.49e-15 | 1.57e-07 | 1.93e-05 |

![Phase Portraits](https://raw.githubusercontent.com/DanishKhan2002/diffgames/main/assets/phase_portraits.png)

![Convergence Curves](https://raw.githubusercontent.com/DanishKhan2002/diffgames/main/assets/convergence.png)

## 2D Mixture-of-Gaussians GAN (`torch.nn.Module`)

Run:

```bash
python examples/mog_gan.py
```

Two-layer `Tanh` MLP Generator and Discriminator networks trained on an 8-mode Gaussian ring (`lr=0.05`, 6000 steps, shared initial weights and mini-batch sequence):

| Optimizer | Modes Covered | High-Quality Samples | Symmetric Distance | Time (s, CPU) |
|---|---|---|---|---|
| SimGDA | 6 / 8 | 63.3% | 0.132 | 8.0 |
| Extragradient | 3 / 8 | 30.1% | 0.164 | 9.3 |
| OGDA | 8 / 8 | 79.1% | 0.091 | 4.9 |
| Consensus | 6 / 8 | 78.0% | 0.082 | 13.3 |
| SGA | 8 / 8 | 83.7% | 0.070 | 12.1 |

![2D MoG GAN Benchmark](https://raw.githubusercontent.com/DanishKhan2002/diffgames/main/assets/mog_gan.png)