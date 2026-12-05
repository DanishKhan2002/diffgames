# Contributing to `diffgames`

Thank you for your interest in contributing to `diffgames`! Contributions of all kinds—bug reports, documentation improvements, new benchmark games, and new game optimization algorithms—are welcome.

Please note that this project follows a [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

## Getting Support & Reporting Issues

- **Questions and usage support:** Open a new issue on [GitHub Issues](https://github.com/DanishKhan2002/diffgames/issues) describing your use case or question.
- **Bug reports:** Open a GitHub Issue and include:
  - your Python, PyTorch, and `diffgames` versions (`python -c "import torch, diffgames; print(torch.__version__, diffgames.__version__)"`),
  - your operating system and device (`cpu`, `cuda`, or `mps`),
  - a minimal reproducible code snippet and the full error traceback.
- **Feature requests:** Open an issue describing the proposed algorithm, benchmark game, or API improvement—ideally with a reference to the relevant paper.

## Development Setup

1. Fork the repository on GitHub and clone your fork locally:

```bash
git clone https://github.com/DanishKhan2002/diffgames.git
cd diffgames
```

2. Create a virtual environment and install `diffgames` in editable mode with development and example dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev,examples]"
```

3. Run the test suite to verify your setup:

```bash
pytest -v
```

## Contributing Code

### Adding a New Optimizer

All optimizers in `diffgames` share a unified contract:

1. Create a module in `src/diffgames/optim/` and subclass `GameOptimizer` from `diffgames.optim.base`.
2. Implement `step(self, closure)` following the forward-only closure contract (return `loss.detach()`, do not require `.backward()` inside `closure`).
3. Use `self._compute_grads` (and `_half_squared_norm` / `_compute_second_order_grads` for second-order methods) so frozen parameters, unused parameters, `float64`, and GPU devices work consistently.
4. Export the new class in `src/diffgames/optim/__init__.py` and `src/diffgames/__init__.py`.
5. Add the optimizer to `ALL_OPTIMIZERS` in `tests/test_nn_and_api.py` and add dedicated convergence tests on benchmark games.

### Adding a New Benchmark Game

1. Create a module in `src/diffgames/games/` and subclass `ZeroSumGame` from `diffgames.games.base`.
2. Export the class in `src/diffgames/games/__init__.py` and `src/diffgames/__init__.py`.
3. Add unit tests in `tests/test_games.py` verifying output shapes, scalar return value, and known equilibrium properties.

## Pull Request Checklist

Before opening a Pull Request against `main`, please make sure:

- [ ] All existing and newly added tests pass locally (`pytest -v`).
- [ ] New public classes and methods include clear docstrings and type annotations.
- [ ] Code changes stay focused on a single feature or fix.
- [ ] `README.md` or documentation pages are updated if the public API changes.
