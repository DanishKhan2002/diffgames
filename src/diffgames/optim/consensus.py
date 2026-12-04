from __future__ import annotations

from collections.abc import Callable, Iterable
import torch
from torch import Tensor

from .base import GameOptimizer


class ConsensusOptimization(GameOptimizer):
    """Consensus Optimization (Mescheder et al., 2017) for min_x max_y f(x, y)."""

    def __init__(
        self,
        params_x: Iterable[Tensor],
        params_y: Iterable[Tensor],
        lr: float = 1e-2,
        gamma: float = 0.1,
    ) -> None:
        if gamma < 0.0:
            raise ValueError(f"Invalid gamma value: {gamma}. Must be >= 0.")
        super().__init__(params_x, params_y, lr=lr)
        self.gamma: float = float(gamma)

    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        loss = self._eval_closure(closure)
        grads_x, grads_y = self._compute_grads(loss, create_graph=True)

        params = self.params_x + self.params_y
        reg = self._half_squared_norm(grads_x + grads_y)
        reg_grads = self._compute_second_order_grads(
            reg, params, retain_graph=False
        )

        n_x = len(self.params_x)
        reg_x, reg_y = reg_grads[:n_x], reg_grads[n_x:]

        with torch.no_grad():
            for p, g, rg in zip(self.params_x, grads_x, reg_x):
                if g is not None:
                    p.add_(g, alpha=-self.lr)
                if rg is not None:
                    p.add_(rg, alpha=-self.lr * self.gamma)

            for p, g, rg in zip(self.params_y, grads_y, reg_y):
                if g is not None:
                    p.add_(g, alpha=self.lr)
                if rg is not None:
                    p.add_(rg, alpha=-self.lr * self.gamma)

        return loss.detach()