from __future__ import annotations

from collections.abc import Callable, Iterable
import torch
from torch import Tensor

from .base import GameOptimizer


class SGA(GameOptimizer):
    """Symplectic Gradient Adjustment (Balduzzi et al., 2018) for min_x max_y f(x, y)."""

    def __init__(
        self,
        params_x: Iterable[Tensor],
        params_y: Iterable[Tensor],
        lr: float = 1e-2,
        lam: float = 0.1,
    ) -> None:
        if lam < 0.0:
            raise ValueError(f"Invalid lam value: {lam}. Must be >= 0.")
        super().__init__(params_x, params_y, lr=lr)
        self.lam: float = float(lam)

    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        loss = self._eval_closure(closure)
        grads_x, grads_y = self._compute_grads(loss, create_graph=True)

        half_norm_y = self._half_squared_norm(grads_y)
        half_norm_x = self._half_squared_norm(grads_x)

        adj_x = self._compute_second_order_grads(
            half_norm_y, self.params_x, retain_graph=True
        )
        adj_y = self._compute_second_order_grads(
            half_norm_x, self.params_y, retain_graph=False
        )

        with torch.no_grad():
            for p, g, a in zip(self.params_x, grads_x, adj_x):
                if g is not None:
                    p.add_(g, alpha=-self.lr)
                if a is not None:
                    p.add_(a, alpha=-self.lr * self.lam)

            for p, g, a in zip(self.params_y, grads_y, adj_y):
                if g is not None:
                    p.add_(g, alpha=self.lr)
                if a is not None:
                    p.add_(a, alpha=-self.lr * self.lam)

        return loss.detach()