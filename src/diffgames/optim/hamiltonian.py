from __future__ import annotations

from collections.abc import Callable
import torch
from torch import Tensor

from .base import GameOptimizer


class HamiltonianGD(GameOptimizer):
    """Hamiltonian Gradient Descent (Balduzzi et al., 2018; Abernethy et al., 2021)
    for min_x max_y f(x, y).
    """

    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        loss = self._eval_closure(closure)
        grads_x, grads_y = self._compute_grads(loss, create_graph=True)

        params = self.params_x + self.params_y
        hamiltonian = self._half_squared_norm(grads_x + grads_y)
        h_grads = self._compute_second_order_grads(
            hamiltonian, params, retain_graph=False
        )

        with torch.no_grad():
            for p, hg in zip(params, h_grads):
                if hg is not None:
                    p.add_(hg, alpha=-self.lr)

        return loss.detach()