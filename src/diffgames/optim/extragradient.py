from __future__ import annotations

from collections.abc import Callable
import torch
from torch import Tensor

from .base import GameOptimizer


class Extragradient(GameOptimizer):
    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        loss = self._eval_closure(closure)
        grads_x, grads_y = self._compute_grads(loss, create_graph=False)

        with torch.no_grad():
            saved_x = [p.detach().clone() for p in self.params_x]
            saved_y = [p.detach().clone() for p in self.params_y]

            for p, g in zip(self.params_x, grads_x):
                if g is not None:
                    p.add_(g, alpha=-self.lr)
            for p, g in zip(self.params_y, grads_y):
                if g is not None:
                    p.add_(g, alpha=self.lr)

        loss_mid = self._eval_closure(closure)
        mid_grads_x, mid_grads_y = self._compute_grads(loss_mid, create_graph=False)

        with torch.no_grad():
            for p, p_old, g in zip(self.params_x, saved_x, mid_grads_x):
                p.copy_(p_old)
                if g is not None:
                    p.add_(g, alpha=-self.lr)
            for p, p_old, g in zip(self.params_y, saved_y, mid_grads_y):
                p.copy_(p_old)
                if g is not None:
                    p.add_(g, alpha=self.lr)

        return loss.detach()