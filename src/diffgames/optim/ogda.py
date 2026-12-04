#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 22:48:55 2026

@author: danish
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import torch
from torch import Tensor

from .base import GameOptimizer


class OGDA(GameOptimizer):
    """Optimistic Gradient Descent-Ascent for min_x max_y f(x, y)."""

    def __init__(
        self,
        params_x: Iterable[Tensor],
        params_y: Iterable[Tensor],
        lr: float = 1e-2,
    ) -> None:
        super().__init__(params_x, params_y, lr=lr)
        self._prev_grad_x: list[Tensor | None] = [None] * len(self.params_x)
        self._prev_grad_y: list[Tensor | None] = [None] * len(self.params_y)

    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        loss = self._eval_closure(closure)
        grads_x, grads_y = self._compute_grads(loss, create_graph=False)

        with torch.no_grad():
            for i, (p, g) in enumerate(zip(self.params_x, grads_x)):
                if g is None:
                    self._prev_grad_x[i] = None
                    continue
                prev = self._prev_grad_x[i]
                if prev is None:
                    p.add_(g, alpha=-self.lr)
                else:
                    p.add_(g, alpha=-2.0 * self.lr)
                    p.add_(prev, alpha=self.lr)
                self._prev_grad_x[i] = g.detach().clone()

            for i, (p, g) in enumerate(zip(self.params_y, grads_y)):
                if g is None:
                    self._prev_grad_y[i] = None
                    continue
                prev = self._prev_grad_y[i]
                if prev is None:
                    p.add_(g, alpha=self.lr)
                else:
                    p.add_(g, alpha=2.0 * self.lr)
                    p.add_(prev, alpha=-self.lr)
                self._prev_grad_y[i] = g.detach().clone()

        return loss.detach()