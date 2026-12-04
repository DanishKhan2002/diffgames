#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 21:25:56 2026

@author: danish
"""

from __future__ import annotations

from collections.abc import Callable
import torch
from torch import Tensor

from .base import GameOptimizer


class SimGDA(GameOptimizer):
    """Simultaneous Gradient Descent-Ascent for min_x max_y f(x, y)."""

    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        loss = self._eval_closure(closure)
        grads_x, grads_y = self._compute_grads(loss, create_graph=False)

        with torch.no_grad():
            for p, g in zip(self.params_x, grads_x):
                if g is not None:
                    p.add_(g, alpha=-self.lr)

            for p, g in zip(self.params_y, grads_y):
                if g is not None:
                    p.add_(g, alpha=self.lr)

        return loss.detach()