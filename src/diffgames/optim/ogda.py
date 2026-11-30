#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 22:48:55 2026

@author: danish
"""

import torch


class OGDA:
    """Optimistic Gradient Descent-Ascent for min_x max_y f(x, y)."""

    def __init__(self, params_x, params_y, lr: float = 1e-2):
        self.params_x = list(params_x)
        self.params_y = list(params_y)
        self.lr = lr
        self._prev_grad_x = [None] * len(self.params_x)
        self._prev_grad_y = [None] * len(self.params_y)

    def zero_grad(self):
        for p in self.params_x + self.params_y:
            if p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        for i, p in enumerate(self.params_x):
            if p.grad is None:
                continue
            if self._prev_grad_x[i] is None:
                p.add_(p.grad, alpha=-self.lr)
            else:
                p.add_(p.grad, alpha=-2.0 * self.lr)
                p.add_(self._prev_grad_x[i], alpha=self.lr)
            self._prev_grad_x[i] = p.grad.clone()

        for i, p in enumerate(self.params_y):
            if p.grad is None:
                continue
            if self._prev_grad_y[i] is None:
                p.add_(p.grad, alpha=self.lr)
            else:
                p.add_(p.grad, alpha=2.0 * self.lr)
                p.add_(self._prev_grad_y[i], alpha=-self.lr)
            self._prev_grad_y[i] = p.grad.clone()