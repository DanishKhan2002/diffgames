#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 21:41:42 2026

@author: danish
"""

import torch


class SGA:
    """Symplectic Gradient Adjustment (Balduzzi et al., 2018) for min_x max_y f(x, y)."""

    def __init__(self, params_x, params_y, lr: float = 1e-2, lam: float = 0.1):
        self.params_x = list(params_x)
        self.params_y = list(params_y)
        self.lr = lr
        self.lam = lam

    def step(self, loss: torch.Tensor):
        params = self.params_x + self.params_y
        grads = torch.autograd.grad(loss, params, create_graph=True)

        n_x = len(self.params_x)
        grads_x, grads_y = grads[:n_x], grads[n_x:]

        half_norm_y = 0.5 * sum(torch.sum(g**2) for g in grads_y)
        half_norm_x = 0.5 * sum(torch.sum(g**2) for g in grads_x)

        adj_x = torch.autograd.grad(
            half_norm_y, self.params_x, retain_graph=True, allow_unused=True
        )
        adj_y = torch.autograd.grad(
            half_norm_x, self.params_y, allow_unused=True
        )

        with torch.no_grad():
            for p, g, a in zip(self.params_x, grads_x, adj_x):
                adj = a if a is not None else torch.zeros_like(p)
                p.add_(g + self.lam * adj, alpha=-self.lr)

            for p, g, a in zip(self.params_y, grads_y, adj_y):
                adj = a if a is not None else torch.zeros_like(p)
                p.add_(g - self.lam * adj, alpha=self.lr)