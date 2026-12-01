#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 09:53:14 2026

@author: danish
"""

import torch


class ConsensusOptimization:
    """Consensus Optimization (Mescheder et al., 2017) for min_x max_y f(x, y)."""

    def __init__(self, params_x, params_y, lr: float = 1e-2, gamma: float = 0.1):
        self.params_x = list(params_x)
        self.params_y = list(params_y)
        self.lr = lr
        self.gamma = gamma

    def step(self, loss: torch.Tensor):
        params = self.params_x + self.params_y
        grads = torch.autograd.grad(loss, params, create_graph=True)

        reg = 0.5 * sum(torch.sum(g**2) for g in grads)
        reg_grads = torch.autograd.grad(reg, params)

        n_x = len(self.params_x)
        grads_x, grads_y = grads[:n_x], grads[n_x:]
        reg_x, reg_y = reg_grads[:n_x], reg_grads[n_x:]

        with torch.no_grad():
            for p, g, rg in zip(self.params_x, grads_x, reg_x):
                p.add_(g + self.gamma * rg, alpha=-self.lr)

            for p, g, rg in zip(self.params_y, grads_y, reg_y):
                p.add_(g - self.gamma * rg, alpha=self.lr)