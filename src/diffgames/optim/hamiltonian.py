#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 22:41:37 2026

@author: danish
"""

import torch


class HamiltonianGD:
    """Hamiltonian Gradient Descent (Balduzzi et al., 2018; Abernethy et al., 2021)
    for min_x max_y f(x, y).
    """

    def __init__(self, params_x, params_y, lr: float = 1e-2):
        self.params_x = list(params_x)
        self.params_y = list(params_y)
        self.lr = lr

    def step(self, loss: torch.Tensor):
        params = self.params_x + self.params_y
        grads = torch.autograd.grad(loss, params, create_graph=True)

        hamiltonian = 0.5 * sum(torch.sum(g**2) for g in grads)
        h_grads = torch.autograd.grad(hamiltonian, params, allow_unused=True)

        with torch.no_grad():
            for p, hg in zip(params, h_grads):
                if hg is not None:
                    p.add_(hg, alpha=-self.lr)