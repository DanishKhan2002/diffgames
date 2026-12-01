#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 23:19:03 2026

@author: danish
"""

import torch
from .base import ZeroSumGame


class QuadraticGame(ZeroSumGame):
    """Strongly convex-concave game f(x, y) = (mu/2)||x||^2 + x^T A y - (mu/2)||y||^2."""

    def __init__(self, matrix: torch.Tensor | None = None, mu: float = 0.5):
        if matrix is None:
            self.A = torch.tensor([[1.0]])
        else:
            self.A = matrix.float()
        self.mu = mu

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        reg_x = 0.5 * self.mu * torch.sum(x**2)
        reg_y = 0.5 * self.mu * torch.sum(y**2)
        return reg_x + (x @ self.A @ y) - reg_y