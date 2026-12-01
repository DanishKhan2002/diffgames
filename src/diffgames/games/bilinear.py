#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 23:20:30 2026

@author: danish
"""

import torch
from .base import ZeroSumGame


class BilinearGame(ZeroSumGame):
    """Bilinear zero-sum game f(x, y) = x^T A y."""

    def __init__(self, matrix: torch.Tensor | None = None):
        if matrix is None:
            self.A = torch.tensor([[1.0]])
        else:
            self.A = matrix.float()

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x @ self.A @ y