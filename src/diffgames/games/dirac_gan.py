#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 21:29:05 2026

@author: danish
"""

import math
import torch
import torch.nn.functional as F
from .base import ZeroSumGame


class DiracGAN(ZeroSumGame):
    """Dirac-GAN benchmark (Mescheder et al., 2018).

    Non-convex-non-concave zero-sum game:
        f(x, y) = -softplus(x^T y) - log(2)

    Unique Nash equilibrium at (0, 0).
    """

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dot = torch.sum(x * y)
        return -F.softplus(dot) - math.log(2.0)