#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 21:41:19 2026

@author: danish
"""

import torch
from .base import ZeroSumGame


class Forsaken(ZeroSumGame):
    """Forsaken game (Hsieh et al., 2021).

    2D non-convex-non-concave benchmark with a unique Nash equilibrium
    near (0.07803, 0.41193) surrounded by a spurious attracting limit cycle:
        f(x, y) = x * (y - 0.45) + phi(x) - phi(y),
        phi(z) = 0.25 * z^2 - 0.5 * z^4 + (1/6) * z^6.
    """

    @staticmethod
    def _phi(z: torch.Tensor) -> torch.Tensor:
        return 0.25 * z**2 - 0.5 * z**4 + (1.0 / 6.0) * z**6

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.sum(x * (y - 0.45) + self._phi(x) - self._phi(y))