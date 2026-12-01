#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 23:17:17 2026

@author: danish
"""

from abc import ABC, abstractmethod
import torch


class ZeroSumGame(ABC):
    """Base class for continuous two-player zero-sum games min_x max_y f(x, y)."""

    @abstractmethod
    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pass