#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 21:45:31 2026

@author: danish
"""

import torch


class Extragradient:
    """Extragradient (EG) optimizer for min_x max_y f(x, y)."""

    def __init__(self, params_x, params_y, lr: float = 1e-2):
        self.params_x = list(params_x)
        self.params_y = list(params_y)
        self.lr = lr
        self._saved_x = []
        self._saved_y = []

    def zero_grad(self):
        for p in self.params_x + self.params_y:
            if p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def extrapolation(self):
        # Сохраняем копию текущих координат
        self._saved_x = [p.clone() for p in self.params_x]
        self._saved_y = [p.clone() for p in self.params_y]

        # Делаем пробный шаг вперед
        for p in self.params_x:
            if p.grad is not None:
                p.add_(p.grad, alpha=-self.lr)

        for p in self.params_y:
            if p.grad is not None:
                p.add_(p.grad, alpha=self.lr)

    @torch.no_grad()
    def step(self):
        # Возвращаемся в исходную точку и шагаем по новым градиентам
        for p, p_old in zip(self.params_x, self._saved_x):
            p.copy_(p_old)
            if p.grad is not None:
                p.add_(p.grad, alpha=-self.lr)

        for p, p_old in zip(self.params_y, self._saved_y):
            p.copy_(p_old)
            if p.grad is not None:
                p.add_(p.grad, alpha=self.lr)