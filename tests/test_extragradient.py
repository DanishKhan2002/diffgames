#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 21:48:58 2026

@author: danish
"""

import torch
from diffgames import SimGDA, Extragradient


def test_extragradient_converges_on_bilinear():
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = Extragradient([x], [y], lr=0.2)

    for _ in range(100):
        opt.zero_grad()
        (x * y).backward()
        opt.extrapolation()

        opt.zero_grad()
        (x * y).backward()
        opt.step()

    dist = torch.sqrt(x**2 + y**2).item()
    assert dist < 0.25


def test_simgda_diverges_on_bilinear():
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = SimGDA([x], [y], lr=0.2)

    for _ in range(100):
        opt.zero_grad()
        (x * y).backward()
        opt.step()

    dist = torch.sqrt(x**2 + y**2).item()
    assert dist > 2.0