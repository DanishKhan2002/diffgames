#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 22:50:56 2026

@author: danish
"""

import torch
from diffgames import OGDA


def test_ogda_converges_on_bilinear():
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = OGDA([x], [y], lr=0.2)

    for _ in range(100):
        opt.zero_grad()
        (x * y).backward()
        opt.step()

    dist = torch.sqrt(x**2 + y**2).item()
    assert dist < 0.25