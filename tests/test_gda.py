#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 21:27:58 2026

@author: danish
"""

import torch
from diffgames import SimGDA


def test_simgda_bilinear_step():
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)

    opt = SimGDA([x], [y], lr=0.1)

    opt.zero_grad()
    loss = x * y
    loss.backward()
    opt.step()

    assert torch.isclose(x, torch.tensor([0.9]))
    assert torch.isclose(y, torch.tensor([1.1]))