#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 09:54:46 2026

@author: danish
"""
import torch
from diffgames import ConsensusOptimization
from diffgames.games import BilinearGame


def test_consensus_converges_on_bilinear():
    game = BilinearGame()
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = ConsensusOptimization([x], [y], lr=0.2, gamma=0.5)

    for _ in range(100):
        loss = game(x, y)
        opt.step(loss)

    dist = torch.sqrt(x**2 + y**2).item()
    assert dist < 1e-2
