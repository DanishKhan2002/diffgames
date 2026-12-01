#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 23:21:11 2026

@author: danish
"""

import torch
from diffgames.games import BilinearGame, QuadraticGame


def test_bilinear_game_1d():
    game = BilinearGame()
    x = torch.tensor([2.0])
    y = torch.tensor([3.0])
    assert torch.isclose(game(x, y), torch.tensor(6.0))


def test_quadratic_game_equilibrium_gradient_is_zero():
    game = QuadraticGame(mu=0.5)
    x = torch.tensor([0.0], requires_grad=True)
    y = torch.tensor([0.0], requires_grad=True)

    loss = game(x, y)
    loss.backward()

    assert torch.isclose(x.grad, torch.tensor([0.0]))
    assert torch.isclose(y.grad, torch.tensor([0.0]))