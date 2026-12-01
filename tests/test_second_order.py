#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 22:42:44 2026

@author: danish
"""

import torch
from diffgames.games import BilinearGame, QuadraticGame, DiracGAN
from diffgames.optim import SGA, HamiltonianGD


def test_sga_converges_on_bilinear():
    game = BilinearGame()
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = SGA([x], [y], lr=0.1, lam=1.0)

    for _ in range(100):
        opt.step(game(x, y))

    assert x.abs().item() < 1e-2
    assert y.abs().item() < 1e-2


def test_sga_converges_on_quadratic():
    game = QuadraticGame(mu=0.5)
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([-1.0], requires_grad=True)
    opt = SGA([x], [y], lr=0.1, lam=1.0)

    for _ in range(100):
        opt.step(game(x, y))

    assert x.abs().item() < 1e-2
    assert y.abs().item() < 1e-2


def test_sga_converges_on_dirac_gan():
    game = DiracGAN()
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = SGA([x], [y], lr=0.2, lam=1.0)

    for _ in range(200):
        opt.step(game(x, y))

    assert x.abs().item() < 0.05
    assert y.abs().item() < 0.05


def test_sga_handles_decoupled_game():
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = SGA([x], [y], lr=0.1, lam=0.5)

    for _ in range(50):
        loss = 0.5 * x.pow(2).sum() - 0.5 * y.pow(2).sum()
        opt.step(loss)

    assert x.abs().item() < 0.05
    assert y.abs().item() < 0.05


def test_hamiltonian_converges_on_bilinear():
    game = BilinearGame()
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = HamiltonianGD([x], [y], lr=0.1)

    for _ in range(100):
        opt.step(game(x, y))

    assert x.abs().item() < 1e-3
    assert y.abs().item() < 1e-3


def test_hamiltonian_converges_on_dirac_gan():
    game = DiracGAN()
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = HamiltonianGD([x], [y], lr=0.2)

    for _ in range(200):
        opt.step(game(x, y))

    assert x.abs().item() < 0.05
    assert y.abs().item() < 0.05