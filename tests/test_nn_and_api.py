#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 12:23:27 2026

@author: danish
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffgames import (
    ConsensusOptimization,
    Extragradient,
    GameOptimizer,
    HamiltonianGD,
    OGDA,
    SGA,
    SimGDA,
)

ALL_OPTIMIZERS = [
    SimGDA,
    Extragradient,
    OGDA,
    ConsensusOptimization,
    SGA,
    HamiltonianGD,
]


def _make_gan_modules(device: torch.device | str = "cpu"):
    torch.manual_seed(42)
    gen = nn.Sequential(
        nn.Linear(4, 8),
        nn.Tanh(),
        nn.Linear(8, 2),
    ).to(device)
    disc = nn.Sequential(
        nn.Linear(2, 8),
        nn.Tanh(),
        nn.Linear(8, 1),
    ).to(device)
    return gen, disc


def _gan_objective(gen: nn.Module, disc: nn.Module, real: torch.Tensor, z: torch.Tensor):
    # Standard non-saturating / minimax GAN objective:
    # min_G max_D E[log(sigmoid(D(real)))] + E[log(1 - sigmoid(D(G(z))))]
    fake = gen(z)
    real_term = -F.softplus(-disc(real)).mean()
    fake_term = -F.softplus(disc(fake)).mean()
    return real_term + fake_term


@pytest.mark.parametrize("opt_cls", ALL_OPTIMIZERS)
def test_optimizer_inherits_base_class(opt_cls):
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)
    opt = opt_cls([x], [y], lr=1e-2)
    assert isinstance(opt, GameOptimizer)


@pytest.mark.parametrize("opt_cls", ALL_OPTIMIZERS)
def test_nn_module_min_max_training(opt_cls):
    gen, disc = _make_gan_modules()
    init_gen = [p.detach().clone() for p in gen.parameters()]
    init_disc = [p.detach().clone() for p in disc.parameters()]

    opt = opt_cls(gen.parameters(), disc.parameters(), lr=1e-2)

    torch.manual_seed(0)
    real = torch.randn(16, 2)
    z = torch.randn(16, 4)

    for _ in range(5):
        loss = opt.step(lambda: _gan_objective(gen, disc, real, z))
        assert not loss.requires_grad
        assert torch.isfinite(loss)

    for p in list(gen.parameters()) + list(disc.parameters()):
        assert torch.all(torch.isfinite(p))

    assert any(not torch.allclose(p, p0) for p, p0 in zip(gen.parameters(), init_gen))
    assert any(not torch.allclose(p, p0) for p, p0 in zip(disc.parameters(), init_disc))


@pytest.mark.parametrize("opt_cls", ALL_OPTIMIZERS)
def test_frozen_parameters_are_not_updated(opt_cls):
    gen, disc = _make_gan_modules()

    # Freeze the first linear layer of the generator
    for p in gen[0].parameters():
        p.requires_grad = False

    frozen_before = [p.detach().clone() for p in gen[0].parameters()]
    active_before = [p.detach().clone() for p in gen[2].parameters()]

    opt = opt_cls(gen.parameters(), disc.parameters(), lr=1e-2)

    torch.manual_seed(0)
    real = torch.randn(16, 2)
    z = torch.randn(16, 4)

    loss = opt.step(lambda: _gan_objective(gen, disc, real, z))
    assert torch.isfinite(loss)

    for p, p0 in zip(gen[0].parameters(), frozen_before):
        assert torch.equal(p, p0)

    assert any(
        not torch.allclose(p, p0) for p, p0 in zip(gen[2].parameters(), active_before)
    )


@pytest.mark.parametrize("opt_cls", ALL_OPTIMIZERS)
def test_unused_parameter_does_not_crash(opt_cls):
    x = torch.tensor([1.0], requires_grad=True)
    x_unused = torch.tensor([5.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)

    opt = opt_cls([x, x_unused], [y], lr=0.1)
    loss = opt.step(lambda: x * y)

    assert torch.isfinite(loss)
    assert torch.equal(x_unused, torch.tensor([5.0]))


@pytest.mark.parametrize("opt_cls", ALL_OPTIMIZERS)
def test_linear_objective_zero_second_derivatives(opt_cls):
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)

    opt = opt_cls([x], [y], lr=0.1)
    loss = opt.step(lambda: 2.0 * x + 3.0 * y)

    assert torch.isfinite(loss)
    assert torch.isfinite(x) and torch.isfinite(y)


@pytest.mark.parametrize("opt_cls", ALL_OPTIMIZERS)
def test_float64_precision_preserved(opt_cls):
    x = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)

    opt = opt_cls([x], [y], lr=0.1)
    loss = opt.step(lambda: x * y)

    assert x.dtype == torch.float64
    assert y.dtype == torch.float64
    assert loss.dtype == torch.float64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("opt_cls", ALL_OPTIMIZERS)
def test_gpu_support_if_available(opt_cls):
    device = torch.device("cuda")
    gen, disc = _make_gan_modules(device=device)
    opt = opt_cls(gen.parameters(), disc.parameters(), lr=1e-2)

    real = torch.randn(16, 2, device=device)
    z = torch.randn(16, 4, device=device)

    loss = opt.step(lambda: _gan_objective(gen, disc, real, z))
    assert loss.device.type == "cuda"
    assert torch.isfinite(loss)


def test_validation_errors():
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)

    with pytest.raises(ValueError):
        SimGDA([x], [y], lr=-0.1)

    with pytest.raises(TypeError):
        SimGDA(x, [y])

    with pytest.raises(ValueError):
        SimGDA([], [y])

    with pytest.raises(ValueError):
        SimGDA([x], [x])

    with pytest.raises(ValueError):
        ConsensusOptimization([x], [y], gamma=-1.0)

    with pytest.raises(ValueError):
        SGA([x], [y], lam=-1.0)

    opt = SimGDA([x], [y])
    with pytest.raises(ValueError):
        opt.step(lambda: torch.tensor([1.0, 2.0]))