import math
import torch
from diffgames.games import (
    ZeroSumGame,
    BilinearGame,
    QuadraticGame,
    DiracGAN,
    Forsaken,
)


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


def test_dirac_gan_equilibrium():
    game = DiracGAN()
    assert isinstance(game, ZeroSumGame)

    x = torch.tensor([0.0], requires_grad=True)
    y = torch.tensor([0.0], requires_grad=True)

    loss = game(x, y)
    assert torch.allclose(loss, torch.tensor(-2.0 * math.log(2.0)), atol=1e-6)

    loss.backward()
    assert torch.allclose(x.grad, torch.zeros_like(x), atol=1e-6)
    assert torch.allclose(y.grad, torch.zeros_like(y), atol=1e-6)


def test_dirac_gan_nonzero_grad_away_from_equilibrium():
    game = DiracGAN()
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)

    game(x, y).backward()
    assert x.grad.abs().item() > 0.1
    assert y.grad.abs().item() > 0.1


def test_forsaken_equilibrium():
    game = Forsaken()
    assert isinstance(game, ZeroSumGame)

    x = torch.tensor([0.07803], requires_grad=True)
    y = torch.tensor([0.41193], requires_grad=True)

    loss = game(x, y)
    loss.backward()

    assert x.grad.abs().item() < 1e-4
    assert y.grad.abs().item() < 1e-4


def test_forsaken_origin_gradients():
    game = Forsaken()
    x = torch.tensor([0.0], requires_grad=True)
    y = torch.tensor([0.0], requires_grad=True)

    game(x, y).backward()
    assert torch.allclose(x.grad, torch.tensor([-0.45]), atol=1e-6)
    assert torch.allclose(y.grad, torch.tensor([0.0]), atol=1e-6)