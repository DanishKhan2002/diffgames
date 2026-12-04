import torch
from diffgames import SimGDA


def test_simgda_bilinear_step():
    x = torch.tensor([1.0], requires_grad=True)
    y = torch.tensor([1.0], requires_grad=True)

    opt = SimGDA([x], [y], lr=0.1)
    loss = opt.step(lambda: x * y)

    assert not loss.requires_grad
    assert torch.isclose(loss, torch.tensor([1.0]))
    assert torch.isclose(x, torch.tensor([0.9]))
    assert torch.isclose(y, torch.tensor([1.1]))