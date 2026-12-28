import pytest


def test_gelu_derivatives_match_autograd():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.activations import (
        gelu,
        gelu_prime,
        gelu_second,
        gelu_third,
    )

    x = torch.tensor([-2.0, 0.0, 1.0, 2.0], dtype=torch.float64, requires_grad=True)

    first = torch.autograd.grad(gelu(x).sum(), x, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), x, create_graph=True)[0]
    third = torch.autograd.grad(second.sum(), x)[0]

    torch.testing.assert_close(first, gelu_prime(x))
    torch.testing.assert_close(second, gelu_second(x))
    torch.testing.assert_close(third, gelu_third(x))
