import math

import torch

# Activation functions and their analytic derivatives.


def normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def normal_pdf(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x**2) / math.sqrt(2.0 * torch.pi)


def gelu(x: torch.Tensor) -> torch.Tensor:
    return x * normal_cdf(x)


def gelu_prime(x: torch.Tensor) -> torch.Tensor:
    return normal_cdf(x) + x * normal_pdf(x)


def gelu_second(x: torch.Tensor) -> torch.Tensor:
    return (2 - x**2) * normal_pdf(x)


def gelu_third(x: torch.Tensor) -> torch.Tensor:
    return (x**3 - 4 * x) * normal_pdf(x)
