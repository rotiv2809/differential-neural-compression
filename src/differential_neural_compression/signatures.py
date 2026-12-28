"""Signature definitions and numerically stable reconstruction."""

import torch


def derivative_ratios(s: torch.Tensor) -> torch.Tensor:
    s_1 = s[..., 1:]
    s_0 = s[..., :-1]
    return s_1/s_0


def structural_signature(s: torch.Tensor) -> torch.Tensor:
    r = derivative_ratios(s)
    r_1 = r[..., 1:]
    r_0 = r[..., :-1]
    return r_1/r_0


def reconstruct_derivatives(
    M: torch.Tensor,
    s0: torch.Tensor,
    s1: torch.Tensor
) -> torch.Tensor:
    
    r_0 = s1/s0
    r_0 = r_0.unsqueeze(-1)
    s0 = s0.unsqueeze(-1)
    r = torch.cumprod(M, dim=-1) * r_0
    r = torch.cat((r_0, r), dim=-1)
    d = torch.cumprod(r, dim=-1) * s0
    d = torch.cat((s0, d), dim=-1)

    return d


def taylor_eval(
    s: torch.Tensor,
    x: torch.Tensor,
    x0: float = 0.0
) -> torch.Tensor:

    n = s.size(-1)

    n_tensor = torch.arange(n, device=s.device)

    n_factorial = torch.cumprod(
        n_tensor.clamp_min(1),
        dim=-1,
        dtype=s.dtype
    )

    coefficients = s / n_factorial

    x_tensor = (x - x0).unsqueeze(-1) ** n_tensor

    estimator = coefficients * x_tensor

    return estimator.sum(dim=-1)
