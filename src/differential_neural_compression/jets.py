"""Analytic directional jets for GELU MLPs."""

import torch

from differential_neural_compression.activations import (
    gelu,
    gelu_prime,
    gelu_second,
    gelu_third,
)
from differential_neural_compression.models import TeacherMLP


def hidden_jets(
    model: TeacherMLP,
    x: torch.Tensor,
    direction: torch.Tensor,
    max_order: int = 3,
) -> tuple[torch.Tensor, ...]:

    if not 0 <= max_order <= 3:
        raise ValueError("max_order must be between 0 and 3")

    z = model.l1(x)
    v = direction @ model.l1.weight.T

    derivatives = (
        gelu,
        gelu_prime,
        gelu_second,
        gelu_third,
    )

    return tuple(derivatives[n](z) * v**n for n in range(max_order + 1))


def extract_jet(
    model: TeacherMLP,
    x: torch.Tensor,
    direction: torch.Tensor,
    max_order: int = 3,
) -> tuple[torch.Tensor, ...]:

    hidden = hidden_jets(model, x, direction, max_order)

    outputs = [model.l2(hidden[0])]

    for h in hidden[1:]:
        outputs.append(h @ model.l2.weight.T)

    return tuple(outputs)
