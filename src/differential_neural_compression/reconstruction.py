"""Ridge and derivative-aware reconstruction objectives."""

import torch

from differential_neural_compression.activations import gelu
from differential_neural_compression.models import TeacherMLP


def build_A0(student: TeacherMLP, calib_x: torch.Tensor) -> torch.Tensor:
    """A0 = gelu(calib_x @ W1.T + b1), shape (N, h)."""
    return gelu(student.l1(calib_x))


def build_B0(teacher: TeacherMLP, calib_x: torch.Tensor) -> torch.Tensor:
    """B0 = teacher(calib_x) - teacher.l2.bias, shape (N, p)."""
    return teacher(calib_x) - teacher.l2.bias


def ridge_reconstruction(
    A: torch.Tensor, Y: torch.Tensor, W0: torch.Tensor, lam: float = 0.01
) -> torch.Tensor:
    """Solve min_W ||A @ W - Y||_F^2 + lam * ||W - W0||_F^2."""
    if lam <= 0:
        raise ValueError("lam must be positive")

    gram = A.T @ A
    identity = torch.eye(A.size(-1), dtype=A.dtype, device=A.device)
    right_hand_side = A.T @ Y + lam * W0
    return torch.linalg.solve(gram + lam * identity, right_hand_side)


def reconstruct_l2(
    student: TeacherMLP,
    teacher: TeacherMLP,
    calib_x: torch.Tensor,
    lambda_: float,
) -> None:
    """Build A0 and B0, solve for W and copy W.T into student.l2.weight."""
    with torch.no_grad():
        A0 = build_A0(student, calib_x)
        B0 = build_B0(teacher, calib_x)
        W0 = student.l2.weight.T
        W = ridge_reconstruction(A0, B0, W0, lambda_)
        student.l2.weight.copy_(W.T)
