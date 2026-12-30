"""Evaluation metrics and held-out comparisons."""

import torch


def relative_mse(y_student: torch.Tensor, y_teacher: torch.Tensor) -> torch.Tensor:
    denominator = y_teacher.pow(2).sum()
    if denominator == torch.zeros_like(denominator):
        raise ValueError("y_teacher is all zeros")
    else:
        mse = (y_student - y_teacher).pow(2).sum() / denominator
        return mse
