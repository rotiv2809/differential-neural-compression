"""Structured pruning and mask selection."""

import torch
from torch import nn
from differential_neural_compression.models import TeacherMLP

def prune_mlp(
    teacher: TeacherMLP,
    keep_indices: torch.Tensor
) -> TeacherMLP:
    s1_in = teacher.l1.in_features
    s1_out = teacher.l1.out_features
    s2_out = teacher.l2.out_features

    student = TeacherMLP(s1_in, keep_indices.numel(), s2_out)
    student = student.to(device=teacher.l1.weight.device, dtype=teacher.l1.weight.dtype)

    with torch.no_grad():
        student.l1.weight.copy_(teacher.l1.weight[keep_indices, :])
        student.l1.bias.copy_(teacher.l1.bias[keep_indices])
        student.l2.weight.copy_(teacher.l2.weight[:, keep_indices])
        student.l2.bias.copy_(teacher.l2.bias)

    return student








