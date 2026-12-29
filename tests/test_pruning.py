import torch

from differential_neural_compression.activations import gelu
from differential_neural_compression.models import TeacherMLP
from differential_neural_compression.pruning import prune_mlp


def test_prune_equivalence():
    torch.manual_seed(0)
    teacher = TeacherMLP(4, 24, 3)
    keep_indices = torch.arange(12)
    student = prune_mlp(teacher, keep_indices)

    x = torch.randn(5, 4)

    with torch.no_grad():
        w1 = teacher.l1.weight[keep_indices, :]
        b1 = teacher.l1.bias[keep_indices]
        w2 = teacher.l2.weight[:, keep_indices]
        b2 = teacher.l2.bias

        h = gelu(x @ w1.T + b1)
        expected = h @ w2.T + b2
        actual = student(x)

    max_diff = (actual - expected).abs().max().item()
    assert max_diff < 1e-5, (
        f"Student difere do teacher mascarado: max_diff={max_diff:.3e}"
    )
