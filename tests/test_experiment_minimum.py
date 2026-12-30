import torch

from differential_neural_compression.metrics import relative_mse
from differential_neural_compression.models import TeacherMLP
from differential_neural_compression.pruning import prune_mlp


def test_minimum_experiment():
    torch.manual_seed(42)
    teacher = TeacherMLP(4, 24, 3)

    test = torch.randn(256, 4)

    keep_indices = torch.arange(12)
    student = prune_mlp(teacher, keep_indices)

    with torch.no_grad():
        y_teacher = teacher(test)
        y_student = student(test)

    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())
    error = relative_mse(y_student, y_teacher)

    print(f"teacher params: {teacher_params}")
    print(f"student params: {student_params}")
    print(f"relative_mse (test, before recovery): {error.item():.6f}")

    assert teacher_params == 195
    assert student_params == 99
    assert error > 0
