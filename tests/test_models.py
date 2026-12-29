import pytest


def test_output_shape():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.models import TeacherMLP

    model = TeacherMLP(4, 24, 3)
    x = torch.randn(1024, 4)

    assert model(x).shape == (1024, 3)


def test_single_sample():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.models import TeacherMLP

    model = TeacherMLP(4, 24, 3)
    x = torch.randn(1, 4)

    assert model(x).shape == (1, 3)


def test_forward_equivalence():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from differential_neural_compression.models import TeacherMLP

    torch.manual_seed(42)
    model = TeacherMLP().double()
    x = torch.randn(10, 4, dtype=torch.float64)

    z = x @ model.l1.weight.T + model.l1.bias
    h = F.gelu(z, approximate="none")
    expected = h @ model.l2.weight.T + model.l2.bias

    torch.testing.assert_close(model(x), expected)
