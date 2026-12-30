import pytest


def test_ridge_reconstruction_satisfies_normal_equation():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.reconstruction import ridge_reconstruction

    A = torch.tensor([[1.0, 0.5], [0.2, 1.0], [1.5, -0.5]], dtype=torch.float64)
    Y = torch.tensor([[1.0], [2.0], [-1.0]], dtype=torch.float64)
    W0 = torch.tensor([[0.3], [-0.2]], dtype=torch.float64)
    lam = 0.4

    W = ridge_reconstruction(A, Y, W0, lam)
    gradient = A.T @ (A @ W - Y) + lam * (W - W0)

    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)


def test_ridge_reconstruction_requires_positive_regularization():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.reconstruction import ridge_reconstruction

    with pytest.raises(ValueError, match="lam must be positive"):
        ridge_reconstruction(torch.eye(2), torch.ones(2, 1), torch.zeros(2, 1), 0)


def test_reconstruct_l2_reduces_calibration_error():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.models import TeacherMLP
    from differential_neural_compression.pruning import prune_mlp
    from differential_neural_compression.reconstruction import reconstruct_l2

    torch.manual_seed(4)
    teacher = TeacherMLP(4, 12, 3).double()
    student = prune_mlp(teacher, torch.arange(6))
    calib_x = torch.randn(64, 4, dtype=torch.float64)
    target = teacher(calib_x)
    initial_error = torch.mean((student(calib_x) - target) ** 2)

    reconstruct_l2(student, teacher, calib_x, lambda_=0.01)

    final_error = torch.mean((student(calib_x) - target) ** 2)
    assert final_error < initial_error
