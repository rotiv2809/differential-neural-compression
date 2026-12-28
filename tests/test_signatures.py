import pytest


def test_exponential_signature():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.signatures import structural_signature

    s = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0], dtype=torch.float64)

    expected = torch.ones(3, dtype=s.dtype)

    torch.testing.assert_close(structural_signature(s), expected)


def test_rational_signature():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.signatures import structural_signature

    s = torch.tensor([1.0, 1.0, 2.0, 6.0, 24.0], dtype=torch.float64)

    expected = torch.tensor([2.0, 1.5, 4 / 3], dtype=s.dtype)

    torch.testing.assert_close(structural_signature(s), expected)


def test_reconstruction_roundtrip():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.signatures import (
        reconstruct_derivatives,
        structural_signature,
    )

    s = torch.tensor([1.0, 1.0, 2.0, 6.0, 24.0], dtype=torch.float64)

    M = structural_signature(s)
    reconstructed = reconstruct_derivatives(M, s[0], s[1])

    torch.testing.assert_close(reconstructed, s)


def test_taylor_eval():
    torch = pytest.importorskip("torch")
    from differential_neural_compression.signatures import taylor_eval

    s = torch.tensor([1.0, 1.0, 2.0, 6.0, 24.0], dtype=torch.float64)
    x = torch.tensor([0.0, 0.25, 0.5], dtype=s.dtype)

    expected = torch.tensor([1.0, 1.33203125, 1.9375], dtype=s.dtype)

    torch.testing.assert_close(taylor_eval(s, x), expected)
