import math

import pytest

torch = pytest.importorskip("torch")

from experiments.synthetic.e01_analytical_signatures import (
    exponential_mixture,
    signature_value,
)


def test_hankel_determinant_identity_for_general_derivative_sequence():
    s = torch.tensor([2.0, -3.0, 5.0, 7.0], dtype=torch.float64)
    for n in range(2):
        matrix = torch.tensor(
            [[s[n], s[n + 1]], [s[n + 1], s[n + 2]]], dtype=s.dtype
        )
        m = s[n] * s[n + 2] / s[n + 1] ** 2
        torch.testing.assert_close(
            m - 1, torch.linalg.det(matrix) / s[n + 1] ** 2
        )


def test_pure_exponential_has_unit_signature():
    for n in range(8):
        s = torch.tensor([3.0 * 2.0**k for k in range(n, n + 3)], dtype=torch.float64)
        m, status = signature_value(s, 0)
        assert status == "defined"
        assert m == pytest.approx(1.0)


@pytest.mark.parametrize("q", [0.1, 0.5, 0.9, 0.999])
@pytest.mark.parametrize("amplitude_ratio", [0.1, 1.0, 10.0])
def test_positive_exponential_mixture_signature_and_determinant(q, amplitude_ratio):
    s = exponential_mixture(q, amplitude_ratio, order=6)
    for n in range(5):
        expected_m = 1.0 + (
            (1.0 - q) ** 2 * amplitude_ratio * q**n
        ) / (1.0 + q * amplitude_ratio * q**n) ** 2
        observed_m = s[n] * s[n + 2] / s[n + 1] ** 2
        torch.testing.assert_close(
            observed_m, torch.tensor(expected_m, dtype=torch.float64)
        )
        determinant = s[n] * s[n + 2] - s[n + 1] ** 2
        expected_det = amplitude_ratio * q**n * (1.0 - q) ** 2
        torch.testing.assert_close(
            determinant, torch.tensor(expected_det, dtype=torch.float64)
        )


@pytest.mark.parametrize("lam", [0.25, 1.0, 2.0])
def test_rational_signature_prediction(lam):
    derivatives = torch.tensor(
        [math.factorial(n) * lam**n for n in range(8)], dtype=torch.float64
    )
    for n in range(6):
        m = (
            derivatives[n]
            * derivatives[n + 2]
            / derivatives[n + 1] ** 2
        )
        assert m.item() == pytest.approx(1.0 + 1.0 / (n + 1))


@pytest.mark.parametrize("lam", [0.25, 1.0, 2.0])
def test_logarithm_signature_prediction(lam):
    derivatives = torch.tensor(
        [0.0]
        + [
            (-1.0) ** (n - 1) * math.factorial(n - 1) * lam**n
            for n in range(1, 9)
        ],
        dtype=torch.float64,
    )
    for n in range(1, 7):
        m = (
            derivatives[n]
            * derivatives[n + 2]
            / derivatives[n + 1] ** 2
        )
        assert m.item() == pytest.approx(1.0 + 1.0 / n)


def test_exact_and_near_zero_signature_denominators_are_not_regularized():
    exact, exact_status = signature_value(
        torch.tensor([1.0, 0.0, 2.0], dtype=torch.float64), 0
    )
    near, near_status = signature_value(
        torch.tensor([1.0, 1e-14, 2.0], dtype=torch.float64), 0
    )
    assert exact is None
    assert exact_status == "exact_zero"
    assert near is None
    assert near_status == "near_zero"


def test_opposite_sign_exponentials_create_zero_and_sign_change():
    q = 0.5
    amplitude_b = -4.0
    s = torch.tensor(
        [1.0 + amplitude_b * q**n for n in range(5)], dtype=torch.float64
    )
    assert s[2].item() == 0.0
    assert s[3].item() > 0.0
    assert signature_value(s, 1) == (None, "exact_zero")


@pytest.mark.parametrize(
    ("function_name", "x0", "derivatives", "expected_status"),
    [
        ("sin", 0.0, [0.0, 1.0, 0.0, -1.0], "defined"),
        ("cos", 0.0, [1.0, 0.0, -1.0, 0.0], "exact_zero"),
        ("sin", math.pi / 2, [1.0, 0.0, -1.0, 0.0], "exact_zero"),
        ("cos", math.pi / 2, [0.0, -1.0, 0.0, 1.0], "defined"),
    ],
)
def test_sine_and_cosine_at_distinct_expansion_points(
    function_name, x0, derivatives, expected_status
):
    derivatives = torch.tensor(derivatives, dtype=torch.float64)
    _, status = signature_value(derivatives, 0)
    assert status == expected_status

    if function_name == "sin" and x0 == 0.0:
        _, second_status = signature_value(derivatives, 1)
        assert second_status == "exact_zero"


def test_nonfinite_derivatives_are_reported_as_overflow():
    _, status = signature_value(
        torch.tensor([1.0, float("inf"), 2.0], dtype=torch.float64), 0
    )
    assert status == "overflow"
