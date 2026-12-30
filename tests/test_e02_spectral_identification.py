import pytest

torch = pytest.importorskip("torch")

from experiments.synthetic.e02_spectral_identification import (
    analytic_derivatives,
    anchor_derivative_nonlinear_fit,
    direct_nonlinear_fit,
    matrix_pencil,
    minimal_prony_explicit,
    minimal_prony_linear,
    overdetermined_prony,
    signature_equivalence_control,
    signature_nonlinear_fit,
    variable_projection_fit,
)


def _known_sequence(order=15):
    return analytic_derivatives(1.3, 0.7, 1.7, 0.51, order)


def _assert_matches_truth(fit, atol=1e-7):
    assert fit.valid_solution, (fit.method, fit.status, fit.message)
    modes, amplitudes = fit.ordered()
    torch.testing.assert_close(
        torch.tensor(modes, dtype=torch.float64),
        torch.tensor([1.7, 0.51], dtype=torch.float64),
        atol=atol,
        rtol=atol,
    )
    torch.testing.assert_close(
        torch.tensor(amplitudes, dtype=torch.float64),
        torch.tensor([1.3, 0.7], dtype=torch.float64),
        atol=atol,
        rtol=atol,
    )


def test_analytic_derivatives_are_raw_float64_values():
    actual = analytic_derivatives(1.3, 0.7, 1.7, 0.51, 3)
    expected = torch.tensor(
        [
            2.0,
            1.3 * 1.7 + 0.7 * 0.51,
            1.3 * 1.7**2 + 0.7 * 0.51**2,
            1.3 * 1.7**3 + 0.7 * 0.51**3,
        ],
        dtype=torch.float64,
    )
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected)


def test_minimal_prony_explicit_and_linear_system_agree():
    observations = _known_sequence(3)
    explicit = minimal_prony_explicit(observations)
    linear = minimal_prony_linear(observations)
    _assert_matches_truth(explicit)
    _assert_matches_truth(linear)
    torch.testing.assert_close(
        torch.tensor((*explicit.ordered()[0], *explicit.ordered()[1])),
        torch.tensor((*linear.ordered()[0], *linear.ordered()[1])),
    )


def test_prony_reports_singular_denominator_and_negative_discriminant():
    singular = minimal_prony_explicit(
        torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    )
    negative = minimal_prony_explicit(
        torch.tensor([1.0, 0.0, -1.0, 0.0], dtype=torch.float64)
    )
    assert singular.status == "singular_denominator"
    assert negative.status == "negative_discriminant"


def test_overdetermined_prony_and_matrix_pencil_recover_clean_modes():
    observations = _known_sequence(15)
    overdetermined = overdetermined_prony(observations)
    pencil, diagnostics = matrix_pencil(observations)
    _assert_matches_truth(overdetermined, atol=1e-6)
    _assert_matches_truth(pencil, atol=1e-6)
    assert diagnostics["hankel_shape"] == "8x8"
    assert len(diagnostics["hankel_singular_values"].split(",")) > 2
    assert diagnostics["hankel_condition_rank2"] > 1


def test_signature_anchors_reconstruct_first_four_and_match_minimal_prony():
    observations = _known_sequence(15)
    s0, s1 = observations[:2]
    m0 = s0 * observations[2] / s1**2
    m1 = s1 * observations[3] / observations[2] ** 2
    s2_recovered = m0 * s1**2 / s0
    s3_recovered = m1 * s2_recovered**2 / s1
    torch.testing.assert_close(
        torch.stack((s2_recovered, s3_recovered)), observations[2:4]
    )

    original = minimal_prony_explicit(observations[:4])
    equivalent = signature_equivalence_control(observations)
    _assert_matches_truth(equivalent)
    torch.testing.assert_close(
        torch.tensor((*original.ordered()[0], *original.ordered()[1])),
        torch.tensor((*equivalent.ordered()[0], *equivalent.ordered()[1])),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "fit_function",
    [
        direct_nonlinear_fit,
        variable_projection_fit,
        signature_nonlinear_fit,
        anchor_derivative_nonlinear_fit,
    ],
)
def test_nonlinear_methods_recover_clean_mixture(fit_function):
    _assert_matches_truth(fit_function(_known_sequence(15)), atol=1e-5)


def test_direct_fit_global_scaling_uses_equivalent_amplitude_bounds():
    observations = _known_sequence(15)
    scale = torch.max(torch.abs(observations)).item()
    baseline = direct_nonlinear_fit(observations)
    scaled = direct_nonlinear_fit(observations / scale, amplitude_scale=scale)
    assert baseline.valid_solution
    assert scaled.valid_solution
    baseline_modes, baseline_amplitudes = baseline.ordered()
    scaled_modes, scaled_amplitudes = scaled.ordered()
    torch.testing.assert_close(
        torch.tensor(scaled_modes, dtype=torch.float64),
        torch.tensor(baseline_modes, dtype=torch.float64),
        atol=1e-8,
        rtol=1e-8,
    )
    torch.testing.assert_close(
        torch.tensor(scaled_amplitudes, dtype=torch.float64) * scale,
        torch.tensor(baseline_amplitudes, dtype=torch.float64),
        atol=1e-8,
        rtol=1e-8,
    )
