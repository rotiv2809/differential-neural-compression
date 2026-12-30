import math

import numpy as np
import pytest

from differential_neural_compression.signature_families import (
    evaluate_signature_family,
    family_parameter_count,
    reconstruct_taylor_coefficients,
    signature_atoms,
    signatures_from_taylor_coefficients,
)
from experiments.synthetic.e03_heterogeneous_signatures import (
    _pade_degrees,
    build_marginal_comparisons,
    build_targets,
    raw_derivatives_from_coefficients,
)


def test_atom_families_cover_zero_order_signed_rho_and_zero_rho():
    orders = np.arange(4, dtype=np.int64)
    np.testing.assert_allclose(
        signature_atoms(orders, "algebraic", np.array([0.2, 1.0])),
        [[0.2, 0.1, 0.2 / 3, 0.05]],
    )
    np.testing.assert_allclose(
        signature_atoms(orders, "geometric", np.array([-0.2, -0.5])),
        [[-0.2, 0.1, -0.05, 0.025]],
    )
    np.testing.assert_allclose(
        signature_atoms(orders, "geometric", np.array([0.3, 0.0])),
        [[0.3, 0.0, 0.0, 0.0]],
    )
    np.testing.assert_allclose(
        signature_atoms(orders, "mixed", np.array([0.4, 0.0, 0.7])),
        [[0.4, 0.0, 0.0, 0.0]],
    )
    np.testing.assert_allclose(
        signature_atoms(orders, "shifted_mixed", np.array([0.2, 0.0, 1.0, 2.0])),
        [[0.1, 0.0, 0.0, 0.0]],
    )


@pytest.mark.parametrize(
    ("family", "atom_count", "atom_parameters"),
    [
        ("algebraic", 2, 2),
        ("geometric", 2, 2),
        ("mixed", 2, 3),
        ("shifted_mixed", 2, 4),
    ],
)
def test_parameter_counts_remove_inactive_family_parameters(
    family, atom_count, atom_parameters
):
    free = family_parameter_count(family, atom_count)
    assert free == atom_count * atom_parameters
    assert family_parameter_count(family, atom_count, include_anchors=True) == free + 2


def test_invalid_family_parameters_are_rejected():
    with pytest.raises(ValueError, match="alpha must be positive"):
        signature_atoms(np.arange(2), "algebraic", np.array([0.1, 0.0]))
    with pytest.raises(ValueError, match="gamma must be positive"):
        signature_atoms(np.arange(2), "shifted_mixed", np.array([0.1, 0.2, 1.0, 0.0]))
    with pytest.raises(ValueError, match="atom_count"):
        family_parameter_count("geometric", 4)


def test_coefficient_signature_matches_raw_derivative_definition():
    coefficients = np.array([1.7, -0.4, 0.2, -0.03, 0.005], dtype=np.float64)
    raw = raw_derivatives_from_coefficients(coefficients)
    points = signatures_from_taylor_coefficients(coefficients)
    for point in points:
        n = point.order
        expected = raw[n] * raw[n + 2] / raw[n + 1] ** 2
        assert point.status == "defined"
        assert point.value == pytest.approx(expected, rel=1e-13, abs=1e-13)


def test_stable_coefficient_recurrence_round_trips_without_factorials():
    orders = np.arange(80, dtype=np.int64)
    signatures = evaluate_signature_family(orders, "mixed", np.array([0.02, 0.35, 0.8]))
    original = reconstruct_taylor_coefficients(signatures, 1.2, 0.25, 81)
    assert original.status == "complete"
    assert np.isfinite(original.coefficients).all()

    extracted = signatures_from_taylor_coefficients(original.coefficients)
    assert all(point.status == "defined" for point in extracted)
    recovered = reconstruct_taylor_coefficients(
        np.array([point.value for point in extracted]),
        original.coefficients[0],
        original.coefficients[1],
        81,
    )
    assert recovered.status == "complete"
    np.testing.assert_allclose(
        recovered.coefficients, original.coefficients, rtol=2e-13, atol=0.0
    )


def test_local_signature_diagnostics_report_zeros_instability_and_sign_changes():
    exact = signatures_from_taylor_coefficients(np.array([1.0, 0.0, 2.0]))
    assert exact[0].value is None
    assert exact[0].status == "exact_zero_denominator"

    near = signatures_from_taylor_coefficients(np.array([1.0, 1e-14, 2.0]))
    assert near[0].status == "ill_conditioned_denominator"
    assert near[0].value is not None

    sign_change = signatures_from_taylor_coefficients(np.array([1.0, -1.0, 1.0]))
    assert sign_change[0].sign_change

    nonfinite = signatures_from_taylor_coefficients(np.array([1.0, np.inf, 2.0]))
    assert nonfinite[0].status == "nonfinite_input"
    assert nonfinite[0].value is None


def test_zero_anchors_and_zero_signature_do_not_silently_reconstruct():
    assert (
        reconstruct_taylor_coefficients(np.ones(3), 0.0, 1.0, 4).status
        == "zero_initial_anchor"
    )
    assert (
        reconstruct_taylor_coefficients(np.ones(3), 1.0, 0.0, 4).status
        == "zero_first_anchor"
    )
    zero_signature = reconstruct_taylor_coefficients(
        np.array([0.0, 1.0, 1.0]), 1.0, 1.0, 4
    )
    assert zero_signature.status == "exact_zero_reconstructed_coefficient"
    assert zero_signature.first_failure_order == 2


def test_analytical_controls_have_expected_exact_signatures_and_anchors():
    targets = {target.target_id: target for target in build_targets()}

    rational = signatures_from_taylor_coefficients(
        targets["control_reciprocal_rational"].coefficients
    )
    for point in rational[:6]:
        assert point.value == pytest.approx(1.0 + 1.0 / (point.order + 1))

    negative_fraction = signatures_from_taylor_coefficients(
        targets["control_negative_fractional_power"].coefficients
    )
    for point in negative_fraction[:6]:
        n = point.order
        assert point.value == pytest.approx((0.7 + n + 1.0) / (0.7 + n))

    positive_fraction = signatures_from_taylor_coefficients(
        targets["control_positive_fractional_power"].coefficients
    )
    for point in positive_fraction[:6]:
        n = point.order
        assert point.value == pytest.approx((1.7 - n - 1.0) / (1.7 - n))

    shifted_log = signatures_from_taylor_coefficients(
        targets["control_shifted_logarithm"].coefficients
    )
    assert shifted_log[0].value == pytest.approx(-2.0)
    for point in shifted_log[1:6]:
        assert point.value == pytest.approx(1.0 + 1.0 / point.order)

    unshifted = targets["diagnostic_unshifted_logarithm"]
    unshifted_signatures = signatures_from_taylor_coefficients(unshifted.coefficients)
    assert unshifted.coefficients[0] == 0.0
    assert unshifted_signatures[0].value == pytest.approx(0.0)
    assert (
        reconstruct_taylor_coefficients(
            np.array(
                [
                    point.value
                    for point in unshifted_signatures
                    if point.value is not None
                ]
            ),
            unshifted.coefficients[0],
            unshifted.coefficients[1],
            8,
        ).status
        == "zero_initial_anchor"
    )


def test_raw_derivative_controls_and_signature_generated_references():
    targets = {target.target_id: target for target in build_targets()}
    order = np.arange(10)

    exponential = raw_derivatives_from_coefficients(
        targets["control_pure_exponential"].coefficients[:10]
    )
    np.testing.assert_allclose(exponential, 1.3 * 0.7**order, rtol=1e-14)
    exponential_signatures = signatures_from_taylor_coefficients(
        targets["control_pure_exponential"].coefficients
    )
    assert all(
        point.value == pytest.approx(1.0) for point in exponential_signatures[:8]
    )

    rational = raw_derivatives_from_coefficients(
        targets["control_reciprocal_rational"].coefficients[:10]
    )
    rational_expected = np.asarray(
        [math.factorial(n) * 0.4**n for n in order], dtype=np.float64
    )
    np.testing.assert_allclose(rational, rational_expected, rtol=1e-14, atol=0.0)

    negative_power = raw_derivatives_from_coefficients(
        targets["control_negative_fractional_power"].coefficients[:10]
    )
    positive_power = raw_derivatives_from_coefficients(
        targets["control_positive_fractional_power"].coefficients[:10]
    )
    negative_expected = np.asarray(
        [0.4**n * math.prod(0.7 + j for j in range(n)) for n in order]
    )
    positive_expected = np.asarray(
        [0.4**n * math.prod(1.7 - j for j in range(n)) for n in order]
    )
    np.testing.assert_allclose(negative_power, negative_expected, rtol=1e-14)
    np.testing.assert_allclose(positive_power, positive_expected, rtol=1e-14)

    shifted_log = raw_derivatives_from_coefficients(
        targets["control_shifted_logarithm"].coefficients[:10]
    )
    unshifted_log = raw_derivatives_from_coefficients(
        targets["diagnostic_unshifted_logarithm"].coefficients[:10]
    )
    log_expected = np.asarray(
        [
            2.0 if n == 0 else (-1.0) ** (n - 1) * math.factorial(n - 1) * 0.4**n
            for n in order
        ]
    )
    np.testing.assert_allclose(shifted_log, log_expected, rtol=1e-14)
    np.testing.assert_allclose(
        unshifted_log,
        np.where(order == 0, 0.0, log_expected),
        rtol=1e-14,
    )

    generated = [
        target for target in targets.values() if target.generated_from_signature
    ]
    assert len(generated) == 3
    assert all(
        target.reference_validation_error is not None
        and target.reference_validation_error <= 1e-12
        for target in generated
    )


def test_pade_degree_rule_is_fixed_by_observation_budget():
    assert _pade_degrees(8) == (3, 4)
    assert _pade_degrees(16) == (7, 8)


def test_marginal_comparisons_keep_both_matched_objectives():
    rows = []
    for method in ("signature_space", "coefficient_space"):
        for family in ("mixed", "shifted_mixed"):
            for atom_count in (1, 2, 3):
                rows.append(
                    {
                        "method": method,
                        "family": family,
                        "atom_count": atom_count,
                        "target_id": "target",
                        "N": 8,
                        "noise_model": "clean",
                        "sigma": 0.0,
                        "seed": -1,
                        "interpolation_relative_l2_error": 0.1 / atom_count,
                        "total_representation_parameter_count": (
                            2 + atom_count * (3 if family == "mixed" else 4)
                        ),
                        "valid_solution": True,
                    }
                )
    comparisons = build_marginal_comparisons(rows)
    assert len(comparisons) == 14
    assert {row["method"] for row in comparisons} == {
        "signature_space",
        "coefficient_space",
    }
    assert all(row["finite_pair"] for row in comparisons)
