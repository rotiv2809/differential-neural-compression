import math
from pathlib import Path

import numpy as np
import pytest

from differential_neural_compression.structural_descriptors import (
    DescriptorResult,
    derivative_descriptors,
    greedy_sparse_bases,
    normalized_function_values,
)
from experiments.synthetic.e03b_structural_similarity import (
    CALIBRATION_GRID,
    EVALUATION_GRID,
    FAMILY_LABELS,
    VALUE_DESCRIPTOR_GRID,
    FunctionSpec,
    _anchor_alignment,
    _classification,
    _transfer_for_pair,
    build_dataset,
    build_dictionary,
    compute_descriptors,
    fit_standardizer,
    resolve_output_dir,
)


def _exponential_jet(amplitude, rate):
    return np.asarray([amplitude * rate**n for n in range(12)], dtype=np.float64)


def test_signature_and_canonical_taylor_descriptors_are_scale_invariant():
    original = _exponential_jet(1.7, 0.4)
    transformed = _exponential_jet(3.2, 1.3)
    base_descriptors = derivative_descriptors(original)
    transformed_descriptors = derivative_descriptors(transformed)

    for descriptor in ("D3", "D5"):
        assert base_descriptors[descriptor].status == "ok"
        assert transformed_descriptors[descriptor].status == "ok"
        np.testing.assert_allclose(
            base_descriptors[descriptor].values,
            transformed_descriptors[descriptor].values,
            rtol=2e-13,
            atol=2e-13,
        )

    np.testing.assert_allclose(
        transformed_descriptors["D2"].values,
        1.3 / 0.4 * base_descriptors["D2"].values,
    )


def test_distinct_exponentials_share_signature_but_not_function_values():
    slow = _exponential_jet(1.0, 0.4)
    fast = _exponential_jet(1.0, 1.3)
    slow_descriptors = derivative_descriptors(slow)
    fast_descriptors = derivative_descriptors(fast)

    np.testing.assert_allclose(slow_descriptors["D3"].values, np.zeros(10), atol=1e-14)
    np.testing.assert_allclose(fast_descriptors["D3"].values, np.zeros(10), atol=1e-14)
    np.testing.assert_allclose(
        slow_descriptors["D3"].values,
        fast_descriptors["D3"].values,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        slow_descriptors["D5"].values,
        [1.0 / math.factorial(n) for n in range(2, 12)],
    )
    np.testing.assert_allclose(
        slow_descriptors["D5"].values, fast_descriptors["D5"].values
    )
    x = np.linspace(-1.0, 1.0, 51)
    assert np.linalg.norm(np.exp(0.4 * x) - np.exp(1.3 * x)) > 1.0
    assert not np.allclose(
        normalized_function_values(np.exp(0.4 * x)).values,
        normalized_function_values(np.exp(1.3 * x)).values,
    )


def test_additive_offset_is_not_mistaken_for_signature_invariance():
    base = _exponential_jet(1.0, 0.7)
    shifted = base.copy()
    shifted[0] += 0.5
    base_d3 = derivative_descriptors(base)["D3"]
    shifted_d3 = derivative_descriptors(shifted)["D3"]

    assert base_d3.status == shifted_d3.status == "ok"
    assert base_d3.values[0] != shifted_d3.values[0]
    np.testing.assert_allclose(base_d3.values[1:], shifted_d3.values[1:])


def test_exact_and_near_zero_denominators_are_reported_without_replacement():
    exact = np.zeros(12, dtype=np.float64)
    exact[0] = 1.0
    exact[2] = 2.0
    exact_descriptors = derivative_descriptors(exact)
    assert exact_descriptors["D2"].status == "exact_zero_ratio_denominator_at_1"
    assert exact_descriptors["D3"].status == "exact_zero_denominator_at_0"
    assert exact_descriptors["D5"].status == "exact_zero_s1"

    near = _exponential_jet(1.0, 1e-14)
    near_descriptors = derivative_descriptors(near)
    assert near_descriptors["D5"].status == "near_zero_s1"


def test_normalized_values_reject_zero_and_nonfinite_data():
    assert normalized_function_values(np.zeros(4)).status == "exact_zero_function_norm"
    assert (
        normalized_function_values(np.array([1.0, np.inf])).status
        == "nonfinite_function_values"
    )


def test_greedy_sparse_basis_finds_exact_dictionary_atom_and_reports_fit():
    x = np.linspace(-0.5, 0.5, 41)
    dictionary = np.column_stack((np.ones_like(x), np.exp(0.7 * x), x))
    target = 2.5 * dictionary[:, 1]

    fits = greedy_sparse_bases(dictionary, target, max_atoms=3)
    assert len(fits) == 3
    assert fits[0].atom_indices == (1,)
    assert fits[0].calibration_relative_error < 1e-14
    assert fits[0].status == "ok"


@pytest.mark.parametrize(
    ("family", "parameters", "expected"),
    [
        (
            "rational",
            {"amplitude": 2.0, "rate": 0.4, "center": 0.0, "offset": 1.0},
            [3.0, 0.8, 0.64, 0.768],
        ),
        (
            "fractional_power",
            {
                "amplitude": 1.5,
                "rate": 0.3,
                "center": 0.0,
                "exponent": 1.7,
                "offset": 0.2,
            },
            [1.7, 0.765, 0.16065, -0.0144585],
        ),
        (
            "shifted_logarithm",
            {"amplitude": 2.0, "rate": 0.4, "center": 0.0, "offset": 3.0},
            [3.0, 0.8, -0.32, 0.256],
        ),
        (
            "sine",
            {"amplitude": 2.0, "frequency": 0.5, "phase": 0.0, "offset": 1.0},
            [1.0, 1.0, 0.0, -0.25],
        ),
    ],
)
def test_analytic_target_derivatives_match_closed_forms(family, parameters, expected):
    target = FunctionSpec("analytic", family, parameters)
    np.testing.assert_allclose(
        target.raw_derivatives(0.0, order=3), expected, rtol=1e-13, atol=1e-13
    )


def test_analytic_target_families_are_finite_on_registered_intervals():
    targets = build_dataset()
    assert len(targets) == 240
    assert {target.family for target in targets} == set(FAMILY_LABELS)
    for target in targets:
        assert np.isfinite(target.evaluate(EVALUATION_GRID)).all()
        assert np.isfinite(target.raw_derivatives(0.0)).all()


def test_two_exponential_and_heterogeneous_raw_derivative_controls():
    exponential_sum = FunctionSpec(
        "two_exp",
        "two_exponentials",
        {
            "amplitude_1": 0.5,
            "rate_1": 1.2,
            "amplitude_2": 1.0,
            "rate_2": 0.3,
        },
    )
    np.testing.assert_allclose(
        exponential_sum.raw_derivatives(0.0, order=3),
        [1.5, 0.9, 0.81, 0.891],
        rtol=1e-14,
        atol=1e-14,
    )

    heterogeneous = FunctionSpec(
        "exp_plus_rational",
        "exponential_rational",
        {
            "offset": 0.1,
            "exponential_amplitude": 0.8,
            "exponential_rate": 0.5,
            "rational_amplitude": 0.4,
            "rational_rate": 0.2,
            "rational_center": 0.1,
        },
    )
    base = 1.02
    expected = [
        0.1 + 0.8 + 0.4 / base,
        0.8 * 0.5 + 0.4 * 0.2 / base**2,
        0.8 * 0.5**2 + 0.4 * 2 * 0.2**2 / base**3,
        0.8 * 0.5**3 + 0.4 * 6 * 0.2**3 / base**4,
    ]
    np.testing.assert_allclose(
        heterogeneous.raw_derivatives(0.0, order=3),
        expected,
        rtol=1e-14,
        atol=1e-14,
    )

    cancellation = FunctionSpec(
        "exact_cancel",
        "exponential_cancellation",
        {
            "offset": 0.0,
            "amplitude_1": 1.0,
            "rate_1": 0.8,
            "amplitude_2": 1.0,
            "rate_2": 0.3,
        },
    )
    cancellation_jet = cancellation.raw_derivatives(0.0, order=2)
    assert cancellation_jet[0] == 0.0
    np.testing.assert_allclose(cancellation_jet[1:], [0.5, 0.55])


def test_standardizer_uses_only_training_rows_and_rejects_invalid_descriptors():
    features = {
        "train_a": {"D1": DescriptorResult(np.array([1.0, 3.0]), "ok")},
        "train_b": {"D1": DescriptorResult(np.array([3.0, 5.0]), "ok")},
        "test": {"D1": DescriptorResult(np.array([101.0, 103.0]), "ok")},
        "invalid": {"D1": DescriptorResult(None, "exact_zero_c0")},
    }
    scaler = fit_standardizer(["train_a", "train_b"], features, "D1")
    assert scaler is not None
    np.testing.assert_allclose(scaler.mean, [2.0, 4.0])
    np.testing.assert_allclose(scaler.transform([101.0, 103.0]), [99.0, 99.0])
    assert fit_standardizer(["invalid"], features, "D1") is None


def test_classification_reports_invalid_descriptor_failure_rate():
    features = {
        "train": {"D1": DescriptorResult(np.array([1.0, 2.0]), "ok")},
        "valid": {"D1": DescriptorResult(np.array([1.1, 2.1]), "ok")},
        "invalid": {"D1": DescriptorResult(None, "exact_zero_c0")},
    }
    scaler = fit_standardizer(["train"], features, "D1")
    assert scaler is not None
    result = _classification(
        "D1",
        ["valid", "invalid"],
        {
            "train": "single_exponential",
            "valid": "single_exponential",
            "invalid": "rational",
        },
        ["train"],
        features,
        scaler,
        "test",
    )

    assert result["valid_descriptor_count"] == 1
    assert result["valid_descriptor_fraction"] == 0.5
    assert result["invalid_descriptor_count"] == 1
    assert result["invalid_descriptor_fraction"] == 0.5


def test_fixed_dictionary_positive_controls_reconstruct_with_one_atom():
    atoms = build_dictionary()
    assert len(atoms) == 19
    control_atom = next(atom for atom in atoms if atom.atom_id == "exp_+0.50")
    x = np.asarray([-0.5, 0.0, 0.5])
    np.testing.assert_allclose(control_atom.evaluate(x), np.exp(0.5 * x))
    assert CALIBRATION_GRID.size == 41
    assert np.all(np.isin(VALUE_DESCRIPTOR_GRID, CALIBRATION_GRID))
    assert np.all(np.abs(VALUE_DESCRIPTOR_GRID) <= 0.5)

    source = FunctionSpec(
        "source",
        "single_exponential",
        {"amplitude": 1.0, "rate": 0.5},
    )
    target = FunctionSpec(
        "target",
        "single_exponential",
        {"amplitude": 1.7, "rate": 0.5},
    )
    source_basis = {
        "atom_indices": (
            next(i for i, atom in enumerate(atoms) if atom.atom_id == "exp_+0.50"),
        )
    }
    transfer = _transfer_for_pair(
        source, target, source_basis, atoms, "original_coordinates"
    )
    assert transfer["status"] == "ok"
    assert transfer["valid"]
    assert transfer["error"] < 1e-12


def test_anchor_alignment_does_not_apply_an_unregistered_input_scale_cap():
    source = FunctionSpec(
        "slow",
        "single_exponential",
        {"amplitude": 1.0, "rate": 0.3},
    )
    target = FunctionSpec(
        "fast",
        "single_exponential",
        {"amplitude": 1.0, "rate": 1.3},
    )
    amplitude, input_scale, status = _anchor_alignment(source, target)
    assert status == "ok"
    assert amplitude == 1.0
    assert input_scale > 4.0

    atoms = build_dictionary()
    exponential_index = next(
        index for index, atom in enumerate(atoms) if atom.atom_id == "exp_+0.50"
    )
    transfer = _transfer_for_pair(
        source,
        target,
        {"atom_indices": (exponential_index,)},
        atoms,
        "anchor_aligned",
    )
    assert transfer["status"] == "ok"
    assert transfer["valid"]
    assert np.isfinite(transfer["error"])


def test_descriptor_bundle_keeps_signature_undefined_for_exponential_model_fit():
    target = FunctionSpec(
        "exp",
        "single_exponential",
        {"amplitude": 1.0, "rate": 0.7},
    )
    descriptors, metadata = compute_descriptors(target)
    assert descriptors["D3"].status == "ok"
    assert descriptors["D4"].values is None
    assert descriptors["D4"].status == "unidentifiable_signature_signal"
    assert metadata["nfev"] == 0


def test_e03b_output_dir_resolution_is_repository_relative(tmp_path):
    root = Path(__file__).resolve().parents[1]
    assert (
        resolve_output_dir(Path("results/smoke")).resolve()
        == (root / "results" / "smoke").resolve()
    )
    outside = tmp_path / "outside"
    with pytest.raises(ValueError, match="inside the repository"):
        resolve_output_dir(outside)
    file_path = tmp_path / "not_a_directory"
    file_path.write_text("x")
    with pytest.raises(ValueError, match="inside the repository"):
        resolve_output_dir(file_path)
