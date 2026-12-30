from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.mlp.e05_neural_reconstruction import (
    HIDDEN_DIM,
    _candidate_complexity,
    _compact_shared,
    _predict_numpy,
    build_teacher,
    compact_from_arrays,
    fit_candidates,
    make_input_splits,
    resolve_output_dir,
)


def test_full_hidden_set_reconstructs_teacher_and_preserves_shape():
    teacher, _ = build_teacher("T1_random", 4)
    arrays = (
        teacher.l1.weight.detach().numpy(),
        teacher.l1.bias.detach().numpy(),
        teacher.l2.weight.detach().numpy(),
        teacher.l2.bias.detach().numpy(),
    )
    compact = _compact_shared(
        arrays,
        tuple(range(HIDDEN_DIM)),
        teacher.l2.weight.detach().numpy().T.copy(),
    )
    x = torch.linspace(-1.0, 1.0, 44, dtype=torch.float64).reshape(11, 4)
    with torch.no_grad():
        expected = teacher(x)
        actual = compact(x)
    assert actual.shape == (11, 3)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_independent_and_deduplicated_supports_have_identical_predictions():
    teacher, _ = build_teacher("T1_random", 2)
    splits = make_input_splits(2)
    candidates, _ = fit_candidates(
        teacher, splits["calibration"][:128], "T1_random", 2, 128
    )
    candidate_map = {
        (candidate.method, candidate.requested_keep_count): candidate
        for candidate in candidates
    }
    x = splits["id_test"][:37]
    for keep_count in (1, 6, 12, 24):
        independent = candidate_map[("M2", keep_count)]
        deduplicated = candidate_map[("M3", keep_count)]
        np.testing.assert_allclose(
            _predict_numpy(independent.model, x),
            _predict_numpy(deduplicated.model, x),
            rtol=1e-12,
            atol=1e-12,
        )


def test_every_selection_method_is_exact_when_all_teacher_neurons_are_retained():
    teacher, _ = build_teacher("T1_random", 5)
    splits = make_input_splits(5)
    candidates, _ = fit_candidates(
        teacher, splits["calibration"][:128], "T1_random", 5, 128
    )
    x = splits["ood_test"][:41]
    reference = _predict_numpy(teacher, x)
    for candidate in candidates:
        if candidate.requested_keep_count != HIDDEN_DIM:
            continue
        reconstructed = _predict_numpy(candidate.model, x)
        relative_error = np.linalg.norm(reconstructed - reference) / np.linalg.norm(
            reference
        )
        assert relative_error < 1e-12, (candidate.method, relative_error)


def test_compact_export_round_trip_and_cost_accounting():
    teacher, _ = build_teacher("T1_random", 1)
    splits = make_input_splits(1)
    candidates, _ = fit_candidates(
        teacher, splits["calibration"][:128], "T1_random", 1, 128
    )
    candidate = next(
        row
        for row in candidates
        if row.method == "M4" and row.requested_keep_count == 6
    )
    arrays = candidate.model.export_arrays()
    reloaded = compact_from_arrays(arrays)
    np.testing.assert_allclose(
        _predict_numpy(reloaded, splits["ood_test"][:23]),
        _predict_numpy(candidate.model, splits["ood_test"][:23]),
        rtol=1e-14,
        atol=1e-14,
    )

    cost = _candidate_complexity(candidate)
    assert cost["unique_retained_neurons"] == 6
    assert cost["physical_neuron_copies"] == 6
    assert cost["dense_float64_parameter_count"] == 8 * 6 + 3
    assert cost["dense_serialized_bytes"] == 16 + 8 * (8 * 6 + 3)
    assert cost["support_index_bytes"] == 2 * 4 * (3 * 6)
    assert cost["activation_evaluations_per_input"] == 6


def test_reconstruction_selection_is_deterministic_and_finite():
    teacher_a, _ = build_teacher("T2_clustered", 3)
    teacher_b, _ = build_teacher("T2_clustered", 3)
    inputs = make_input_splits(3)
    candidates_a, _ = fit_candidates(
        teacher_a, inputs["calibration"][:128], "T2_clustered", 3, 128
    )
    candidates_b, _ = fit_candidates(
        teacher_b, inputs["calibration"][:128], "T2_clustered", 3, 128
    )
    assert [
        (candidate.method, candidate.option_id, candidate.supports)
        for candidate in candidates_a
    ] == [
        (candidate.method, candidate.option_id, candidate.supports)
        for candidate in candidates_b
    ]
    for candidate in candidates_a:
        prediction = _predict_numpy(candidate.model, inputs["ood_test"][:31])
        assert np.isfinite(prediction).all()


def test_trained_teacher_fits_the_fixed_synthetic_task():
    teacher, training_mse = build_teacher("T3_trained", 0)
    assert training_mse is not None
    assert np.isfinite(training_mse)
    assert training_mse < 1.0
    assert all(not parameter.requires_grad for parameter in teacher.parameters())


def test_e05_output_dir_resolution_is_repository_relative(tmp_path):
    root = Path(__file__).resolve().parents[1]
    assert (
        resolve_output_dir(Path("results/smoke")).resolve()
        == (root / "results" / "smoke").resolve()
    )
    outside = tmp_path / "outside"
    with pytest.raises(ValueError, match="inside the repository"):
        resolve_output_dir(outside)
