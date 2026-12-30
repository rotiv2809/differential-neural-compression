import numpy as np

from experiments.synthetic.e04_joint_functional_reconstruction import (
    CALIBRATION_GRID,
    DICTIONARY_CONDITIONS,
    OUTPUT_COUNTS,
    SPACING_LEVELS,
    Atom,
    _rank_summary,
    build_collection,
    build_dictionary,
    complexity_bounds,
    dictionary_matrix,
    omp_paths,
    run_case,
    somp_path,
)


def test_shared_complexity_bounds_and_independent_exponentials():
    lower, upper = complexity_bounds([1, 1, 1])
    assert (lower, upper) == (1, 3)

    x = CALIBRATION_GRID
    matrix = np.column_stack((np.exp(x), np.exp(2.0 * x), np.exp(3.0 * x)))
    assert np.linalg.matrix_rank(matrix) == 3


def test_regimes_have_registered_support_overlap():
    complete = build_collection("A1_complete", 4, "in_dictionary", 2)
    partial = build_collection("A2_partial", 4, "in_dictionary", 2)
    none = build_collection("A3_none", 4, "in_dictionary", 2)

    unique_count = lambda collection: len(
        {atom.key for support in collection.generating_supports for atom in support}
    )
    assert [len(row) for row in complete.generating_supports] == [3] * 4
    assert unique_count(complete) == 3
    assert unique_count(partial) == 6
    assert unique_count(none) == 12


def test_in_dictionary_and_off_grid_controls_are_disjoint_and_finite():
    dictionary_keys = {atom.key for atom in build_dictionary()}
    for output_count in OUTPUT_COUNTS:
        for condition in DICTIONARY_CONDITIONS:
            collection = build_collection("A3_none", output_count, condition, seed=3)
            target_keys = {
                atom.key
                for support in collection.generating_supports
                for atom in support
            }
            if condition == "in_dictionary":
                assert target_keys <= dictionary_keys
            else:
                assert target_keys.isdisjoint(dictionary_keys)
            assert np.isfinite(collection.evaluate(np.linspace(-0.75, 0.75, 101))).all()

    for output_count in OUTPUT_COUNTS:
        for condition in DICTIONARY_CONDITIONS:
            for spacing in SPACING_LEVELS:
                collection = build_collection(
                    "A4_similar", output_count, condition, seed=0, spacing=spacing
                )
                assert all(
                    len(support) == 3 for support in collection.generating_supports
                )
                assert np.isfinite(collection.evaluate(CALIBRATION_GRID)).all()


def test_omp_recovers_exact_sparse_support():
    rng = np.random.default_rng(42)
    design, _ = np.linalg.qr(rng.normal(size=(CALIBRATION_GRID.size, 3)))
    expected = 1.7 * design[:, 0] - 0.4 * design[:, 1]
    path = omp_paths(design, expected, max_atoms=2)
    assert len(path) == 2
    support, coefficients = path[-1]
    assert set(support) == {0, 1}
    np.testing.assert_allclose(
        design[:, list(support)] @ coefficients,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_somp_normalizes_outputs_before_aggregate_selection():
    rng = np.random.default_rng(24)
    design, _ = np.linalg.qr(rng.normal(size=(25, 3)))
    coefficients = np.asarray([[1.0, 2.0, -0.5], [0.7, -1.0, 1.2]], dtype=np.float64)
    outputs = design[:, [0, 2]] @ coefficients
    outputs[:, 0] *= 1e6
    outputs[:, 1] *= 1e-4
    outputs[:, 2] *= 3.0

    path = somp_path(design, outputs, max_atoms=2)
    assert len(path) == 2
    assert set(path[-1][0]) == {0, 2}


def test_calibration_rank_can_be_smaller_than_restricted_atom_count():
    dictionary = build_dictionary()
    design = dictionary_matrix(dictionary, CALIBRATION_GRID)
    keys = {atom.key: index for index, atom in enumerate(dictionary)}
    positive = keys[Atom("exponential", (0.7,)).key]
    negative = keys[Atom("exponential", (-0.4,)).key]
    one_function = design[:, positive] + design[:, negative]
    outputs = one_function[:, None] * np.asarray([[1.0, 2.0, -0.5]])

    assert _rank_summary(outputs)["numerical_rank"] == 1
    best_one_atom_error = min(
        np.linalg.norm(
            outputs
            - design[:, index, None]
            @ np.linalg.lstsq(design[:, index, None], outputs, rcond=None)[0]
        )
        / np.linalg.norm(outputs)
        for index in range(design.shape[1])
    )
    assert best_one_atom_error > 1e-8
    pair, _, _, _ = np.linalg.lstsq(
        design[:, [positive, negative]], one_function, rcond=None
    )
    np.testing.assert_allclose(
        design[:, [positive, negative]] @ pair,
        one_function,
        rtol=1e-12,
        atol=1e-12,
    )


def test_b1_deduplication_preserves_b0_predictions_and_oracle_fits():
    dictionary = build_dictionary()
    collection = build_collection("A1_complete", 4, "in_dictionary", seed=0)
    model_rows, selected_rows, _, _, _ = run_case(collection, 0.0, dictionary)
    models = {(row["method"], row["option_id"]): row for row in model_rows}

    for atom_count in range(1, 7):
        independent = models[("B0", f"k={atom_count}")]
        deduplicated = models[("B1", f"k={atom_count}")]
        assert (
            independent["test_global_relative_l2"]
            == deduplicated["test_global_relative_l2"]
        )
    selected = {row["method"]: row for row in selected_rows}
    assert selected["B0"]["support_rows_json"] == selected["B1"]["support_rows_json"]
    assert (
        selected["B0"]["test_global_relative_l2"]
        == selected["B1"]["test_global_relative_l2"]
    )
    assert selected["B5"]["oracle_only"] is True
    assert selected["B5"]["selected_by_validation"] is False
    assert selected["B5"]["test_global_relative_l2"] < 1e-10
