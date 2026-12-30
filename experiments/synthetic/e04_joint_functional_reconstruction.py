"""Reproduce E04: joint reconstruction and shared functional dictionaries."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
SEEDS = (0, 1, 2, 3, 4)
OUTPUT_COUNTS = (4, 8, 16)
REGIMES = ("A1_complete", "A2_partial", "A3_none", "A4_similar")
DICTIONARY_CONDITIONS = ("in_dictionary", "off_grid")
NOISE_LEVELS = (0.0, 1e-4, 1e-2)
SPACING_LEVELS = (0.025, 0.05, 0.1)
MAX_INDIVIDUAL_ATOMS = 6
VALIDATION_TOLERANCE = 0.05
RANK_RELATIVE_TOLERANCE = 1e-10
ZERO_OUTPUT_RELATIVE_TOLERANCE = 1e-12
CALIBRATION_GRID = np.linspace(-0.5, 0.5, 25, dtype=np.float64)
VALIDATION_GRID = np.concatenate(
    (
        np.linspace(-0.75, -0.70, 6, dtype=np.float64),
        np.linspace(0.70, 0.75, 6, dtype=np.float64),
    )
)
INTERPOLATION_GRID = np.setdiff1d(
    np.linspace(-0.5, 0.5, 101, dtype=np.float64),
    CALIBRATION_GRID,
)
EXTRAPOLATION_GRID = np.concatenate(
    (
        np.linspace(-0.68, -0.52, 20, dtype=np.float64),
        np.linspace(0.52, 0.68, 20, dtype=np.float64),
    )
)
TEST_GRID = np.concatenate((INTERPOLATION_GRID, EXTRAPOLATION_GRID))
FAMILY_CODES = {
    "constant": 0,
    "exponential": 1,
    "rational": 2,
    "power": 3,
    "logarithm": 4,
    "sine": 5,
    "cosine": 6,
}
NONLINEAR_FAMILIES = ("exponential", "rational", "power", "logarithm", "sine", "cosine")


@dataclass(frozen=True)
class Atom:
    family: str
    parameters: tuple[float, ...]

    @property
    def key(self) -> str:
        encoded = ",".join(format(float(value), ".12g") for value in self.parameters)
        return f"{self.family}:{encoded}"

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=np.float64)
        if self.family == "constant":
            result = np.ones_like(values)
        elif self.family == "exponential":
            (rate,) = self.parameters
            result = np.exp(rate * values)
        elif self.family == "rational":
            (rate,) = self.parameters
            result = 1.0 / (1.0 - rate * values)
        elif self.family == "power":
            rate, exponent = self.parameters
            result = np.power(1.0 + rate * values, exponent)
        elif self.family == "logarithm":
            (rate,) = self.parameters
            result = np.log(1.0 + rate * values)
        elif self.family in ("sine", "cosine"):
            (frequency,) = self.parameters
            function = np.sin if self.family == "sine" else np.cos
            result = function(frequency * values)
        else:
            raise ValueError(f"Unknown atom family: {self.family}")
        return np.asarray(result, dtype=np.float64)


@dataclass(frozen=True)
class FunctionCollection:
    case_id: str
    regime: str
    output_count: int
    dictionary_condition: str
    seed: int
    spacing: float | None
    generating_supports: tuple[tuple[Atom, ...], ...]
    coefficients: np.ndarray
    cancellation_ratios: tuple[float, ...]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        points = np.asarray(x, dtype=np.float64)
        result = np.zeros((points.size, self.output_count), dtype=np.float64)
        for output_index, support in enumerate(self.generating_supports):
            for atom_index, atom in enumerate(support):
                result[:, output_index] += self.coefficients[
                    output_index, atom_index
                ] * atom.evaluate(points)
        return result


@dataclass
class CandidateModel:
    method: str
    option_id: str
    atoms: tuple[Atom, ...]
    support_rows: tuple[tuple[int, ...], ...]
    coefficients: np.ndarray
    fit_seconds: float
    polynomial_left: np.ndarray | None = None
    polynomial_right: np.ndarray | None = None
    polynomial_degree: int | None = None
    status: str = "ok"

    @property
    def is_polynomial(self) -> bool:
        return self.polynomial_left is not None

    def predict(self, x: np.ndarray) -> np.ndarray:
        points = np.asarray(x, dtype=np.float64)
        if self.is_polynomial:
            assert self.polynomial_left is not None
            assert self.polynomial_right is not None
            assert self.polynomial_degree is not None
            basis = np.polynomial.chebyshev.chebvander(
                2.0 * points, self.polynomial_degree
            )
            return basis @ self.polynomial_left @ self.polynomial_right
        if not self.atoms:
            return np.zeros((points.size, self.coefficients.shape[0]), dtype=np.float64)
        matrix = np.column_stack([atom.evaluate(points) for atom in self.atoms])
        return matrix @ self.coefficients.T


def build_dictionary() -> list[Atom]:
    """Build the candidate dictionary independently of generated targets."""
    atoms = []
    exp_rates = np.round(np.arange(-1.0, 1.00001, 0.025), 12)
    atoms.extend(Atom("exponential", (float(rate),)) for rate in exp_rates)
    signed_rates = (-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4)
    atoms.extend(Atom("rational", (rate,)) for rate in signed_rates)
    atoms.extend(
        Atom("power", (rate, exponent))
        for rate in signed_rates
        for exponent in (0.5, 1.0, 1.5)
    )
    atoms.extend(Atom("logarithm", (rate,)) for rate in signed_rates)
    atoms.extend(
        Atom(family, (frequency,))
        for frequency in (0.5, 1.0, 1.5, 2.0)
        for family in ("sine", "cosine")
    )
    return atoms


def dictionary_matrix(atoms: list[Atom], x: np.ndarray) -> np.ndarray:
    return np.column_stack([atom.evaluate(x) for atom in atoms])


def _draw_atom(
    rng: np.random.Generator,
    dictionary_condition: str,
    family: str | None = None,
) -> Atom:
    families = ("exponential", "rational", "power", "logarithm", "sine", "cosine")
    selected_family = family or str(rng.choice(families))
    if dictionary_condition == "in_dictionary":
        candidates = [
            atom for atom in build_dictionary() if atom.family == selected_family
        ]
        return candidates[int(rng.integers(len(candidates)))]
    if dictionary_condition != "off_grid":
        raise ValueError(f"Unknown dictionary condition: {dictionary_condition}")

    if selected_family == "exponential":
        interval = int(rng.integers(80))
        rate = -1.0 + (interval + 0.5) * 0.025
        rate += float(rng.uniform(-0.012, 0.012))
        return Atom("exponential", (rate,))
    if selected_family in ("rational", "logarithm"):
        interval = int(rng.integers(6))
        sign = -1.0 if interval < 3 else 1.0
        lower = 0.1 + (interval % 3) * 0.1
        rate = sign * (lower + float(rng.uniform(0.01, 0.09)))
        return Atom(selected_family, (rate,))
    if selected_family == "power":
        interval = int(rng.integers(6))
        sign = -1.0 if interval < 3 else 1.0
        lower = 0.1 + (interval % 3) * 0.1
        rate = sign * (lower + float(rng.uniform(0.01, 0.09)))
        exponent = float(rng.choice((0.75, 1.25)))
        return Atom("power", (rate, exponent))
    if selected_family in ("sine", "cosine"):
        interval = int(rng.integers(3))
        frequency = 0.5 + (interval + 0.5) * 0.5
        frequency += float(rng.uniform(-0.2, 0.2))
        return Atom(selected_family, (frequency,))
    raise ValueError(f"Unsupported atom family: {selected_family}")


def _draw_unique(
    rng: np.random.Generator,
    condition: str,
    used_keys: set[str],
    family: str | None = None,
) -> Atom:
    if condition == "in_dictionary":
        candidates = [
            atom
            for atom in build_dictionary()
            if atom.key not in used_keys and (family is None or atom.family == family)
        ]
        if not candidates and family is not None:
            candidates = [
                atom for atom in build_dictionary() if atom.key not in used_keys
            ]
        if not candidates:
            raise RuntimeError("No unused dictionary atoms remain")
        atom = candidates[int(rng.integers(len(candidates)))]
        used_keys.add(atom.key)
        return atom
    for _ in range(1000):
        atom = _draw_atom(rng, condition, family)
        if atom.key not in used_keys:
            used_keys.add(atom.key)
            return atom
    raise RuntimeError("Could not draw a unique generating atom")


def _coefficient_matrix(
    rng: np.random.Generator,
    supports: tuple[tuple[Atom, ...], ...],
) -> np.ndarray:
    coefficients = rng.choice((-1.0, 1.0), size=(len(supports), 3))
    coefficients *= rng.uniform(0.5, 1.5, size=(len(supports), 3))
    if supports:
        coefficients[0] = (1.0, -1.0, 0.1)
    return np.asarray(coefficients, dtype=np.float64)


def _cancellation_ratios(
    supports: tuple[tuple[Atom, ...], ...],
    coefficients: np.ndarray,
    x: np.ndarray,
) -> tuple[float, ...]:
    ratios = []
    for output_index, support in enumerate(supports):
        terms = [
            coefficients[output_index, atom_index] * atom.evaluate(x)
            for atom_index, atom in enumerate(support)
        ]
        total_term_norm = sum(float(np.linalg.norm(term)) for term in terms)
        result_norm = float(np.linalg.norm(np.sum(terms, axis=0)))
        ratios.append(total_term_norm / result_norm if result_norm > 0.0 else math.inf)
    return tuple(ratios)


def build_collection(
    regime: str,
    output_count: int,
    dictionary_condition: str,
    seed: int,
    spacing: float | None = None,
) -> FunctionCollection:
    if regime not in REGIMES:
        raise ValueError(f"Unknown sharing regime: {regime}")
    if output_count not in OUTPUT_COUNTS:
        raise ValueError(f"Unsupported output count: {output_count}")
    if dictionary_condition not in DICTIONARY_CONDITIONS:
        raise ValueError(f"Unknown dictionary condition: {dictionary_condition}")
    if regime == "A4_similar" and spacing not in SPACING_LEVELS:
        raise ValueError("A4 requires one registered separation level")
    if regime != "A4_similar" and spacing is not None:
        raise ValueError("Spacing applies only to A4")

    regime_index = REGIMES.index(regime)
    condition_index = DICTIONARY_CONDITIONS.index(dictionary_condition)
    spacing_index = SPACING_LEVELS.index(spacing) if spacing is not None else 0
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [seed, regime_index, output_count, condition_index, spacing_index]
        )
    )
    dictionary = build_dictionary()
    dictionary_by_key = {atom.key: atom for atom in dictionary}
    used: set[str] = set()
    supports: list[tuple[Atom, ...]] = []

    if regime == "A1_complete":
        common = (
            _draw_unique(rng, dictionary_condition, used, "exponential"),
            _draw_unique(rng, dictionary_condition, used, "rational"),
            _draw_unique(rng, dictionary_condition, used, "power"),
        )
        supports = [common for _ in range(output_count)]
    elif regime == "A2_partial":
        common = (
            _draw_unique(rng, dictionary_condition, used, "exponential"),
            _draw_unique(rng, dictionary_condition, used, "rational"),
        )
        local_families = ("power", "logarithm", "sine", "cosine")
        for output_index in range(output_count):
            family = local_families[output_index % len(local_families)]
            local = _draw_unique(rng, dictionary_condition, used, family)
            supports.append((*common, local))
    elif regime == "A3_none":
        for output_index in range(output_count):
            families = (
                ("exponential", "rational", "power")
                if output_index == 0
                else tuple(
                    rng.choice(
                        (
                            "exponential",
                            "rational",
                            "power",
                            "logarithm",
                            "sine",
                            "cosine",
                        ),
                        size=3,
                        replace=False,
                    ).tolist()
                )
            )
            support = tuple(
                _draw_unique(rng, dictionary_condition, used, str(family))
                for family in families
            )
            supports.append(support)
    else:
        assert spacing is not None
        offset_grid = (-0.025, 0.0, 0.025)
        offgrid_shift = 0.0125 if dictionary_condition == "off_grid" else 0.0
        for output_index in range(output_count):
            center = (output_index - output_count // 2) * spacing
            support = []
            for offset in offset_grid:
                atom = Atom("exponential", (center + offset + offgrid_shift,))
                if dictionary_condition == "in_dictionary":
                    if atom.key not in dictionary_by_key:
                        raise AssertionError(
                            "A4 in-dictionary atom is absent from dictionary"
                        )
                    atom = dictionary_by_key[atom.key]
                elif atom.key in dictionary_by_key:
                    raise AssertionError(
                        "A4 off-grid atom unexpectedly matches dictionary"
                    )
                support.append(atom)
            supports.append(tuple(support))

    support_tuple = tuple(supports)
    coefficients = _coefficient_matrix(rng, support_tuple)
    ratios = _cancellation_ratios(support_tuple, coefficients, CALIBRATION_GRID)
    if dictionary_condition == "in_dictionary":
        for support in support_tuple:
            if any(atom.key not in dictionary_by_key for atom in support):
                raise AssertionError("Ground-truth in-dictionary atom is missing")
    if dictionary_condition == "off_grid" and any(
        atom.key in dictionary_by_key for support in support_tuple for atom in support
    ):
        raise AssertionError("Off-grid target contains an exact dictionary atom")

    suffix = f"_d{spacing:g}" if spacing is not None else ""
    case_id = f"{regime}_p{output_count}_{dictionary_condition}_seed{seed}{suffix}"
    return FunctionCollection(
        case_id=case_id,
        regime=regime,
        output_count=output_count,
        dictionary_condition=dictionary_condition,
        seed=seed,
        spacing=spacing,
        generating_supports=support_tuple,
        coefficients=coefficients,
        cancellation_ratios=ratios,
    )


def noisy_calibration(
    clean_values: np.ndarray,
    sigma: float,
    seed: int,
) -> np.ndarray:
    clean = np.asarray(clean_values, dtype=np.float64)
    scales = np.sqrt(np.mean(np.square(clean), axis=0))
    rng = np.random.default_rng(seed)
    return clean + sigma * scales[None, :] * rng.standard_normal(clean.shape)


def _normalized_columns(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(matrix, axis=0)
    if np.any(norms == 0.0) or not np.isfinite(norms).all():
        raise ValueError("Dictionary contains a zero or non-finite calibration column")
    return matrix / norms[None, :], norms


def omp_paths(
    design: np.ndarray,
    target: np.ndarray,
    max_atoms: int,
    excluded: set[int] | None = None,
) -> list[tuple[tuple[int, ...], np.ndarray]]:
    """Return OMP support/coefficient paths for a single target vector."""
    matrix = np.asarray(design, dtype=np.float64)
    observations = np.asarray(target, dtype=np.float64)
    if (
        matrix.ndim != 2
        or observations.ndim != 1
        or matrix.shape[0] != observations.size
    ):
        raise ValueError("OMP design and target dimensions do not match")
    if max_atoms < 0:
        raise ValueError("max_atoms must be nonnegative")
    if not np.isfinite(matrix).all() or not np.isfinite(observations).all():
        raise ValueError("OMP inputs must be finite")
    normalized, column_norms = _normalized_columns(matrix)
    unavailable = set(excluded or ())
    selected: list[int] = []
    residual = observations.copy()
    paths: list[tuple[tuple[int, ...], np.ndarray]] = []
    while len(selected) < min(max_atoms, matrix.shape[1] - len(unavailable)):
        correlations = normalized.T @ residual
        correlations[list(unavailable.union(selected))] = 0.0
        scores = np.abs(correlations)
        if not np.isfinite(scores).all() or float(np.max(scores)) == 0.0:
            break
        candidate = int(np.argmax(scores))
        proposed = [*selected, candidate]
        fitted, _, rank, _ = np.linalg.lstsq(
            normalized[:, proposed], observations, rcond=None
        )
        if int(rank) != len(proposed) or not np.isfinite(fitted).all():
            unavailable.add(candidate)
            continue
        selected = proposed
        residual = observations - normalized[:, selected] @ fitted
        raw_coefficients = fitted / column_norms[selected]
        paths.append((tuple(selected), raw_coefficients.copy()))
    return paths


def somp_path(
    design: np.ndarray,
    observations: np.ndarray,
    max_atoms: int,
) -> list[tuple[tuple[int, ...], np.ndarray]]:
    """Select common atoms by aggregate normalized residual correlations."""
    matrix = np.asarray(design, dtype=np.float64)
    values = np.asarray(observations, dtype=np.float64)
    if matrix.ndim != 2 or values.ndim != 2 or matrix.shape[0] != values.shape[0]:
        raise ValueError("S-OMP design and observation dimensions do not match")
    if not np.isfinite(matrix).all() or not np.isfinite(values).all():
        raise ValueError("S-OMP inputs must be finite")
    normalized, column_norms = _normalized_columns(matrix)
    output_scales = np.sqrt(np.mean(np.square(values), axis=0))
    if np.any(output_scales == 0.0) or not np.isfinite(output_scales).all():
        raise ValueError("S-OMP outputs must have finite, nonzero calibration RMS")
    scaled_values = values / output_scales[None, :]
    residual = scaled_values.copy()
    selected: list[int] = []
    paths: list[tuple[tuple[int, ...], np.ndarray]] = []
    unavailable: set[int] = set()
    while len(selected) < min(max_atoms, matrix.shape[1]):
        correlations = normalized.T @ residual
        correlations[list(unavailable.union(selected)), :] = 0.0
        scores = np.sum(np.square(correlations), axis=1)
        if not np.isfinite(scores).all() or float(np.max(scores)) == 0.0:
            break
        candidate = int(np.argmax(scores))
        proposed = [*selected, candidate]
        fitted, _, rank, _ = np.linalg.lstsq(
            normalized[:, proposed], scaled_values, rcond=None
        )
        if int(rank) != len(proposed) or not np.isfinite(fitted).all():
            unavailable.add(candidate)
            continue
        selected = proposed
        residual = scaled_values - normalized[:, selected] @ fitted
        raw_coefficients = (fitted / column_norms[selected, None]) * output_scales[
            None, :
        ]
        paths.append((tuple(selected), raw_coefficients.copy()))
    return paths


def _fit_fixed_support(
    design: np.ndarray,
    values: np.ndarray,
    support: tuple[int, ...],
) -> tuple[np.ndarray, int, float]:
    matrix = np.asarray(design, dtype=np.float64)[:, list(support)]
    target = np.asarray(values, dtype=np.float64)
    coefficients, _, rank, singular_values = np.linalg.lstsq(matrix, target, rcond=None)
    condition = (
        float(singular_values[0] / singular_values[-1])
        if singular_values.size and singular_values[-1] > 0.0
        else math.inf
    )
    return coefficients, int(rank), condition


def _model_from_rows(
    method: str,
    option_id: str,
    dictionary: list[Atom],
    support_rows_global: list[tuple[int, ...]],
    coefficient_rows_global: list[dict[int, float]],
    fit_seconds: float,
) -> CandidateModel:
    pool_ids = sorted(
        {atom_index for support in support_rows_global for atom_index in support}
    )
    local_id = {atom_index: index for index, atom_index in enumerate(pool_ids)}
    coefficients = np.zeros((len(support_rows_global), len(pool_ids)), dtype=np.float64)
    support_rows = []
    for output_index, (support, coefficient_map) in enumerate(
        zip(support_rows_global, coefficient_rows_global, strict=True)
    ):
        local_support = tuple(local_id[index] for index in support)
        support_rows.append(local_support)
        for atom_index, coefficient in coefficient_map.items():
            if atom_index in local_id:
                coefficients[output_index, local_id[atom_index]] = coefficient
    return CandidateModel(
        method=method,
        option_id=option_id,
        atoms=tuple(dictionary[index] for index in pool_ids),
        support_rows=tuple(support_rows),
        coefficients=coefficients,
        fit_seconds=fit_seconds,
    )


def _relative_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
) -> dict[str, float | int | None]:
    pred = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(reference, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError(
            "Prediction and reference matrices must have the same 2-D shape"
        )
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        return {
            "global_relative_l2": None,
            "mean_output_relative_l2": None,
            "median_output_relative_l2": None,
            "worst_output_relative_l2": None,
            "undefined_output_count": int(target.shape[1]),
            "status": "nonfinite_values",
        }
    norms = np.linalg.norm(target, axis=0)
    largest = float(np.max(norms)) if norms.size else 0.0
    valid = norms > ZERO_OUTPUT_RELATIVE_TOLERANCE * largest
    errors = np.linalg.norm(pred - target, axis=0)
    relative = errors[valid] / norms[valid]
    target_norm = float(np.linalg.norm(target))
    return {
        "global_relative_l2": (
            float(np.linalg.norm(pred - target) / target_norm)
            if target_norm > 0.0
            else None
        ),
        "mean_output_relative_l2": float(np.mean(relative)) if relative.size else None,
        "median_output_relative_l2": float(np.median(relative))
        if relative.size
        else None,
        "worst_output_relative_l2": float(np.max(relative)) if relative.size else None,
        "undefined_output_count": int(target.shape[1] - np.count_nonzero(valid)),
        "status": "ok" if relative.size else "all_outputs_near_zero",
    }


def model_complexity(
    model: CandidateModel,
    dictionary_size: int,
    dictionary_keys: set[str] | None = None,
) -> dict[str, int | float]:
    """Account separately for atom work, coefficients, indices, and bytes."""
    output_count = int(model.coefficients.shape[0])
    if model.is_polynomial:
        assert model.polynomial_left is not None
        assert model.polynomial_right is not None
        assert model.polynomial_degree is not None
        rank = int(model.polynomial_right.shape[0])
        left_values = int(model.polynomial_left.size)
        right_values = int(model.polynomial_right.size)
        parameters = left_values + right_values
        recurrence_ops = 2 * model.polynomial_degree * rank
        output_ops = 2 * rank * output_count
        return {
            "distinct_functional_atom_count": rank,
            "distinct_dictionary_atom_count": 0,
            "atom_evaluation_calls_per_input": rank,
            "nonzero_output_coefficients": int(
                np.count_nonzero(model.polynomial_right)
            ),
            "dense_output_coefficient_count": right_values,
            "stored_real_parameter_count": parameters,
            "stored_support_entry_count": 0,
            "learned_atom_parameter_count": 0,
            "support_index_bytes": 0,
            "sparse_serialized_bytes": 8 + 8 * parameters,
            "dense_serialized_bytes": 8 + 8 * parameters,
            "estimated_nonlinear_evaluations_per_input": 0,
            "estimated_multiply_adds_per_input": recurrence_ops + output_ops,
            "estimated_evaluation_work_units": recurrence_ops + output_ops,
        }

    pool_size = len(model.atoms)
    supports = [set(row) for row in model.support_rows]
    selected_term_count = sum(len(row) for row in supports)
    coefficient_scale = (
        float(np.max(np.abs(model.coefficients))) if model.coefficients.size else 0.0
    )
    threshold = max(1e-14, coefficient_scale * 1e-12)
    nonzero_count = int(np.count_nonzero(np.abs(model.coefficients) > threshold))
    family_counts = {
        family: sum(atom.family == family for atom in model.atoms)
        for family in NONLINEAR_FAMILIES
    }
    nonlinear_count = sum(family_counts.values())
    evaluation_calls = selected_term_count if model.method == "B0" else nonlinear_count
    multiply_adds = 2 * selected_term_count
    dense_coefficient_count = (
        output_count * dictionary_size
        if model.method == "B0"
        else output_count * pool_size
    )
    if model.method == "B0":
        support_index_bytes = 4 * selected_term_count
        sparse_bytes = 8 + 12 * selected_term_count
        dense_bytes = 8 + 8 * dense_coefficient_count
    elif model.method == "B1":
        support_index_bytes = 4 * pool_size + 4 * selected_term_count
        sparse_bytes = 8 + support_index_bytes + 8 * selected_term_count
        dense_bytes = 8 + 4 * pool_size + 8 * dense_coefficient_count
    elif model.method == "B5":
        fixed_keys = dictionary_keys or set()
        fixed_count = sum(atom.key in fixed_keys for atom in model.atoms)
        off_grid_atoms = [atom for atom in model.atoms if atom.key not in fixed_keys]
        learned_atom_parameters = sum(len(atom.parameters) for atom in off_grid_atoms)
        definition_bytes = sum(2 + 8 * len(atom.parameters) for atom in off_grid_atoms)
        support_index_bytes = 4 * fixed_count + 4 * selected_term_count
        sparse_bytes = (
            8 + definition_bytes + support_index_bytes + 8 * selected_term_count
        )
        dense_bytes = (
            8 + definition_bytes + 4 * fixed_count + 8 * dense_coefficient_count
        )
    else:
        learned_atom_parameters = 0
        support_index_bytes = 4 * pool_size + 4 * nonzero_count
        sparse_bytes = 8 + support_index_bytes + 8 * nonzero_count
        dense_bytes = 8 + 4 * pool_size + 8 * dense_coefficient_count
    if model.method != "B5":
        learned_atom_parameters = 0
    return {
        "distinct_functional_atom_count": pool_size,
        "distinct_dictionary_atom_count": (
            sum(atom.key in (dictionary_keys or set()) for atom in model.atoms)
            if model.method == "B5"
            else pool_size
        ),
        "atom_evaluation_calls_per_input": evaluation_calls,
        "nonzero_output_coefficients": nonzero_count,
        "dense_output_coefficient_count": dense_coefficient_count,
        "stored_real_parameter_count": nonzero_count + learned_atom_parameters,
        "stored_support_entry_count": selected_term_count,
        "learned_atom_parameter_count": learned_atom_parameters,
        "support_index_bytes": support_index_bytes,
        "sparse_serialized_bytes": sparse_bytes,
        "dense_serialized_bytes": dense_bytes,
        "estimated_nonlinear_evaluations_per_input": evaluation_calls,
        "estimated_multiply_adds_per_input": multiply_adds,
        "estimated_evaluation_work_units": evaluation_calls + multiply_adds,
        **{f"{family}_atom_count": count for family, count in family_counts.items()},
    }


def _metrics_for_model(
    model: CandidateModel,
    validation_values: np.ndarray,
    interpolation_values: np.ndarray,
    extrapolation_values: np.ndarray,
) -> dict[str, Any]:
    validation = _relative_metrics(model.predict(VALIDATION_GRID), validation_values)
    interpolation = _relative_metrics(
        model.predict(INTERPOLATION_GRID), interpolation_values
    )
    extrapolation = _relative_metrics(
        model.predict(EXTRAPOLATION_GRID), extrapolation_values
    )
    test_all = _relative_metrics(
        model.predict(TEST_GRID),
        np.concatenate((interpolation_values, extrapolation_values), axis=0),
    )
    return {
        **{f"validation_{key}": value for key, value in validation.items()},
        **{f"interpolation_{key}": value for key, value in interpolation.items()},
        **{f"extrapolation_{key}": value for key, value in extrapolation.items()},
        **{f"test_{key}": value for key, value in test_all.items()},
    }


def _select_by_validation(
    models: list[CandidateModel],
    rows_by_option: dict[str, dict[str, Any]],
    byte_key: str = "sparse_serialized_bytes",
) -> CandidateModel:
    eligible = [
        model
        for model in models
        if rows_by_option[model.option_id]["validation_worst_output_relative_l2"]
        is not None
    ]
    if not eligible:
        raise RuntimeError("No valid candidate model is available for selection")
    accurate = [
        model
        for model in eligible
        if rows_by_option[model.option_id]["validation_worst_output_relative_l2"]
        <= VALIDATION_TOLERANCE
    ]
    if accurate:
        return min(
            accurate,
            key=lambda model: (
                rows_by_option[model.option_id][byte_key],
                rows_by_option[model.option_id]["validation_worst_output_relative_l2"],
                model.option_id,
            ),
        )
    return min(
        eligible,
        key=lambda model: (
            rows_by_option[model.option_id]["validation_worst_output_relative_l2"],
            rows_by_option[model.option_id][byte_key],
            model.option_id,
        ),
    )


def _support_scores(
    model: CandidateModel,
    truth: tuple[tuple[Atom, ...], ...],
) -> tuple[float | None, float | None]:
    if model.is_polynomial:
        return None, None
    predicted_total = 0
    correct = 0
    truth_total = sum(len(row) for row in truth)
    coef_scale = (
        float(np.max(np.abs(model.coefficients))) if model.coefficients.size else 0.0
    )
    threshold = max(1e-14, coef_scale * 1e-9)
    for output_index, support in enumerate(model.support_rows):
        truth_keys = {atom.key for atom in truth[output_index]}
        predicted_keys = {
            model.atoms[index].key
            for index in support
            if abs(model.coefficients[output_index, index]) > threshold
        }
        predicted_total += len(predicted_keys)
        correct += len(truth_keys.intersection(predicted_keys))
    precision = correct / predicted_total if predicted_total else None
    recall = correct / truth_total if truth_total else None
    return precision, recall


def _rank_summary(matrix: np.ndarray) -> dict[str, Any]:
    values = np.asarray(matrix, dtype=np.float64)
    singular = np.linalg.svd(values, compute_uv=False)
    if not singular.size or singular[0] == 0.0:
        return {
            "singular_values_json": json.dumps([]),
            "numerical_rank": 0,
            "effective_rank": 0.0,
            "rank_90_energy": 0,
            "rank_95_energy": 0,
            "rank_99_energy": 0,
            "condition_number": None,
        }
    positive = singular > RANK_RELATIVE_TOLERANCE * singular[0]
    retained = singular[positive]
    energy = np.square(singular)
    probabilities = energy / float(np.sum(energy))
    probabilities = probabilities[probabilities > 0.0]
    effective_rank = float(np.exp(-np.sum(probabilities * np.log(probabilities))))

    def energy_rank(fraction: float) -> int:
        return int(np.searchsorted(np.cumsum(energy) / np.sum(energy), fraction) + 1)

    return {
        "singular_values_json": json.dumps(singular.tolist()),
        "numerical_rank": int(np.count_nonzero(positive)),
        "effective_rank": effective_rank,
        "rank_90_energy": energy_rank(0.90),
        "rank_95_energy": energy_rank(0.95),
        "rank_99_energy": energy_rank(0.99),
        "condition_number": (
            float(singular[0] / retained[-1]) if retained.size else None
        ),
    }


def _point_at_size(
    path: list[tuple[tuple[int, ...], np.ndarray]],
    atom_count: int,
) -> tuple[tuple[int, ...], np.ndarray]:
    if not path or atom_count == 0:
        return (), np.empty(0, dtype=np.float64)
    return path[min(atom_count, len(path)) - 1]


def _fit_b0_models(
    dictionary: list[Atom],
    design: np.ndarray,
    observed: np.ndarray,
    validation_design: np.ndarray,
    validation_values: np.ndarray,
) -> tuple[list[CandidateModel], CandidateModel]:
    started = time.perf_counter()
    paths = [
        omp_paths(design, observed[:, output_index], MAX_INDIVIDUAL_ATOMS)
        for output_index in range(observed.shape[1])
    ]
    fit_seconds = time.perf_counter() - started
    models = []
    for atom_count in range(1, MAX_INDIVIDUAL_ATOMS + 1):
        support_rows = []
        coefficient_rows = []
        for path in paths:
            support, coefficients = _point_at_size(path, atom_count)
            support_rows.append(support)
            coefficient_rows.append(
                {
                    atom_index: float(value)
                    for atom_index, value in zip(support, coefficients, strict=True)
                }
            )
        models.append(
            _model_from_rows(
                "B0",
                f"k={atom_count}",
                dictionary,
                support_rows,
                coefficient_rows,
                fit_seconds,
            )
        )

    selected_supports = []
    selected_coefficients = []
    for output_index, path in enumerate(paths):
        if not path:
            selected_supports.append(())
            selected_coefficients.append({})
            continue
        errors = []
        for support, coefficients in path:
            prediction = validation_design[:, list(support)] @ coefficients
            metrics = _relative_metrics(
                prediction[:, None], validation_values[:, output_index, None]
            )
            errors.append(metrics["worst_output_relative_l2"])
        admissible = [
            index
            for index, error in enumerate(errors)
            if error is not None and error <= VALIDATION_TOLERANCE
        ]
        if admissible:
            chosen = min(admissible, key=lambda index: (len(path[index][0]), index))
        else:
            chosen = min(
                range(len(errors)),
                key=lambda index: (
                    math.inf if errors[index] is None else float(errors[index]),
                    len(path[index][0]),
                ),
            )
        support, coefficients = path[chosen]
        selected_supports.append(support)
        selected_coefficients.append(
            {
                atom_index: float(value)
                for atom_index, value in zip(support, coefficients, strict=True)
            }
        )
    selected = _model_from_rows(
        "B0",
        "individual_validation_selection",
        dictionary,
        selected_supports,
        selected_coefficients,
        fit_seconds,
    )
    return models, selected


def _copy_deduplicated(model: CandidateModel, option_id: str) -> CandidateModel:
    return CandidateModel(
        method="B1",
        option_id=option_id,
        atoms=model.atoms,
        support_rows=model.support_rows,
        coefficients=model.coefficients.copy(),
        fit_seconds=model.fit_seconds,
        status=model.status,
    )


def _fit_b2_models(
    dictionary: list[Atom],
    design: np.ndarray,
    observed: np.ndarray,
) -> list[CandidateModel]:
    started = time.perf_counter()
    maximum = min(3 * observed.shape[1], design.shape[0], design.shape[1])
    path = somp_path(design, observed, maximum)
    fit_seconds = time.perf_counter() - started
    models = []
    for atom_count, (support, coefficients) in enumerate(path, start=1):
        supports = [support for _ in range(observed.shape[1])]
        coefficient_rows = [
            {
                atom_index: float(coefficients[position, output_index])
                for position, atom_index in enumerate(support)
            }
            for output_index in range(observed.shape[1])
        ]
        models.append(
            _model_from_rows(
                "B2",
                f"shared_k={atom_count}",
                dictionary,
                supports,
                coefficient_rows,
                fit_seconds,
            )
        )
    return models


def _fit_b3_models(
    dictionary: list[Atom],
    design: np.ndarray,
    observed: np.ndarray,
) -> list[CandidateModel]:
    started = time.perf_counter()
    common_path = somp_path(design, observed, 2)
    common_options: list[tuple[tuple[int, ...], np.ndarray]] = [
        ((), np.empty((0, observed.shape[1]), dtype=np.float64)),
        *common_path,
    ]
    local_paths: dict[int, list[list[tuple[tuple[int, ...], np.ndarray]]]] = {}
    for common_count, (common_support, common_coefficients) in enumerate(
        common_options
    ):
        output_paths = []
        for output_index in range(observed.shape[1]):
            residual = observed[:, output_index].copy()
            if common_support:
                residual -= (
                    design[:, list(common_support)]
                    @ common_coefficients[:, output_index]
                )
            output_paths.append(
                omp_paths(
                    design,
                    residual,
                    3,
                    excluded=set(common_support),
                )
            )
        local_paths[common_count] = output_paths

    models = []
    for common_count, (common_support, _) in enumerate(common_options):
        output_paths = local_paths[common_count]
        maximum_local = max((len(path) for path in output_paths), default=0)
        for local_count in range(min(3, maximum_local) + 1):
            if common_count == 0 and local_count == 0:
                continue
            support_rows = []
            coefficient_rows = []
            for output_index, path in enumerate(output_paths):
                local_support, _ = _point_at_size(path, local_count)
                support = (*common_support, *local_support)
                if support:
                    coefficients, rank, _ = _fit_fixed_support(
                        design, observed[:, output_index], support
                    )
                    if rank != len(support):
                        support = ()
                        coefficients = np.empty(0, dtype=np.float64)
                else:
                    coefficients = np.empty(0, dtype=np.float64)
                support_rows.append(support)
                coefficient_rows.append(
                    {
                        atom_index: float(value)
                        for atom_index, value in zip(support, coefficients, strict=True)
                    }
                )
            models.append(
                _model_from_rows(
                    "B3",
                    f"common={common_count}_local={local_count}",
                    dictionary,
                    support_rows,
                    coefficient_rows,
                    0.0,
                )
            )
    fit_seconds = time.perf_counter() - started
    for model in models:
        model.fit_seconds = fit_seconds
    return models


def _fit_b4_models(
    observed: np.ndarray,
) -> list[CandidateModel]:
    started = time.perf_counter()
    degree = 12
    basis = np.polynomial.chebyshev.chebvander(2.0 * CALIBRATION_GRID, degree)
    output_scales = np.sqrt(np.mean(np.square(observed), axis=0))
    if np.any(output_scales == 0.0):
        raise ValueError("B4 requires nonzero calibration RMS for every output")
    scaled = observed / output_scales[None, :]
    coefficients, _, _, _ = np.linalg.lstsq(basis, scaled, rcond=None)
    left_vectors, singular_values, right_vectors = np.linalg.svd(
        coefficients, full_matrices=False
    )
    fit_seconds = time.perf_counter() - started
    models = []
    maximum_rank = min(observed.shape[1], degree + 1)
    for rank in range(1, maximum_rank + 1):
        left = left_vectors[:, :rank] * singular_values[None, :rank]
        right = right_vectors[:rank, :] * output_scales[None, :]
        models.append(
            CandidateModel(
                method="B4",
                option_id=f"chebyshev_rank={rank}",
                atoms=(),
                support_rows=tuple(() for _ in range(observed.shape[1])),
                coefficients=right.T.copy(),
                fit_seconds=fit_seconds,
                polynomial_left=left.copy(),
                polynomial_right=right.copy(),
                polynomial_degree=degree,
            )
        )
    return models


def _fit_b5_oracle(
    collection: FunctionCollection,
    design_by_key: dict[str, np.ndarray],
    observed: np.ndarray,
) -> CandidateModel:
    started = time.perf_counter()
    atoms_by_key = {
        atom.key: atom for support in collection.generating_supports for atom in support
    }
    pool = tuple(atoms_by_key[key] for key in sorted(atoms_by_key))
    local_ids = {atom.key: index for index, atom in enumerate(pool)}
    coefficients = np.zeros((collection.output_count, len(pool)), dtype=np.float64)
    support_rows = []
    for output_index, support in enumerate(collection.generating_supports):
        indices = tuple(local_ids[atom.key] for atom in support)
        support_rows.append(indices)
        matrix = np.column_stack([design_by_key[pool[index].key] for index in indices])
        fitted, _, rank, _ = np.linalg.lstsq(
            matrix,
            observed[:, output_index],
            rcond=None,
        )
        if int(rank) != len(indices) or not np.isfinite(fitted).all():
            return CandidateModel(
                method="B5",
                option_id="known_generating_support",
                atoms=pool,
                support_rows=tuple(support_rows),
                coefficients=coefficients,
                fit_seconds=time.perf_counter() - started,
                status="rank_deficient_oracle_support",
            )
        coefficients[output_index, list(indices)] = fitted
    return CandidateModel(
        method="B5",
        option_id="known_generating_support",
        atoms=pool,
        support_rows=tuple(support_rows),
        coefficients=coefficients,
        fit_seconds=time.perf_counter() - started,
    )


def _measure_evaluation_seconds(model: CandidateModel) -> float:
    model.predict(TEST_GRID)
    durations = []
    for _ in range(20):
        started = time.perf_counter()
        model.predict(TEST_GRID)
        durations.append(time.perf_counter() - started)
    return float(np.median(durations))


def _case_rank_rows(
    collection: FunctionCollection,
    clean_calibration: np.ndarray,
    observed_calibration: np.ndarray,
    sigma: float,
) -> list[dict[str, Any]]:
    rows = []
    for role, values in (
        ("clean_target_calibration", clean_calibration),
        ("observed_calibration", observed_calibration),
    ):
        rows.append(
            {
                "case_id": collection.case_id,
                "noise_sigma": sigma,
                "matrix_role": role,
                "matrix_shape": json.dumps(list(values.shape)),
                **_rank_summary(values),
            }
        )
    unique_atoms = {
        atom.key: atom for support in collection.generating_supports for atom in support
    }
    atom_pool = [unique_atoms[key] for key in sorted(unique_atoms)]
    generating_matrix = dictionary_matrix(atom_pool, CALIBRATION_GRID)
    rows.append(
        {
            "case_id": collection.case_id,
            "noise_sigma": sigma,
            "matrix_role": "generating_atom_matrix",
            "matrix_shape": json.dumps(list(generating_matrix.shape)),
            "generating_atom_count": len(atom_pool),
            "full_column_rank": (
                _rank_summary(generating_matrix)["numerical_rank"] == len(atom_pool)
            ),
            **_rank_summary(generating_matrix),
        }
    )
    return rows


def _model_record(
    collection: FunctionCollection,
    sigma: float,
    model: CandidateModel,
    dictionary_size: int,
    validation_values: np.ndarray,
    interpolation_values: np.ndarray,
    extrapolation_values: np.ndarray,
    rank_summary: dict[str, Any],
    dictionary_keys: set[str],
    selected: bool,
) -> dict[str, Any]:
    metrics = _metrics_for_model(
        model,
        validation_values,
        interpolation_values,
        extrapolation_values,
    )
    complexity = model_complexity(model, dictionary_size, dictionary_keys)
    precision, recall = _support_scores(model, collection.generating_supports)
    return {
        "case_id": collection.case_id,
        "regime": collection.regime,
        "output_count": collection.output_count,
        "dictionary_condition": collection.dictionary_condition,
        "seed": collection.seed,
        "noise_sigma": sigma,
        "spacing": collection.spacing,
        "method": model.method,
        "option_id": model.option_id,
        "selected_by_validation": selected,
        "oracle_only": model.method == "B5",
        "status": model.status,
        "fit_seconds": model.fit_seconds,
        "evaluation_seconds_per_test_grid": None,
        "support_recovery_precision": (
            precision if collection.dictionary_condition == "in_dictionary" else None
        ),
        "support_recovery_recall": (
            recall if collection.dictionary_condition == "in_dictionary" else None
        ),
        "support_rows_json": json.dumps(
            [[model.atoms[index].key for index in row] for row in model.support_rows]
        ),
        "atom_ids_json": json.dumps([atom.key for atom in model.atoms]),
        "validation_worst_output_relative_l2": metrics[
            "validation_worst_output_relative_l2"
        ],
        "cancellation_ratio_mean": float(np.mean(collection.cancellation_ratios)),
        "cancellation_ratio_max": float(np.max(collection.cancellation_ratios)),
        "generating_distinct_atom_count": len(
            {atom.key for support in collection.generating_supports for atom in support}
        ),
        "functional_rank_calibration": rank_summary["numerical_rank"],
        "functional_effective_rank_calibration": rank_summary["effective_rank"],
        **complexity,
        **metrics,
    }


def _case_metadata(collection: FunctionCollection, sigma: float) -> dict[str, Any]:
    truth_unique = {
        atom.key for support in collection.generating_supports for atom in support
    }
    individual_counts = [len(support) for support in collection.generating_supports]
    return {
        "case_id": collection.case_id,
        "regime": collection.regime,
        "output_count": collection.output_count,
        "dictionary_condition": collection.dictionary_condition,
        "seed": collection.seed,
        "noise_sigma": sigma,
        "spacing": collection.spacing,
        "generating_supports_json": json.dumps(
            [
                [atom.key for atom in support]
                for support in collection.generating_supports
            ]
        ),
        "generating_distinct_atom_count": len(truth_unique),
        "generating_atoms_per_output_json": json.dumps(individual_counts),
        "max_individual_generating_atoms": max(individual_counts),
        "sum_individual_generating_atoms": sum(individual_counts),
        "cancellation_ratios_json": json.dumps(collection.cancellation_ratios),
        "mean_cancellation_ratio": float(np.mean(collection.cancellation_ratios)),
        "max_cancellation_ratio": float(np.max(collection.cancellation_ratios)),
    }


def _noise_seed(collection: FunctionCollection, sigma: float) -> int:
    sigma_index = NOISE_LEVELS.index(sigma)
    regime_index = REGIMES.index(collection.regime)
    condition_index = DICTIONARY_CONDITIONS.index(collection.dictionary_condition)
    spacing_index = (
        SPACING_LEVELS.index(collection.spacing) if collection.spacing else 0
    )
    seed_sequence = np.random.SeedSequence(
        [
            7001,
            collection.seed,
            regime_index,
            collection.output_count,
            condition_index,
            spacing_index,
            sigma_index,
        ]
    )
    return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])


def _matched_budget_rows(
    collection: FunctionCollection,
    sigma: float,
    model_rows: list[dict[str, Any]],
    models: list[CandidateModel],
) -> list[dict[str, Any]]:
    eligible_methods = ("B0", "B1", "B2", "B3", "B4")
    row_by_key = {
        (model.method, model.option_id): row
        for model, row in zip(models, model_rows, strict=True)
    }
    results = []
    for cost_key, budget_name in (
        ("sparse_serialized_bytes", "serialized_bytes"),
        ("estimated_evaluation_work_units", "evaluation_work"),
    ):
        costs = [
            float(row[cost_key])
            for row in model_rows
            if row["method"] in eligible_methods
        ]
        if not costs:
            continue
        limits = np.quantile(costs, (0.25, 0.50, 0.75))
        for level, limit in zip(("Q25", "Q50", "Q75"), limits, strict=True):
            for method in eligible_methods:
                options = [
                    model
                    for model in models
                    if model.method == method
                    and row_by_key[(method, model.option_id)][cost_key] <= limit
                    and row_by_key[(method, model.option_id)][
                        "validation_worst_output_relative_l2"
                    ]
                    is not None
                ]
                if options:
                    selected = min(
                        options,
                        key=lambda model: (
                            row_by_key[(method, model.option_id)][
                                "validation_worst_output_relative_l2"
                            ],
                            row_by_key[(method, model.option_id)][cost_key],
                            model.option_id,
                        ),
                    )
                    source = row_by_key[(method, selected.option_id)]
                    status = "ok"
                    option_id = selected.option_id
                    validation_error = source["validation_worst_output_relative_l2"]
                    test_error = source["test_global_relative_l2"]
                    interp_error = source["interpolation_global_relative_l2"]
                    extrap_error = source["extrapolation_global_relative_l2"]
                    actual_cost = source[cost_key]
                else:
                    status = "no_option_under_budget"
                    option_id = None
                    validation_error = test_error = interp_error = extrap_error = None
                    actual_cost = None
                results.append(
                    {
                        "case_id": collection.case_id,
                        "regime": collection.regime,
                        "output_count": collection.output_count,
                        "dictionary_condition": collection.dictionary_condition,
                        "seed": collection.seed,
                        "noise_sigma": sigma,
                        "spacing": collection.spacing,
                        "budget_type": budget_name,
                        "budget_level": level,
                        "budget_limit": float(limit),
                        "method": method,
                        "status": status,
                        "option_id": option_id,
                        "candidate_count": len(options),
                        "actual_cost": actual_cost,
                        "validation_worst_output_relative_l2": validation_error,
                        "test_global_relative_l2": test_error,
                        "interpolation_global_relative_l2": interp_error,
                        "extrapolation_global_relative_l2": extrap_error,
                    }
                )
    return results


def run_case(
    collection: FunctionCollection,
    sigma: float,
    dictionary: list[Atom],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    clean_calibration = collection.evaluate(CALIBRATION_GRID)
    noise = noisy_calibration(
        clean_calibration,
        sigma,
        _noise_seed(collection, sigma),
    )
    validation_values = collection.evaluate(VALIDATION_GRID)
    interpolation_values = collection.evaluate(INTERPOLATION_GRID)
    extrapolation_values = collection.evaluate(EXTRAPOLATION_GRID)
    design = dictionary_matrix(dictionary, CALIBRATION_GRID)
    validation_design = dictionary_matrix(dictionary, VALIDATION_GRID)
    dictionary_keys = {atom.key for atom in dictionary}
    rank_summary = _rank_summary(clean_calibration)
    rank_rows = _case_rank_rows(collection, clean_calibration, noise, sigma)
    design_by_key = {
        atom.key: atom.evaluate(CALIBRATION_GRID)
        for atom in collection.generating_supports[0]
    }
    for support in collection.generating_supports[1:]:
        for atom in support:
            design_by_key.setdefault(atom.key, atom.evaluate(CALIBRATION_GRID))

    b0_curves, b0_independent = _fit_b0_models(
        dictionary,
        design,
        noise,
        validation_design,
        validation_values,
    )
    b1_curves = [_copy_deduplicated(model, model.option_id) for model in b0_curves]
    for independent_model, deduplicated_model in zip(b0_curves, b1_curves, strict=True):
        for points in (
            CALIBRATION_GRID,
            VALIDATION_GRID,
            INTERPOLATION_GRID,
            EXTRAPOLATION_GRID,
        ):
            np.testing.assert_allclose(
                independent_model.predict(points),
                deduplicated_model.predict(points),
                rtol=0.0,
                atol=1e-12,
            )
    b1_selected = _copy_deduplicated(
        b0_independent,
        "deduplicated_b0_selection",
    )
    for points in (
        CALIBRATION_GRID,
        VALIDATION_GRID,
        INTERPOLATION_GRID,
        EXTRAPOLATION_GRID,
    ):
        np.testing.assert_allclose(
            b0_independent.predict(points),
            b1_selected.predict(points),
            rtol=0.0,
            atol=1e-12,
        )
    b2_models = _fit_b2_models(dictionary, design, noise)
    b3_models = _fit_b3_models(dictionary, design, noise)
    b4_models = _fit_b4_models(noise)

    b5_model = _fit_b5_oracle(collection, design_by_key, noise)

    models = [
        *b0_curves,
        b0_independent,
        *b1_curves,
        b1_selected,
        *b2_models,
        *b3_models,
        *b4_models,
        b5_model,
    ]
    selected_models = {
        "B0": b0_independent,
        "B1": b1_selected,
        "B2": _select_by_validation(
            b2_models,
            {
                model.option_id: _metrics_for_model(
                    model,
                    validation_values,
                    interpolation_values,
                    extrapolation_values,
                )
                | model_complexity(model, len(dictionary), dictionary_keys)
                for model in b2_models
            },
        ),
        "B3": _select_by_validation(
            b3_models,
            {
                model.option_id: _metrics_for_model(
                    model,
                    validation_values,
                    interpolation_values,
                    extrapolation_values,
                )
                | model_complexity(model, len(dictionary), dictionary_keys)
                for model in b3_models
            },
        ),
        "B4": _select_by_validation(
            b4_models,
            {
                model.option_id: _metrics_for_model(
                    model,
                    validation_values,
                    interpolation_values,
                    extrapolation_values,
                )
                | model_complexity(model, len(dictionary), dictionary_keys)
                for model in b4_models
            },
        ),
    }
    selected_models["B5"] = b5_model
    selected_keys = {
        (method, model.option_id) for method, model in selected_models.items()
    }

    model_rows = []
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for model in models:
        selected = (
            model.method != "B5" and (model.method, model.option_id) in selected_keys
        )
        row = _model_record(
            collection,
            sigma,
            model,
            len(dictionary),
            validation_values,
            interpolation_values,
            extrapolation_values,
            rank_summary,
            dictionary_keys,
            selected,
        )
        model_rows.append(row)
        records[(model.method, model.option_id)] = row

    selected_rows = []
    for method, model in selected_models.items():
        row = records[(method, model.option_id)].copy()
        row["evaluation_seconds_per_test_grid"] = _measure_evaluation_seconds(model)
        row["evaluation_microseconds_per_test_grid"] = (
            row["evaluation_seconds_per_test_grid"] * 1e6
        )
        row["oracle_only"] = method == "B5"
        selected_rows.append(row)

    support_rows = []
    for output_index, support in enumerate(collection.generating_supports):
        support_rows.append(
            {
                "case_id": collection.case_id,
                "noise_sigma": sigma,
                "output_index": output_index,
                "method": "GROUND_TRUTH",
                "oracle_only": True,
                "atom_ids_json": json.dumps([atom.key for atom in support]),
            }
        )
    for method in ("B0", "B1", "B2", "B3"):
        model = selected_models[method]
        for output_index, support in enumerate(model.support_rows):
            support_rows.append(
                {
                    "case_id": collection.case_id,
                    "noise_sigma": sigma,
                    "output_index": output_index,
                    "method": method,
                    "oracle_only": False,
                    "atom_ids_json": json.dumps(
                        [model.atoms[index].key for index in support]
                    ),
                }
            )

    matched_rows = _matched_budget_rows(collection, sigma, model_rows, models)
    return model_rows, selected_rows, rank_rows, support_rows, matched_rows


def complexity_bounds(individual_atom_counts: list[int]) -> tuple[int, int]:
    if not individual_atom_counts or any(count < 0 for count in individual_atom_counts):
        raise ValueError(
            "Individual atom counts must be a nonempty list of nonnegative ints"
        )
    return max(individual_atom_counts), sum(individual_atom_counts)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return path_relative_to_root(value)
    return value


def path_relative_to_root(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(
            _jsonable(payload),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _support_key_matrix(
    collection: FunctionCollection,
) -> tuple[list[Atom], np.ndarray]:
    atom_map = {
        atom.key: atom for support in collection.generating_supports for atom in support
    }
    pool = [atom_map[key] for key in sorted(atom_map)]
    index = {atom.key: i for i, atom in enumerate(pool)}
    matrix = np.zeros((collection.output_count, len(pool)), dtype=np.int8)
    for output, support in enumerate(collection.generating_supports):
        for atom in support:
            matrix[output, index[atom.key]] = 1
    return pool, matrix


def smoke_test() -> dict[str, Any]:
    dictionary = build_dictionary()
    if len({atom.key for atom in dictionary}) != len(dictionary):
        raise AssertionError("Candidate dictionary contains duplicate atom IDs")
    if not np.isfinite(dictionary_matrix(dictionary, TEST_GRID)).all():
        raise AssertionError("A candidate atom is not finite on the evaluation grid")

    exact = build_collection("A1_complete", 4, "in_dictionary", seed=0)
    off_grid = build_collection("A3_none", 4, "off_grid", seed=1)
    if any(len(support) != 3 for support in exact.generating_supports):
        raise AssertionError("Each output must have three generating atoms")
    if any(
        atom.key in {candidate.key for candidate in dictionary}
        for support in off_grid.generating_supports
        for atom in support
    ):
        raise AssertionError("Off-grid target contains a candidate dictionary atom")
    expected_lower, expected_upper = complexity_bounds([1, 2, 3])
    if (expected_lower, expected_upper) != (3, 6):
        raise AssertionError("Shared complexity bound helper returned an invalid bound")

    simple_x = np.linspace(-0.5, 0.5, 25, dtype=np.float64)
    simple_design = np.column_stack(
        (np.exp(0.5 * simple_x), 1.0 / (1.0 - 0.2 * simple_x), simple_x)
    )
    simple_target = 2.0 * simple_design[:, 0] - 0.7 * simple_design[:, 1]
    simple_path = omp_paths(simple_design, simple_target, 2)
    if not simple_path or set(simple_path[0][0]) != {0}:
        raise AssertionError("OMP did not recover an exact one-atom control")

    model_rows, selected_rows, rank_rows, support_rows, matched_rows = run_case(
        exact, 0.0, dictionary
    )
    b0_by_id = {row["option_id"]: row for row in model_rows if row["method"] == "B0"}
    b1_by_id = {row["option_id"]: row for row in model_rows if row["method"] == "B1"}
    if {key for key in b0_by_id if key.startswith("k=")} != {
        key for key in b1_by_id if key.startswith("k=")
    }:
        raise AssertionError("B0 and B1 budget paths do not match")
    if len(selected_rows) != 6 or not rank_rows or not support_rows or not matched_rows:
        raise AssertionError("Smoke run did not exercise every required output")

    return {
        "status": "passed",
        "dictionary_atom_count": len(dictionary),
        "exact_support_count_per_output": 3,
        "off_grid_support_count_per_output": 3,
        "b0_b1_model_rows": len(b0_by_id) + len(b1_by_id),
        "selected_method_rows": len(selected_rows),
        "rank_rows": len(rank_rows),
        "matched_budget_rows": len(matched_rows),
        "functional_rank_a1": _rank_summary(exact.evaluate(CALIBRATION_GRID))[
            "numerical_rank"
        ],
    }


def _iter_collections():
    for regime in REGIMES:
        spacing_values = SPACING_LEVELS if regime == "A4_similar" else (None,)
        for output_count in OUTPUT_COUNTS:
            for condition in DICTIONARY_CONDITIONS:
                for seed in SEEDS:
                    for spacing in spacing_values:
                        yield build_collection(
                            regime,
                            output_count,
                            condition,
                            seed,
                            spacing,
                        )


def _aggregate_selected(
    selected_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in selected_rows:
        if row["method"] == "B5":
            continue
        key = (
            row["regime"],
            row["dictionary_condition"],
            row["method"],
            str(row["noise_sigma"]),
        )
        grouped.setdefault(key, []).append(row)
    summary = []
    for (regime, condition, method, sigma), rows in sorted(grouped.items()):
        summary.append(
            {
                "regime": regime,
                "dictionary_condition": condition,
                "method": method,
                "noise_sigma": float(sigma),
                "case_count": len(rows),
                "mean_test_global_relative_l2": float(
                    np.mean(
                        [
                            row["test_global_relative_l2"]
                            for row in rows
                            if row["test_global_relative_l2"] is not None
                        ]
                    )
                ),
                "median_test_global_relative_l2": float(
                    np.median(
                        [
                            row["test_global_relative_l2"]
                            for row in rows
                            if row["test_global_relative_l2"] is not None
                        ]
                    )
                ),
                "p90_test_global_relative_l2": float(
                    np.quantile(
                        [
                            row["test_global_relative_l2"]
                            for row in rows
                            if row["test_global_relative_l2"] is not None
                        ],
                        0.9,
                    )
                ),
                "mean_distinct_atom_count": float(
                    np.mean([row["distinct_functional_atom_count"] for row in rows])
                ),
                "mean_serialized_bytes_sparse": float(
                    np.mean([row["sparse_serialized_bytes"] for row in rows])
                ),
                "mean_estimated_evaluation_work": float(
                    np.mean([row["estimated_evaluation_work_units"] for row in rows])
                ),
            }
        )
    return summary


def _summary_payload(
    model_rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    rank_rows: list[dict[str, Any]],
    matched_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    method_summary = _aggregate_selected(selected_rows)
    matched_comparison = []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in matched_rows:
        if row["status"] != "ok":
            continue
        grouped.setdefault(
            (row["budget_type"], row["budget_level"], row["method"]), []
        ).append(row)
    for (budget_type, level, method), rows in sorted(grouped.items()):
        matched_comparison.append(
            {
                "budget_type": budget_type,
                "budget_level": level,
                "method": method,
                "case_count": len(rows),
                "mean_test_global_relative_l2": float(
                    np.mean([row["test_global_relative_l2"] for row in rows])
                ),
                "median_test_global_relative_l2": float(
                    np.median([row["test_global_relative_l2"] for row in rows])
                ),
            }
        )
    return {
        "experiment": "E04",
        "case_count": len(
            {(row["case_id"], row["noise_sigma"]) for row in selected_rows}
        ),
        "model_option_count": len(model_rows),
        "selected_model_count": len(selected_rows),
        "rank_record_count": len(rank_rows),
        "matched_budget_record_count": len(matched_rows),
        "selected_summary": method_summary,
        "matched_budget_summary": matched_comparison,
    }


def _representative_collection(
    regime: str,
    output_count: int,
    condition: str = "in_dictionary",
) -> FunctionCollection:
    spacing = 0.05 if regime == "A4_similar" else None
    return build_collection(
        regime,
        output_count,
        condition,
        seed=0,
        spacing=spacing,
    )


def _pareto_points(
    rows: list[dict[str, Any]],
    x_key: str,
    y_key: str,
) -> list[dict[str, Any]]:
    usable = [
        row
        for row in rows
        if row.get(x_key) is not None
        and row.get(y_key) is not None
        and float(row[x_key]) > 0.0
        and float(row[y_key]) >= 0.0
    ]
    usable.sort(key=lambda row: (float(row[x_key]), float(row[y_key])))
    frontier = []
    best_error = math.inf
    for row in usable:
        error = float(row[y_key])
        if error < best_error:
            frontier.append(row)
            best_error = error
    return frontier


def _save_plots(
    output_dir: Path,
    model_rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    rank_rows: list[dict[str, Any]],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    written = []
    method_colors = {
        "B0": "#1f77b4",
        "B1": "#ff7f0e",
        "B2": "#2ca02c",
        "B3": "#d62728",
        "B4": "#9467bd",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    line_grid = np.linspace(-0.75, 0.75, 301, dtype=np.float64)
    for axis, regime in zip(axes.flat, REGIMES, strict=True):
        collection = _representative_collection(regime, 8)
        values = collection.evaluate(line_grid)
        for output_index in range(collection.output_count):
            axis.plot(
                line_grid,
                values[:, output_index],
                linewidth=1.0,
                alpha=0.75,
                label=f"f{output_index + 1}",
            )
        axis.axvspan(-0.5, 0.5, color="grey", alpha=0.08)
        axis.set_title(regime.replace("_", " "))
        axis.set_xlabel("x")
        axis.set_ylabel("Function value")
    axes.flat[0].legend(ncol=2, fontsize=7)
    fig.suptitle("Representative vector-valued targets (p=8)")
    path = figure_dir / "e04_representative_targets.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path_relative_to_root(path))

    fig, axes = plt.subplots(4, 3, figsize=(16, 12), constrained_layout=True)
    column_titles = ("Ground truth", "B0 independent", "B2 S-OMP")
    for row_index, regime in enumerate(REGIMES):
        collection = _representative_collection(regime, 4)
        truth_atoms, truth_matrix = _support_key_matrix(collection)
        case_id = collection.case_id
        chosen = {
            row["method"]: row
            for row in selected_rows
            if row["case_id"] == case_id and row["noise_sigma"] == 0.0
        }
        truth_keys = {atom.key for atom in truth_atoms}
        recovered_keys = set()
        for method in ("B0", "B2"):
            record = chosen.get(method)
            if record:
                for support in json.loads(record["support_rows_json"]):
                    recovered_keys.update(support)
        all_keys = sorted(truth_keys | recovered_keys)
        key_index = {key: index for index, key in enumerate(all_keys)}
        matrices = [truth_matrix]
        for method in ("B0", "B2"):
            matrix = np.zeros((collection.output_count, len(all_keys)), dtype=np.int8)
            record = chosen.get(method)
            if record:
                for output_index, support in enumerate(
                    json.loads(record["support_rows_json"])
                ):
                    for atom_key in support:
                        matrix[output_index, key_index[atom_key]] = 1
            matrices.append(matrix)
        if truth_matrix.shape[1] != len(all_keys):
            expanded_truth = np.zeros(
                (collection.output_count, len(all_keys)), dtype=np.int8
            )
            for output_index, support in enumerate(collection.generating_supports):
                for atom in support:
                    expanded_truth[output_index, key_index[atom.key]] = 1
            matrices[0] = expanded_truth
        for column, (axis, matrix) in enumerate(
            zip(axes[row_index], matrices, strict=True)
        ):
            axis.imshow(
                matrix,
                aspect="auto",
                interpolation="nearest",
                cmap="Greens",
                vmin=0,
                vmax=1,
            )
            axis.set_title(column_titles[column] if row_index == 0 else "")
            axis.set_ylabel(f"{regime}\noutput")
            axis.set_xlabel("Atom index")
    fig.suptitle(
        "Generating and recovered support heatmaps (p=4, clean, in-dictionary)"
    )
    path = figure_dir / "e04_support_heatmaps.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path_relative_to_root(path))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, regime in zip(axes.flat, REGIMES, strict=True):
        collection = _representative_collection(regime, 8)
        rows = [
            row
            for row in rank_rows
            if row["case_id"] == collection.case_id
            and row["noise_sigma"] == 0.0
            and row["matrix_role"] == "clean_target_calibration"
        ]
        if rows:
            spectrum = np.asarray(
                json.loads(rows[0]["singular_values_json"]),
                dtype=np.float64,
            )
            axis.semilogy(
                np.arange(1, spectrum.size + 1),
                np.maximum(spectrum / spectrum[0], 1e-16),
                marker="o",
            )
        axis.set_title(regime.replace("_", " "))
        axis.set_xlabel("Singular-value index")
        axis.set_ylabel("Normalized singular value")
        axis.set_ylim(1e-16, 2)
    fig.suptitle("Calibration functional-matrix spectra (p=8)")
    path = figure_dir / "e04_singular_value_spectra.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path_relative_to_root(path))

    representative_ids = {
        _representative_collection(regime, 8).case_id for regime in REGIMES
    }
    representative_models = [
        row
        for row in model_rows
        if row["case_id"] in representative_ids
        and row["noise_sigma"] == 0.0
        and row["dictionary_condition"] == "in_dictionary"
        and row["method"] != "B5"
    ]
    figure_specs = (
        (
            "distinct_functional_atom_count",
            "Distinct functional atoms",
            "e04_error_vs_distinct_atoms.png",
        ),
        (
            "sparse_serialized_bytes",
            "Sparse serialized bytes",
            "e04_error_vs_serialized_size.png",
        ),
        (
            "estimated_evaluation_work_units",
            "Estimated evaluation work units / input",
            "e04_error_vs_evaluation_cost.png",
        ),
    )
    for x_key, x_label, filename in figure_specs:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        for axis, regime in zip(axes.flat, REGIMES, strict=True):
            case_id = _representative_collection(regime, 8).case_id
            for method in ("B0", "B1", "B2", "B3", "B4"):
                rows = [
                    row
                    for row in representative_models
                    if row["case_id"] == case_id and row["method"] == method
                ]
                rows.sort(key=lambda row: float(row[x_key]))
                if rows:
                    axis.plot(
                        [row[x_key] for row in rows],
                        [
                            max(float(row["test_global_relative_l2"]), 1e-16)
                            for row in rows
                        ],
                        marker=".",
                        linewidth=1.0,
                        markersize=4,
                        color=method_colors[method],
                        label=method,
                    )
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_title(regime.replace("_", " "))
            axis.set_xlabel(x_label)
            axis.set_ylabel("Held-out global relative L2")
        axes.flat[0].legend(fontsize=8)
        fig.suptitle("Reconstruction accuracy versus representation budget")
        path = figure_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path_relative_to_root(path))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, regime in zip(axes.flat, REGIMES, strict=True):
        case_id = _representative_collection(regime, 8).case_id
        rows = [row for row in representative_models if row["case_id"] == case_id]
        for method in ("B0", "B1", "B2", "B3", "B4"):
            method_rows = [row for row in rows if row["method"] == method]
            frontier = _pareto_points(
                method_rows,
                "sparse_serialized_bytes",
                "test_global_relative_l2",
            )
            if frontier:
                axis.plot(
                    [row["sparse_serialized_bytes"] for row in frontier],
                    [
                        max(float(row["test_global_relative_l2"]), 1e-16)
                        for row in frontier
                    ],
                    marker="o",
                    markersize=3,
                    color=method_colors[method],
                    label=method,
                )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(regime.replace("_", " "))
        axis.set_xlabel("Sparse serialized bytes")
        axis.set_ylabel("Held-out global relative L2")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Representation Pareto frontiers")
    path = figure_dir / "e04_pareto_frontiers.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path_relative_to_root(path))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    selected_index = {
        (row["case_id"], row["noise_sigma"], row["method"]): row
        for row in selected_rows
    }
    complexity_data = []
    for (case_id, sigma, method), independent in selected_index.items():
        if method != "B0" or sigma != 0.0:
            continue
        shared = selected_index.get((case_id, sigma, "B2"))
        if shared is None:
            continue
        individual_supports = json.loads(independent["support_rows_json"])
        counts = [len(support) for support in individual_supports]
        complexity_data.append(
            (
                independent["regime"],
                max(counts, default=0),
                sum(counts),
                int(shared["distinct_functional_atom_count"]),
            )
        )
    for axis, x_index, xlabel in (
        (axes[0], 1, "Maximum individual selected atoms"),
        (axes[1], 2, "Sum of individual selected atoms"),
    ):
        for regime in REGIMES:
            subset = [
                (point[x_index], point[3])
                for point in complexity_data
                if point[0] == regime
            ]
            if subset:
                axis.scatter(
                    [point[0] for point in subset],
                    [point[1] for point in subset],
                    s=14,
                    alpha=0.55,
                    label=regime,
                )
        axis.set_xlabel(xlabel)
        axis.set_ylabel("B2 shared atom count")
        axis.legend(fontsize=7)
    fig.suptitle("Joint atom counts versus individual support bounds")
    path = figure_dir / "e04_joint_vs_independent_complexity.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path_relative_to_root(path))

    fig, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    clean_selected = [
        row
        for row in selected_rows
        if row["noise_sigma"] == 0.0 and row["method"] != "B5"
    ]
    for method in ("B0", "B1", "B2", "B3", "B4"):
        rows = [row for row in clean_selected if row["method"] == method]
        axis.scatter(
            [row["functional_rank_calibration"] for row in rows],
            [max(float(row["test_global_relative_l2"]), 1e-16) for row in rows],
            s=12,
            alpha=0.45,
            color=method_colors[method],
            label=method,
        )
    axis.set_yscale("log")
    axis.set_xlabel("Calibration functional numerical rank")
    axis.set_ylabel("Held-out global relative L2")
    axis.legend()
    axis.set_title("Reconstruction error versus calibration functional rank")
    path = figure_dir / "e04_error_vs_functional_rank.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path_relative_to_root(path))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for axis, metric, ylabel in (
        (axes[0], "interpolation_global_relative_l2", "Interpolation relative L2"),
        (axes[1], "extrapolation_global_relative_l2", "Extrapolation relative L2"),
    ):
        positions = np.arange(5)
        width = 0.34
        for condition_index, condition in enumerate(DICTIONARY_CONDITIONS):
            means = []
            for method in ("B0", "B1", "B2", "B3", "B4"):
                vals = [
                    row[metric]
                    for row in selected_rows
                    if row["method"] == method
                    and row["dictionary_condition"] == condition
                    and row["noise_sigma"] == 0.0
                    and row[metric] is not None
                ]
                means.append(float(np.mean(vals)) if vals else np.nan)
            axis.bar(
                positions + (condition_index - 0.5) * width,
                means,
                width,
                label=condition.replace("_", " "),
            )
        axis.set_xticks(positions, ("B0", "B1", "B2", "B3", "B4"))
        axis.set_yscale("log")
        axis.set_ylabel(ylabel)
        axis.legend(fontsize=8)
    fig.suptitle("In-dictionary versus off-grid reconstruction")
    path = figure_dir / "e04_in_vs_off_grid.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path_relative_to_root(path))
    return written


def run_experiment(output_dir: Path = RESULTS) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    output_dir.relative_to(ROOT)
    started = time.perf_counter()
    dictionary = build_dictionary()
    all_model_rows = []
    all_selected_rows = []
    all_rank_rows = []
    all_support_rows = []
    all_matched_rows = []
    for collection in _iter_collections():
        for sigma in NOISE_LEVELS:
            (
                model_rows,
                selected_rows,
                rank_rows,
                support_rows,
                matched_rows,
            ) = run_case(collection, sigma, dictionary)
            all_model_rows.extend(model_rows)
            all_selected_rows.extend(selected_rows)
            all_rank_rows.extend(rank_rows)
            all_support_rows.extend(support_rows)
            all_matched_rows.extend(matched_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "model_results": ("e04_model_results.csv", all_model_rows),
        "selected_models": ("e04_selected_models.csv", all_selected_rows),
        "matched_budgets": ("e04_matched_budgets.csv", all_matched_rows),
        "rank_results": ("e04_rank_results.csv", all_rank_rows),
        "supports": ("e04_supports.csv", all_support_rows),
    }
    output_files = {}
    for label, (filename, rows) in files.items():
        output_path = output_dir / filename
        _write_csv(output_path, rows)
        output_files[label] = path_relative_to_root(output_path)

    figures = _save_plots(
        output_dir,
        all_model_rows,
        all_selected_rows,
        all_rank_rows,
    )
    runtime = time.perf_counter() - started
    summary = _summary_payload(
        all_model_rows,
        all_selected_rows,
        all_rank_rows,
        all_matched_rows,
    )
    summary.update(
        {
            "runtime_seconds": runtime,
            "output_files": output_files,
            "figures": figures,
            "dictionary_atom_count": len(dictionary),
            "dictionary_bytes": sum(2 + 8 * len(atom.parameters) for atom in dictionary)
            + 8,
            "cpu_only": True,
            "dtype": "float64",
        }
    )
    metadata = {
        "experiment": "E04",
        "dtype": "float64",
        "cpu_only": True,
        "runtime_environment": {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
            "matplotlib": importlib.metadata.version("matplotlib"),
        },
        "generation_seeds": list(SEEDS),
        "output_counts": list(OUTPUT_COUNTS),
        "sharing_regimes": list(REGIMES),
        "dictionary_conditions": list(DICTIONARY_CONDITIONS),
        "noise_levels": list(NOISE_LEVELS),
        "spacing_levels": list(SPACING_LEVELS),
        "calibration_grid": CALIBRATION_GRID.tolist(),
        "validation_grid": VALIDATION_GRID.tolist(),
        "interpolation_grid": INTERPOLATION_GRID.tolist(),
        "extrapolation_grid": EXTRAPOLATION_GRID.tolist(),
        "validation_tolerance": VALIDATION_TOLERANCE,
        "rank_relative_tolerance": RANK_RELATIVE_TOLERANCE,
        "zero_output_relative_tolerance": ZERO_OUTPUT_RELATIVE_TOLERANCE,
        "max_individual_omp_atoms": MAX_INDIVIDUAL_ATOMS,
        "max_somp_atoms": ("min(3*p, calibration point count, dictionary size)"),
        "dictionary": [
            {
                "atom_id": atom.key,
                "family": atom.family,
                "parameters": list(atom.parameters),
            }
            for atom in dictionary
        ],
        "dictionary_storage_convention": {
            "float64_bytes": 8,
            "dictionary_index_bytes": 4,
            "family_code_bytes": 1,
            "parameter_count_bytes": 1,
            "model_header_bytes": 8,
            "fixed_dictionary_bytes": sum(
                2 + 8 * len(atom.parameters) for atom in dictionary
            )
            + 8,
            "amortization": "fixed candidate dictionary counted once, outside per-model bytes",
        },
        "methods": {
            "B0": "independent OMP; validation-selected per-output support",
            "B1": "deduplicated B0 pool; coefficients/predictions unchanged",
            "B2": "output-RMS-normalized simultaneous OMP",
            "B3": "0-2 common S-OMP atoms plus up to 3 per-output OMP atoms",
            "B4": "calibration-fitted degree-12 Chebyshev coefficient SVD",
            "B5": "ground-truth support oracle; excluded from competitive ranking",
        },
        "case_count": summary["case_count"],
        "model_option_count": summary["model_option_count"],
        "selected_model_count": summary["selected_model_count"],
        "runtime_seconds": runtime,
        "reproduction_command": (
            "python experiments/synthetic/e04_joint_functional_reconstruction.py --smoke && "
            "python experiments/synthetic/e04_joint_functional_reconstruction.py"
        ),
        "output_files": output_files,
        "figures": figures,
    }
    _save_json(output_dir / "e04_results.json", summary)
    _save_json(output_dir / "e04_metadata.json", metadata)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run bounded smoke checks")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS,
        help="directory under the repository for CSV, JSON, and figure outputs",
    )
    arguments = parser.parse_args()
    if arguments.smoke:
        print(json.dumps(smoke_test(), indent=2, allow_nan=False))
        return
    summary = run_experiment(arguments.output_dir)
    print(
        json.dumps(
            {
                "experiment": summary["experiment"],
                "runtime_seconds": summary["runtime_seconds"],
                "case_count": summary["case_count"],
                "model_option_count": summary["model_option_count"],
                "output_files": summary["output_files"],
                "figures": summary["figures"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
