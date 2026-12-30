"""Numerically explicit structural descriptors and sparse basis selection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .signature_families import signatures_from_taylor_coefficients

DESCRIPTOR_RELATIVE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class DescriptorResult:
    values: np.ndarray | None
    status: str


@dataclass(frozen=True)
class SparseBasisFit:
    atom_indices: tuple[int, ...]
    coefficients: np.ndarray
    calibration_relative_error: float
    rank: int
    condition_number: float
    status: str


def normalized_function_values(values: np.ndarray) -> DescriptorResult:
    """Normalize sampled function values by their root-mean-square."""
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError("function values must be one-dimensional")
    if not np.isfinite(data).all():
        return DescriptorResult(None, "nonfinite_function_values")
    scale = float(np.sqrt(np.mean(np.square(data))))
    if scale == 0.0:
        return DescriptorResult(None, "exact_zero_function_norm")
    return DescriptorResult(data / scale, "ok")


def _taylor_coefficients(raw_derivatives: np.ndarray) -> np.ndarray:
    coefficients = np.empty_like(raw_derivatives)
    factorial = 1.0
    for n, derivative in enumerate(raw_derivatives):
        if n > 1:
            factorial *= n
        coefficients[n] = derivative / factorial
    return coefficients


def _invalid(status: str) -> DescriptorResult:
    return DescriptorResult(None, status)


def derivative_descriptors(
    raw_derivatives: np.ndarray,
    relative_tolerance: float = DESCRIPTOR_RELATIVE_TOLERANCE,
) -> dict[str, DescriptorResult]:
    """Build D1, D2, D3 and D5 from one raw derivative jet s_0..s_11.

    D4 requires optimization and is intentionally produced by the experiment
    runner. No invalid anchor or denominator is replaced by an epsilon.
    """
    derivatives = np.asarray(raw_derivatives, dtype=np.float64)
    if derivatives.ndim != 1 or derivatives.size != 12:
        raise ValueError("raw_derivatives must contain s_0 through s_11")
    if not np.isfinite(relative_tolerance) or relative_tolerance < 0.0:
        raise ValueError("relative_tolerance must be finite and nonnegative")
    if not np.isfinite(derivatives).all():
        invalid = _invalid("nonfinite_raw_derivative")
        return {name: invalid for name in ("D1", "D2", "D3", "D5")}

    coefficients = _taylor_coefficients(derivatives)

    coefficient_scale = float(np.max(np.abs(coefficients)))
    if coefficients[0] == 0.0:
        d1 = _invalid("exact_zero_c0")
    elif abs(coefficients[0]) <= relative_tolerance * coefficient_scale:
        d1 = _invalid("near_zero_c0")
    else:
        d1 = DescriptorResult(coefficients / coefficients[0], "ok")

    ratios = np.empty(10, dtype=np.float64)
    ratio_status = "ok"
    for n in range(10):
        local_scale = max(abs(float(derivatives[n])), abs(float(derivatives[n + 1])))
        denominator = float(derivatives[n])
        if denominator == 0.0:
            ratio_status = f"exact_zero_ratio_denominator_at_{n}"
            break
        if local_scale > 0.0 and abs(denominator) <= relative_tolerance * local_scale:
            ratio_status = f"near_zero_ratio_denominator_at_{n}"
            break
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            ratios[n] = derivatives[n + 1] / denominator
        if not np.isfinite(ratios[n]):
            ratio_status = f"nonfinite_ratio_at_{n}"
            break
    d2 = (
        DescriptorResult(ratios, "ok")
        if ratio_status == "ok"
        else _invalid(ratio_status)
    )

    signature_points = signatures_from_taylor_coefficients(
        coefficients, relative_tolerance=relative_tolerance
    )
    signature_status = next(
        (
            f"{point.status}_at_{point.order}"
            for point in signature_points
            if point.status != "defined" or point.value is None
        ),
        "ok",
    )
    signature_signal = np.asarray(
        [point.value for point in signature_points if point.value is not None],
        dtype=np.float64,
    )
    if signature_status == "ok" and signature_signal.size == 10:
        d3 = DescriptorResult(signature_signal - 1.0, "ok")
    elif signature_status == "ok":
        d3 = _invalid("incomplete_signature_sequence")
    else:
        d3 = _invalid(signature_status)

    anchors = derivatives[:2]
    anchor_scale = float(np.max(np.abs(anchors)))
    if derivatives[0] == 0.0:
        d5 = _invalid("exact_zero_s0")
    elif (
        anchor_scale > 0.0 and abs(derivatives[0]) <= relative_tolerance * anchor_scale
    ):
        d5 = _invalid("near_zero_s0")
    elif derivatives[1] == 0.0:
        d5 = _invalid("exact_zero_s1")
    elif (
        anchor_scale > 0.0 and abs(derivatives[1]) <= relative_tolerance * anchor_scale
    ):
        d5 = _invalid("near_zero_s1")
    else:
        with np.errstate(
            over="ignore", divide="ignore", invalid="ignore", under="ignore"
        ):
            ratio0 = derivatives[1] / derivatives[0]
            powers = np.power(ratio0, np.arange(2, 12, dtype=np.int64))
            denominators = derivatives[0] * powers
        if not np.isfinite(ratio0) or not np.isfinite(denominators).all():
            d5 = _invalid("nonfinite_canonical_coefficients")
        elif np.any(denominators == 0.0):
            d5 = _invalid("underflowed_canonical_scale")
        else:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                canonical = coefficients[2:] / denominators
            d5 = (
                DescriptorResult(canonical, "ok")
                if np.isfinite(canonical).all()
                else _invalid("nonfinite_canonical_coefficients")
            )

    return {"D1": d1, "D2": d2, "D3": d3, "D5": d5}


def fit_linear_coefficients(
    atom_matrix: np.ndarray,
    observations: np.ndarray,
) -> SparseBasisFit:
    """Fit linear coefficients for a frozen atom set using SVD least squares."""
    matrix = np.asarray(atom_matrix, dtype=np.float64)
    target = np.asarray(observations, dtype=np.float64)
    if matrix.ndim != 2 or target.ndim != 1 or matrix.shape[0] != target.size:
        raise ValueError("atom_matrix and observations have incompatible shapes")
    if matrix.shape[1] == 0:
        raise ValueError("at least one atom is required")
    if not np.isfinite(matrix).all() or not np.isfinite(target).all():
        return SparseBasisFit((), np.empty(0), math.inf, 0, math.inf, "nonfinite_input")
    target_norm = float(np.linalg.norm(target))
    if target_norm == 0.0:
        return SparseBasisFit(
            (), np.empty(0), math.inf, 0, math.inf, "exact_zero_target_norm"
        )
    coefficients, _, rank, singular_values = np.linalg.lstsq(matrix, target, rcond=None)
    if not np.isfinite(coefficients).all():
        return SparseBasisFit(
            (), coefficients, math.inf, int(rank), math.inf, "nonfinite_solution"
        )
    residual = target - matrix @ coefficients
    relative_error = float(np.linalg.norm(residual) / target_norm)
    condition = (
        float(singular_values[0] / singular_values[-1])
        if singular_values.size and singular_values[-1] > 0.0
        else math.inf
    )
    status = "ok" if int(rank) == matrix.shape[1] else "rank_deficient"
    return SparseBasisFit(
        tuple(range(matrix.shape[1])),
        coefficients,
        relative_error,
        int(rank),
        condition,
        status,
    )


def greedy_sparse_bases(
    atom_matrix: np.ndarray,
    observations: np.ndarray,
    max_atoms: int = 3,
) -> list[SparseBasisFit]:
    """Greedily select one through max_atoms by calibration SSE reduction."""
    matrix = np.asarray(atom_matrix, dtype=np.float64)
    target = np.asarray(observations, dtype=np.float64)
    if matrix.ndim != 2 or target.ndim != 1 or matrix.shape[0] != target.size:
        raise ValueError("atom_matrix and observations have incompatible shapes")
    if not 1 <= max_atoms <= matrix.shape[1]:
        raise ValueError("max_atoms must be between one and the dictionary size")
    if not np.isfinite(matrix).all() or not np.isfinite(target).all():
        return []
    if float(np.linalg.norm(target)) == 0.0:
        return []

    selected: list[int] = []
    results: list[SparseBasisFit] = []
    for _ in range(max_atoms):
        candidates: list[tuple[float, int, np.ndarray, int, float]] = []
        for atom_index in range(matrix.shape[1]):
            if atom_index in selected:
                continue
            indices = [*selected, atom_index]
            submatrix = matrix[:, indices]
            coefficients, _, rank, singular_values = np.linalg.lstsq(
                submatrix, target, rcond=None
            )
            if int(rank) != len(indices) or not np.isfinite(coefficients).all():
                continue
            residual = target - submatrix @ coefficients
            squared_error = float(np.dot(residual, residual))
            condition = (
                float(singular_values[0] / singular_values[-1])
                if singular_values.size and singular_values[-1] > 0.0
                else math.inf
            )
            candidates.append(
                (squared_error, atom_index, coefficients, int(rank), condition)
            )
        if not candidates:
            break
        _, chosen, coefficients, rank, condition = min(
            candidates, key=lambda item: (item[0], item[1])
        )
        selected.append(chosen)
        submatrix = matrix[:, selected]
        residual = target - submatrix @ coefficients
        relative_error = float(np.linalg.norm(residual) / np.linalg.norm(target))
        results.append(
            SparseBasisFit(
                tuple(selected),
                coefficients.copy(),
                relative_error,
                rank,
                condition,
                "ok",
            )
        )
    return results
