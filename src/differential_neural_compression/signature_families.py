"""Compact signature atom families and Taylor-coefficient recurrence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

SignatureFamily = Literal["algebraic", "geometric", "mixed", "shifted_mixed"]

FAMILY_PARAMETER_NAMES: dict[SignatureFamily, tuple[str, ...]] = {
    "algebraic": ("theta", "alpha"),
    "geometric": ("theta", "rho"),
    "mixed": ("theta", "rho", "alpha"),
    "shifted_mixed": ("theta", "rho", "alpha", "gamma"),
}
SIGNATURE_DENOMINATOR_RELATIVE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class SignaturePoint:
    order: int
    value: float | None
    status: str
    local_denominator_ratio: float | None
    sign_change: bool


@dataclass(frozen=True)
class CoefficientReconstruction:
    coefficients: np.ndarray
    status: str
    first_failure_order: int | None


def family_parameter_count(
    family: SignatureFamily, atom_count: int, include_anchors: bool = False
) -> int:
    """Count free atom parameters, optionally including the two Taylor anchors."""
    if family not in FAMILY_PARAMETER_NAMES:
        raise ValueError(f"Unknown signature family: {family}")
    if atom_count not in (1, 2, 3):
        raise ValueError("atom_count must be one of 1, 2, or 3")
    count = len(FAMILY_PARAMETER_NAMES[family]) * atom_count
    return count + (2 if include_anchors else 0)


def signature_atoms(
    orders: np.ndarray, family: SignatureFamily, parameters: np.ndarray
) -> np.ndarray:
    """Evaluate the selected atoms; parameters are flattened atom-by-atom."""
    if family not in FAMILY_PARAMETER_NAMES:
        raise ValueError(f"Unknown signature family: {family}")
    n = np.asarray(orders, dtype=np.int64)
    if n.ndim != 1 or np.any(n < 0):
        raise ValueError(
            "orders must be a one-dimensional array of nonnegative integers"
        )

    values = np.asarray(parameters, dtype=np.float64)
    stride = len(FAMILY_PARAMETER_NAMES[family])
    if values.ndim != 1 or values.size == 0 or values.size % stride:
        raise ValueError(
            f"{family} parameters must be a nonempty flat sequence in groups of {stride}"
        )
    atom_count = values.size // stride
    if atom_count not in (1, 2, 3):
        raise ValueError("signature families support one, two, or three atoms")
    if not np.isfinite(values).all():
        raise ValueError("signature parameters must be finite")

    atoms = np.empty((atom_count, n.size), dtype=np.float64)
    for atom_index, atom_values in enumerate(values.reshape(atom_count, stride)):
        theta = float(atom_values[0])
        if family == "algebraic":
            alpha = float(atom_values[1])
            if alpha <= 0.0:
                raise ValueError("algebraic alpha must be positive")
            atoms[atom_index] = theta / np.power(n + 1.0, alpha)
        elif family == "geometric":
            rho = float(atom_values[1])
            if rho == 0.0:
                atoms[atom_index] = theta * (n == 0)
            else:
                atoms[atom_index] = theta * np.power(rho, n)
        elif family == "mixed":
            rho, alpha = float(atom_values[1]), float(atom_values[2])
            if alpha <= 0.0:
                raise ValueError("mixed alpha must be positive")
            geometric = (
                np.asarray(n == 0, dtype=np.float64) if rho == 0.0 else np.power(rho, n)
            )
            atoms[atom_index] = theta * geometric / np.power(n + 1.0, alpha)
        else:
            rho, alpha, gamma = map(float, atom_values[1:])
            if alpha <= 0.0:
                raise ValueError("shifted mixed alpha must be positive")
            if gamma <= 0.0:
                raise ValueError("shifted mixed gamma must be positive")
            geometric = (
                np.asarray(n == 0, dtype=np.float64) if rho == 0.0 else np.power(rho, n)
            )
            atoms[atom_index] = theta * geometric / np.power(n + gamma, alpha)
    return atoms


def evaluate_signature_family(
    orders: np.ndarray, family: SignatureFamily, parameters: np.ndarray
) -> np.ndarray:
    """Evaluate M_n = 1 + the sum of the selected family atoms."""
    return 1.0 + np.sum(signature_atoms(orders, family, parameters), axis=0)


def signatures_from_taylor_coefficients(
    coefficients: np.ndarray,
    relative_tolerance: float = SIGNATURE_DENOMINATOR_RELATIVE_TOLERANCE,
) -> list[SignaturePoint]:
    """Compute M_n from c_n with local conditioning diagnostics.

    The denominator is checked relative to its own adjacent coefficient
    triple, not against a global raw-derivative scale. Ill-conditioned but
    nonzero signatures retain their computed value and are explicitly marked.
    """
    c = np.asarray(coefficients, dtype=np.float64)
    if c.ndim != 1:
        raise ValueError("coefficients must be one-dimensional")
    if not np.isfinite(relative_tolerance) or relative_tolerance < 0.0:
        raise ValueError("relative_tolerance must be finite and nonnegative")

    points = []
    for n in range(max(0, c.size - 2)):
        triple = c[n : n + 3]
        sign_change = bool(
            (
                triple[0] != 0.0
                and triple[1] != 0.0
                and np.signbit(triple[0]) != np.signbit(triple[1])
            )
            or (
                triple[1] != 0.0
                and triple[2] != 0.0
                and np.signbit(triple[1]) != np.signbit(triple[2])
            )
        )
        if not np.isfinite(triple).all():
            points.append(SignaturePoint(n, None, "nonfinite_input", None, sign_change))
            continue
        scale = float(np.max(np.abs(triple)))
        denominator = float(triple[1])
        if denominator == 0.0:
            points.append(
                SignaturePoint(n, None, "exact_zero_denominator", 0.0, sign_change)
            )
            continue
        denominator_ratio = abs(denominator) / scale
        normalized = triple / scale
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            value = (
                (n + 2.0)
                / (n + 1.0)
                * (normalized[0] / normalized[1])
                * (normalized[2] / normalized[1])
            )
        if not np.isfinite(value):
            points.append(
                SignaturePoint(
                    n, None, "nonfinite_signature", denominator_ratio, sign_change
                )
            )
            continue
        status = (
            "ill_conditioned_denominator"
            if denominator_ratio <= relative_tolerance
            else "defined"
        )
        points.append(
            SignaturePoint(n, float(value), status, denominator_ratio, sign_change)
        )
    return points


def reconstruct_taylor_coefficients(
    signatures: np.ndarray,
    c0: float,
    c1: float,
    order: int,
) -> CoefficientReconstruction:
    """Recover c_0..c_order without forming factorial-scaled derivatives."""
    if order < 1:
        raise ValueError("order must be at least one")
    m = np.asarray(signatures, dtype=np.float64)
    required = max(0, order - 1)
    if m.ndim != 1 or m.size < required:
        raise ValueError(f"at least {required} signatures are required")

    coefficients = np.full(order + 1, np.nan, dtype=np.float64)
    if not np.isfinite(c0) or not np.isfinite(c1):
        return CoefficientReconstruction(coefficients, "nonfinite_anchor", 0)
    if c0 == 0.0:
        return CoefficientReconstruction(coefficients, "zero_initial_anchor", 0)
    if c1 == 0.0:
        return CoefficientReconstruction(coefficients, "zero_first_anchor", 1)

    coefficients[:2] = (c0, c1)
    ratio = c1 / c0
    if not np.isfinite(ratio):
        return CoefficientReconstruction(coefficients, "nonfinite_anchor_ratio", 1)

    for n in range(order - 1):
        if not np.isfinite(m[n]):
            return CoefficientReconstruction(coefficients, "nonfinite_signature", n)
        next_ratio = m[n] * (n + 1.0) / (n + 2.0) * ratio
        next_coefficient = coefficients[n + 1] * next_ratio
        if not np.isfinite(next_ratio) or not np.isfinite(next_coefficient):
            return CoefficientReconstruction(
                coefficients, "nonfinite_reconstruction", n + 2
            )
        coefficients[n + 2] = next_coefficient
        if next_coefficient == 0.0 and n + 2 < order:
            return CoefficientReconstruction(
                coefficients, "exact_zero_reconstructed_coefficient", n + 2
            )
        ratio = next_ratio
    return CoefficientReconstruction(coefficients, "complete", None)
