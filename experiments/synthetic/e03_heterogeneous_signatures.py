"""Reproduce E03: differential-signature models for heterogeneous functions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from differential_neural_compression.signature_families import (
    FAMILY_PARAMETER_NAMES,
    SignatureFamily,
    evaluate_signature_family,
    family_parameter_count,
    reconstruct_taylor_coefficients,
    signatures_from_taylor_coefficients,
)

RESULTS = ROOT / "results"
FAMILIES: tuple[SignatureFamily, ...] = (
    "algebraic",
    "geometric",
    "mixed",
    "shifted_mixed",
)
ATOM_COUNTS = (1, 2, 3)
OBSERVATION_COUNTS = (8, 16)
NOISE_SIGMAS = (1e-8, 1e-6, 1e-4, 1e-2)
NOISE_MODELS = ("relative_coefficient", "additive_coefficient")
SEEDS = (0, 1, 2, 3, 4)
RECONSTRUCTION_DEGREE = 32
REFERENCE_ORDER = 128
REFERENCE_CONVERGENCE_TOLERANCE = 1e-12
THETA_BOUNDS = (-0.04, 0.04)
RHO_BOUNDS = (-0.8, 0.8)
ALPHA_BOUNDS = (0.25, 2.0)
GAMMA_BOUNDS = (0.5, 4.0)
OPTIMIZER_STARTS = 2
OPTIMIZER_MAX_NFEV_PER_START = 60
OPTIMIZER_TOLERANCE = 1e-9
SIGNATURE_DENOMINATOR_TOLERANCE = 1e-12
FUNCTION_ACCURACY_THRESHOLD = 1e-2
PADE_CONDITION_THRESHOLD = 1e12
PADE_REAL_POLE_TOLERANCE = 1e-8
INTERPOLATION_GRID = np.linspace(-0.5, 0.5, 101, dtype=np.float64)
LEFT_GENERALIZATION_GRID = np.linspace(-1.0, -0.5, 51, endpoint=False, dtype=np.float64)
RIGHT_GENERALIZATION_GRID = np.linspace(0.5, 1.0, 51, endpoint=True, dtype=np.float64)[
    1:
]
GENERALIZATION_GRID = np.concatenate(
    (LEFT_GENERALIZATION_GRID, RIGHT_GENERALIZATION_GRID)
)
FULL_EVALUATION_GRID = np.concatenate(
    (LEFT_GENERALIZATION_GRID, INTERPOLATION_GRID, RIGHT_GENERALIZATION_GRID)
)

ANALYTICAL_EXPECTATIONS = {
    "pure_exponential": "M_n = 1",
    "reciprocal_rational": "M_n = 1 + 1/(n+1)",
    "negative_fractional_power": "M_n = 1 + 1/(n+p), p=0.7",
    "positive_fractional_power": "M_n = (p-n-1)/(p-n), p=1.7",
    "shifted_logarithm": "M_0 depends on its constant anchor; M_n = 1+1/n for n>=1",
    "unshifted_logarithm": "M_0 = 0 is defined, but c_0=0 prevents anchored recurrence",
}


@dataclass(frozen=True)
class Target:
    target_id: str
    category: str
    description: str
    coefficients: np.ndarray
    evaluate: Callable[[np.ndarray], np.ndarray]
    amplitude_configuration: str
    generated_from_signature: bool = False
    generator_family: str | None = None
    generator_atom_count: int | None = None
    reference_validation_error: float | None = None


@dataclass
class FitOutcome:
    parameters: np.ndarray | None
    status: str
    converged: bool
    nfev: int
    runtime_seconds: float
    objective_rmse: float | None
    selected_start: int | None
    successful_starts: int
    failed_starts: int
    start_statuses: list[str]


def _exp_coefficients(amplitude: float, rate: float, order: int) -> np.ndarray:
    coefficients = np.zeros(order + 1, dtype=np.float64)
    coefficients[0] = amplitude
    for n in range(order):
        coefficients[n + 1] = coefficients[n] * rate / (n + 1)
    return coefficients


def _rational_coefficients(amplitude: float, rate: float, order: int) -> np.ndarray:
    coefficients = np.empty(order + 1, dtype=np.float64)
    coefficients[0] = amplitude
    for n in range(order):
        coefficients[n + 1] = coefficients[n] * rate
    return coefficients


def _negative_fractional_coefficients(
    amplitude: float, rate: float, exponent: float, order: int
) -> np.ndarray:
    coefficients = np.empty(order + 1, dtype=np.float64)
    coefficients[0] = amplitude
    for n in range(order):
        coefficients[n + 1] = coefficients[n] * rate * (exponent + n) / (n + 1)
    return coefficients


def _positive_fractional_coefficients(
    amplitude: float, rate: float, exponent: float, order: int
) -> np.ndarray:
    coefficients = np.empty(order + 1, dtype=np.float64)
    coefficients[0] = amplitude
    for n in range(order):
        coefficients[n + 1] = coefficients[n] * rate * (exponent - n) / (n + 1)
    return coefficients


def _logarithm_coefficients(
    constant: float, amplitude: float, rate: float, order: int
) -> np.ndarray:
    coefficients = np.zeros(order + 1, dtype=np.float64)
    coefficients[0] = constant
    for n in range(1, order + 1):
        coefficients[n] = amplitude * (-1.0) ** (n + 1) * rate**n / n
    return coefficients


def raw_derivatives_from_coefficients(coefficients: np.ndarray) -> np.ndarray:
    """Convert a short coefficient vector to raw derivatives with overflow flags."""
    c = np.asarray(coefficients, dtype=np.float64)
    result = np.empty_like(c)
    factorial = 1.0
    for n, value in enumerate(c):
        if n > 1:
            factorial *= n
        result[n] = value * factorial
    return result


def _target(
    target_id: str,
    category: str,
    description: str,
    coefficients: np.ndarray,
    evaluate: Callable[[np.ndarray], np.ndarray],
    amplitude_configuration: object,
) -> Target:
    return Target(
        target_id=target_id,
        category=category,
        description=description,
        coefficients=np.asarray(coefficients, dtype=np.float64),
        evaluate=evaluate,
        amplitude_configuration=json.dumps(
            amplitude_configuration, sort_keys=True, separators=(",", ":")
        ),
    )


def _make_analytical_targets(order: int) -> list[Target]:
    targets = []

    exp_amplitude, exp_rate = 1.3, 0.7
    targets.append(
        _target(
            "control_pure_exponential",
            "analytical_control",
            "1.3*exp(0.7*x)",
            _exp_coefficients(exp_amplitude, exp_rate, order),
            lambda x, a=exp_amplitude, r=exp_rate: a * np.exp(r * x),
            {"amplitude": exp_amplitude, "rate": exp_rate},
        )
    )

    rational_rate = 0.4
    targets.append(
        _target(
            "control_reciprocal_rational",
            "analytical_control",
            "1/(1-0.4*x)",
            _rational_coefficients(1.0, rational_rate, order),
            lambda x, r=rational_rate: 1.0 / (1.0 - r * x),
            {"amplitude": 1.0, "rate": rational_rate},
        )
    )

    negative_exponent = 0.7
    targets.append(
        _target(
            "control_negative_fractional_power",
            "analytical_control",
            "(1-0.4*x)^(-0.7)",
            _negative_fractional_coefficients(
                1.0, rational_rate, negative_exponent, order
            ),
            lambda x, r=rational_rate, p=negative_exponent: (1.0 - r * x) ** (-p),
            {"amplitude": 1.0, "rate": rational_rate, "exponent": negative_exponent},
        )
    )

    positive_exponent = 1.7
    targets.append(
        _target(
            "control_positive_fractional_power",
            "analytical_control",
            "(1+0.4*x)^1.7",
            _positive_fractional_coefficients(
                1.0, rational_rate, positive_exponent, order
            ),
            lambda x, r=rational_rate, p=positive_exponent: (1.0 + r * x) ** p,
            {"amplitude": 1.0, "rate": rational_rate, "exponent": positive_exponent},
        )
    )

    shifted_constant = 2.0
    targets.append(
        _target(
            "control_shifted_logarithm",
            "analytical_control",
            "2+log(1+0.4*x)",
            _logarithm_coefficients(shifted_constant, 1.0, rational_rate, order),
            lambda x, c=shifted_constant, r=rational_rate: c + np.log1p(r * x),
            {"constant": shifted_constant, "log_amplitude": 1.0, "rate": rational_rate},
        )
    )

    targets.append(
        _target(
            "diagnostic_unshifted_logarithm",
            "zero_anchor_diagnostic",
            "log(1+0.4*x), c_0=0",
            _logarithm_coefficients(0.0, 1.0, rational_rate, order),
            lambda x, r=rational_rate: np.log1p(r * x),
            {"constant": 0.0, "log_amplitude": 1.0, "rate": rational_rate},
        )
    )
    return targets


def _sum_coefficients(*terms: np.ndarray) -> np.ndarray:
    return np.sum(np.stack(terms, axis=0), axis=0, dtype=np.float64)


def _make_heterogeneous_targets(order: int) -> list[Target]:
    rate = 0.4
    targets = []

    for index, (exp_a, rational_a) in enumerate(((1.0, 1.0), (0.65, 1.35)), start=1):
        coefficients = _sum_coefficients(
            _exp_coefficients(exp_a, 0.7, order),
            _rational_coefficients(rational_a, rate, order),
        )
        targets.append(
            _target(
                f"heterogeneous_exponential_rational_{index}",
                "heterogeneous",
                f"{exp_a}*exp(0.7*x)+{rational_a}/(1-0.4*x)",
                coefficients,
                lambda x, a=exp_a, b=rational_a, r=rate: (
                    a * np.exp(0.7 * x) + b / (1.0 - r * x)
                ),
                {"exponential_amplitude": exp_a, "rational_amplitude": rational_a},
            )
        )

    for index, (exp_a, log_a) in enumerate(((1.0, 1.0), (0.8, 1.2)), start=1):
        coefficients = _sum_coefficients(
            _exp_coefficients(exp_a, 0.6, order),
            _logarithm_coefficients(0.0, log_a, rate, order),
        )
        targets.append(
            _target(
                f"heterogeneous_exponential_logarithmic_{index}",
                "heterogeneous",
                f"{exp_a}*exp(0.6*x)+{log_a}*log(1+0.4*x)",
                coefficients,
                lambda x, a=exp_a, b=log_a, r=rate: (
                    a * np.exp(0.6 * x) + b * np.log1p(r * x)
                ),
                {"exponential_amplitude": exp_a, "logarithmic_amplitude": log_a},
            )
        )

    for index, (exp_a, fraction_a) in enumerate(((1.0, 1.0), (1.25, 0.75)), start=1):
        coefficients = _sum_coefficients(
            _exp_coefficients(exp_a, 0.5, order),
            _negative_fractional_coefficients(fraction_a, rate, 0.7, order),
        )
        targets.append(
            _target(
                f"heterogeneous_exponential_fractional_{index}",
                "heterogeneous",
                f"{exp_a}*exp(0.5*x)+{fraction_a}*(1-0.4*x)^(-0.7)",
                coefficients,
                lambda x, a=exp_a, b=fraction_a, r=rate: (
                    a * np.exp(0.5 * x) + b * (1.0 - r * x) ** (-0.7)
                ),
                {"exponential_amplitude": exp_a, "fractional_amplitude": fraction_a},
            )
        )

    amplitude_triplets = ((1.0, 1.0, 1.0), (0.65, 1.25, 0.8), (1.35, 0.7, 1.15))
    for index, (exp_a, rational_a, log_a) in enumerate(amplitude_triplets, start=1):
        coefficients = _sum_coefficients(
            _exp_coefficients(exp_a, 0.5, order),
            _rational_coefficients(rational_a, rate, order),
            _logarithm_coefficients(0.0, log_a, rate, order),
        )
        targets.append(
            _target(
                f"heterogeneous_three_family_{index}",
                "heterogeneous",
                f"{exp_a}*exp(0.5*x)+{rational_a}/(1-0.4*x)+{log_a}*log(1+0.4*x)",
                coefficients,
                lambda x, a=exp_a, b=rational_a, c=log_a, r=rate: (
                    a * np.exp(0.5 * x) + b / (1.0 - r * x) + c * np.log1p(r * x)
                ),
                {
                    "exponential_amplitude": exp_a,
                    "rational_amplitude": rational_a,
                    "logarithmic_amplitude": log_a,
                },
            )
        )
    return targets


def _make_signature_generated_target(
    target_id: str,
    family: SignatureFamily,
    parameters: np.ndarray,
    c0: float,
    c1: float,
) -> Target:
    orders = np.arange(REFERENCE_ORDER - 1, dtype=np.int64)
    signatures = evaluate_signature_family(orders, family, parameters)
    reconstruction = reconstruct_taylor_coefficients(
        signatures, c0, c1, REFERENCE_ORDER
    )
    if reconstruction.status != "complete":
        raise ValueError(
            f"{target_id}: synthetic coefficient recurrence failed: "
            f"{reconstruction.status}"
        )
    coefficients = reconstruction.coefficients
    if not np.isfinite(coefficients).all():
        raise ValueError(f"{target_id}: synthetic coefficients are non-finite")

    short_coefficients = coefficients[:97]
    x = FULL_EVALUATION_GRID
    short_values = np.polynomial.polynomial.polyval(x, short_coefficients)
    reference_values = np.polynomial.polynomial.polyval(x, coefficients)
    denominator = np.linalg.norm(reference_values)
    convergence_error = (
        float(np.linalg.norm(short_values - reference_values) / denominator)
        if denominator > 0.0
        else math.inf
    )
    if convergence_error > REFERENCE_CONVERGENCE_TOLERANCE:
        raise ValueError(
            f"{target_id}: order-96 reference does not converge to order-128 "
            f"reference: {convergence_error}"
        )

    return Target(
        target_id=target_id,
        category="signature_generated_control",
        description=f"Taylor series generated by known {family} signature atoms",
        coefficients=coefficients,
        evaluate=lambda points, c=coefficients: np.polynomial.polynomial.polyval(
            points, c
        ),
        amplitude_configuration=json.dumps(
            {"anchors_c0_c1": [c0, c1]},
            separators=(",", ":"),
        ),
        generated_from_signature=True,
        generator_family=family,
        generator_atom_count=(len(parameters) // len(FAMILY_PARAMETER_NAMES[family])),
        reference_validation_error=convergence_error,
    )


def build_targets(order: int = REFERENCE_ORDER) -> list[Target]:
    targets = _make_analytical_targets(order)
    targets.extend(_make_heterogeneous_targets(order))
    targets.extend(
        [
            _make_signature_generated_target(
                "synthetic_algebraic_k1",
                "algebraic",
                np.asarray([0.03, 1.1], dtype=np.float64),
                1.2,
                0.25,
            ),
            _make_signature_generated_target(
                "synthetic_mixed_k2",
                "mixed",
                np.asarray([0.02, 0.35, 0.7, -0.015, -0.2, 1.2], dtype=np.float64),
                1.1,
                0.2,
            ),
            _make_signature_generated_target(
                "synthetic_shifted_mixed_k3",
                "shifted_mixed",
                np.asarray(
                    [
                        0.012,
                        0.4,
                        0.6,
                        1.2,
                        -0.009,
                        -0.3,
                        1.3,
                        2.0,
                        0.006,
                        0.15,
                        0.9,
                        0.7,
                    ],
                    dtype=np.float64,
                ),
                1.3,
                0.18,
            ),
        ]
    )
    if order != REFERENCE_ORDER:
        targets = [
            Target(
                target.target_id,
                target.category,
                target.description,
                target.coefficients[: order + 1],
                target.evaluate,
                target.amplitude_configuration,
                target.generated_from_signature,
                target.generator_family,
                target.generator_atom_count,
                target.reference_validation_error,
            )
            for target in targets
        ]
    return targets


def _observation_digest(coefficients: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(coefficients, dtype=np.float64).tobytes()
    ).hexdigest()


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def _relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float | None:
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if not np.isfinite(pred).all() or not np.isfinite(ref).all():
        return None
    denominator = float(np.linalg.norm(ref))
    if denominator == 0.0:
        return None
    return float(np.linalg.norm(pred - ref) / denominator)


def _absolute_rmse(prediction: np.ndarray, reference: np.ndarray) -> float | None:
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if not np.isfinite(pred).all() or not np.isfinite(ref).all():
        return None
    return float(np.sqrt(np.mean(np.square(pred - ref, dtype=np.float64))))


def _fixed_bounds(
    family: SignatureFamily, atom_count: int
) -> tuple[np.ndarray, np.ndarray]:
    lows = []
    highs = []
    for _ in range(atom_count):
        for name in FAMILY_PARAMETER_NAMES[family]:
            if name == "theta":
                low, high = THETA_BOUNDS
            elif name == "rho":
                low, high = RHO_BOUNDS
            elif name == "alpha":
                low, high = ALPHA_BOUNDS
            else:
                low, high = GAMMA_BOUNDS
            lows.append(low)
            highs.append(high)
    return np.asarray(lows, dtype=np.float64), np.asarray(highs, dtype=np.float64)


def _initial_values(family: SignatureFamily, atom_count: int) -> tuple[np.ndarray, ...]:
    starts = []
    start_specs = (
        (0.015 / atom_count, 1.0, 0.25, 1.5),
        (-0.02 / atom_count, 1.5, -0.35, 2.0),
    )
    names = FAMILY_PARAMETER_NAMES[family]
    for theta, alpha, rho, gamma in start_specs:
        values = []
        for _ in range(atom_count):
            per_atom = {"theta": theta, "alpha": alpha, "rho": rho, "gamma": gamma}
            values.extend(per_atom[name] for name in names)
        starts.append(np.asarray(values, dtype=np.float64))
    return tuple(starts)


def _run_multistart(
    objective: Callable[[np.ndarray], np.ndarray],
    family: SignatureFamily,
    atom_count: int,
) -> FitOutcome:
    from scipy.optimize import least_squares

    started = time.perf_counter()
    lower, upper = _fixed_bounds(family, atom_count)
    starts = _initial_values(family, atom_count)
    candidates = []
    statuses = []
    successful_starts = 0
    failed_starts = 0
    nfev = 0
    for start_index, initial in enumerate(starts):
        try:
            fit = least_squares(
                objective,
                initial,
                bounds=(lower, upper),
                method="trf",
                max_nfev=OPTIMIZER_MAX_NFEV_PER_START,
                ftol=OPTIMIZER_TOLERANCE,
                xtol=OPTIMIZER_TOLERANCE,
                gtol=OPTIMIZER_TOLERANCE,
                x_scale="jac",
            )
        except (
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
            FloatingPointError,
        ) as error:
            failed_starts += 1
            statuses.append(f"start_{start_index}:exception:{type(error).__name__}")
            continue
        nfev += int(fit.nfev)
        finite = np.isfinite(fit.x).all() and np.isfinite(fit.fun).all()
        if not finite:
            failed_starts += 1
            statuses.append(f"start_{start_index}:nonfinite")
            continue
        if fit.success:
            successful_starts += 1
        else:
            failed_starts += 1
        statuses.append(
            f"start_{start_index}:{'converged' if fit.success else 'not_converged'}"
        )
        candidates.append(
            (
                float(np.mean(np.square(fit.fun))),
                start_index,
                fit.x.copy(),
                bool(fit.success),
            )
        )

    runtime = time.perf_counter() - started
    if not candidates:
        return FitOutcome(
            None,
            "all_starts_failed",
            False,
            nfev,
            runtime,
            None,
            None,
            successful_starts,
            failed_starts,
            statuses,
        )

    objective_rmse, selected_start, parameters, converged = min(
        candidates, key=lambda candidate: candidate[0]
    )
    if converged and failed_starts:
        status = "converged_with_other_start_failures"
    elif converged:
        status = "converged"
    else:
        status = "best_finite_start_not_converged"
    return FitOutcome(
        parameters,
        status,
        converged,
        nfev,
        runtime,
        math.sqrt(objective_rmse),
        selected_start,
        successful_starts,
        failed_starts,
        statuses,
    )


def _fit_signature_family(
    method: str,
    family: SignatureFamily,
    atom_count: int,
    observed_coefficients: np.ndarray,
    observed_signatures: np.ndarray | None,
    n_observations: int,
) -> FitOutcome:
    if observed_coefficients[0] == 0.0:
        return FitOutcome(
            None, "zero_initial_anchor", False, 0, 0.0, None, None, 0, 0, []
        )
    if observed_coefficients[1] == 0.0:
        return FitOutcome(
            None, "zero_first_anchor", False, 0, 0.0, None, None, 0, 0, []
        )

    orders = np.arange(n_observations - 2, dtype=np.int64)
    if method == "signature_space":
        if observed_signatures is None:
            return FitOutcome(
                None,
                "undefined_observed_signature",
                False,
                0,
                0.0,
                None,
                None,
                0,
                0,
                [],
            )
        signal_scale = _rms(observed_signatures - 1.0)
        if signal_scale == 0.0:
            signal_scale = 1.0

        def objective(parameters: np.ndarray) -> np.ndarray:
            predicted = evaluate_signature_family(orders, family, parameters)
            return (predicted - observed_signatures) / signal_scale

    elif method == "coefficient_space":
        observed_higher = observed_coefficients[2:n_observations]
        coefficient_scale = _rms(observed_higher)
        if coefficient_scale == 0.0:
            coefficient_scale = 1.0

        def objective(parameters: np.ndarray) -> np.ndarray:
            predicted_signatures = evaluate_signature_family(orders, family, parameters)
            reconstruction = reconstruct_taylor_coefficients(
                predicted_signatures,
                float(observed_coefficients[0]),
                float(observed_coefficients[1]),
                n_observations - 1,
            )
            if reconstruction.status != "complete":
                raise FloatingPointError(reconstruction.status)
            return (
                reconstruction.coefficients[2:n_observations] - observed_higher
            ) / coefficient_scale

    else:
        raise ValueError(f"Unknown fitting method: {method}")
    return _run_multistart(objective, family, atom_count)


def _pade_degrees(n_observations: int) -> tuple[int, int]:
    denominator_degree = n_observations // 2
    numerator_degree = n_observations - denominator_degree - 1
    return numerator_degree, denominator_degree


def _pade_fit(observed_coefficients: np.ndarray) -> dict[str, object]:
    from scipy.linalg import LinAlgWarning, lstsq

    count = observed_coefficients.size
    numerator_degree, denominator_degree = _pade_degrees(count)
    rows = np.arange(numerator_degree + 1, count, dtype=np.int64)
    matrix = np.asarray(
        [
            [
                observed_coefficients[n - j] if n >= j else 0.0
                for j in range(1, denominator_degree + 1)
            ]
            for n in rows
        ],
        dtype=np.float64,
    )
    rhs = -observed_coefficients[rows]
    condition = float(np.linalg.cond(matrix)) if matrix.size else math.inf
    warnings_list = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", LinAlgWarning)
            denominator_free, _, rank, singular_values = lstsq(
                matrix, rhs, lapack_driver="gelsd"
            )
            warnings_list.extend(str(item.message) for item in caught)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        return {
            "status": f"solve_failed:{type(error).__name__}",
            "numerator_degree": numerator_degree,
            "denominator_degree": denominator_degree,
            "parameter_count": numerator_degree + 1 + denominator_degree,
            "condition_number": condition,
            "rank": 0,
            "numerator": None,
            "denominator": None,
            "real_poles": [],
            "warnings": warnings_list,
        }

    denominator = np.concatenate(
        ([1.0], np.asarray(denominator_free, dtype=np.float64))
    )
    numerator = np.empty(numerator_degree + 1, dtype=np.float64)
    for n in range(numerator_degree + 1):
        numerator[n] = sum(
            denominator[j] * observed_coefficients[n - j]
            for j in range(min(n, denominator_degree) + 1)
        )
    if denominator_degree:
        roots = np.roots(denominator[::-1])
    else:
        roots = np.asarray([], dtype=np.complex128)
    real_poles = [
        float(root.real)
        for root in roots
        if abs(root.imag) <= PADE_REAL_POLE_TOLERANCE * max(1.0, abs(float(root.real)))
        and -1.0 <= float(root.real) <= 1.0
    ]
    if int(rank) < denominator_degree:
        status = "rank_deficient"
    elif condition > PADE_CONDITION_THRESHOLD:
        status = "ill_conditioned"
    elif real_poles:
        status = "real_pole_in_evaluation_interval"
    elif warnings_list:
        status = "solver_warning"
    else:
        status = "ok"
    return {
        "status": status,
        "numerator_degree": numerator_degree,
        "denominator_degree": denominator_degree,
        "parameter_count": numerator_degree + 1 + denominator_degree,
        "condition_number": condition,
        "rank": int(rank),
        "smallest_singular_value": (
            float(singular_values[-1]) if len(singular_values) else None
        ),
        "numerator": numerator,
        "denominator": denominator,
        "real_poles": real_poles,
        "warnings": warnings_list,
    }


def _pade_series(
    numerator: np.ndarray, denominator: np.ndarray, order: int
) -> np.ndarray:
    coefficients = np.zeros(order + 1, dtype=np.float64)
    for n in range(order + 1):
        numerator_value = numerator[n] if n < numerator.size else 0.0
        coefficients[n] = numerator_value - sum(
            denominator[j] * coefficients[n - j]
            for j in range(1, min(n, denominator.size - 1) + 1)
        )
    return coefficients


def _pade_evaluate(
    numerator: np.ndarray, denominator: np.ndarray, points: np.ndarray
) -> np.ndarray:
    top = np.polynomial.polynomial.polyval(points, numerator)
    bottom = np.polynomial.polynomial.polyval(points, denominator)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return top / bottom


def _signature_error_metrics(
    predicted_coefficients: np.ndarray, observed_coefficients: np.ndarray
) -> dict[str, object]:
    observed_points = signatures_from_taylor_coefficients(
        observed_coefficients,
        relative_tolerance=SIGNATURE_DENOMINATOR_TOLERANCE,
    )
    predicted_points = signatures_from_taylor_coefficients(
        predicted_coefficients,
        relative_tolerance=SIGNATURE_DENOMINATOR_TOLERANCE,
    )
    count = min(len(observed_points), len(predicted_points))
    paired = [
        (observed_points[i].value, predicted_points[i].value)
        for i in range(count)
        if observed_points[i].value is not None
        and predicted_points[i].value is not None
    ]
    absolute = (
        np.asarray([predicted - observed for observed, predicted in paired])
        if paired
        else np.asarray([], dtype=np.float64)
    )
    observed_values = (
        np.asarray([observed for observed, _ in paired], dtype=np.float64)
        if paired
        else np.asarray([], dtype=np.float64)
    )
    relative = (
        float(np.linalg.norm(absolute) / np.linalg.norm(observed_values))
        if paired and np.linalg.norm(observed_values) > 0.0
        else None
    )
    statuses = [point.status for point in observed_points[:count]]
    return {
        "signature_absolute_rmse": (
            float(np.sqrt(np.mean(np.square(absolute)))) if paired else None
        ),
        "signature_relative_l2_error": relative,
        "signature_comparison_count": len(paired),
        "signature_observed_count": len(observed_points[:count]),
        "signature_exact_zero_denominator_count": statuses.count(
            "exact_zero_denominator"
        ),
        "signature_ill_conditioned_count": statuses.count(
            "ill_conditioned_denominator"
        ),
        "signature_nonfinite_count": sum(
            status.startswith("nonfinite") for status in statuses
        ),
        "signature_sign_change_count": sum(
            point.sign_change for point in observed_points[:count]
        ),
    }


def _functional_metrics(
    prediction: Callable[[np.ndarray], np.ndarray],
    target: Target,
    predicted_coefficients: np.ndarray,
) -> dict[str, object]:
    metrics: dict[str, object] = {
        "interpolation_absolute_rmse": None,
        "interpolation_relative_l2_error": None,
        "generalization_absolute_rmse": None,
        "generalization_relative_l2_error": None,
        "full_interval_absolute_rmse": None,
        "full_interval_relative_l2_error": None,
        "function_eval_status": "finite",
    }
    if not np.isfinite(predicted_coefficients).all():
        metrics["function_eval_status"] = "nonfinite_reconstructed_coefficients"
        return metrics
    for label, grid in (
        ("interpolation", INTERPOLATION_GRID),
        ("generalization", GENERALIZATION_GRID),
        ("full_interval", FULL_EVALUATION_GRID),
    ):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            predicted = np.asarray(prediction(grid), dtype=np.float64)
        exact = np.asarray(target.evaluate(grid), dtype=np.float64)
        metrics[f"{label}_absolute_rmse"] = _absolute_rmse(predicted, exact)
        metrics[f"{label}_relative_l2_error"] = _relative_l2(predicted, exact)
        if not np.isfinite(predicted).all():
            metrics["function_eval_status"] = "nonfinite_function_evaluation"
    return metrics


def _coefficient_metrics(
    predicted_coefficients: np.ndarray,
    observed_coefficients: np.ndarray,
    reference_coefficients: np.ndarray,
    n_observations: int,
) -> dict[str, object]:
    observed_prediction = predicted_coefficients[:n_observations]
    observed = observed_coefficients[:n_observations]
    heldout_prediction = predicted_coefficients[
        n_observations : RECONSTRUCTION_DEGREE + 1
    ]
    heldout_reference = reference_coefficients[
        n_observations : RECONSTRUCTION_DEGREE + 1
    ]
    return {
        "observed_coefficient_absolute_rmse": _absolute_rmse(
            observed_prediction, observed
        ),
        "observed_coefficient_relative_l2_error": _relative_l2(
            observed_prediction, observed
        ),
        "heldout_coefficient_absolute_rmse": _absolute_rmse(
            heldout_prediction, heldout_reference
        ),
        "heldout_coefficient_relative_l2_error": _relative_l2(
            heldout_prediction, heldout_reference
        ),
        "heldout_coefficient_count": heldout_reference.size,
    }


def _budget_matched_taylor_metrics(
    total_representation_parameters: int,
    n_observations: int,
    observed_coefficients: np.ndarray,
    target: Target,
) -> dict[str, object]:
    if total_representation_parameters > n_observations:
        return {
            "budget_matched_taylor_coefficient_count": total_representation_parameters,
            "budget_matched_taylor_status": "insufficient_observed_coefficients",
            "budget_matched_taylor_interpolation_relative_l2_error": None,
            "budget_matched_taylor_generalization_relative_l2_error": None,
        }
    coefficients = np.zeros(RECONSTRUCTION_DEGREE + 1, dtype=np.float64)
    coefficients[:total_representation_parameters] = observed_coefficients[
        :total_representation_parameters
    ]
    prediction = lambda points: np.polynomial.polynomial.polyval(points, coefficients)
    values = _functional_metrics(prediction, target, coefficients)
    return {
        "budget_matched_taylor_coefficient_count": total_representation_parameters,
        "budget_matched_taylor_status": "evaluated",
        "budget_matched_taylor_interpolation_relative_l2_error": values[
            "interpolation_relative_l2_error"
        ],
        "budget_matched_taylor_generalization_relative_l2_error": values[
            "generalization_relative_l2_error"
        ],
    }


def _make_base_row(
    target: Target,
    n_observations: int,
    sigma: float,
    noise_model: str,
    seed: int,
    observed_coefficients: np.ndarray,
) -> dict[str, object]:
    return {
        "target_id": target.target_id,
        "target_category": target.category,
        "target_description": target.description,
        "amplitude_configuration": target.amplitude_configuration,
        "generated_from_signature_control": target.generated_from_signature,
        "generator_family_for_reference_only": target.generator_family,
        "generator_atom_count_for_reference_only": target.generator_atom_count,
        "reference_order_96_vs_128_relative_error": target.reference_validation_error,
        "N": n_observations,
        "sigma": sigma,
        "noise_model": noise_model,
        "seed": seed,
        "observation_sha256": _observation_digest(observed_coefficients),
    }


def _evaluate_model_row(
    row: dict[str, object],
    target: Target,
    observed_coefficients: np.ndarray,
    reference_coefficients: np.ndarray,
    n_observations: int,
    predicted_coefficients: np.ndarray,
    prediction: Callable[[np.ndarray], np.ndarray],
    free_parameter_count: int,
    parameter_count: int,
    fit_finite: bool,
    converged: bool,
    fit_status: str,
    evaluation_status: str | None = None,
) -> dict[str, object]:
    finite_coefficients = bool(np.isfinite(predicted_coefficients).all())
    coefficient_metrics = _coefficient_metrics(
        predicted_coefficients,
        observed_coefficients,
        reference_coefficients,
        n_observations,
    )
    signature_metrics = _signature_error_metrics(
        predicted_coefficients[:n_observations],
        observed_coefficients,
    )
    functional = _functional_metrics(
        prediction,
        target,
        predicted_coefficients,
    )
    function_error = functional["interpolation_relative_l2_error"]
    function_accurate = (
        function_error is not None
        and math.isfinite(float(function_error))
        and float(function_error) <= FUNCTION_ACCURACY_THRESHOLD
        and evaluation_status in (None, "ok")
    )
    finite_solution = (
        fit_finite
        and finite_coefficients
        and functional["function_eval_status"] == "finite"
    )
    valid_solution = finite_solution and converged
    if evaluation_status not in (None, "ok"):
        valid_solution = False
    row.update(
        {
            "free_model_parameter_count": free_parameter_count,
            "total_representation_parameter_count": parameter_count,
            "finite_solution": finite_solution,
            "converged": converged,
            "valid_solution": valid_solution,
            "function_accurate": function_accurate,
            "fit_status": fit_status,
            "evaluation_status": evaluation_status,
        }
    )
    row.update(coefficient_metrics)
    row.update(signature_metrics)
    row.update(functional)
    return row


def _fit_rows_for_configuration(
    target: Target,
    n_observations: int,
    sigma: float,
    noise_model: str,
    seed: int,
    observed_coefficients: np.ndarray,
) -> list[dict[str, object]]:
    base = _make_base_row(
        target, n_observations, sigma, noise_model, seed, observed_coefficients
    )
    observed_points = signatures_from_taylor_coefficients(
        observed_coefficients,
        relative_tolerance=SIGNATURE_DENOMINATOR_TOLERANCE,
    )
    observed_signatures = np.asarray(
        [
            point.value
            for point in observed_points[: n_observations - 2]
            if point.value is not None
        ],
        dtype=np.float64,
    )
    all_fit_signatures_defined = len(observed_signatures) == n_observations - 2
    has_ill_conditioned_observation = any(
        point.status == "ill_conditioned_denominator"
        for point in observed_points[: n_observations - 2]
    )
    reference = target.coefficients
    rows = []

    for family in FAMILIES:
        for atom_count in ATOM_COUNTS:
            free_count = family_parameter_count(family, atom_count)
            representation_count = family_parameter_count(
                family, atom_count, include_anchors=True
            )
            for method in ("signature_space", "coefficient_space"):
                method_started = time.perf_counter()
                method_row = dict(base)
                method_row.update(
                    {
                        "method": method,
                        "family": family,
                        "atom_count": atom_count,
                        "optimizer_start_count": OPTIMIZER_STARTS,
                        "optimizer_max_nfev_per_start": OPTIMIZER_MAX_NFEV_PER_START,
                        "observation_count": n_observations,
                        "signature_observation_count": n_observations - 2,
                        "optimizer_nfev": 0,
                        "runtime_seconds": 0.0,
                        "optimizer_runtime_seconds": 0.0,
                        "optimizer_objective_rmse": None,
                        "optimizer_selected_start": None,
                        "optimizer_successful_starts": 0,
                        "optimizer_failed_starts": 0,
                        "optimizer_start_statuses": "[]",
                        "estimated_parameters": None,
                        "observed_signature_ill_conditioned": (
                            has_ill_conditioned_observation
                        ),
                        "pade_numerator_degree": None,
                        "pade_denominator_degree": None,
                        "pade_condition_number": None,
                        "pade_real_poles_in_interval": "[]",
                        "pade_parameter_count": None,
                    }
                )
                if target.category == "zero_anchor_diagnostic":
                    outcome = FitOutcome(
                        None,
                        "zero_target_initial_anchor",
                        False,
                        0,
                        0.0,
                        None,
                        None,
                        0,
                        0,
                        [],
                    )
                elif method == "signature_space" and not all_fit_signatures_defined:
                    outcome = FitOutcome(
                        None,
                        "undefined_observed_signature",
                        False,
                        0,
                        0.0,
                        None,
                        None,
                        0,
                        0,
                        [],
                    )
                else:
                    outcome = _fit_signature_family(
                        method,
                        family,
                        atom_count,
                        observed_coefficients,
                        observed_signatures if all_fit_signatures_defined else None,
                        n_observations,
                    )
                method_row.update(
                    {
                        "optimizer_nfev": outcome.nfev,
                        "optimizer_runtime_seconds": outcome.runtime_seconds,
                        "optimizer_objective_rmse": outcome.objective_rmse,
                        "optimizer_selected_start": outcome.selected_start,
                        "optimizer_successful_starts": outcome.successful_starts,
                        "optimizer_failed_starts": outcome.failed_starts,
                        "optimizer_start_statuses": json.dumps(outcome.start_statuses),
                        "estimated_parameters": (
                            json.dumps(outcome.parameters.tolist())
                            if outcome.parameters is not None
                            else None
                        ),
                    }
                )
                if outcome.parameters is None:
                    failed_coefficients = np.full(
                        RECONSTRUCTION_DEGREE + 1, np.nan, dtype=np.float64
                    )
                    failed_prediction = lambda points: np.full_like(
                        points, np.nan, dtype=np.float64
                    )
                    evaluated = _evaluate_model_row(
                        method_row,
                        target,
                        observed_coefficients,
                        reference,
                        n_observations,
                        failed_coefficients,
                        failed_prediction,
                        free_count,
                        representation_count,
                        False,
                        False,
                        outcome.status,
                    )
                    evaluated["validity_reason"] = outcome.status
                    evaluated.update(
                        {
                            "budget_matched_taylor_coefficient_count": representation_count,
                            "budget_matched_taylor_status": (
                                "insufficient_observed_coefficients"
                                if representation_count > n_observations
                                else "not_evaluated_due_to_fit_failure"
                            ),
                            "budget_matched_taylor_interpolation_relative_l2_error": None,
                            "budget_matched_taylor_generalization_relative_l2_error": None,
                        }
                    )
                    evaluated["runtime_seconds"] = time.perf_counter() - method_started
                    rows.append(evaluated)
                    continue

                fitted_signatures = evaluate_signature_family(
                    np.arange(RECONSTRUCTION_DEGREE - 1, dtype=np.int64),
                    family,
                    outcome.parameters,
                )
                reconstruction = reconstruct_taylor_coefficients(
                    fitted_signatures,
                    float(observed_coefficients[0]),
                    float(observed_coefficients[1]),
                    RECONSTRUCTION_DEGREE,
                )
                predicted_coefficients = reconstruction.coefficients
                prediction = lambda points, c=predicted_coefficients: (
                    np.polynomial.polynomial.polyval(points, c)
                )
                validity_status = "ok"
                if reconstruction.status != "complete":
                    validity_status = reconstruction.status
                elif has_ill_conditioned_observation:
                    validity_status = "ill_conditioned_observed_signature"
                evaluated = _evaluate_model_row(
                    method_row,
                    target,
                    observed_coefficients,
                    reference,
                    n_observations,
                    predicted_coefficients,
                    prediction,
                    free_count,
                    representation_count,
                    bool(np.isfinite(outcome.parameters).all()),
                    outcome.converged,
                    outcome.status,
                    validity_status,
                )
                evaluated["optimizer_converged"] = outcome.converged
                evaluated["valid_solution"] = (
                    evaluated["valid_solution"] and validity_status == "ok"
                )
                evaluated["validity_reason"] = validity_status
                evaluated.update(
                    _budget_matched_taylor_metrics(
                        representation_count,
                        n_observations,
                        observed_coefficients,
                        target,
                    )
                )
                evaluated["runtime_seconds"] = time.perf_counter() - method_started
                rows.append(evaluated)

    direct_started = time.perf_counter()
    direct_coefficients = np.zeros(RECONSTRUCTION_DEGREE + 1, dtype=np.float64)
    direct_coefficients[:n_observations] = observed_coefficients
    direct_row = dict(base)
    direct_row.update(
        {
            "method": "direct_taylor_observed",
            "family": None,
            "atom_count": None,
            "optimizer_start_count": 0,
            "optimizer_max_nfev_per_start": 0,
            "observation_count": n_observations,
            "signature_observation_count": n_observations - 2,
            "optimizer_nfev": 0,
            "runtime_seconds": 0.0,
            "optimizer_runtime_seconds": 0.0,
            "optimizer_objective_rmse": None,
            "optimizer_selected_start": None,
            "optimizer_successful_starts": 0,
            "optimizer_failed_starts": 0,
            "optimizer_start_statuses": "[]",
            "estimated_parameters": None,
            "observed_signature_ill_conditioned": has_ill_conditioned_observation,
            "pade_numerator_degree": None,
            "pade_denominator_degree": None,
            "pade_condition_number": None,
            "pade_real_poles_in_interval": "[]",
            "pade_parameter_count": None,
            "budget_matched_taylor_coefficient_count": n_observations,
            "budget_matched_taylor_status": "same_as_direct_taylor_observed",
            "budget_matched_taylor_interpolation_relative_l2_error": None,
            "budget_matched_taylor_generalization_relative_l2_error": None,
        }
    )
    direct_prediction = lambda points: np.polynomial.polynomial.polyval(
        points, direct_coefficients
    )
    direct_result = _evaluate_model_row(
        direct_row,
        target,
        observed_coefficients,
        reference,
        n_observations,
        direct_coefficients,
        direct_prediction,
        n_observations,
        n_observations,
        True,
        True,
        "evaluated",
    )
    direct_result["validity_reason"] = (
        "finite_observed_polynomial"
        if direct_result["finite_solution"]
        else "nonfinite_observed_polynomial"
    )
    direct_result["runtime_seconds"] = time.perf_counter() - direct_started
    rows.append(direct_result)

    pade_started = time.perf_counter()
    pade = _pade_fit(observed_coefficients)
    pade_coefficients = (
        _pade_series(pade["numerator"], pade["denominator"], RECONSTRUCTION_DEGREE)
        if pade["numerator"] is not None and pade["denominator"] is not None
        else np.full(RECONSTRUCTION_DEGREE + 1, np.nan, dtype=np.float64)
    )
    pade_row = dict(base)
    pade_row.update(
        {
            "method": "pade",
            "family": None,
            "atom_count": None,
            "optimizer_start_count": 0,
            "optimizer_max_nfev_per_start": 0,
            "observation_count": n_observations,
            "signature_observation_count": n_observations - 2,
            "optimizer_nfev": 0,
            "runtime_seconds": 0.0,
            "optimizer_runtime_seconds": 0.0,
            "optimizer_objective_rmse": None,
            "optimizer_selected_start": None,
            "optimizer_successful_starts": 0,
            "optimizer_failed_starts": 0,
            "optimizer_start_statuses": "[]",
            "estimated_parameters": (
                json.dumps(
                    {
                        "numerator": pade["numerator"].tolist(),
                        "denominator": pade["denominator"].tolist(),
                    }
                )
                if pade["numerator"] is not None
                else None
            ),
            "observed_signature_ill_conditioned": has_ill_conditioned_observation,
            "pade_numerator_degree": pade["numerator_degree"],
            "pade_denominator_degree": pade["denominator_degree"],
            "pade_condition_number": pade["condition_number"],
            "pade_rank": pade["rank"],
            "pade_real_poles_in_interval": json.dumps(pade["real_poles"]),
            "pade_parameter_count": pade["parameter_count"],
            "pade_solver_warnings": json.dumps(pade["warnings"]),
        }
    )
    if pade["numerator"] is not None and pade["denominator"] is not None:
        pade_prediction = lambda points, p=pade["numerator"], q=pade["denominator"]: (
            _pade_evaluate(p, q, points)
        )
    else:
        pade_prediction = lambda points: np.full_like(points, np.nan, dtype=np.float64)
    pade_finite = bool(np.isfinite(pade_coefficients).all())
    pade_converged = (
        pade["numerator"] is not None
        and pade["denominator"] is not None
        and int(pade["rank"]) == int(pade["denominator_degree"])
    )
    pole_status = (
        "real_pole_in_evaluation_interval"
        if pade["real_poles"]
        else (str(pade["status"]) if pade["status"] != "ok" else "ok")
    )
    pade_result = _evaluate_model_row(
        pade_row,
        target,
        observed_coefficients,
        reference,
        n_observations,
        pade_coefficients,
        pade_prediction,
        int(pade["parameter_count"]),
        int(pade["parameter_count"]),
        pade_finite,
        pade_converged,
        str(pade["status"]),
        pole_status,
    )
    pade_result["validity_reason"] = pole_status
    pade_result["runtime_seconds"] = time.perf_counter() - pade_started
    rows.append(pade_result)

    exact_started = time.perf_counter()
    exact_coefficients = np.zeros(RECONSTRUCTION_DEGREE + 1, dtype=np.float64)
    exact_coefficients[:] = reference[: RECONSTRUCTION_DEGREE + 1]
    exact_row = dict(base)
    exact_row.update(
        {
            "method": "exact_target_taylor_32",
            "family": None,
            "atom_count": None,
            "optimizer_start_count": 0,
            "optimizer_max_nfev_per_start": 0,
            "observation_count": n_observations,
            "signature_observation_count": n_observations - 2,
            "optimizer_nfev": 0,
            "runtime_seconds": 0.0,
            "optimizer_runtime_seconds": 0.0,
            "optimizer_objective_rmse": None,
            "optimizer_selected_start": None,
            "optimizer_successful_starts": 0,
            "optimizer_failed_starts": 0,
            "optimizer_start_statuses": "[]",
            "estimated_parameters": None,
            "observed_signature_ill_conditioned": has_ill_conditioned_observation,
            "pade_numerator_degree": None,
            "pade_denominator_degree": None,
            "pade_condition_number": None,
            "pade_real_poles_in_interval": "[]",
            "pade_parameter_count": None,
            "budget_matched_taylor_coefficient_count": RECONSTRUCTION_DEGREE + 1,
            "budget_matched_taylor_status": "oracle_reference_not_a_fitted_model",
            "budget_matched_taylor_interpolation_relative_l2_error": 0.0,
            "budget_matched_taylor_generalization_relative_l2_error": 0.0,
        }
    )
    exact_prediction = lambda points: np.polynomial.polynomial.polyval(
        points, exact_coefficients
    )
    exact_result = _evaluate_model_row(
        exact_row,
        target,
        observed_coefficients,
        reference,
        n_observations,
        exact_coefficients,
        exact_prediction,
        RECONSTRUCTION_DEGREE + 1,
        RECONSTRUCTION_DEGREE + 1,
        True,
        True,
        "oracle_truncation_reference",
    )
    exact_result["validity_reason"] = "exact_target_truncated_taylor_reference"
    exact_result["runtime_seconds"] = time.perf_counter() - exact_started
    rows.append(exact_result)

    return rows


def _configurations(targets: list[Target], smoke: bool = False):
    if smoke:
        target_ids = {
            "control_pure_exponential",
            "heterogeneous_exponential_rational_1",
            "synthetic_algebraic_k1",
        }
        targets = [target for target in targets if target.target_id in target_ids]

    for target in targets:
        for n_observations in OBSERVATION_COUNTS:
            clean = target.coefficients[:n_observations].copy()
            yield target, n_observations, 0.0, "clean", -1, clean
            if smoke:
                noise_sigmas = (1e-4,)
                seeds = (0,)
            else:
                noise_sigmas = NOISE_SIGMAS
                seeds = SEEDS
            for seed in seeds:
                random_vector = np.random.default_rng(seed).standard_normal(
                    n_observations
                )
                additive_scale = float(np.max(np.abs(clean)))
                for sigma in noise_sigmas:
                    for noise_model in NOISE_MODELS:
                        if noise_model == "relative_coefficient":
                            observed = clean * (1.0 + sigma * random_vector)
                        else:
                            observed = clean + sigma * additive_scale * random_vector
                        yield (
                            target,
                            n_observations,
                            sigma,
                            noise_model,
                            seed,
                            np.asarray(observed, dtype=np.float64),
                        )


def _complexity_rows() -> list[dict[str, object]]:
    rows = []
    for family in FAMILIES:
        for atom_count in ATOM_COUNTS:
            atom_count_parameters = family_parameter_count(family, atom_count)
            for n_observations in OBSERVATION_COUNTS:
                rows.append(
                    {
                        "method": "signature_space_and_coefficient_space",
                        "family": family,
                        "atom_count": atom_count,
                        "atom_parameter_count": atom_count_parameters,
                        "anchor_parameter_count": 2,
                        "total_representation_parameter_count": (
                            atom_count_parameters + 2
                        ),
                        "observation_count": n_observations,
                        "signature_observation_count": n_observations - 2,
                        "starts": OPTIMIZER_STARTS,
                        "max_nfev_per_start": OPTIMIZER_MAX_NFEV_PER_START,
                        "total_nfev_budget": (
                            OPTIMIZER_STARTS * OPTIMIZER_MAX_NFEV_PER_START
                        ),
                    }
                )
    for n_observations in OBSERVATION_COUNTS:
        numerator_degree, denominator_degree = _pade_degrees(n_observations)
        rows.extend(
            [
                {
                    "method": "direct_taylor_observed",
                    "family": None,
                    "atom_count": None,
                    "atom_parameter_count": n_observations - 2,
                    "anchor_parameter_count": 2,
                    "total_representation_parameter_count": n_observations,
                    "observation_count": n_observations,
                    "signature_observation_count": n_observations - 2,
                    "starts": 0,
                    "max_nfev_per_start": 0,
                    "total_nfev_budget": 0,
                    "numerator_degree": None,
                    "denominator_degree": None,
                },
                {
                    "method": "pade",
                    "family": None,
                    "atom_count": None,
                    "atom_parameter_count": n_observations,
                    "anchor_parameter_count": 0,
                    "total_representation_parameter_count": n_observations,
                    "observation_count": n_observations,
                    "signature_observation_count": n_observations - 2,
                    "starts": 0,
                    "max_nfev_per_start": 0,
                    "total_nfev_budget": 0,
                    "numerator_degree": numerator_degree,
                    "denominator_degree": denominator_degree,
                },
                {
                    "method": "exact_target_taylor_32",
                    "family": None,
                    "atom_count": None,
                    "atom_parameter_count": RECONSTRUCTION_DEGREE - 1,
                    "anchor_parameter_count": 2,
                    "total_representation_parameter_count": (RECONSTRUCTION_DEGREE + 1),
                    "observation_count": n_observations,
                    "signature_observation_count": n_observations - 2,
                    "starts": 0,
                    "max_nfev_per_start": 0,
                    "total_nfev_budget": 0,
                    "numerator_degree": None,
                    "denominator_degree": None,
                },
            ]
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty E03 table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


ERROR_METRICS = (
    "signature_absolute_rmse",
    "signature_relative_l2_error",
    "observed_coefficient_absolute_rmse",
    "observed_coefficient_relative_l2_error",
    "heldout_coefficient_absolute_rmse",
    "heldout_coefficient_relative_l2_error",
    "interpolation_absolute_rmse",
    "interpolation_relative_l2_error",
    "generalization_absolute_rmse",
    "generalization_relative_l2_error",
    "full_interval_absolute_rmse",
    "full_interval_relative_l2_error",
)
RUNTIME_METRICS = ("runtime_seconds", "optimizer_runtime_seconds", "optimizer_nfev")


def _quantile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), percentile))


def summarize_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    group_names = (
        "target_id",
        "target_category",
        "N",
        "sigma",
        "noise_model",
        "method",
        "family",
        "atom_count",
        "free_model_parameter_count",
        "total_representation_parameter_count",
    )
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = tuple(row.get(name) for name in group_names)
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        record = dict(zip(group_names, key))
        finite_count = sum(row.get("finite_solution") is True for row in group)
        converged_count = sum(row.get("converged") is True for row in group)
        valid_count = sum(row.get("valid_solution") is True for row in group)
        accurate_count = sum(row.get("function_accurate") is True for row in group)
        record.update(
            {
                "configuration_count": len(group),
                "finite_solution_count": finite_count,
                "converged_solution_count": converged_count,
                "valid_solution_count": valid_count,
                "function_accurate_count": accurate_count,
                "finite_fraction": finite_count / len(group),
                "converged_fraction": converged_count / len(group),
                "valid_fraction": valid_count / len(group),
                "function_accurate_fraction": accurate_count / len(group),
                "fit_status_counts": json.dumps(
                    {
                        str(status): sum(
                            row.get("fit_status") == status for row in group
                        )
                        for status in sorted(
                            {str(row.get("fit_status")) for row in group}
                        )
                    },
                    sort_keys=True,
                ),
            }
        )
        for metric in ERROR_METRICS:
            values = [
                number
                for row in group
                if (number := _finite_number(row.get(metric))) is not None
            ]
            record[f"{metric}_finite_count"] = len(values)
            record[f"{metric}_nonfinite_or_missing_count"] = len(group) - len(values)
            record[f"{metric}_mean"] = float(np.mean(values)) if values else None
            record[f"{metric}_median"] = _quantile(values, 0.5)
            record[f"{metric}_p90"] = _quantile(values, 0.9)
            record[f"{metric}_p99"] = _quantile(values, 0.99)
        for metric in RUNTIME_METRICS:
            values = [
                number
                for row in group
                if (number := _finite_number(row.get(metric))) is not None
            ]
            record[f"{metric}_finite_count"] = len(values)
            record[f"{metric}_median"] = _quantile(values, 0.5)
            record[f"{metric}_p90"] = _quantile(values, 0.9)
            record[f"{metric}_p99"] = _quantile(values, 0.99)
        summary.append(record)
    return summary


def build_marginal_comparisons(
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    fit_rows = [
        row
        for row in rows
        if row.get("method") in ("signature_space", "coefficient_space")
    ]
    by_configuration: dict[
        tuple[object, ...], dict[tuple[str, str, int], dict[str, object]]
    ] = {}
    config_fields = ("target_id", "N", "noise_model", "sigma", "seed")
    for row in fit_rows:
        key = tuple(row.get(name) for name in config_fields)
        by_configuration.setdefault(key, {})[
            (
                str(row["method"]),
                str(row["family"]),
                int(row["atom_count"]),
            )
        ] = row
    comparisons = []
    for config, models in by_configuration.items():
        for method in ("signature_space", "coefficient_space"):
            method_models = {
                (family, atom_count): value
                for (row_method, family, atom_count), value in models.items()
                if row_method == method
            }
            for family in FAMILIES:
                for lower_k in (1, 2):
                    low_row = method_models.get((family, lower_k))
                    high_row = method_models.get((family, lower_k + 1))
                    if low_row is None or high_row is None:
                        continue
                    comparisons.append(
                        _marginal_row(
                            config,
                            method,
                            f"add_atom_{lower_k}_to_{lower_k + 1}",
                            family,
                            family,
                            low_row,
                            high_row,
                        )
                    )
            for atom_count in ATOM_COUNTS:
                base_row = method_models.get(("mixed", atom_count))
                shifted_row = method_models.get(("shifted_mixed", atom_count))
                if base_row is not None and shifted_row is not None:
                    comparisons.append(
                        _marginal_row(
                            config,
                            method,
                            "add_shift_parameter_gamma",
                            "mixed",
                            "shifted_mixed",
                            base_row,
                            shifted_row,
                        )
                    )
    return comparisons


def _marginal_row(
    config: tuple[object, ...],
    method: str,
    comparison: str,
    lower_family: str,
    higher_family: str,
    lower_row: dict[str, object],
    higher_row: dict[str, object],
) -> dict[str, object]:
    lower_error = _finite_number(lower_row.get("interpolation_relative_l2_error"))
    higher_error = _finite_number(higher_row.get("interpolation_relative_l2_error"))
    both_finite = lower_error is not None and higher_error is not None
    return {
        "target_id": config[0],
        "N": config[1],
        "noise_model": config[2],
        "sigma": config[3],
        "seed": config[4],
        "method": method,
        "comparison": comparison,
        "lower_family": lower_family,
        "higher_family": higher_family,
        "lower_atom_count": lower_row["atom_count"],
        "higher_atom_count": higher_row["atom_count"],
        "lower_total_parameter_count": lower_row[
            "total_representation_parameter_count"
        ],
        "higher_total_parameter_count": higher_row[
            "total_representation_parameter_count"
        ],
        "lower_relative_interpolation_error": lower_error,
        "higher_relative_interpolation_error": higher_error,
        "finite_pair": both_finite,
        "higher_complexity_improved_function_error": (
            higher_error < lower_error if both_finite else None
        ),
        "lower_valid": lower_row.get("valid_solution"),
        "higher_valid": higher_row.get("valid_solution"),
    }


def write_plots(
    summary: list[dict[str, object]],
    marginal_rows: list[dict[str, object]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = RESULTS / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    clean_heterogeneous = [
        row
        for row in summary
        if row["target_category"] == "heterogeneous"
        and row["sigma"] == 0.0
        and row["method"] in ("signature_space", "coefficient_space")
        and row["interpolation_relative_l2_error_median"] is not None
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    for ax, family in zip(axes.flat, FAMILIES):
        family_rows = [row for row in clean_heterogeneous if row["family"] == family]
        for method, marker in (
            ("signature_space", "o"),
            ("coefficient_space", "s"),
        ):
            method_rows = sorted(
                [row for row in family_rows if row["method"] == method],
                key=lambda row: int(row["atom_count"]),
            )
            by_k: dict[int, list[float]] = {}
            for row in method_rows:
                by_k.setdefault(int(row["atom_count"]), []).append(
                    float(row["interpolation_relative_l2_error_median"])
                )
            if by_k:
                ks = sorted(by_k)
                medians = [float(np.median(by_k[k])) for k in ks]
                ax.plot(ks, medians, marker=marker, label=method.replace("_", " "))
        ax.set_yscale("log")
        ax.set_xticks(ATOM_COUNTS)
        ax.set_xlabel("atom count k")
        ax.set_ylabel("median relative interpolation L2 error")
        ax.set_title(family.replace("_", " "))
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("E03 clean heterogeneous targets: family size and objective")
    fig.tight_layout()
    fig.savefig(figure_dir / "e03_clean_heterogeneous_errors.png", dpi=160)
    plt.close(fig)

    methods = ("signature_space", "coefficient_space")
    comparisons = (
        "add_atom_1_to_2",
        "add_atom_2_to_3",
        "add_shift_parameter_gamma",
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, method in zip(axes, methods):
        data = []
        labels = []
        for comparison in comparisons:
            values = [
                float(row["higher_relative_interpolation_error"])
                / max(float(row["lower_relative_interpolation_error"]), 1e-16)
                for row in marginal_rows
                if row["method"] == method
                and row["comparison"] == comparison
                and row["finite_pair"]
                and float(row["lower_relative_interpolation_error"]) > 0.0
                and float(row["higher_relative_interpolation_error"]) > 0.0
            ]
            if values:
                data.append(values)
                labels.append(comparison.replace("_", "\n"))
        if data:
            ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.axhline(1.0, color="black", linewidth=1, linestyle="--")
        ax.set_yscale("log")
        ax.set_title(method.replace("_", " "))
        ax.set_ylabel("higher/lower complexity interpolation error ratio")
        ax.grid(True, axis="y", which="both", alpha=0.25)
    fig.suptitle("E03 marginal complexity comparisons (ratio < 1 is lower error)")
    fig.tight_layout()
    fig.savefig(figure_dir / "e03_marginal_complexity.png", dpi=160)
    plt.close(fig)

    selected = [
        row
        for row in summary
        if row["target_category"]
        in (
            "analytical_control",
            "heterogeneous",
            "signature_generated_control",
        )
        and row["sigma"] in (0.0, 1e-2)
        and row["method"]
        in (
            "direct_taylor_observed",
            "pade",
            "signature_space",
            "coefficient_space",
            "exact_target_taylor_32",
        )
        and row["interpolation_relative_l2_error_median"] is not None
    ]
    fig, ax = plt.subplots(figsize=(13, 6))
    plot_methods = (
        "direct_taylor_observed",
        "pade",
        "signature_space",
        "coefficient_space",
        "exact_target_taylor_32",
    )
    values = []
    labels = []
    for method in plot_methods:
        errors = [
            float(row["interpolation_relative_l2_error_median"])
            for row in selected
            if row["method"] == method
        ]
        if errors:
            values.append(errors)
            labels.append(method.replace("_", "\n"))
    if values:
        ax.boxplot(values, tick_labels=labels, showfliers=False)
    ax.set_yscale("log")
    ax.set_ylabel("median relative interpolation L2 error")
    ax.set_title("E03 method distributions (clean and sigma=0.01 slices)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "e03_method_comparison.png", dpi=160)
    plt.close(fig)

    noise_methods = (
        "direct_taylor_observed",
        "pade",
        "signature_space",
        "coefficient_space",
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, noise_model in zip(axes, NOISE_MODELS):
        for method in noise_methods:
            sigmas = []
            medians = []
            for sigma in NOISE_SIGMAS:
                errors = [
                    float(row["interpolation_relative_l2_error_median"])
                    for row in summary
                    if row["noise_model"] == noise_model
                    and row["sigma"] == sigma
                    and row["method"] == method
                    and row["interpolation_relative_l2_error_median"] is not None
                ]
                if errors:
                    sigmas.append(sigma)
                    medians.append(float(np.median(errors)))
            if sigmas:
                ax.plot(sigmas, medians, marker="o", label=method.replace("_", " "))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Taylor-coefficient noise sigma")
        ax.set_title(noise_model.replace("_", " "))
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("median relative interpolation L2 error")
    fig.suptitle(
        "E03 noise sensitivity (median of target/family groups; "
        "model grids differ by method)"
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "e03_noise_sensitivity.png", dpi=160)
    plt.close(fig)


def _noise_configuration_count() -> int:
    return 1 + len(NOISE_MODELS) * len(NOISE_SIGMAS) * len(SEEDS)


def _metadata(
    targets: list[Target], rows: list[dict[str, object]], runtime_seconds: float
) -> dict[str, object]:
    return {
        "experiment": "E03",
        "dtype": "numpy.float64",
        "target_count": len(targets),
        "target_ids": [target.target_id for target in targets],
        "target_categories": {
            category: sum(target.category == category for target in targets)
            for category in sorted({target.category for target in targets})
        },
        "observation_counts": list(OBSERVATION_COUNTS),
        "noise_models": list(NOISE_MODELS),
        "noise_sigmas": list(NOISE_SIGMAS),
        "seeds": list(SEEDS),
        "noise_configurations_per_target_budget": _noise_configuration_count(),
        "total_observation_configurations": (
            len(targets) * len(OBSERVATION_COUNTS) * _noise_configuration_count()
        ),
        "result_row_count": len(rows),
        "families": list(FAMILIES),
        "atom_counts": list(ATOM_COUNTS),
        "bounds": {
            "theta": list(THETA_BOUNDS),
            "rho": list(RHO_BOUNDS),
            "alpha": list(ALPHA_BOUNDS),
            "gamma": list(GAMMA_BOUNDS),
        },
        "optimizer": {
            "starts": OPTIMIZER_STARTS,
            "max_nfev_per_start": OPTIMIZER_MAX_NFEV_PER_START,
            "total_max_nfev": OPTIMIZER_STARTS * OPTIMIZER_MAX_NFEV_PER_START,
            "method": "scipy.optimize.least_squares(method='trf', x_scale='jac')",
            "ftol": OPTIMIZER_TOLERANCE,
            "xtol": OPTIMIZER_TOLERANCE,
            "gtol": OPTIMIZER_TOLERANCE,
        },
        "common_reconstruction_degree": RECONSTRUCTION_DEGREE,
        "reference_order": REFERENCE_ORDER,
        "interpolation_interval": [-0.5, 0.5],
        "generalization_intervals": ["[-1,-0.5)", "(0.5,1]"],
        "function_accuracy_threshold_relative_interpolation_l2": (
            FUNCTION_ACCURACY_THRESHOLD
        ),
        "signature_denominator_relative_tolerance_local_triplet": (
            SIGNATURE_DENOMINATOR_TOLERANCE
        ),
        "pade_degree_rule": {
            str(n): list(_pade_degrees(n)) for n in OBSERVATION_COUNTS
        },
        "pade_parameter_count": {
            str(n): sum(_pade_degrees(n)) + 1 for n in OBSERVATION_COUNTS
        },
        "pade_denominator_constant": 1.0,
        "pade_condition_threshold": PADE_CONDITION_THRESHOLD,
        "preregistered_expectations": [
            "Exact-compatible signature families should recover clean compatible targets.",
            "Shifted algebraic atoms may improve reconstruction in functions with shifted derivative-order decay.",
            "Richer signature families may overfit observed orders.",
            "Fitting M_n does not add information compared with the same finite jet and anchors.",
            "Padé is expected to be a strong rational-target control.",
            "Low signature-fitting loss need not imply accurate function reconstruction.",
            "No consistent advantage for signature-space fitting is assumed.",
        ],
        "additive_noise_definition": (
            "c_i + sigma*max(abs(clean observed coefficients))*z_i; "
            "different from raw-derivative additive noise in E01/E02."
        ),
        "ground_truth_parameters_passed_to_estimators": False,
        "full_sweep_runtime_seconds": runtime_seconds,
        "results_csv": "results/tables/e03_results.csv",
        "results_json": "results/e03_results.json",
        "preregistered_protocol": (
            "experiments/synthetic/e03_preregistered_protocol.md"
        ),
    }


def run_sweep(smoke: bool = False) -> tuple[list[dict[str, object]], list[Target]]:
    targets = build_targets()
    rows = []
    configurations = _configurations(targets, smoke=smoke)
    config_count = (
        len(targets)
        if smoke
        else (len(targets) * len(OBSERVATION_COUNTS) * _noise_configuration_count())
    )
    for index, config in enumerate(configurations, start=1):
        target, n_observations, sigma, model, seed, observed = config
        rows.extend(
            _fit_rows_for_configuration(
                target,
                n_observations,
                sigma,
                model,
                seed,
                observed,
            )
        )
        if index % 20 == 0:
            print(f"E03 processed {index} observation configurations", flush=True)
    print(f"E03 processed {index if rows else 0} configurations (plan: {config_count})")
    return rows, targets


def run_smoke() -> None:
    rows, targets = run_sweep(smoke=True)
    expected_configurations = 3 * len(OBSERVATION_COUNTS) * (1 + len(NOISE_MODELS))
    expected_rows = expected_configurations * (len(FAMILIES) * len(ATOM_COUNTS) * 2 + 3)
    if len(rows) != expected_rows:
        raise AssertionError(f"smoke row count {len(rows)} != {expected_rows}")
    hashes_by_config: dict[str, set[str]] = {}
    for row in rows:
        key = "|".join(
            str(row[name])
            for name in ("target_id", "N", "sigma", "noise_model", "seed")
        )
        hashes_by_config.setdefault(key, set()).add(str(row["observation_sha256"]))
    if any(len(digests) != 1 for digests in hashes_by_config.values()):
        raise AssertionError("methods did not share identical noisy coefficients")
    for target in targets:
        if target.generated_from_signature and (
            target.reference_validation_error is None
            or target.reference_validation_error > REFERENCE_CONVERGENCE_TOLERANCE
        ):
            raise AssertionError(f"{target.target_id}: reference convergence failed")
    print(
        f"E03 smoke passed: {expected_configurations} configurations, "
        f"{len(rows)} result rows, "
        f"{sum(target.generated_from_signature for target in targets)} "
        "signature-generated targets."
    )


def write_results(
    rows: list[dict[str, object]],
    targets: list[Target],
    runtime_seconds: float,
) -> None:
    table_dir = RESULTS / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_rows(rows)
    marginal = build_marginal_comparisons(rows)
    complexity = _complexity_rows()
    _write_csv(table_dir / "e03_results.csv", rows)
    _write_csv(table_dir / "e03_summary.csv", summary)
    _write_csv(table_dir / "e03_model_complexity.csv", complexity)
    _write_csv(table_dir / "e03_marginal_comparisons.csv", marginal)
    metadata = _metadata(targets, rows, runtime_seconds)
    (RESULTS / "e03_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    machine_results = {
        "metadata": metadata,
        "summary": summary,
        "model_complexity": complexity,
        "marginal_comparison_summary": _summarize_marginals(marginal),
    }
    (RESULTS / "e03_results.json").write_text(
        json.dumps(machine_results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_plots(summary, marginal)


def _summarize_marginals(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = (row["method"], row["comparison"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (method, comparison), group in groups.items():
        paired = [row for row in group if row["finite_pair"]]
        improved = sum(
            row["higher_complexity_improved_function_error"] is True for row in paired
        )
        summary.append(
            {
                "method": method,
                "comparison": comparison,
                "configuration_count": len(group),
                "finite_pair_count": len(paired),
                "higher_complexity_improved_count": improved,
                "higher_complexity_improved_fraction": (
                    improved / len(paired) if paired else None
                ),
                "median_relative_error_ratio": _quantile(
                    [
                        float(row["higher_relative_interpolation_error"])
                        / float(row["lower_relative_interpolation_error"])
                        for row in paired
                        if float(row["lower_relative_interpolation_error"]) > 0.0
                        and float(row["higher_relative_interpolation_error"]) > 0.0
                    ],
                    0.5,
                ),
            }
        )
    return summary


def _read_marginal_plot_rows() -> list[dict[str, object]]:
    path = RESULTS / "tables" / "e03_marginal_comparisons.csv"
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for field in (
            "lower_relative_interpolation_error",
            "higher_relative_interpolation_error",
        ):
            row[field] = _finite_number(row[field])
        row["finite_pair"] = row["finite_pair"].lower() == "true"
    return rows


def regenerate_plots() -> None:
    result_path = RESULTS / "e03_results.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    write_plots(payload["summary"], _read_marginal_plot_rows())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="run a small deterministic implementation check without writing full results",
    )
    mode.add_argument(
        "--plots-only",
        action="store_true",
        help="regenerate figures from existing E03 summary and marginal CSV files",
    )
    args = parser.parse_args()
    if args.smoke:
        run_smoke()
        return
    if args.plots_only:
        regenerate_plots()
        print("E03 plots regenerated from existing results.")
        return
    started = time.perf_counter()
    rows, targets = run_sweep()
    runtime = time.perf_counter() - started
    write_results(rows, targets, runtime)
    print(
        f"E03 wrote {len(rows)} rows from {len(targets)} targets in "
        f"{runtime:.2f} seconds."
    )
    print("Tables: results/tables/e03_*.csv")
    print(
        "Metadata and JSON summary: results/e03_metadata.json, results/e03_results.json"
    )
    print("Figures: results/figures/e03_*.png")


if __name__ == "__main__":
    main()
