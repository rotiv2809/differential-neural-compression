"""Reproduce E02: spectral and differential-signature identification."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.synthetic.e01_analytical_signatures import (
    AMPLITUDE_RATIOS,
    NOISE_LEVELS,
    Q_VALUES,
    SEEDS,
    _noise_sequences,
    signature_value,
)

RESULTS = ROOT / "results"
LAMBDA_VALUES = (0.5, 1.0, 2.0)
OBSERVATION_COUNTS = (4, 8, 16, 32)
MAX_DERIVATIVE_ORDER = 39
NOISE_MODELS = ("multiplicative_relative", "additive_normalized_by_s0")
OPTIMIZER_MAX_NFEV = 80
OPTIMIZER_TOLERANCE = 1e-9
Q_BOUNDS = (1e-8, 1.0 - 1e-8)
LOG_AMPLITUDE_BOUNDS = (-20.0, 20.0)
LOG_RATE_BOUNDS = (-12.0, 4.0)
LOG_RATIO_BOUNDS = (-20.0, 20.0)
FAVORABLE_FUNCTION_RELATIVE_ERROR = 1e-2
FAVORABLE_MODE_RELATIVE_ERROR = 1e-1
FAVORABLE_MIN_VALID_FRACTION = 0.8
METHODS = (
    "prony_minimal_explicit",
    "prony_minimal_linear",
    "prony_overdetermined",
    "matrix_pencil",
    "nonlinear_direct",
    "nonlinear_variable_projection",
    "signature_nls",
    "anchor_derivative_nls",
    "prony_signature_equivalence",
)


@dataclass
class Identification:
    method: str
    modes: tuple[float, float] | None
    amplitudes: tuple[float, float] | None
    status: str
    converged: bool
    nfev: int = 0
    runtime_seconds: float = 0.0
    message: str = ""

    def ordered(self) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        if self.modes is None or self.amplitudes is None:
            return self.modes, self.amplitudes
        if self.modes[0] >= self.modes[1]:
            return self.modes, self.amplitudes
        return (self.modes[1], self.modes[0]), (
            self.amplitudes[1],
            self.amplitudes[0],
        )

    @property
    def physically_valid(self) -> bool:
        modes, amplitudes = self.ordered()
        if modes is None or amplitudes is None:
            return False
        return (
            all(math.isfinite(x) for x in (*modes, *amplitudes))
            and modes[0] > modes[1] > 0.0
            and amplitudes[0] > 0.0
            and amplitudes[1] > 0.0
        )

    @property
    def valid_solution(self) -> bool:
        return self.physically_valid and self.converged


def analytic_derivatives(
    amplitude_a: float,
    amplitude_b: float,
    lambda_rate: float,
    mu_rate: float,
    max_order: int = MAX_DERIVATIVE_ORDER,
) -> torch.Tensor:
    """Return raw derivatives s_n in float64, not Taylor coefficients."""
    orders = torch.arange(max_order + 1, dtype=torch.float64)
    lam = torch.tensor(lambda_rate, dtype=torch.float64)
    mu = torch.tensor(mu_rate, dtype=torch.float64)
    return amplitude_a * lam**orders + amplitude_b * mu**orders


def minimal_prony_explicit(observations: torch.Tensor) -> Identification:
    """Recover recurrence roots using the closed-form S and P expressions."""
    start = time.perf_counter()
    s0, s1, s2, s3 = observations[:4]
    denominator = s0 * s2 - s1.square()
    if not torch.isfinite(denominator):
        return Identification(
            "prony_minimal_explicit",
            None,
            None,
            "nonfinite_denominator",
            False,
            runtime_seconds=time.perf_counter() - start,
        )
    if denominator.item() == 0.0:
        return Identification(
            "prony_minimal_explicit",
            None,
            None,
            "singular_denominator",
            False,
            runtime_seconds=time.perf_counter() - start,
        )
    sum_modes = (s0 * s3 - s1 * s2) / denominator
    product_modes = (s1 * s3 - s2.square()) / denominator
    return _prony_roots(
        "prony_minimal_explicit", sum_modes, product_modes, observations[:2], start
    )


def minimal_prony_linear(observations: torch.Tensor) -> Identification:
    """Estimate recurrence coefficients by solving the two-row linear system."""
    start = time.perf_counter()
    s0, s1, s2, s3 = observations[:4]
    denominator = s0 * s2 - s1.square()
    if not torch.isfinite(denominator):
        return Identification(
            "prony_minimal_linear",
            None,
            None,
            "nonfinite_denominator",
            False,
            runtime_seconds=time.perf_counter() - start,
        )
    if denominator.item() == 0.0:
        return Identification(
            "prony_minimal_linear",
            None,
            None,
            "singular_denominator",
            False,
            runtime_seconds=time.perf_counter() - start,
        )
    matrix = torch.stack((torch.stack((s1, -s0)), torch.stack((s2, -s1))))
    rhs = torch.stack((s2, s3))
    solution = torch.linalg.solve(matrix, rhs)
    return _prony_roots(
        "prony_minimal_linear", solution[0], solution[1], observations[:2], start
    )


def overdetermined_prony(observations: torch.Tensor) -> Identification:
    """Estimate a second-order recurrence from every available derivative."""
    start = time.perf_counter()
    n = observations.numel()
    matrix = torch.stack((observations[1 : n - 1], -observations[: n - 2]), dim=1)
    target = observations[2:]
    if not torch.isfinite(matrix).all() or not torch.isfinite(target).all():
        return Identification(
            "prony_overdetermined",
            None,
            None,
            "nonfinite_observations",
            False,
            runtime_seconds=time.perf_counter() - start,
        )
    coefficients = torch.linalg.lstsq(matrix, target).solution
    return _prony_roots(
        "prony_overdetermined",
        coefficients[0],
        coefficients[1],
        observations,
        start,
        recover_all_amplitudes=True,
    )


def _prony_roots(
    method: str,
    sum_modes: torch.Tensor,
    product_modes: torch.Tensor,
    amplitude_observations: torch.Tensor,
    started: float,
    recover_all_amplitudes: bool = False,
) -> Identification:
    discriminant = sum_modes.square() - 4.0 * product_modes
    if not torch.isfinite(discriminant):
        return Identification(
            method,
            None,
            None,
            "nonfinite_discriminant",
            False,
            runtime_seconds=time.perf_counter() - started,
        )
    if discriminant.item() < 0.0:
        return Identification(
            method,
            None,
            None,
            "negative_discriminant",
            False,
            runtime_seconds=time.perf_counter() - started,
        )
    root = torch.sqrt(discriminant)
    modes = ((sum_modes + root) / 2.0, (sum_modes - root) / 2.0)
    amplitudes = _linear_amplitudes(
        modes, amplitude_observations, recover_all_amplitudes
    )
    if amplitudes is None:
        return Identification(
            method,
            tuple(x.item() for x in modes),
            None,
            "amplitude_solve_failed",
            False,
            runtime_seconds=time.perf_counter() - started,
        )
    status = (
        "ok"
        if modes[0].item() > modes[1].item() > 0.0
        else "nonpositive_or_repeated_modes"
    )
    return Identification(
        method,
        tuple(float(x.item()) for x in modes),
        tuple(float(x) for x in amplitudes),
        status,
        True,
        runtime_seconds=time.perf_counter() - started,
    )


def _linear_amplitudes(
    modes: tuple[torch.Tensor, torch.Tensor],
    observations: torch.Tensor,
    all_observations: bool = False,
) -> tuple[float, float] | None:
    count = observations.numel() if all_observations else min(2, observations.numel())
    orders = torch.arange(count, dtype=torch.float64)
    design = torch.stack((modes[0] ** orders, modes[1] ** orders), dim=1)
    solution = torch.linalg.lstsq(design, observations[:count]).solution
    if not torch.isfinite(solution).all():
        return None
    return float(solution[0].item()), float(solution[1].item())


def matrix_pencil(
    observations: torch.Tensor,
) -> tuple[Identification, dict[str, object]]:
    """Apply a rank-two truncated-SVD matrix pencil to shifted Hankel matrices."""
    start = time.perf_counter()
    count = observations.numel()
    rows = count // 2
    columns = count - rows
    h0 = torch.stack(
        [
            torch.stack([observations[i + j] for j in range(columns)])
            for i in range(rows)
        ]
    )
    h1 = torch.stack(
        [
            torch.stack([observations[i + j + 1] for j in range(columns)])
            for i in range(rows)
        ]
    )
    u, singular_values, vh = torch.linalg.svd(h0, full_matrices=False)
    diagnostics = {
        "hankel_shape": f"{rows}x{columns}",
        "hankel_singular_values": json.dumps(
            [float(value) for value in singular_values.tolist()],
            separators=(",", ":"),
        ),
        "hankel_condition_full": _condition_number(singular_values, full=True),
        "hankel_condition_rank2": _condition_number(singular_values, full=False),
    }
    if singular_values.numel() < 2 or singular_values[1].item() == 0.0:
        return (
            Identification(
                "matrix_pencil",
                None,
                None,
                "rank_below_two",
                False,
                runtime_seconds=time.perf_counter() - start,
            ),
            diagnostics,
        )
    left = u[:, :2]
    right = vh[:2, :].T
    reduced = left.T @ h1 @ right @ torch.diag(1.0 / singular_values[:2])
    eigenvalues = torch.linalg.eigvals(reduced)
    real_scale = max(1.0, float(torch.max(torch.abs(eigenvalues.real)).item()))
    if torch.max(torch.abs(eigenvalues.imag)).item() > (
        100.0 * torch.finfo(torch.float64).eps * real_scale
    ):
        return (
            Identification(
                "matrix_pencil",
                None,
                None,
                "complex_modes",
                False,
                runtime_seconds=time.perf_counter() - start,
            ),
            diagnostics,
        )
    modes = tuple(float(value.item()) for value in eigenvalues.real)
    amp_modes = tuple(torch.tensor(value, dtype=torch.float64) for value in modes)
    amplitudes = _linear_amplitudes(amp_modes, observations, all_observations=True)
    if amplitudes is None:
        result = Identification(
            "matrix_pencil",
            modes,
            None,
            "amplitude_solve_failed",
            False,
            runtime_seconds=time.perf_counter() - start,
        )
    else:
        ordered_modes, ordered_amplitudes = _order_estimates(modes, amplitudes)
        status = (
            "ok"
            if ordered_modes[0] > ordered_modes[1] > 0.0
            else "nonpositive_or_repeated_modes"
        )
        result = Identification(
            "matrix_pencil",
            ordered_modes,
            ordered_amplitudes,
            status,
            True,
            runtime_seconds=time.perf_counter() - start,
        )
    return result, diagnostics


def _condition_number(singular_values: torch.Tensor, full: bool) -> float | None:
    if singular_values.numel() == 0 or singular_values[-1].item() == 0.0:
        return math.inf if singular_values.numel() else None
    denominator = singular_values[-1] if full else singular_values[1]
    if denominator.item() == 0.0:
        return math.inf
    return float((singular_values[0] / denominator).item())


def _order_estimates(
    modes: tuple[float, float], amplitudes: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    if modes[0] >= modes[1]:
        return modes, amplitudes
    return (modes[1], modes[0]), (amplitudes[1], amplitudes[0])


def _fit_nonlinear(
    method: str,
    objective: Callable[[np.ndarray], np.ndarray],
    initial: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    parameter_decoder: Callable[
        [np.ndarray], tuple[tuple[float, float], tuple[float, float]]
    ],
) -> Identification:
    from scipy.optimize import least_squares

    start = time.perf_counter()
    try:
        fit = least_squares(
            objective,
            initial,
            bounds=(lower, upper),
            max_nfev=OPTIMIZER_MAX_NFEV,
            ftol=OPTIMIZER_TOLERANCE,
            xtol=OPTIMIZER_TOLERANCE,
            gtol=OPTIMIZER_TOLERANCE,
        )
    except (
        ValueError,
        RuntimeError,
        np.linalg.LinAlgError,
        FloatingPointError,
    ) as error:
        return Identification(
            method,
            None,
            None,
            "optimizer_exception",
            False,
            runtime_seconds=time.perf_counter() - start,
            message=str(error),
        )
    modes, amplitudes = parameter_decoder(fit.x)
    status = "converged" if fit.success else "optimizer_not_converged"
    return Identification(
        method,
        modes,
        amplitudes,
        status,
        bool(fit.success),
        nfev=int(fit.nfev),
        runtime_seconds=time.perf_counter() - start,
        message=str(fit.message),
    )


def direct_nonlinear_fit(
    observations: torch.Tensor, amplitude_scale: float = 1.0
) -> Identification:
    """Fit a sequence normalized by amplitude_scale with equivalent amplitude bounds."""
    if not math.isfinite(amplitude_scale) or amplitude_scale <= 0.0:
        raise ValueError("amplitude_scale must be finite and positive")
    values = observations.detach().cpu().numpy()
    orders = np.arange(values.size, dtype=np.float64)
    scale = float(np.max(np.abs(values)))
    scale = scale if scale > 0.0 else 1.0
    log_amplitude_scale = math.log(amplitude_scale)
    log_amplitude_bounds = (
        LOG_AMPLITUDE_BOUNDS[0] - log_amplitude_scale,
        LOG_AMPLITUDE_BOUNDS[1] - log_amplitude_scale,
    )
    log_initial_amplitude_bounds = (
        -19.0 - log_amplitude_scale,
        19.0 - log_amplitude_scale,
    )

    def decode(parameters: np.ndarray):
        amp_a, amp_b = np.exp(parameters[:2])
        lam = math.exp(float(parameters[2]))
        q = float(parameters[3])
        return (lam, q * lam), (float(amp_a), float(amp_b))

    def residual(parameters: np.ndarray) -> np.ndarray:
        modes, amps = decode(parameters)
        prediction = amps[0] * modes[0] ** orders + amps[1] * modes[1] ** orders
        return (prediction - values) / scale

    s0 = float(values[0])
    s1 = float(values[1])
    ratio = s1 / s0 if s0 != 0.0 else 1.0
    lambda_initial = min(max(1.5 * ratio, math.exp(LOG_RATE_BOUNDS[0]) * 2), 20.0)
    amplitude_initial = min(
        max(abs(s0) / 2.0, math.exp(log_initial_amplitude_bounds[0])),
        math.exp(log_initial_amplitude_bounds[1]),
    )
    initial = np.array(
        [
            math.log(amplitude_initial),
            math.log(amplitude_initial),
            math.log(lambda_initial),
            0.5,
        ],
        dtype=np.float64,
    )
    lower = np.array(
        [
            log_amplitude_bounds[0],
            log_amplitude_bounds[0],
            LOG_RATE_BOUNDS[0],
            Q_BOUNDS[0],
        ],
        dtype=np.float64,
    )
    upper = np.array(
        [
            log_amplitude_bounds[1],
            log_amplitude_bounds[1],
            LOG_RATE_BOUNDS[1],
            Q_BOUNDS[1],
        ],
        dtype=np.float64,
    )
    return _fit_nonlinear("nonlinear_direct", residual, initial, lower, upper, decode)


def _nonnegative_linear_projection(
    design: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Solve the two-amplitude nonnegative least-squares subproblem."""
    candidates: list[np.ndarray] = []
    unconstrained = np.linalg.lstsq(design, values, rcond=None)[0]
    if np.all(unconstrained >= 0.0):
        candidates.append(unconstrained)
    candidates.append(np.zeros(2, dtype=np.float64))
    for column in range(2):
        vector = design[:, column]
        amplitude = max(float(vector @ values / (vector @ vector)), 0.0)
        candidate = np.zeros(2, dtype=np.float64)
        candidate[column] = amplitude
        candidates.append(candidate)
    return min(
        candidates,
        key=lambda amplitudes: float(np.linalg.norm(design @ amplitudes - values)),
    )


def variable_projection_fit(observations: torch.Tensor) -> Identification:
    """Optimize rates while projecting nonnegative amplitudes by least squares."""
    values = observations.detach().cpu().numpy()
    orders = np.arange(values.size, dtype=np.float64)
    scale = float(np.max(np.abs(values)))
    scale = scale if scale > 0.0 else 1.0

    def decode(parameters: np.ndarray):
        lam = math.exp(float(parameters[0]))
        q = float(parameters[1])
        design = np.column_stack((lam**orders, (q * lam) ** orders))
        amps = _nonnegative_linear_projection(design, values)
        return (lam, q * lam), (float(amps[0]), float(amps[1]))

    def residual(parameters: np.ndarray) -> np.ndarray:
        modes, amps = decode(parameters)
        prediction = amps[0] * modes[0] ** orders + amps[1] * modes[1] ** orders
        return (prediction - values) / scale

    s0, s1 = float(values[0]), float(values[1])
    ratio = s1 / s0 if s0 != 0.0 else 1.0
    lambda_initial = min(max(1.5 * ratio, math.exp(LOG_RATE_BOUNDS[0]) * 2), 20.0)
    initial = np.array([math.log(lambda_initial), 0.5], dtype=np.float64)
    lower = np.array([LOG_RATE_BOUNDS[0], Q_BOUNDS[0]], dtype=np.float64)
    upper = np.array([LOG_RATE_BOUNDS[1], Q_BOUNDS[1]], dtype=np.float64)
    return _fit_nonlinear(
        "nonlinear_variable_projection",
        residual,
        initial,
        lower,
        upper,
        decode,
    )


def signature_nonlinear_fit(observations: torch.Tensor) -> Identification:
    """Estimate q and B/A by least squares on defined differential signatures."""
    values: list[float] = []
    orders: list[int] = []
    for n in range(observations.numel() - 2):
        signature, status = signature_value(observations, n)
        if status == "defined" and signature is not None:
            values.append(signature - 1.0)
            orders.append(n)
    if len(values) < 2:
        return Identification(
            "signature_nls", None, None, "fewer_than_two_defined_signatures", False
        )
    observed_excess = np.asarray(values, dtype=np.float64)
    order_array = np.asarray(orders, dtype=np.float64)
    scale = float(np.max(np.abs(observed_excess)))
    scale = scale if scale > 0.0 else 1.0
    anchors = observations[:2]
    if anchors[0].item() == 0.0:
        return Identification("signature_nls", None, None, "zero_s0_anchor", False)
    anchor_rate = anchors[1].item() / anchors[0].item()
    if anchor_rate <= 0.0:
        return Identification(
            "signature_nls", None, None, "nonpositive_anchor_ratio", False
        )

    def decode(parameters: np.ndarray):
        q = float(parameters[0])
        t = math.exp(float(parameters[1]))
        lam = anchor_rate * (1.0 + t) / (1.0 + t * q)
        amp_a = anchors[0].item() / (1.0 + t)
        amp_b = t * amp_a
        return (lam, q * lam), (amp_a, amp_b)

    def residual(parameters: np.ndarray) -> np.ndarray:
        q = float(parameters[0])
        t = math.exp(float(parameters[1]))
        predicted = ((1.0 - q) ** 2 * t * q**order_array) / (
            1.0 + t * q ** (order_array + 1.0)
        ) ** 2
        return (predicted - observed_excess) / scale

    initial = np.array([0.5, 0.0], dtype=np.float64)
    lower = np.array([Q_BOUNDS[0], LOG_RATIO_BOUNDS[0]], dtype=np.float64)
    upper = np.array([Q_BOUNDS[1], LOG_RATIO_BOUNDS[1]], dtype=np.float64)
    return _fit_nonlinear(
        "signature_nls",
        residual,
        initial,
        lower,
        upper,
        decode,
    )


def anchor_derivative_nonlinear_fit(observations: torch.Tensor) -> Identification:
    """Fit q,t in derivative space using exactly the signature anchor formulas."""
    values = observations.detach().cpu().numpy()
    if values[0] == 0.0:
        return Identification(
            "anchor_derivative_nls", None, None, "zero_s0_anchor", False
        )
    anchor_rate = float(values[1] / values[0])
    if anchor_rate <= 0.0:
        return Identification(
            "anchor_derivative_nls", None, None, "nonpositive_anchor_ratio", False
        )
    orders = np.arange(2, values.size, dtype=np.float64)
    target = values[2:]
    scale = float(np.max(np.abs(values)))
    scale = scale if scale > 0.0 else 1.0

    def decode(parameters: np.ndarray):
        q = float(parameters[0])
        t = math.exp(float(parameters[1]))
        lam = anchor_rate * (1.0 + t) / (1.0 + t * q)
        amp_a = float(values[0]) / (1.0 + t)
        amp_b = t * amp_a
        return (lam, q * lam), (amp_a, amp_b)

    def residual(parameters: np.ndarray) -> np.ndarray:
        modes, amps = decode(parameters)
        prediction = amps[0] * modes[0] ** orders + amps[1] * modes[1] ** orders
        return (prediction - target) / scale

    initial = np.array([0.5, 0.0], dtype=np.float64)
    lower = np.array([Q_BOUNDS[0], LOG_RATIO_BOUNDS[0]], dtype=np.float64)
    upper = np.array([Q_BOUNDS[1], LOG_RATIO_BOUNDS[1]], dtype=np.float64)
    return _fit_nonlinear(
        "anchor_derivative_nls",
        residual,
        initial,
        lower,
        upper,
        decode,
    )


def signature_equivalence_control(observations: torch.Tensor) -> Identification:
    """Rebuild s2,s3 from s0,s1,M0,M1 before the minimal-Prony control."""
    start = time.perf_counter()
    if observations.numel() < 4:
        return Identification(
            "prony_signature_equivalence", None, None, "requires_four_values", False
        )
    m0, status0 = signature_value(observations, 0)
    m1, status1 = signature_value(observations, 1)
    s0, s1 = observations[0].item(), observations[1].item()
    if status0 != "defined" or status1 != "defined" or s0 == 0.0 or s1 == 0.0:
        return Identification(
            "prony_signature_equivalence",
            None,
            None,
            "undefined_recurrence",
            False,
            runtime_seconds=time.perf_counter() - start,
        )
    s2 = m0 * s1**2 / s0
    s3 = m1 * s2**2 / s1
    if not math.isfinite(s2) or not math.isfinite(s3):
        return Identification(
            "prony_signature_equivalence",
            None,
            None,
            "nonfinite_reconstruction",
            False,
            runtime_seconds=time.perf_counter() - start,
        )
    reconstructed = torch.tensor([s0, s1, s2, s3], dtype=torch.float64)
    result = minimal_prony_explicit(reconstructed)
    result.method = "prony_signature_equivalence"
    result.runtime_seconds += time.perf_counter() - start
    return result


def _condition_diagnostics(observations: torch.Tensor) -> dict[str, object]:
    count = observations.numel()
    rows = count // 2
    columns = count - rows
    h0 = torch.stack(
        [
            torch.stack([observations[i + j] for j in range(columns)])
            for i in range(rows)
        ]
    )
    singular_values = torch.linalg.svdvals(h0)
    return {
        "hankel_shape": f"{rows}x{columns}",
        "hankel_singular_values": json.dumps(
            [float(value) for value in singular_values.tolist()],
            separators=(",", ":"),
        ),
        "hankel_condition_full": _condition_number(singular_values, full=True),
        "hankel_condition_rank2": _condition_number(singular_values, full=False),
    }


def _function_metrics(
    estimate: Identification,
    truth_a: float,
    truth_b: float,
    truth_lambda: float,
    truth_mu: float,
    observation_count: int,
) -> dict[str, float | None]:
    modes, amplitudes = estimate.ordered()
    empty = {
        key: None
        for key in (
            "mode_mean_absolute_error",
            "mode_mean_relative_error",
            "amplitude_mean_absolute_error",
            "amplitude_mean_relative_error",
            "interpolation_absolute_rmse",
            "interpolation_relative_l2_error",
            "interpolation_max_absolute_error",
            "extrapolation_absolute_rmse",
            "extrapolation_relative_l2_error",
            "extrapolation_max_absolute_error",
            "heldout_derivative_relative_l2_error",
        )
    }
    if modes is None or amplitudes is None:
        return empty
    if not all(math.isfinite(value) for value in (*modes, *amplitudes)):
        return empty
    mode_truth = (truth_lambda, truth_mu)
    amp_truth = (truth_a, truth_b)
    mode_abs = [abs(modes[i] - mode_truth[i]) for i in range(2)]
    amp_abs = [abs(amplitudes[i] - amp_truth[i]) for i in range(2)]
    mode_rel = [mode_abs[i] / abs(mode_truth[i]) for i in range(2)]
    amp_rel = [amp_abs[i] / abs(amp_truth[i]) for i in range(2)]

    def evaluate(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        target = truth_a * torch.exp(truth_lambda * x) + truth_b * torch.exp(
            truth_mu * x
        )
        prediction = amplitudes[0] * torch.exp(modes[0] * x) + amplitudes[
            1
        ] * torch.exp(modes[1] * x)
        return target, prediction

    def region_error(x: torch.Tensor, prefix: str) -> dict[str, float | None]:
        target, prediction = evaluate(x)
        error = prediction - target
        if not torch.isfinite(target).all() or not torch.isfinite(prediction).all():
            return {
                f"{prefix}_absolute_rmse": None,
                f"{prefix}_relative_l2_error": None,
                f"{prefix}_max_absolute_error": None,
            }
        abs_rmse = torch.sqrt(torch.mean(error.square())).item()
        target_norm = torch.linalg.vector_norm(target).item()
        return {
            f"{prefix}_absolute_rmse": abs_rmse,
            f"{prefix}_relative_l2_error": (
                torch.linalg.vector_norm(error).item() / target_norm
                if target_norm > 0.0
                else None
            ),
            f"{prefix}_max_absolute_error": torch.max(torch.abs(error)).item(),
        }

    interpolation = torch.linspace(-1.0, 1.0, 101, dtype=torch.float64)
    left_extrapolation = -2.0 + torch.arange(51, dtype=torch.float64) / 51.0
    right_extrapolation = 1.0 + torch.arange(1, 51, dtype=torch.float64) / 51.0
    extrapolation = torch.cat((left_extrapolation, right_extrapolation))
    holdout_orders = torch.arange(
        observation_count, MAX_DERIVATIVE_ORDER + 1, dtype=torch.float64
    )
    truth_derivatives = truth_a * truth_lambda**holdout_orders + truth_b * (
        truth_mu**holdout_orders
    )
    prediction_derivatives = (
        amplitudes[0] * modes[0] ** holdout_orders
        + amplitudes[1] * modes[1] ** holdout_orders
    )
    heldout_norm = torch.linalg.vector_norm(truth_derivatives).item()
    heldout_relative = (
        torch.linalg.vector_norm(prediction_derivatives - truth_derivatives).item()
        / heldout_norm
        if heldout_norm > 0.0
        else None
    )
    result: dict[str, float | None] = {
        "mode_mean_absolute_error": sum(mode_abs) / 2.0,
        "mode_mean_relative_error": sum(mode_rel) / 2.0,
        "amplitude_mean_absolute_error": sum(amp_abs) / 2.0,
        "amplitude_mean_relative_error": sum(amp_rel) / 2.0,
        "heldout_derivative_relative_l2_error": heldout_relative,
    }
    result.update(region_error(interpolation, "interpolation"))
    result.update(region_error(extrapolation, "extrapolation"))
    return result


def _sample_digest(observations: torch.Tensor) -> str:
    return hashlib.sha256(observations.detach().cpu().numpy().tobytes()).hexdigest()


def _as_float(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _method_rows(
    q: float,
    ratio: float,
    lambda_rate: float,
    n_observed: int,
    sigma: float,
    seed: int,
    noise_model: str,
    observations: torch.Tensor,
    observation_hash: str,
    hankel_diagnostics: dict[str, object],
) -> list[dict[str, object]]:
    def time_method(
        function: Callable[[torch.Tensor], Identification],
    ) -> Identification:
        start = time.perf_counter()
        fit = function(observations)
        fit.runtime_seconds = time.perf_counter() - start
        return fit

    explicit = time_method(minimal_prony_explicit)
    linear = time_method(minimal_prony_linear)
    overdetermined = time_method(overdetermined_prony)
    pencil_start = time.perf_counter()
    pencil, pencil_diagnostics = matrix_pencil(observations)
    pencil.runtime_seconds = time.perf_counter() - pencil_start
    direct = time_method(direct_nonlinear_fit)
    variable = time_method(variable_projection_fit)
    signature_fit = time_method(signature_nonlinear_fit)
    anchor_fit = time_method(anchor_derivative_nonlinear_fit)
    equivalence = time_method(signature_equivalence_control)
    fits = (
        explicit,
        linear,
        overdetermined,
        pencil,
        direct,
        variable,
        signature_fit,
        anchor_fit,
        equivalence,
    )
    pencil_delta = {
        key: value
        for key, value in pencil_diagnostics.items()
        if key not in {"hankel_shape", "hankel_singular_values"}
    }
    outputs = []
    for fit in fits:
        modes, amplitudes = fit.ordered()
        metrics = _function_metrics(
            fit,
            1.0,
            ratio,
            lambda_rate,
            q * lambda_rate,
            n_observed,
        )
        used = (
            4
            if fit.method
            in (
                "prony_minimal_explicit",
                "prony_minimal_linear",
                "prony_signature_equivalence",
            )
            else n_observed
        )
        row: dict[str, object] = {
            "q": q,
            "B_over_A": ratio,
            "lambda_true": lambda_rate,
            "mu_true": q * lambda_rate,
            "A_true": 1.0,
            "B_true": ratio,
            "N": n_observed,
            "sigma": sigma,
            "noise_model": noise_model,
            "seed": seed,
            "method": fit.method,
            "observations_used": used,
            "signature_count_used": (
                sum(
                    signature_value(observations, n)[1] == "defined"
                    for n in range(n_observed - 2)
                )
                if fit.method == "signature_nls"
                else None
            ),
            "observation_sha256": observation_hash,
            "status": fit.status,
            "valid_solution": fit.valid_solution,
            "physically_valid": fit.physically_valid,
            "converged": fit.converged,
            "optimizer_nfev": fit.nfev,
            "runtime_seconds": fit.runtime_seconds,
            "failure_message": fit.message,
            "lambda_estimate": _as_float(modes[0]) if modes is not None else None,
            "mu_estimate": _as_float(modes[1]) if modes is not None else None,
            "A_estimate": _as_float(amplitudes[0]) if amplitudes is not None else None,
            "B_estimate": _as_float(amplitudes[1]) if amplitudes is not None else None,
            **metrics,
            **hankel_diagnostics,
        }
        if fit.method == "matrix_pencil":
            row.update(pencil_delta)
        outputs.append(row)
    return outputs


def run_sweep() -> list[dict[str, object]]:
    torch.set_num_threads(1)
    rows: list[dict[str, object]] = []
    configuration_count = (
        len(Q_VALUES)
        * len(AMPLITUDE_RATIOS)
        * len(LAMBDA_VALUES)
        * len(OBSERVATION_COUNTS)
        * len(NOISE_LEVELS)
        * len(NOISE_MODELS)
        * len(SEEDS)
    )
    completed = 0
    for q in Q_VALUES:
        for ratio in AMPLITUDE_RATIOS:
            for lambda_rate in LAMBDA_VALUES:
                mu_rate = q * lambda_rate
                truth = analytic_derivatives(
                    1.0, ratio, lambda_rate, mu_rate, MAX_DERIVATIVE_ORDER
                )
                for sigma in NOISE_LEVELS:
                    for seed in SEEDS:
                        noise_sequences = _noise_sequences(truth, sigma, seed)
                        for noise_model in NOISE_MODELS:
                            observed_full = noise_sequences[noise_model][0]
                            for n_observed in OBSERVATION_COUNTS:
                                observed = observed_full[:n_observed].contiguous()
                                digest = _sample_digest(observed)
                                hankel = _condition_diagnostics(observed)
                                estimate_rows = _method_rows(
                                    q,
                                    ratio,
                                    lambda_rate,
                                    n_observed,
                                    sigma,
                                    seed,
                                    noise_model,
                                    observed,
                                    digest,
                                    hankel,
                                )
                                rows.extend(estimate_rows)
                                completed += 1
                                if (
                                    completed % 500 == 0
                                    or completed == configuration_count
                                ):
                                    print(
                                        f"E02 processed {completed}/{configuration_count} "
                                        "observation configurations",
                                        flush=True,
                                    )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty results table: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    keys = ("method", "q", "N", "sigma", "noise_model")
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        grouped.setdefault(key, []).append(row)
    summary = []
    for key, group in grouped.items():
        record: dict[str, object] = dict(zip(keys, key))
        record["configuration_count"] = len(group)
        record["valid_solution_count"] = sum(
            bool(row["valid_solution"]) for row in group
        )
        record["failed_solution_count"] = len(group) - record["valid_solution_count"]
        record["physical_solution_count"] = sum(
            bool(row["physically_valid"]) for row in group
        )
        for metric in (
            "mode_mean_relative_error",
            "amplitude_mean_relative_error",
            "interpolation_relative_l2_error",
            "extrapolation_relative_l2_error",
            "heldout_derivative_relative_l2_error",
            "runtime_seconds",
        ):
            vals = [
                float(row[metric])
                for row in group
                if row[metric] is not None and math.isfinite(float(row[metric]))
            ]
            record[f"mean_{metric}"] = _mean(vals)
        summary.append(record)
    return summary


def _group_mean(
    rows: list[dict[str, object]],
    method: str,
    metric: str,
    predicate: Callable[[dict[str, object]], bool],
) -> float | None:
    values = [
        float(row[metric])
        for row in rows
        if row["method"] == method
        and predicate(row)
        and row.get(metric) is not None
        and math.isfinite(float(row[metric]))
    ]
    return _mean(values)


def _write_plots(rows: list[dict[str, object]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    figure_dir = RESULTS / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_methods = (
        "prony_minimal_explicit",
        "prony_overdetermined",
        "matrix_pencil",
        "nonlinear_direct",
        "nonlinear_variable_projection",
        "signature_nls",
        "anchor_derivative_nls",
    )

    def clean_method(name: str) -> str:
        return name.replace("_", " ")

    base = lambda row: row["sigma"] == 0.0 and row["N"] == 32
    for metric, ylabel, filename, title in (
        (
            "mode_mean_relative_error",
            "Mean relative mode error",
            "e02_parameter_error.png",
            "Parameter identification at N=32, no noise",
        ),
        (
            "interpolation_relative_l2_error",
            "Relative L2 function error",
            "e02_function_error.png",
            "Interpolation error at N=32, no noise",
        ),
    ):
        fig, axis = plt.subplots(figsize=(9, 5))
        for method in plot_methods:
            values = [
                _group_mean(
                    rows,
                    method,
                    metric,
                    lambda row, q=q: base(row) and row["q"] == q,
                )
                for q in Q_VALUES
            ]
            axis.plot(Q_VALUES, values, marker="o", label=clean_method(method))
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set(xlabel="q = mu/lambda", ylabel=ylabel)
        axis.set_title(title)
        axis.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=160)
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5))
    for method in plot_methods:
        for noise_model in NOISE_MODELS:
            values = [
                _group_mean(
                    rows,
                    method,
                    "interpolation_relative_l2_error",
                    lambda row, sigma=sigma, noise_model=noise_model: (
                        row["N"] == 32
                        and row["sigma"] == sigma
                        and row["noise_model"] == noise_model
                    ),
                )
                for sigma in NOISE_LEVELS
            ]
            axis.plot(
                NOISE_LEVELS,
                values,
                marker=".",
                label=f"{clean_method(method)} / {noise_model}",
            )
    axis.set_xscale("symlog", linthresh=1e-8)
    axis.set_yscale("log")
    axis.set(xlabel="Noise sigma", ylabel="Mean relative interpolation error")
    axis.set_title("Noise sensitivity at N=32")
    axis.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(figure_dir / "e02_noise_sensitivity.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    for ratio in AMPLITUDE_RATIOS:
        means = []
        for q in Q_VALUES:
            values = [
                (1.0 - q) ** 2 * ratio * q**n / (1.0 + q * ratio * q**n) ** 2
                for n in range(30)
            ]
            means.append(_mean(values))
        axis.plot(Q_VALUES, means, marker="o", label=f"B/A={ratio:g}")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(xlabel="q = mu/lambda", ylabel="Mean clean |M_n - 1|, n=0..29")
    axis.set_title("Mode-separation signal in the differential signature")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "e02_mode_separation.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5))
    for method in plot_methods:
        values = [
            _group_mean(
                rows,
                method,
                "runtime_seconds",
                lambda row, n=n: row["N"] == n and row["sigma"] == 0.0,
            )
            for n in OBSERVATION_COUNTS
        ]
        axis.plot(OBSERVATION_COUNTS, values, marker="o", label=clean_method(method))
    axis.set_yscale("log")
    axis.set(
        xlabel="Available derivative observations N", ylabel="Mean method runtime (s)"
    )
    axis.set_title("Runtime versus observation count (clean data)")
    axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figure_dir / "e02_runtime.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5))
    for method in plot_methods:
        values = [
            _group_mean(
                rows,
                method,
                "interpolation_relative_l2_error",
                lambda row, n=n: row["sigma"] == 0.0 and row["N"] == n,
            )
            for n in OBSERVATION_COUNTS
        ]
        budgets = [
            4.0 if method == "prony_minimal_explicit" else float(n)
            for n in OBSERVATION_COUNTS
        ]
        axis.plot(budgets, values, marker="o", label=clean_method(method))
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(
        xlabel="Derivative observations actually used",
        ylabel="Mean relative interpolation error",
    )
    axis.set_title("Accuracy versus information budget (clean data)")
    axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figure_dir / "e02_observation_budget.png", dpi=160)
    plt.close(fig)

    phase_methods = (
        "prony_minimal_explicit",
        "prony_overdetermined",
        "matrix_pencil",
        "nonlinear_direct",
        "signature_nls",
        "anchor_derivative_nls",
    )
    fig, axes = plt.subplots(
        len(phase_methods), 3, figsize=(15, 3.0 * len(phase_methods)), squeeze=False
    )
    sigma_labels = [f"{sigma:g}" for sigma in NOISE_LEVELS]
    for row_index, method in enumerate(phase_methods):
        function_image = np.full((len(NOISE_LEVELS), len(Q_VALUES)), np.nan)
        mode_image = np.full_like(function_image, np.nan)
        valid_image = np.full_like(function_image, np.nan)
        for yi, sigma in enumerate(NOISE_LEVELS):
            for xi, q in enumerate(Q_VALUES):
                group = [
                    row
                    for row in rows
                    if row["method"] == method
                    and row["sigma"] == sigma
                    and row["q"] == q
                ]
                f_values = [
                    float(row["interpolation_relative_l2_error"])
                    for row in group
                    if row["interpolation_relative_l2_error"] is not None
                    and math.isfinite(float(row["interpolation_relative_l2_error"]))
                ]
                mode_values = [
                    float(row["mode_mean_relative_error"])
                    for row in group
                    if row["mode_mean_relative_error"] is not None
                    and math.isfinite(float(row["mode_mean_relative_error"]))
                ]
                function_mean = _mean(f_values)
                mode_mean = _mean(mode_values)
                function_image[yi, xi] = (
                    function_mean if function_mean is not None else np.nan
                )
                mode_image[yi, xi] = mode_mean if mode_mean is not None else np.nan
                valid_image[yi, xi] = (
                    sum(row["valid_solution"] is True for row in group) / len(group)
                    if group
                    else np.nan
                )
        for column_index, (image, threshold, title, use_log_scale) in enumerate(
            (
                (
                    function_image,
                    FAVORABLE_FUNCTION_RELATIVE_ERROR,
                    "relative function error",
                    True,
                ),
                (
                    mode_image,
                    FAVORABLE_MODE_RELATIVE_ERROR,
                    "relative mode error",
                    True,
                ),
                (
                    valid_image,
                    FAVORABLE_MIN_VALID_FRACTION,
                    "valid solution fraction",
                    False,
                ),
            )
        ):
            ax = axes[row_index, column_index]
            norm = None
            if use_log_scale:
                positive = image[np.isfinite(image) & (image > 0.0)]
                if positive.size:
                    vmin = max(float(np.min(positive)), 1e-12)
                    vmax = max(float(np.max(positive)), 1e-11)
                    if vmax <= vmin:
                        vmin = vmax / 10.0
                    norm = LogNorm(vmin=vmin, vmax=vmax)
            artist = ax.imshow(
                image,
                aspect="auto",
                origin="lower",
                norm=norm,
                vmin=0.0 if not use_log_scale else None,
                vmax=1.0 if not use_log_scale else None,
            )
            ax.set_xticks(range(len(Q_VALUES)), [f"{q:g}" for q in Q_VALUES])
            ax.set_yticks(range(len(NOISE_LEVELS)), sigma_labels)
            ax.set(xlabel="q", ylabel="sigma", title=f"{clean_method(method)}: {title}")
            finite_image = image[np.isfinite(image)]
            if finite_image.size and float(np.min(finite_image)) < threshold < float(
                np.max(finite_image)
            ):
                ax.contour(
                    image,
                    levels=[threshold],
                    colors="white",
                    linewidths=1,
                    origin="lower",
                )
            fig.colorbar(artist, ax=ax, label="mean relative error")
    fig.suptitle(
        "E02 phase diagram; favorable thresholds fixed before execution",
        y=1.002,
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "e02_phase_diagram.png", dpi=160)
    plt.close(fig)


def write_results(rows: list[dict[str, object]]) -> None:
    table_dir = RESULTS / "tables"
    _write_csv(table_dir / "e02_results.csv", rows)
    summary = summarize(rows)
    _write_csv(table_dir / "e02_summary.csv", summary)
    metadata = {
        "experiment": "E02",
        "dtype": "torch.float64",
        "q_values": list(Q_VALUES),
        "B_over_A_values": list(AMPLITUDE_RATIOS),
        "lambda_values": list(LAMBDA_VALUES),
        "observation_counts": list(OBSERVATION_COUNTS),
        "noise_levels": list(NOISE_LEVELS),
        "noise_models": list(NOISE_MODELS),
        "seeds": list(SEEDS),
        "methods": list(METHODS),
        "configuration_count": len(rows) // len(METHODS),
        "result_row_count": len(rows),
        "optimizer_max_function_evaluations": OPTIMIZER_MAX_NFEV,
        "optimizer_tolerances": {
            "ftol": OPTIMIZER_TOLERANCE,
            "xtol": OPTIMIZER_TOLERANCE,
            "gtol": OPTIMIZER_TOLERANCE,
        },
        "favorable_thresholds": {
            "relative_interpolation_error": FAVORABLE_FUNCTION_RELATIVE_ERROR,
            "relative_mode_error": FAVORABLE_MODE_RELATIVE_ERROR,
            "minimum_valid_fraction": FAVORABLE_MIN_VALID_FRACTION,
        },
        "additive_noise_normalization": (
            "Add sigma*N(0,1) to s_n/s_0, then multiply by s_0; reused from E01."
        ),
        "ground_truth_excluded_from_estimators": True,
    }
    (RESULTS / "e02_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    _write_plots(rows)


def regenerate_plots_from_saved_results() -> None:
    """Rebuild figures after plot-only edits without rerunning the estimators."""
    path = RESULTS / "tables" / "e02_results.csv"
    numeric_fields = (
        "q",
        "N",
        "sigma",
        "mode_mean_relative_error",
        "interpolation_relative_l2_error",
        "runtime_seconds",
    )
    rows = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            for field in numeric_fields:
                row[field] = float(row[field]) if row[field] else None
            row["N"] = int(row["N"])
            row["valid_solution"] = row["valid_solution"] == "True"
            rows.append(row)
    if not rows:
        raise ValueError(f"No E02 rows found in {path}")
    _write_plots(rows)
    print(f"Regenerated E02 figures from {len(rows)} saved result rows.")


def main() -> None:
    rows = run_sweep()
    write_results(rows)
    print(
        f"E02 wrote {len(rows)} method/configuration rows to "
        "results/tables/e02_results.csv"
    )
    print("E02 summary: results/tables/e02_summary.csv")
    print("E02 plots: results/figures/e02_*.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["--plots-only"]:
        regenerate_plots_from_saved_results()
    elif sys.argv[1:]:
        raise SystemExit("Usage: e02_spectral_identification.py [--plots-only]")
    else:
        main()
