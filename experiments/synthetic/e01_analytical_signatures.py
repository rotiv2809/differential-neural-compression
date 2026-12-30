"""Reproduce E01: analytical signatures and their numerical stability."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
ORDERS = tuple(range(31))
Q_VALUES = (0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999)
AMPLITUDE_RATIOS = (0.1, 1.0, 10.0)
NOISE_LEVELS = (0.0, 1e-8, 1e-6, 1e-4, 1e-2)
SEEDS = (0, 1, 2, 3, 4)
TAYLOR_POINTS = (0.1, 0.25, 0.5)
TAYLOR_ORDERS = tuple(range(2, 33, 2))
NEAR_ZERO_RELATIVE_THRESHOLD = 1e-12


def exponential_mixture(
    q: float, amplitude_ratio: float, order: int = 32
) -> torch.Tensor:
    """Unscaled derivatives at x0=0 for exp(x) + b*exp(q*x), in float64."""
    n = torch.arange(order + 1, dtype=torch.float64)
    return 1.0 + amplitude_ratio * torch.pow(torch.tensor(q, dtype=torch.float64), n)


def signature_value(s: torch.Tensor, n: int) -> tuple[float | None, str]:
    """Return M_n and a diagnostic status without regularizing its denominator."""
    values = s[n : n + 3]
    if not torch.isfinite(values).all():
        return None, "overflow"
    scale = torch.max(torch.abs(s)).item()
    denominator = values[1].item()
    if denominator == 0.0:
        return None, "exact_zero"
    if abs(denominator) <= NEAR_ZERO_RELATIVE_THRESHOLD * scale:
        return None, "near_zero"
    value = (values[0] * values[2] / values[1].square()).item()
    if not math.isfinite(value):
        return None, "overflow"
    return value, "defined"


def reconstruct_from_signature(
    signatures: list[float | None], s0: float, s1: float
) -> list[float | None]:
    """Recover raw derivatives recursively; undefined divisions stay undefined."""
    result: list[float | None] = [s0, s1]
    for n, signature in enumerate(signatures):
        previous = result[n]
        following = result[n + 1]
        if (
            signature is None
            or previous is None
            or following is None
            or previous == 0.0
        ):
            result.append(None)
            continue
        value = signature * following**2 / previous
        result.append(value if math.isfinite(value) else None)
    return result


def taylor_value(derivatives: list[float], x: float) -> float:
    """Evaluate Taylor coefficients s_n/n!, keeping s_n itself unscaled."""
    return math.fsum(
        derivative * x**n / math.factorial(n)
        for n, derivative in enumerate(derivatives)
    )


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _condition(matrix: torch.Tensor) -> float | None:
    if not torch.isfinite(matrix).all():
        return None
    value = torch.linalg.cond(matrix).item()
    return _finite(value)


def _relative_error(error: float, reference: float) -> float | None:
    return error / abs(reference) if reference != 0.0 else None


def _noise_sequences(
    truth: torch.Tensor, sigma: float, seed: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(truth.shape, dtype=torch.float64, generator=generator)
    relative_perturbation = sigma * z
    multiplicative = truth * (1.0 + relative_perturbation)
    normalization_scale = truth[0].item()
    normalized_additive = truth / normalization_scale + sigma * z
    additive = normalized_additive * normalization_scale
    return {
        "multiplicative_relative": (multiplicative, relative_perturbation),
        "additive_normalized_by_s0": (
            additive,
            (additive - truth) / truth,
        ),
    }


def _sample_rows(
    q: float,
    amplitude_ratio: float,
    sigma: float,
    seed: int,
    noise_model: str,
    truth: torch.Tensor,
    observed: torch.Tensor,
    relative_perturbation: torch.Tensor,
) -> list[dict[str, object]]:
    signatures: list[float | None] = []
    statuses: list[str] = []
    for n in ORDERS:
        signature, status = signature_value(observed, n)
        signatures.append(signature)
        statuses.append(status)
    reconstructed = reconstruct_from_signature(
        signatures, observed[0].item(), observed[1].item()
    )

    exact_function = lambda x: math.exp(x) + amplitude_ratio * math.exp(q * x)
    rows = []
    for n in ORDERS:
        true_m = (
            1.0
            + ((1.0 - q) ** 2 * amplitude_ratio * q**n)
            / (1.0 + q * amplitude_ratio * q**n) ** 2
        )
        true_excess = true_m - 1.0
        true_det = amplitude_ratio * q**n * (1.0 - q) ** 2
        observed_m = signatures[n]
        observed_status = statuses[n]

        s_n, s_next, s_next2 = (observed[n + i].item() for i in range(3))
        observed_det = s_n * s_next2 - s_next**2
        observed_hankel = torch.tensor(
            [[s_n, s_next], [s_next, s_next2]], dtype=torch.float64
        )
        true_hankel = torch.tensor(
            [
                [truth[n].item(), truth[n + 1].item()],
                [truth[n + 1].item(), truth[n + 2].item()],
            ],
            dtype=torch.float64,
        )
        matrix_relative_perturbation = (
            torch.linalg.matrix_norm(observed_hankel - true_hankel)
            / torch.linalg.matrix_norm(true_hankel)
        ).item()
        determinant_relative_condition = (
            abs(truth[n].item() * truth[n + 2].item()) + truth[n + 1].item() ** 2
        ) / abs(true_det)

        predicted_noise_change = (
            relative_perturbation[n].item()
            + relative_perturbation[n + 2].item()
            - 2.0 * relative_perturbation[n + 1].item()
        )
        actual_noise_change = (
            observed_m / true_m - 1.0 if observed_m is not None else None
        )
        noise_linearization_residual = (
            actual_noise_change - predicted_noise_change
            if actual_noise_change is not None
            else None
        )

        derivative_index = n + 2
        recovered_derivative = reconstructed[derivative_index]
        derivative_error = (
            abs(recovered_derivative - truth[derivative_index].item())
            if recovered_derivative is not None
            else None
        )
        derivative_relative_error = (
            _relative_error(derivative_error, truth[derivative_index].item())
            if derivative_error is not None
            else None
        )
        truncation_order = derivative_index
        exact_at_points = [exact_function(x) for x in TAYLOR_POINTS]
        direct_taylor = [
            taylor_value(truth[: truncation_order + 1].tolist(), x)
            for x in TAYLOR_POINTS
        ]
        noisy_direct_taylor = [
            taylor_value(observed[: truncation_order + 1].tolist(), x)
            for x in TAYLOR_POINTS
        ]
        signature_taylor = (
            [
                taylor_value(
                    [float(v) for v in reconstructed[: truncation_order + 1]], x
                )
                for x in TAYLOR_POINTS
            ]
            if all(v is not None for v in reconstructed[: truncation_order + 1])
            else None
        )

        def max_abs_error(
            approximation: list[float] | None,
            exact_points: list[float] = exact_at_points,
        ) -> float | None:
            if approximation is None or not all(map(math.isfinite, approximation)):
                return None
            return max(
                abs(approximation[i] - exact_points[i])
                for i in range(len(TAYLOR_POINTS))
            )

        direct_function_error = max_abs_error(direct_taylor)
        noisy_direct_function_error = max_abs_error(noisy_direct_taylor)
        signature_function_error = max_abs_error(signature_taylor)
        identity_error = (
            abs((observed_m - 1.0) - observed_det / s_next**2)
            if observed_m is not None and s_next != 0.0
            else None
        )

        rows.append(
            {
                "q": q,
                "lambda": 1.0,
                "mu": q,
                "A": 1.0,
                "B_over_A": amplitude_ratio,
                "noise_model": noise_model,
                "sigma": sigma,
                "seed": seed,
                "n": n,
                "taylor_truncation_order": truncation_order,
                "M_true": true_m,
                "M_observed": _finite(observed_m),
                "M_status": observed_status,
                "M_absolute_error": (
                    abs(observed_m - true_m) if observed_m is not None else None
                ),
                "M_relative_error": (
                    _relative_error(abs(observed_m - true_m), true_m)
                    if observed_m is not None
                    else None
                ),
                "M_minus_1_true": true_excess,
                "M_minus_1_observed": (
                    observed_m - 1.0 if observed_m is not None else None
                ),
                "M_minus_1_absolute_error": (
                    abs((observed_m - 1.0) - true_excess)
                    if observed_m is not None
                    else None
                ),
                "M_minus_1_relative_error": (
                    _relative_error(abs((observed_m - 1.0) - true_excess), true_excess)
                    if observed_m is not None
                    else None
                ),
                "determinant_true": true_det,
                "determinant_observed": _finite(observed_det),
                "determinant_absolute_error": abs(observed_det - true_det),
                "determinant_relative_error": abs(observed_det - true_det)
                / abs(true_det),
                "determinant_identity_absolute_error": _finite(identity_error),
                "hankel_condition_true": _condition(true_hankel),
                "hankel_condition_observed": _condition(observed_hankel),
                "hankel_relative_perturbation": _finite(matrix_relative_perturbation),
                "determinant_relative_condition": determinant_relative_condition,
                "noise_first_order_prediction": predicted_noise_change,
                "M_fractional_change": _finite(actual_noise_change),
                "noise_first_order_residual": _finite(noise_linearization_residual),
                "reconstructed_derivative_order": derivative_index,
                "reconstructed_derivative": _finite(recovered_derivative),
                "derivative_absolute_error": _finite(derivative_error),
                "derivative_relative_error": _finite(derivative_relative_error),
                "direct_taylor_max_absolute_error": _finite(direct_function_error),
                "noisy_direct_taylor_max_absolute_error": _finite(
                    noisy_direct_function_error
                ),
                "signature_taylor_max_absolute_error": _finite(
                    signature_function_error
                ),
                "signature_vs_noisy_direct_max_absolute_error": (
                    _finite(
                        max(
                            abs(signature_taylor[i] - noisy_direct_taylor[i])
                            for i in range(len(TAYLOR_POINTS))
                        )
                    )
                    if signature_taylor is not None
                    else None
                ),
            }
        )
    return rows


def run_sweep() -> list[dict[str, object]]:
    torch.set_num_threads(1)
    results = []
    for q in Q_VALUES:
        for amplitude_ratio in AMPLITUDE_RATIOS:
            truth = exponential_mixture(q, amplitude_ratio)
            for sigma in NOISE_LEVELS:
                for seed in SEEDS:
                    noises = _noise_sequences(truth, sigma, seed)
                    for noise_model, (
                        observed,
                        relative_perturbation,
                    ) in noises.items():
                        results.extend(
                            _sample_rows(
                                q,
                                amplitude_ratio,
                                sigma,
                                seed,
                                noise_model,
                                truth,
                                observed,
                                relative_perturbation,
                            )
                        )
    return results


def write_results(rows: list[dict[str, object]]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table_path = RESULTS / "tables" / "e01_results.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "experiment": "E01",
        "dtype": "torch.float64",
        "derivative_orders": list(range(33)),
        "signature_orders": list(ORDERS),
        "q_values": list(Q_VALUES),
        "B_over_A_values": list(AMPLITUDE_RATIOS),
        "noise_levels": list(NOISE_LEVELS),
        "noise_models": [
            "multiplicative_relative",
            "additive_normalized_by_s0",
        ],
        "seeds": list(SEEDS),
        "taylor_points": list(TAYLOR_POINTS),
        "taylor_truncation_orders": list(TAYLOR_ORDERS),
        "additive_noise_normalization": "Add sigma*N(0,1) to s_n/s_0, then multiply by s_0.",
        "near_zero_denominator_threshold": (
            "abs(s[n+1]) <= 1e-12 * max(abs(s[0:33])); never regularized."
        ),
        "rows": len(rows),
    }
    (RESULTS / "e01_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def _write_plots(rows: list[dict[str, object]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = RESULTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    for amplitude_ratio in AMPLITUDE_RATIOS:
        points = []
        for q in Q_VALUES:
            signals = [
                abs(
                    1.0
                    + ((1.0 - q) ** 2 * amplitude_ratio * q**n)
                    / (1.0 + q * amplitude_ratio * q**n) ** 2
                    - 1.0
                )
                for n in ORDERS
            ]
            points.append(sum(signals) / len(signals))
        axis.plot(Q_VALUES, points, marker="o", label=f"B/A={amplitude_ratio:g}")
    axis.set(xlabel="q = mu/lambda", ylabel="Mean |M_n - 1|, n=0..30")
    axis.set_title("Analytical mode-separation signal")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "e01_mode_separation.png", dpi=160)
    plt.close(fig)

    for metric, title, filename in (
        ("M_absolute_error", "Absolute error in M_n", "e01_signature_error.png"),
        (
            "noise_first_order_residual",
            "Residual of first-order noise relation",
            "e01_noise_linearization.png",
        ),
    ):
        fig, axis = plt.subplots(figsize=(7, 4.5))
        for noise_model in (
            "multiplicative_relative",
            "additive_normalized_by_s0",
        ):
            groups = []
            for sigma in NOISE_LEVELS:
                values = [
                    float(row[metric])
                    for row in rows
                    if row["noise_model"] == noise_model
                    and row["sigma"] == sigma
                    and row[metric] is not None
                ]
                groups.append(sum(values) / len(values) if values else float("nan"))
            axis.plot(NOISE_LEVELS, groups, marker="o", label=noise_model)
        axis.set_xscale("symlog", linthresh=1e-8)
        axis.set_yscale("symlog", linthresh=1e-15)
        axis.set(xlabel="Noise sigma", ylabel=f"Mean {metric}")
        axis.set_title(title)
        axis.legend()
        fig.tight_layout()
        fig.savefig(figures / filename, dpi=160)
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    for noise_model in (
        "multiplicative_relative",
        "additive_normalized_by_s0",
    ):
        groups = []
        for sigma in NOISE_LEVELS:
            values = [
                float(row["signature_taylor_max_absolute_error"])
                for row in rows
                if row["noise_model"] == noise_model
                and row["sigma"] == sigma
                and row["n"] == 30
                and row["signature_taylor_max_absolute_error"] is not None
            ]
            groups.append(sum(values) / len(values) if values else float("nan"))
        axis.plot(NOISE_LEVELS, groups, marker="o", label=noise_model)
    axis.set_xscale("symlog", linthresh=1e-8)
    axis.set_yscale("symlog", linthresh=1e-15)
    axis.set(xlabel="Noise sigma", ylabel="Mean max Taylor absolute error (order 32)")
    axis.set_title("Functional reconstruction at common truncation order 32")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "e01_function_reconstruction.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    for q in Q_VALUES:
        values = [
            float(row["hankel_condition_true"])
            for row in rows
            if row["q"] == q
            and row["hankel_condition_true"] is not None
            and row["n"] == 0
            and row["noise_model"] == "multiplicative_relative"
            and row["sigma"] == 0.0
        ]
        axis.scatter([q] * len(values), values, s=12)
    axis.set_yscale("log")
    axis.set(xlabel="q = mu/lambda", ylabel="Condition number of H_0")
    axis.set_title("Hankel conditioning at zero noise")
    fig.tight_layout()
    fig.savefig(figures / "e01_hankel_conditioning.png", dpi=160)
    plt.close(fig)


def main() -> None:
    rows = run_sweep()
    write_results(rows)
    _write_plots(rows)
    print(f"E01 wrote {len(rows)} order-level rows to results/tables/e01_results.csv")
    print("E01 plots: results/figures/e01_*.png")


if __name__ == "__main__":
    main()
