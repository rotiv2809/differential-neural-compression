"""Audit E02 baselines without overwriting their result tables or figures."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.synthetic.e01_analytical_signatures import (
    NOISE_LEVELS,
    Q_VALUES,
    ROOT,
    _noise_sequences,
)
from experiments.synthetic.e02_spectral_identification import (
    _function_metrics,
    _sample_digest,
    analytic_derivatives,
    direct_nonlinear_fit,
    matrix_pencil,
    minimal_prony_explicit,
    overdetermined_prony,
    variable_projection_fit,
)

RESULTS = ROOT / "results"
BASELINE = RESULTS / "tables" / "e02_results.csv"
SCALED_METHODS = (
    "prony_minimal_explicit",
    "prony_overdetermined",
    "matrix_pencil",
    "nonlinear_direct",
    "nonlinear_variable_projection",
)
CONFIG_KEYS = (
    "q",
    "B_over_A",
    "lambda_true",
    "N",
    "sigma",
    "noise_model",
    "seed",
)
ERROR_METRICS = (
    "mode_mean_relative_error",
    "amplitude_mean_relative_error",
    "interpolation_absolute_rmse",
    "interpolation_relative_l2_error",
    "interpolation_max_absolute_error",
    "extrapolation_absolute_rmse",
    "extrapolation_relative_l2_error",
    "extrapolation_max_absolute_error",
    "heldout_derivative_relative_l2_error",
)
OUTLIER_THRESHOLD = 1e100
FUNCTION_ACCURACY_THRESHOLD = 1e-2
PHASE_VALID_FRACTION_THRESHOLD = 0.8
SHARED_COLOR_MIN = 1e-12
SHARED_COLOR_MAX = 1e2


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty audit table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _number(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result


def _truth(value: str) -> bool:
    return value == "True"


def _finite_parameters(row: dict[str, str]) -> bool:
    values = [
        _number(row.get(name))
        for name in ("lambda_estimate", "mu_estimate", "A_estimate", "B_estimate")
    ]
    return all(value is not None and math.isfinite(value) for value in values)


def _quantile(values: list[float], percentile: float) -> float | None:
    return (
        float(
            np.quantile(
                np.asarray(values, dtype=np.float64), percentile, method="linear"
            )
        )
        if values
        else None
    )


def build_quantile_summary(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[
            (
                row["method"],
                row["N"],
                row["sigma"],
                row["noise_model"],
            )
        ].append(row)
    summary = []
    for key, group in groups.items():
        method, n, sigma, noise_model = key
        statuses = Counter(row["status"] for row in group)
        finite_parameters = sum(_finite_parameters(row) for row in group)
        physical_count = sum(_truth(row["physically_valid"]) for row in group)
        converged_count = sum(_truth(row["converged"]) for row in group)
        valid_count = sum(_truth(row["valid_solution"]) for row in group)
        function_accurate = sum(
            (error := _number(row["interpolation_relative_l2_error"])) is not None
            and math.isfinite(error)
            and error <= FUNCTION_ACCURACY_THRESHOLD
            for row in group
        )
        function_accurate_valid = sum(
            _truth(row["valid_solution"])
            and (error := _number(row["interpolation_relative_l2_error"])) is not None
            and math.isfinite(error)
            and error <= FUNCTION_ACCURACY_THRESHOLD
            for row in group
        )
        record: dict[str, object] = {
            "method": method,
            "N": int(n),
            "sigma": float(sigma),
            "noise_model": noise_model,
            "total_count": len(group),
            "finite_parameter_count": finite_parameters,
            "physical_solution_count": physical_count,
            "converged_solution_count": converged_count,
            "valid_solution_count": valid_count,
            "invalid_solution_count": len(group) - valid_count,
            "function_accuracy_threshold": FUNCTION_ACCURACY_THRESHOLD,
            "finite_function_accurate_count": function_accurate,
            "valid_and_function_accurate_count": function_accurate_valid,
            "status_counts": json.dumps(dict(statuses), sort_keys=True),
        }
        for metric in ERROR_METRICS:
            values = []
            nonfinite_count = 0
            for row in group:
                value = _number(row[metric])
                if value is None:
                    continue
                if math.isfinite(value):
                    values.append(value)
                else:
                    nonfinite_count += 1
            record[f"{metric}_finite_count"] = len(values)
            record[f"{metric}_nonfinite_count"] = nonfinite_count
            record[f"{metric}_mean"] = statistics.fmean(values) if values else None
            record[f"{metric}_median"] = _quantile(values, 0.50)
            record[f"{metric}_p90"] = _quantile(values, 0.90)
            record[f"{metric}_p99"] = _quantile(values, 0.99)
        summary.append(record)
    return summary


def find_outliers(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    results = []
    for row in rows:
        for metric in ERROR_METRICS:
            value = _number(row[metric])
            if value is None or not math.isfinite(value) or value <= OUTLIER_THRESHOLD:
                continue
            results.append(
                {
                    **{key: row[key] for key in (*CONFIG_KEYS, "method")},
                    "metric": metric,
                    "error_value": value,
                    "status": row["status"],
                    "finite_parameters": _finite_parameters(row),
                    "physically_valid": row["physically_valid"],
                    "converged": row["converged"],
                    "valid_solution": row["valid_solution"],
                    **{
                        key: row[key]
                        for key in (
                            "lambda_estimate",
                            "mu_estimate",
                            "A_estimate",
                            "B_estimate",
                            "optimizer_nfev",
                        )
                    },
                }
            )
    return results


def _scale_fit_amplitudes(fit, factor: float):
    if fit.amplitudes is not None:
        fit.amplitudes = tuple(amplitude * factor for amplitude in fit.amplitudes)
    return fit


def _run_scaled_methods(observations: torch.Tensor, factor: float):
    scaled = observations / factor
    pencil_fit, pencil_diagnostics = matrix_pencil(scaled)
    fits = {
        "prony_minimal_explicit": minimal_prony_explicit(scaled[:4]),
        "prony_overdetermined": overdetermined_prony(scaled),
        "matrix_pencil": pencil_fit,
        "nonlinear_direct": direct_nonlinear_fit(scaled, amplitude_scale=factor),
        "nonlinear_variable_projection": variable_projection_fit(scaled),
    }
    return (
        {method: _scale_fit_amplitudes(fit, factor) for method, fit in fits.items()},
        pencil_diagnostics,
    )


def run_scaling_audit(
    baseline_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    baseline_by_key = {
        (tuple(row[key] for key in CONFIG_KEYS), row["method"]): row
        for row in baseline_rows
    }
    configurations: dict[tuple[str, ...], dict[str, str]] = {}
    for row in baseline_rows:
        configurations.setdefault(tuple(row[key] for key in CONFIG_KEYS), row)
    if len(configurations) != 12600:
        raise ValueError(
            f"Expected 12,600 baseline configurations, got {len(configurations)}"
        )

    audit_rows = []
    for index, (config, baseline_row) in enumerate(configurations.items(), start=1):
        q = float(baseline_row["q"])
        ratio = float(baseline_row["B_over_A"])
        lambda_rate = float(baseline_row["lambda_true"])
        mu_rate = q * lambda_rate
        n_observed = int(baseline_row["N"])
        sigma = float(baseline_row["sigma"])
        seed = int(baseline_row["seed"])
        noise_model = baseline_row["noise_model"]
        truth = analytic_derivatives(1.0, ratio, lambda_rate, mu_rate)
        observed_full = _noise_sequences(truth, sigma, seed)[noise_model][0]
        observations = observed_full[:n_observed].contiguous()
        digest = _sample_digest(observations)
        if digest != baseline_row["observation_sha256"]:
            raise ValueError(f"Regenerated observations differ for {config}")
        factor = torch.max(torch.abs(observations)).item()
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"Invalid global observation scale for {config}: {factor}")

        fits, pencil_diagnostics = _run_scaled_methods(observations, factor)
        for method in SCALED_METHODS:
            baseline = baseline_by_key[(config, method)]
            scaled_fit = fits[method]
            modes, amplitudes = scaled_fit.ordered()
            scaled_metrics = _function_metrics(
                scaled_fit, 1.0, ratio, lambda_rate, mu_rate, n_observed
            )
            result: dict[str, object] = {
                **{name: baseline[name] for name in CONFIG_KEYS},
                "method": method,
                "baseline_observation_sha256": digest,
                "global_scale_max_abs": factor,
                "scaled_max_abs": float(
                    torch.max(torch.abs(observations / factor)).item()
                ),
                "baseline_status": baseline["status"],
                "scaled_status": scaled_fit.status,
                "baseline_converged": baseline["converged"],
                "scaled_converged": scaled_fit.converged,
                "baseline_physically_valid": baseline["physically_valid"],
                "scaled_physically_valid": scaled_fit.physically_valid,
                "baseline_valid_solution": baseline["valid_solution"],
                "scaled_valid_solution": scaled_fit.valid_solution,
                "baseline_optimizer_nfev": baseline["optimizer_nfev"],
                "scaled_optimizer_nfev": scaled_fit.nfev,
                "scaled_runtime_seconds": scaled_fit.runtime_seconds,
                "baseline_hankel_singular_values": baseline["hankel_singular_values"],
                "scaled_hankel_singular_values": (
                    pencil_diagnostics["hankel_singular_values"]
                    if method == "matrix_pencil"
                    else None
                ),
                "baseline_hankel_condition_full": baseline["hankel_condition_full"],
                "scaled_hankel_condition_full": (
                    pencil_diagnostics["hankel_condition_full"]
                    if method == "matrix_pencil"
                    else None
                ),
                "baseline_hankel_condition_rank2": baseline["hankel_condition_rank2"],
                "scaled_hankel_condition_rank2": (
                    pencil_diagnostics["hankel_condition_rank2"]
                    if method == "matrix_pencil"
                    else None
                ),
                "baseline_minimal_prony_determinant": (
                    observations[0] * observations[2] - observations[1].square()
                ).item(),
                "scaled_minimal_prony_determinant": (
                    (observations[0] / factor) * (observations[2] / factor)
                    - (observations[1] / factor).square()
                ).item(),
                "baseline_lambda_estimate": baseline["lambda_estimate"],
                "baseline_mu_estimate": baseline["mu_estimate"],
                "baseline_A_estimate": baseline["A_estimate"],
                "baseline_B_estimate": baseline["B_estimate"],
                "scaled_lambda_estimate": modes[0] if modes is not None else None,
                "scaled_mu_estimate": modes[1] if modes is not None else None,
                "scaled_A_estimate": amplitudes[0] if amplitudes is not None else None,
                "scaled_B_estimate": amplitudes[1] if amplitudes is not None else None,
            }
            for metric in ERROR_METRICS:
                baseline_value = _number(baseline[metric])
                scaled_value = scaled_metrics.get(metric)
                result[f"baseline_{metric}"] = baseline_value
                result[f"scaled_{metric}"] = scaled_value
                if (
                    baseline_value is not None
                    and math.isfinite(baseline_value)
                    and scaled_value is not None
                    and math.isfinite(float(scaled_value))
                ):
                    result[f"scaled_minus_baseline_{metric}"] = (
                        float(scaled_value) - baseline_value
                    )
                else:
                    result[f"scaled_minus_baseline_{metric}"] = None
            audit_rows.append(result)
        if index % 500 == 0 or index == len(configurations):
            print(
                f"Scaling audit processed {index}/{len(configurations)} configurations",
                flush=True,
            )
    return audit_rows


def build_scaling_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    group_keys = ("method", "N", "sigma", "noise_model")
    groups: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(row)
    summary = []
    for key, group in groups.items():
        record: dict[str, object] = dict(zip(group_keys, key))
        record["total_count"] = len(group)
        for side in ("baseline", "scaled"):
            record[f"{side}_valid_count"] = sum(
                row[f"{side}_valid_solution"] in (True, "True") for row in group
            )
        for metric in (
            "mode_mean_relative_error",
            "interpolation_relative_l2_error",
            "extrapolation_relative_l2_error",
        ):
            for side in ("baseline", "scaled"):
                values = [
                    float(row[f"{side}_{metric}"])
                    for row in group
                    if row[f"{side}_{metric}"] is not None
                    and math.isfinite(float(row[f"{side}_{metric}"]))
                ]
                record[f"{side}_{metric}_mean"] = (
                    statistics.fmean(values) if values else None
                )
                record[f"{side}_{metric}_median"] = _quantile(values, 0.50)
                record[f"{side}_{metric}_p90"] = _quantile(values, 0.90)
                record[f"{side}_{metric}_p99"] = _quantile(values, 0.99)
        for metric in ("mode_mean_relative_error", "interpolation_relative_l2_error"):
            paired = [
                (
                    float(row[f"baseline_{metric}"]),
                    float(row[f"scaled_{metric}"]),
                )
                for row in group
                if row[f"baseline_{metric}"] is not None
                and row[f"scaled_{metric}"] is not None
                and math.isfinite(float(row[f"baseline_{metric}"]))
                and math.isfinite(float(row[f"scaled_{metric}"]))
            ]
            record[f"paired_{metric}_count"] = len(paired)
            record[f"scaled_improved_{metric}_count"] = sum(
                scaled < baseline for baseline, scaled in paired
            )
        summary.append(record)
    return summary


def _phase_groups(rows: list[dict[str, str]], method: str, metric: str):
    means = np.full((len(NOISE_LEVELS), len(Q_VALUES)), np.nan)
    valid_fraction = np.full_like(means, np.nan)
    for yi, sigma in enumerate(NOISE_LEVELS):
        for xi, q in enumerate(Q_VALUES):
            group = [
                row
                for row in rows
                if row["method"] == method
                and float(row["sigma"]) == sigma
                and float(row["q"]) == q
            ]
            values = [
                float(row[metric])
                for row in group
                if row[metric] and math.isfinite(float(row[metric]))
            ]
            means[yi, xi] = statistics.fmean(values) if values else np.nan
            valid_fraction[yi, xi] = (
                sum(_truth(row["valid_solution"]) for row in group) / len(group)
                if group
                else np.nan
            )
    return means, valid_fraction


def write_shared_phase_diagrams(rows: list[dict[str, str]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    methods = (
        "prony_minimal_explicit",
        "prony_overdetermined",
        "matrix_pencil",
        "nonlinear_direct",
        "nonlinear_variable_projection",
        "signature_nls",
        "anchor_derivative_nls",
    )
    norm = LogNorm(vmin=SHARED_COLOR_MIN, vmax=SHARED_COLOR_MAX, clip=False)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_over("#d62728")
    for metric, threshold, title, filename, colorbar_label in (
        (
            "interpolation_relative_l2_error",
            FUNCTION_ACCURACY_THRESHOLD,
            "Interpolation relative error",
            "e02_audit_phase_function.png",
            "Mean relative L2 error (shared log scale; >1e2 saturated red)",
        ),
        (
            "mode_mean_relative_error",
            1e-1,
            "Mode relative error",
            "e02_audit_phase_modes.png",
            "Mean relative mode error (shared log scale; >1e2 saturated red)",
        ),
    ):
        fig, axes = plt.subplots(2, 4, figsize=(16, 8), squeeze=False)
        mappable = None
        for index, method in enumerate(methods):
            ax = axes[index // 4][index % 4]
            image, validity = _phase_groups(rows, method, metric)
            mappable = ax.imshow(
                image, origin="lower", aspect="auto", norm=norm, cmap=cmap
            )
            finite = image[np.isfinite(image)]
            if finite.size and float(np.min(finite)) < threshold < float(
                np.max(finite)
            ):
                ax.contour(image, levels=[threshold], colors="white", origin="lower")
            for yi, xi in zip(*np.where(validity < PHASE_VALID_FRACTION_THRESHOLD)):
                ax.scatter(xi, yi, marker="x", color="black", s=18, linewidths=0.8)
            ax.set_title(method.replace("_", " "))
            ax.set_xticks(range(len(Q_VALUES)), [f"{q:g}" for q in Q_VALUES])
            ax.set_yticks(
                range(len(NOISE_LEVELS)), [f"{sigma:g}" for sigma in NOISE_LEVELS]
            )
            ax.set(xlabel="q", ylabel="sigma")
        axes[-1, -1].axis("off")
        fig.suptitle(
            f"Shared color scale across methods — {title}\n"
            "white contour: fixed accuracy threshold; black x: <80% valid",
            y=1.02,
        )
        if mappable is not None:
            fig.colorbar(
                mappable,
                ax=axes.ravel().tolist(),
                label=colorbar_label,
                extend="max",
                shrink=0.85,
            )
        fig.subplots_adjust(top=0.88, right=0.86, wspace=0.3, hspace=0.4)
        fig.savefig(RESULTS / "figures" / filename, dpi=160, bbox_inches="tight")
        plt.close(fig)


def write_scaling_plot(rows: list[dict[str, object]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = SCALED_METHODS
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, metric, title in (
        (
            axes[0],
            "mode_mean_relative_error",
            "Relative mode error: original vs globally scaled",
        ),
        (
            axes[1],
            "interpolation_relative_l2_error",
            "Relative interpolation error: original vs globally scaled",
        ),
    ):
        baseline_medians = []
        scaled_medians = []
        for method in methods:
            group = [
                row
                for row in rows
                if row["method"] == method
                and int(row["N"]) == 32
                and float(row["sigma"]) == 0.0
            ]
            for side, destination in (
                ("baseline", baseline_medians),
                ("scaled", scaled_medians),
            ):
                values = [
                    float(row[f"{side}_{metric}"])
                    for row in group
                    if row[f"{side}_{metric}"] is not None
                    and math.isfinite(float(row[f"{side}_{metric}"]))
                ]
                destination.append(_quantile(values, 0.50) or np.nan)
        positions = np.arange(len(methods), dtype=np.float64)
        width = 0.38
        axis.bar(positions - width / 2, baseline_medians, width, label="E02 baseline")
        axis.bar(positions + width / 2, scaled_medians, width, label="global max-norm")
        axis.set_yscale("log")
        axis.set_xticks(
            positions,
            [method.replace("_", "\n") for method in methods],
            fontsize=7,
        )
        axis.set_title(title)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "e02_audit_scaling_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    torch.set_num_threads(1)
    baseline_rows = _read_csv(BASELINE)
    quantiles = build_quantile_summary(baseline_rows)
    outliers = find_outliers(baseline_rows)
    scaling_rows = run_scaling_audit(baseline_rows)
    scaling_summary = build_scaling_summary(scaling_rows)

    tables = RESULTS / "tables"
    _write_csv(tables / "e02_audit_quantiles.csv", quantiles)
    _write_csv(tables / "e02_audit_outliers.csv", outliers)
    _write_csv(tables / "e02_scaling_audit.csv", scaling_rows)
    _write_csv(tables / "e02_scaling_summary.csv", scaling_summary)
    write_shared_phase_diagrams(baseline_rows)
    write_scaling_plot(scaling_rows)

    outlier_counts = Counter(row["metric"] for row in outliers)
    metadata = {
        "experiment": "E02 diagnostic audit",
        "baseline_file_untouched": str(BASELINE.relative_to(ROOT)),
        "baseline_rows": len(baseline_rows),
        "quantile_summary_rows": len(quantiles),
        "outlier_rows_above_threshold": len(outliers),
        "outlier_threshold": OUTLIER_THRESHOLD,
        "outlier_counts_by_metric": dict(outlier_counts),
        "scaling_configurations": len(scaling_rows) // len(SCALED_METHODS),
        "scaling_method_rows": len(scaling_rows),
        "scaling_methods": list(SCALED_METHODS),
        "scaling_transform": "s_scaled = s / max(abs(s)); restore fitted A,B by that same factor.",
        "shared_phase_color_scale": {
            "norm": "LogNorm",
            "vmin": SHARED_COLOR_MIN,
            "vmax": SHARED_COLOR_MAX,
            "over_color": "red; retains and visibly saturates values above vmax",
        },
        "functional_accuracy_threshold": FUNCTION_ACCURACY_THRESHOLD,
    }
    (RESULTS / "e02_audit_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Audit: baseline={len(baseline_rows)} rows, "
        f"quantiles={len(quantiles)}, outliers={len(outliers)}, "
        f"scaled rows={len(scaling_rows)}"
    )


if __name__ == "__main__":
    main()
