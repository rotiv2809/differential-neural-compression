"""Reproduce E03-B: structural descriptors and shared-basis transfer."""

from __future__ import annotations

import argparse
import csv
import hashlib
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

from differential_neural_compression.signature_families import (
    evaluate_signature_family,
)
from differential_neural_compression.structural_descriptors import (
    DESCRIPTOR_RELATIVE_TOLERANCE,
    DescriptorResult,
    derivative_descriptors,
    fit_linear_coefficients,
    greedy_sparse_bases,
    normalized_function_values,
)
from experiments.synthetic.e03_heterogeneous_signatures import (
    _run_multistart,
)

RESULTS = ROOT / "results"


def resolve_output_dir(output_dir: Path) -> Path:
    candidate = output_dir if output_dir.is_absolute() else ROOT / output_dir
    candidate = candidate.resolve()
    if candidate != ROOT and ROOT not in candidate.parents:
        raise ValueError("output directory must be inside the repository")
    if candidate.exists() and not candidate.is_dir():
        raise ValueError("output directory exists but is not a directory")
    return candidate


DESCRIPTOR_NAMES = ("D0", "D1", "D2", "D3", "D4", "D5")
FAMILY_LABELS = (
    "single_exponential",
    "two_exponentials",
    "rational",
    "fractional_power",
    "shifted_logarithm",
    "sine",
    "cosine",
    "exponential_rational",
    "exponential_logarithm",
    "three_family_mixture",
)
TRAIN_PER_CLASS = 14
VALIDATION_PER_CLASS = 5
TEST_PER_CLASS = 5
GENERATION_SEED = 303
SPLIT_SEED = 2026
TRANSFORM_SEED = 314
RANDOM_NEIGHBOR_SEED = 2026
RANDOM_NEIGHBOR_DRAWS = 50
NOISE_SEEDS = (0, 1, 2, 3, 4)
NOISE_SIGMAS = (0.0, 1e-8, 1e-6, 1e-4, 1e-2)
NOISE_MODELS = ("relative_derivative", "additive_normalized_derivative")
N_DERIVATIVES = 12
MAX_ORDER = N_DERIVATIVES - 1
RATIO_COUNT = 10
SIGNATURE_COUNT = 10
SIGNATURE_SIGNAL_TOLERANCE = 1e-12
DICTIONARY_CONDITION_LIMIT = 1e12
TRANSFER_RATIO_TOLERANCE = 1e-12
FUNCTIONAL_ACCURACY_THRESHOLD = 1e-3
CALIBRATION_GRID = np.linspace(-0.5, 0.5, 41, dtype=np.float64)
EVALUATION_GRID = np.concatenate(
    (
        np.linspace(-1.0, -0.5, 51, endpoint=False, dtype=np.float64),
        np.linspace(0.5, 1.0, 51, endpoint=True, dtype=np.float64)[1:],
    )
)
VALUE_DESCRIPTOR_GRID = CALIBRATION_GRID[
    np.linspace(0, CALIBRATION_GRID.size - 1, 12).round().astype(np.int64)
]


@dataclass(frozen=True)
class FunctionSpec:
    target_id: str
    family: str
    parameters: dict[str, float]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        p = self.parameters
        if self.family == "single_exponential":
            result = p["amplitude"] * np.exp(p["rate"] * x)
        elif self.family == "two_exponentials":
            result = p["amplitude_1"] * np.exp(p["rate_1"] * x) + p[
                "amplitude_2"
            ] * np.exp(p["rate_2"] * x)
        elif self.family == "rational":
            base = 1.0 - p["rate"] * (x - p["center"])
            result = p["offset"] + p["amplitude"] / base
        elif self.family == "fractional_power":
            base = 1.0 + p["rate"] * (x - p["center"])
            result = p["offset"] + p["amplitude"] * np.power(base, p["exponent"])
        elif self.family == "shifted_logarithm":
            base = 1.0 + p["rate"] * (x - p["center"])
            result = p["offset"] + p["amplitude"] * np.log(base)
        elif self.family in ("sine", "cosine"):
            phase = p["frequency"] * x + p["phase"]
            wave = np.sin(phase) if self.family == "sine" else np.cos(phase)
            result = p["offset"] + p["amplitude"] * wave
        elif self.family == "exponential_rational":
            base = 1.0 - p["rational_rate"] * (x - p["rational_center"])
            result = (
                p["offset"]
                + p["exponential_amplitude"] * np.exp(p["exponential_rate"] * x)
                + p["rational_amplitude"] / base
            )
        elif self.family == "exponential_logarithm":
            base = 1.0 + p["log_rate"] * (x - p["log_center"])
            result = (
                p["offset"]
                + p["exponential_amplitude"] * np.exp(p["exponential_rate"] * x)
                + p["log_amplitude"] * np.log(base)
            )
        elif self.family == "three_family_mixture":
            rational_base = 1.0 - p["rational_rate"] * (x - p["rational_center"])
            log_base = 1.0 + p["log_rate"] * (x - p["log_center"])
            result = (
                p["offset"]
                + p["exponential_amplitude"] * np.exp(p["exponential_rate"] * x)
                + p["rational_amplitude"] / rational_base
                + p["log_amplitude"] * np.log(log_base)
            )
        elif self.family == "exponential_cancellation":
            result = (
                p["offset"]
                + p["amplitude_1"] * np.exp(p["rate_1"] * x)
                - p["amplitude_2"] * np.exp(p["rate_2"] * x)
            )
        else:
            raise ValueError(f"Unknown target family: {self.family}")
        return np.asarray(result, dtype=np.float64)

    def raw_derivatives(self, x0: float, order: int = MAX_ORDER) -> np.ndarray:
        p = self.parameters
        derivatives = np.empty(order + 1, dtype=np.float64)
        if self.family == "single_exponential":
            for n in range(order + 1):
                derivatives[n] = (
                    p["amplitude"] * p["rate"] ** n * math.exp(p["rate"] * x0)
                )
        elif self.family in ("two_exponentials", "exponential_cancellation"):
            sign = 1.0 if self.family == "two_exponentials" else -1.0
            for n in range(order + 1):
                derivatives[n] = p["amplitude_1"] * p["rate_1"] ** n * math.exp(
                    p["rate_1"] * x0
                ) + sign * p["amplitude_2"] * p["rate_2"] ** n * math.exp(
                    p["rate_2"] * x0
                )
            if self.family == "exponential_cancellation":
                derivatives[0] += p["offset"]
        elif self.family == "rational":
            base = 1.0 - p["rate"] * (x0 - p["center"])
            for n in range(order + 1):
                derivatives[n] = (
                    p["amplitude"]
                    * math.factorial(n)
                    * p["rate"] ** n
                    / base ** (n + 1)
                )
            derivatives[0] += p["offset"]
        elif self.family == "fractional_power":
            base = 1.0 + p["rate"] * (x0 - p["center"])
            falling = 1.0
            for n in range(order + 1):
                if n:
                    falling *= p["exponent"] - (n - 1)
                derivatives[n] = (
                    p["amplitude"]
                    * falling
                    * p["rate"] ** n
                    * base ** (p["exponent"] - n)
                )
            derivatives[0] += p["offset"]
        elif self.family == "shifted_logarithm":
            base = 1.0 + p["rate"] * (x0 - p["center"])
            derivatives[0] = p["offset"] + p["amplitude"] * math.log(base)
            for n in range(1, order + 1):
                derivatives[n] = (
                    p["amplitude"]
                    * (-1.0) ** (n - 1)
                    * math.factorial(n - 1)
                    * p["rate"] ** n
                    / base**n
                )
        elif self.family in ("sine", "cosine"):
            phase = p["frequency"] * x0 + p["phase"]
            wave = math.sin if self.family == "sine" else math.cos
            for n in range(order + 1):
                derivatives[n] = (
                    p["amplitude"]
                    * p["frequency"] ** n
                    * wave(phase + n * math.pi / 2.0)
                )
            derivatives[0] += p["offset"]
        elif self.family == "exponential_rational":
            base = 1.0 - p["rational_rate"] * (x0 - p["rational_center"])
            for n in range(order + 1):
                derivatives[n] = p["exponential_amplitude"] * p[
                    "exponential_rate"
                ] ** n * math.exp(p["exponential_rate"] * x0) + p[
                    "rational_amplitude"
                ] * math.factorial(n) * p["rational_rate"] ** n / base ** (n + 1)
            derivatives[0] += p["offset"]
        elif self.family == "exponential_logarithm":
            base = 1.0 + p["log_rate"] * (x0 - p["log_center"])
            for n in range(order + 1):
                exponential = (
                    p["exponential_amplitude"]
                    * p["exponential_rate"] ** n
                    * math.exp(p["exponential_rate"] * x0)
                )
                logarithm = (
                    p["log_amplitude"] * math.log(base)
                    if n == 0
                    else p["log_amplitude"]
                    * (-1.0) ** (n - 1)
                    * math.factorial(n - 1)
                    * p["log_rate"] ** n
                    / base**n
                )
                derivatives[n] = exponential + logarithm
            derivatives[0] += p["offset"]
        elif self.family == "three_family_mixture":
            rational_base = 1.0 - p["rational_rate"] * (x0 - p["rational_center"])
            log_base = 1.0 + p["log_rate"] * (x0 - p["log_center"])
            for n in range(order + 1):
                exponential = (
                    p["exponential_amplitude"]
                    * p["exponential_rate"] ** n
                    * math.exp(p["exponential_rate"] * x0)
                )
                rational = (
                    p["rational_amplitude"]
                    * math.factorial(n)
                    * p["rational_rate"] ** n
                    / rational_base ** (n + 1)
                )
                logarithm = (
                    p["log_amplitude"] * math.log(log_base)
                    if n == 0
                    else p["log_amplitude"]
                    * (-1.0) ** (n - 1)
                    * math.factorial(n - 1)
                    * p["log_rate"] ** n
                    / log_base**n
                )
                derivatives[n] = exponential + rational + logarithm
            derivatives[0] += p["offset"]
        else:
            raise ValueError(f"Unknown target family: {self.family}")
        return derivatives


def _signed_rate(rng: np.random.Generator, low: float, high: float) -> float:
    sign = -1.0 if rng.integers(0, 2) else 1.0
    return sign * float(rng.uniform(low, high))


def _target_parameters(family: str, rng: np.random.Generator) -> dict[str, float]:
    amplitude = lambda: float(rng.uniform(0.5, 2.0))
    offset = lambda: float(rng.uniform(-0.5, 0.5))
    center = lambda: float(rng.uniform(-0.2, 0.2))
    if family == "single_exponential":
        return {"amplitude": amplitude(), "rate": float(rng.uniform(0.3, 1.4))}
    if family == "two_exponentials":
        scale = amplitude()
        ratio = float(rng.uniform(0.2, 1.2))
        total = 1.0 + ratio
        return {
            "amplitude_1": scale / total,
            "rate_1": float(rng.uniform(0.8, 1.6)),
            "amplitude_2": scale * ratio / total,
            "rate_2": float(rng.uniform(0.15, 0.7)),
        }
    if family == "rational":
        return {
            "amplitude": amplitude(),
            "rate": _signed_rate(rng, 0.1, 0.35),
            "center": center(),
            "offset": offset(),
        }
    if family == "fractional_power":
        return {
            "amplitude": amplitude(),
            "rate": _signed_rate(rng, 0.1, 0.3),
            "center": center(),
            "exponent": float(rng.uniform(0.4, 2.1)),
            "offset": offset(),
        }
    if family == "shifted_logarithm":
        return {
            "amplitude": amplitude(),
            "rate": _signed_rate(rng, 0.1, 0.3),
            "center": center(),
            "offset": offset(),
        }
    if family in ("sine", "cosine"):
        return {
            "amplitude": amplitude(),
            "frequency": float(rng.uniform(0.4, 2.0)),
            "phase": float(rng.uniform(-math.pi, math.pi)),
            "offset": offset(),
        }
    if family == "exponential_rational":
        return {
            "exponential_amplitude": float(rng.uniform(0.2, 1.2)),
            "exponential_rate": float(rng.uniform(0.3, 1.4)),
            "rational_amplitude": float(rng.uniform(0.2, 1.2)),
            "rational_rate": _signed_rate(rng, 0.1, 0.3),
            "rational_center": center(),
            "offset": offset(),
        }
    if family == "exponential_logarithm":
        return {
            "exponential_amplitude": float(rng.uniform(0.2, 1.2)),
            "exponential_rate": float(rng.uniform(0.3, 1.4)),
            "log_amplitude": float(rng.uniform(0.2, 1.2)),
            "log_rate": _signed_rate(rng, 0.1, 0.3),
            "log_center": center(),
            "offset": offset(),
        }
    if family == "three_family_mixture":
        return {
            "exponential_amplitude": float(rng.uniform(0.2, 1.2)),
            "exponential_rate": float(rng.uniform(0.3, 1.4)),
            "rational_amplitude": float(rng.uniform(0.2, 1.2)),
            "rational_rate": _signed_rate(rng, 0.1, 0.3),
            "rational_center": center(),
            "log_amplitude": float(rng.uniform(0.2, 1.2)),
            "log_rate": _signed_rate(rng, 0.1, 0.3),
            "log_center": center(),
            "offset": offset(),
        }
    raise ValueError(f"Unsupported random family: {family}")


def build_dataset() -> list[FunctionSpec]:
    rng = np.random.default_rng(GENERATION_SEED)
    return [
        FunctionSpec(
            target_id=f"{family}_{index:02d}",
            family=family,
            parameters=_target_parameters(family, rng),
        )
        for family in FAMILY_LABELS
        for index in range(24)
    ]


def split_dataset(
    targets: list[FunctionSpec],
) -> dict[str, str]:
    rng = np.random.default_rng(SPLIT_SEED)
    split_by_id: dict[str, str] = {}
    for family in FAMILY_LABELS:
        family_targets = sorted(
            (target for target in targets if target.family == family),
            key=lambda target: target.target_id,
        )
        permutation = rng.permutation(len(family_targets))
        ordered = [family_targets[i] for i in permutation]
        for index, target in enumerate(ordered):
            if index < TRAIN_PER_CLASS:
                split = "train"
            elif index < TRAIN_PER_CLASS + VALIDATION_PER_CLASS:
                split = "validation"
            else:
                split = "test"
            split_by_id[target.target_id] = split
    return split_by_id


def transformed_jet(
    target: FunctionSpec,
    expansion_point: float = 0.0,
    output_scale: float = 1.0,
    input_scale: float = 1.0,
    output_offset: float = 0.0,
) -> np.ndarray:
    base = target.raw_derivatives(input_scale * expansion_point)
    orders = np.arange(N_DERIVATIVES, dtype=np.int64)
    with np.errstate(over="ignore", invalid="ignore"):
        result = output_scale * np.power(input_scale, orders) * base
    result[0] += output_offset
    return result


def _d4_fit(d3: DescriptorResult) -> tuple[DescriptorResult, dict[str, Any]]:
    metadata: dict[str, Any] = {
        "nfev": 0,
        "runtime_seconds": 0.0,
        "objective_rmse": None,
        "optimizer_status": d3.status,
    }
    if d3.values is None:
        return DescriptorResult(None, f"invalid_D3:{d3.status}"), metadata
    signal = np.asarray(d3.values, dtype=np.float64)
    if signal.shape != (SIGNATURE_COUNT,) or not np.isfinite(signal).all():
        return DescriptorResult(None, "invalid_signature_vector"), metadata
    if float(np.max(np.abs(signal))) <= SIGNATURE_SIGNAL_TOLERANCE:
        return DescriptorResult(None, "unidentifiable_signature_signal"), metadata

    orders = np.arange(SIGNATURE_COUNT, dtype=np.int64)
    observed = 1.0 + signal
    scale = float(np.sqrt(np.mean(np.square(signal))))

    def objective(parameters: np.ndarray) -> np.ndarray:
        predicted = evaluate_signature_family(orders, "mixed", parameters)
        return (predicted - observed) / scale

    started = time.perf_counter()
    outcome = _run_multistart(objective, "mixed", 3)
    metadata.update(
        {
            "nfev": outcome.nfev,
            "runtime_seconds": time.perf_counter() - started,
            "objective_rmse": outcome.objective_rmse,
            "optimizer_status": outcome.status,
            "converged": outcome.converged,
        }
    )
    if outcome.parameters is None or not np.isfinite(outcome.parameters).all():
        return DescriptorResult(None, outcome.status), metadata
    if not outcome.converged:
        return DescriptorResult(
            None, f"optimizer_not_converged:{outcome.status}"
        ), metadata

    atoms = outcome.parameters.reshape(3, 3)
    order = np.lexsort((atoms[:, 0], atoms[:, 2], atoms[:, 1]))
    canonical = atoms[order].reshape(-1).copy()
    return DescriptorResult(canonical, "ok"), metadata


def compute_descriptors(
    target: FunctionSpec,
    expansion_point: float = 0.0,
    output_scale: float = 1.0,
    input_scale: float = 1.0,
    output_offset: float = 0.0,
    noisy_derivatives: np.ndarray | None = None,
) -> tuple[dict[str, DescriptorResult], dict[str, Any]]:
    values = output_scale * target.evaluate(input_scale * VALUE_DESCRIPTOR_GRID)
    values = values + output_offset
    d0 = normalized_function_values(values)
    raw = (
        transformed_jet(
            target, expansion_point, output_scale, input_scale, output_offset
        )
        if noisy_derivatives is None
        else np.asarray(noisy_derivatives, dtype=np.float64)
    )
    derivatives = derivative_descriptors(raw)
    d4, d4_metadata = _d4_fit(derivatives["D3"])
    result = {"D0": d0, **derivatives, "D4": d4}
    return result, d4_metadata


def descriptor_rows(
    targets: list[FunctionSpec],
    split_by_id: dict[str, str],
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, DescriptorResult]],
    dict[str, dict[str, Any]],
]:
    rows = []
    feature_map = {}
    d4_map = {}
    for target in targets:
        if not np.isfinite(target.evaluate(EVALUATION_GRID)).all():
            raise ValueError(f"{target.target_id} is non-finite on evaluation interval")
        raw = target.raw_derivatives(0.0)
        if not np.isfinite(raw).all():
            raise ValueError(f"{target.target_id} has non-finite raw derivatives")
        descriptors, d4_metadata = compute_descriptors(target)
        feature_map[target.target_id] = descriptors
        d4_map[target.target_id] = d4_metadata
        for name in DESCRIPTOR_NAMES:
            item = descriptors[name]
            rows.append(
                {
                    "target_id": target.target_id,
                    "family": target.family,
                    "split": split_by_id[target.target_id],
                    "descriptor": name,
                    "valid": item.values is not None,
                    "status": item.status,
                    "feature_dimension": (
                        int(item.values.size) if item.values is not None else None
                    ),
                    "values_json": (
                        json.dumps(item.values.tolist(), allow_nan=False)
                        if item.values is not None
                        else None
                    ),
                    "parameters_json": json.dumps(
                        target.parameters, sort_keys=True, allow_nan=False
                    ),
                    "d4_nfev": d4_metadata["nfev"] if name == "D4" else None,
                    "d4_optimizer_status": (
                        d4_metadata["optimizer_status"] if name == "D4" else None
                    ),
                }
            )
    return rows, feature_map, d4_map


@dataclass(frozen=True)
class FeatureStandardizer:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.scale


def fit_standardizer(
    target_ids: list[str],
    feature_map: dict[str, dict[str, DescriptorResult]],
    descriptor: str,
) -> FeatureStandardizer | None:
    samples = [
        feature_map[target_id][descriptor].values
        for target_id in target_ids
        if feature_map[target_id][descriptor].values is not None
    ]
    if not samples:
        return None
    matrix = np.stack(samples)
    mean = np.mean(matrix, axis=0)
    scale = np.std(matrix, axis=0)
    scale[scale == 0.0] = 1.0
    return FeatureStandardizer(mean, scale)


def _family_map(targets: list[FunctionSpec]) -> dict[str, str]:
    return {target.target_id: target.family for target in targets}


def _classification(
    descriptor: str,
    evaluation_ids: list[str],
    target_families: dict[str, str],
    training_ids: list[str],
    feature_map: dict[str, dict[str, DescriptorResult]],
    standardizer: FeatureStandardizer | None,
    evaluation_split: str,
) -> dict[str, Any]:
    train_ids = [
        target_id
        for target_id in training_ids
        if feature_map[target_id][descriptor].values is not None
    ]
    if standardizer is None or not train_ids:
        train_vectors = np.empty((0, 0), dtype=np.float64)
    else:
        train_vectors = np.stack(
            [
                standardizer.transform(feature_map[target_id][descriptor].values)
                for target_id in train_ids
            ]
        )
    confusion = np.zeros((len(FAMILY_LABELS), len(FAMILY_LABELS) + 1), dtype=np.int64)
    valid_count = 0
    correct = 0
    predictions: dict[str, str] = {}
    for target_id in sorted(evaluation_ids):
        actual = target_families[target_id]
        item = feature_map[target_id][descriptor]
        if item.values is None or not train_ids:
            predicted = "INVALID"
        else:
            vector = standardizer.transform(item.values)
            distances = np.linalg.norm(train_vectors - vector[None, :], axis=1)
            nearest_index = int(np.argmin(distances))
            predicted = target_families[train_ids[nearest_index]]
            valid_count += 1
        predictions[target_id] = predicted
        actual_index = FAMILY_LABELS.index(actual)
        predicted_index = (
            FAMILY_LABELS.index(predicted)
            if predicted in FAMILY_LABELS
            else len(FAMILY_LABELS)
        )
        confusion[actual_index, predicted_index] += 1
        if predicted == actual:
            correct += 1

    recalls = []
    f1_scores = []
    for index in range(len(FAMILY_LABELS)):
        true_positive = int(confusion[index, index])
        false_positive = int(np.sum(confusion[:, index]) - true_positive)
        support = int(np.sum(confusion[index, :]))
        recall = true_positive / support if support else 0.0
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        recalls.append(recall)
        f1_scores.append(f1)

    total = len(evaluation_ids)
    return {
        "descriptor": descriptor,
        "split": evaluation_split,
        "sample_count": total,
        "valid_descriptor_count": valid_count,
        "valid_descriptor_fraction": valid_count / total if total else None,
        "invalid_descriptor_count": total - valid_count,
        "invalid_descriptor_fraction": (
            (total - valid_count) / total if total else None
        ),
        "accuracy": correct / total if total else None,
        "balanced_accuracy": float(np.mean(recalls)) if total else None,
        "macro_f1": float(np.mean(f1_scores)) if total else None,
        "class_labels": json.dumps([*FAMILY_LABELS, "INVALID"]),
        "confusion_matrix_json": json.dumps(confusion.tolist()),
        "predictions": predictions,
    }


def _silhouette_score(vectors: np.ndarray, labels: list[str]) -> float | None:
    if vectors.shape[0] < 2 or len(set(labels)) < 2:
        return None
    distances = np.linalg.norm(vectors[:, None, :] - vectors[None, :, :], axis=2)
    scores = []
    for index, label in enumerate(labels):
        same = np.asarray(
            [j for j, other in enumerate(labels) if other == label and j != index],
            dtype=np.int64,
        )
        if not same.size:
            continue
        own_distance = float(np.mean(distances[index, same]))
        other_means = [
            float(
                np.mean(
                    distances[
                        index,
                        [j for j, other in enumerate(labels) if other == candidate],
                    ]
                )
            )
            for candidate in set(labels)
            if candidate != label
        ]
        if not other_means:
            continue
        next_distance = min(other_means)
        denominator = max(own_distance, next_distance)
        scores.append(
            0.0 if denominator == 0.0 else (next_distance - own_distance) / denominator
        )
    return float(np.mean(scores)) if scores else None


def classification_and_distance_results(
    targets: list[FunctionSpec],
    split_by_id: dict[str, str],
    feature_map: dict[str, dict[str, DescriptorResult]],
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], dict[str, FeatureStandardizer | None]
]:
    target_families = _family_map(targets)
    split_ids = {
        name: sorted(
            target_id for target_id, split in split_by_id.items() if split == name
        )
        for name in ("train", "validation", "test")
    }
    classification_rows = []
    distance_rows = []
    standardizers: dict[str, FeatureStandardizer | None] = {}
    for descriptor in DESCRIPTOR_NAMES:
        standardizer = fit_standardizer(split_ids["train"], feature_map, descriptor)
        standardizers[descriptor] = standardizer
        for split in ("validation", "test"):
            result = _classification(
                descriptor,
                split_ids[split],
                target_families,
                split_ids["train"],
                feature_map,
                standardizer,
                split,
            )
            classification_rows.append(
                {key: value for key, value in result.items() if key != "predictions"}
            )

        valid_test_ids = [
            target_id
            for target_id in split_ids["test"]
            if feature_map[target_id][descriptor].values is not None
            and standardizer is not None
        ]
        vectors = (
            np.stack(
                [
                    standardizer.transform(feature_map[target_id][descriptor].values)
                    for target_id in valid_test_ids
                ]
            )
            if valid_test_ids
            else np.empty((0, 0), dtype=np.float64)
        )
        labels = [target_families[target_id] for target_id in valid_test_ids]
        intra = []
        inter = []
        for i in range(len(valid_test_ids)):
            for j in range(i + 1, len(valid_test_ids)):
                distance = float(np.linalg.norm(vectors[i] - vectors[j]))
                if labels[i] == labels[j]:
                    intra.append(distance)
                else:
                    inter.append(distance)
        distance_rows.append(
            {
                "descriptor": descriptor,
                "test_valid_count": len(valid_test_ids),
                "test_count": len(split_ids["test"]),
                "test_coverage": (
                    len(valid_test_ids) / len(split_ids["test"])
                    if split_ids["test"]
                    else None
                ),
                "intra_pair_count": len(intra),
                "inter_pair_count": len(inter),
                "intra_distance_mean": float(np.mean(intra)) if intra else None,
                "intra_distance_median": float(np.median(intra)) if intra else None,
                "inter_distance_mean": float(np.mean(inter)) if inter else None,
                "inter_distance_median": float(np.median(inter)) if inter else None,
                "test_silhouette": _silhouette_score(vectors, labels),
                "intra_distances_json": json.dumps(intra),
                "inter_distances_json": json.dumps(inter),
            }
        )
    return classification_rows, distance_rows, standardizers


@dataclass(frozen=True)
class DictionaryAtom:
    atom_id: str
    family: str
    parameters: tuple[float, ...]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.family == "constant":
            result = np.ones_like(x)
        elif self.family == "exponential":
            (rate,) = self.parameters
            result = np.exp(rate * x)
        elif self.family == "rational":
            (rate,) = self.parameters
            result = 1.0 / (1.0 - rate * x)
        elif self.family == "power":
            rate, exponent = self.parameters
            result = np.power(1.0 + rate * x, exponent)
        elif self.family == "logarithm":
            (rate,) = self.parameters
            result = np.log(1.0 + rate * x)
        elif self.family in ("sine", "cosine"):
            (frequency,) = self.parameters
            wave = np.sin if self.family == "sine" else np.cos
            result = wave(frequency * x)
        else:
            raise ValueError(f"Unknown dictionary atom family: {self.family}")
        return np.asarray(result, dtype=np.float64)


def build_dictionary() -> list[DictionaryAtom]:
    atoms = [DictionaryAtom("constant", "constant", ())]
    atoms.extend(
        DictionaryAtom(f"exp_{rate:+.2f}", "exponential", (rate,))
        for rate in (-1.0, -0.5, 0.5, 1.0)
    )
    atoms.extend(
        DictionaryAtom(f"rational_{rate:+.2f}", "rational", (rate,))
        for rate in (-0.35, -0.2, 0.2, 0.35)
    )
    atoms.extend(
        DictionaryAtom(
            f"power_{rate:+.2f}_{exponent:.1f}",
            "power",
            (rate, exponent),
        )
        for rate in (-0.3, 0.3)
        for exponent in (0.6, 1.5)
    )
    atoms.extend(
        DictionaryAtom(f"log_{rate:+.2f}", "logarithm", (rate,)) for rate in (-0.3, 0.3)
    )
    atoms.extend(
        DictionaryAtom(f"{family}_{frequency:.1f}", family, (frequency,))
        for frequency in (0.8, 1.6)
        for family in ("sine", "cosine")
    )
    return atoms


def dictionary_matrix(atoms: list[DictionaryAtom], x: np.ndarray) -> np.ndarray:
    values = np.column_stack([atom.evaluate(x) for atom in atoms])
    return np.asarray(values, dtype=np.float64)


def selected_dictionary_matrix(
    atoms: list[DictionaryAtom], indices: np.ndarray, x: np.ndarray
) -> np.ndarray:
    values = np.column_stack([atoms[int(index)].evaluate(x) for index in indices])
    return np.asarray(values, dtype=np.float64)


def build_positive_controls() -> list[FunctionSpec]:
    return [
        FunctionSpec(
            "positive_control_exponential",
            "single_exponential",
            {"amplitude": 1.0, "rate": 0.5},
        ),
        FunctionSpec(
            "positive_control_rational",
            "rational",
            {"amplitude": 1.0, "rate": 0.2, "center": 0.0, "offset": 0.0},
        ),
        FunctionSpec(
            "positive_control_power",
            "fractional_power",
            {
                "amplitude": 1.0,
                "rate": 0.3,
                "center": 0.0,
                "exponent": 0.6,
                "offset": 0.0,
            },
        ),
        FunctionSpec(
            "positive_control_logarithm",
            "shifted_logarithm",
            {"amplitude": 1.0, "rate": -0.3, "center": 0.0, "offset": 0.0},
        ),
        FunctionSpec(
            "positive_control_sine",
            "sine",
            {
                "amplitude": 1.0,
                "frequency": 0.8,
                "phase": 0.0,
                "offset": 0.0,
            },
        ),
    ]


def _relative_function_error(
    prediction: np.ndarray, reference: np.ndarray
) -> tuple[float | None, str]:
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if not np.isfinite(prediction).all() or not np.isfinite(reference).all():
        return None, "nonfinite_function_values"
    norm = float(np.linalg.norm(reference))
    if norm <= TRANSFER_RATIO_TOLERANCE:
        return None, "near_zero_reference_norm"
    return float(np.linalg.norm(prediction - reference) / norm), "ok"


def select_independent_bases(
    targets: list[FunctionSpec],
    atoms: list[DictionaryAtom],
) -> tuple[dict[str, dict[int, dict[str, Any]]], list[dict[str, Any]]]:
    calibration_dictionary = dictionary_matrix(atoms, CALIBRATION_GRID)
    evaluation_dictionary = dictionary_matrix(atoms, EVALUATION_GRID)
    basis_map: dict[str, dict[int, dict[str, Any]]] = {}
    rows = []
    for target in targets:
        target_calibration = target.evaluate(CALIBRATION_GRID)
        target_evaluation = target.evaluate(EVALUATION_GRID)
        fits = greedy_sparse_bases(
            calibration_dictionary, target_calibration, max_atoms=3
        )
        basis_map[target.target_id] = {}
        for budget, fit in enumerate(fits, start=1):
            indices = np.asarray(fit.atom_indices, dtype=np.int64)
            prediction = evaluation_dictionary[:, indices] @ fit.coefficients
            eval_error, eval_status = _relative_function_error(
                prediction, target_evaluation
            )
            result = {
                "fit": fit,
                "atom_indices": fit.atom_indices,
                "atom_ids": tuple(atoms[index].atom_id for index in fit.atom_indices),
                "evaluation_relative_error": eval_error,
                "evaluation_status": eval_status,
                "validity_status": (
                    "nonfinite_evaluation_error"
                    if eval_error is None
                    else fit.status
                    if fit.status != "ok"
                    else "ill_conditioned_design_matrix"
                    if fit.condition_number > DICTIONARY_CONDITION_LIMIT
                    else "ok"
                ),
                "valid": (
                    fit.status == "ok"
                    and fit.rank == budget
                    and fit.condition_number <= DICTIONARY_CONDITION_LIMIT
                    and eval_error is not None
                ),
                "functionally_accurate": (
                    eval_error is not None
                    and eval_error <= FUNCTIONAL_ACCURACY_THRESHOLD
                ),
            }
            basis_map[target.target_id][budget] = result
            rows.append(
                {
                    "target_id": target.target_id,
                    "family": target.family,
                    "atom_budget": budget,
                    "atom_indices_json": json.dumps(list(fit.atom_indices)),
                    "atom_ids_json": json.dumps(result["atom_ids"]),
                    "linear_coefficients_json": json.dumps(
                        fit.coefficients.tolist(), allow_nan=False
                    ),
                    "calibration_relative_error": fit.calibration_relative_error,
                    "evaluation_relative_error": eval_error,
                    "evaluation_status": eval_status,
                    "rank": fit.rank,
                    "condition_number": fit.condition_number,
                    "fit_status": fit.status,
                    "validity_status": result["validity_status"],
                    "valid": result["valid"],
                    "functionally_accurate": result["functionally_accurate"],
                    "basis_parameter_count": budget,
                }
            )
    return basis_map, rows


def _anchor_alignment(
    source: FunctionSpec, target: FunctionSpec
) -> tuple[float | None, float | None, str]:
    source_jet = source.raw_derivatives(0.0)
    target_jet = target.raw_derivatives(0.0)

    def ratio0(jet: np.ndarray) -> tuple[float | None, str]:
        scale = max(abs(float(jet[0])), abs(float(jet[1])))
        if jet[0] == 0.0:
            return None, "exact_zero_s0"
        if scale > 0.0 and abs(jet[0]) <= DESCRIPTOR_RELATIVE_TOLERANCE * scale:
            return None, "near_zero_s0"
        if jet[1] == 0.0:
            return None, "exact_zero_s1"
        if scale > 0.0 and abs(jet[1]) <= DESCRIPTOR_RELATIVE_TOLERANCE * scale:
            return None, "near_zero_s1"
        value = float(jet[1] / jet[0])
        return (value, "ok") if math.isfinite(value) else (None, "nonfinite_R0")

    source_r0, source_status = ratio0(source_jet)
    target_r0, target_status = ratio0(target_jet)
    if source_status != "ok":
        return None, None, f"source_{source_status}"
    if target_status != "ok":
        return None, None, f"target_{target_status}"
    amplitude = float(target_jet[0] / source_jet[0])
    input_scale = float(target_r0 / source_r0)
    if not math.isfinite(amplitude) or not math.isfinite(input_scale):
        return None, None, "nonfinite_alignment_scale"
    return amplitude, input_scale, "ok"


def _transfer_for_pair(
    source: FunctionSpec,
    target: FunctionSpec,
    source_basis: dict[str, Any],
    atoms: list[DictionaryAtom],
    scenario: str,
) -> dict[str, Any]:
    indices = np.asarray(source_basis["atom_indices"], dtype=np.int64)
    amplitude_scale = 1.0
    input_scale = 1.0
    if scenario == "anchor_aligned":
        amplitude_scale, input_scale, alignment_status = _anchor_alignment(
            source, target
        )
        if alignment_status != "ok":
            return {
                "error": None,
                "status": alignment_status,
                "valid": False,
                "rank": 0,
                "condition_number": math.inf,
                "amplitude_alignment": amplitude_scale,
                "input_alignment": input_scale,
            }
    elif scenario != "original_coordinates":
        raise ValueError(f"Unknown transfer scenario: {scenario}")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        calibration_matrix = amplitude_scale * selected_dictionary_matrix(
            atoms, indices, input_scale * CALIBRATION_GRID
        )
        evaluation_matrix = amplitude_scale * selected_dictionary_matrix(
            atoms, indices, input_scale * EVALUATION_GRID
        )
    if (
        not np.isfinite(calibration_matrix).all()
        or not np.isfinite(evaluation_matrix).all()
    ):
        return {
            "error": None,
            "status": "alignment_domain_failure",
            "valid": False,
            "rank": 0,
            "condition_number": math.inf,
            "amplitude_alignment": amplitude_scale,
            "input_alignment": input_scale,
        }

    target_calibration = target.evaluate(CALIBRATION_GRID)
    target_evaluation = target.evaluate(EVALUATION_GRID)
    fit = fit_linear_coefficients(calibration_matrix, target_calibration)
    if fit.coefficients.size != indices.size or not np.isfinite(fit.coefficients).all():
        return {
            "error": None,
            "status": fit.status,
            "valid": False,
            "rank": fit.rank,
            "condition_number": fit.condition_number,
            "amplitude_alignment": amplitude_scale,
            "input_alignment": input_scale,
        }
    prediction = evaluation_matrix @ fit.coefficients
    error, error_status = _relative_function_error(prediction, target_evaluation)
    status = (
        error_status
        if error_status != "ok"
        else fit.status
        if fit.status != "ok"
        else "ill_conditioned_design_matrix"
        if fit.condition_number > DICTIONARY_CONDITION_LIMIT
        else "ok"
    )
    valid = status == "ok"
    return {
        "error": error,
        "status": status,
        "valid": valid,
        "rank": fit.rank,
        "condition_number": fit.condition_number,
        "amplitude_alignment": amplitude_scale,
        "input_alignment": input_scale,
    }


def _spearman_correlation(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(x) != len(y):
        return None
    from scipy.stats import rankdata

    rank_x = rankdata(np.asarray(x, dtype=np.float64), method="average")
    rank_y = rankdata(np.asarray(y, dtype=np.float64), method="average")
    if np.std(rank_x) == 0.0 or np.std(rank_y) == 0.0:
        return None
    return float(np.corrcoef(rank_x, rank_y)[0, 1])


def compute_transfer_pairs(
    train_targets: list[FunctionSpec],
    test_targets: list[FunctionSpec],
    basis_map: dict[str, dict[int, dict[str, Any]]],
    atoms: list[DictionaryAtom],
    feature_map: dict[str, dict[str, DescriptorResult]],
    standardizers: dict[str, FeatureStandardizer | None],
) -> list[dict[str, Any]]:
    rows = []
    for scenario in ("original_coordinates", "anchor_aligned"):
        for budget in (1, 2, 3):
            for target in test_targets:
                independent = basis_map[target.target_id][budget][
                    "evaluation_relative_error"
                ]
                for source in train_targets:
                    transfer = _transfer_for_pair(
                        source,
                        target,
                        basis_map[source.target_id][budget],
                        atoms,
                        scenario,
                    )
                    error = transfer["error"]
                    penalty = (
                        float(error - independent)
                        if error is not None and independent is not None
                        else None
                    )
                    if not transfer["valid"]:
                        relative_ratio_status = "invalid_transfer"
                    elif not basis_map[target.target_id][budget]["valid"]:
                        relative_ratio_status = "invalid_independent_basis"
                    elif independent is None:
                        relative_ratio_status = "invalid_independent_error"
                    elif abs(independent) <= TRANSFER_RATIO_TOLERANCE:
                        relative_ratio_status = "near_zero_independent_error"
                    else:
                        relative_ratio_status = "ok"
                    relative_ratio = (
                        float(error / independent)
                        if relative_ratio_status == "ok"
                        else None
                    )
                    row: dict[str, Any] = {
                        "scenario": scenario,
                        "atom_budget": budget,
                        "source_id": source.target_id,
                        "source_family": source.family,
                        "target_id": target.target_id,
                        "target_family": target.family,
                        "transfer_relative_error": error,
                        "independent_relative_error": independent,
                        "transfer_penalty": penalty,
                        "transfer_error_ratio": relative_ratio,
                        "transfer_error_ratio_status": relative_ratio_status,
                        "transfer_status": transfer["status"],
                        "transfer_valid": transfer["valid"],
                        "transfer_functionally_accurate": (
                            error is not None and error <= FUNCTIONAL_ACCURACY_THRESHOLD
                        ),
                        "independent_valid": basis_map[target.target_id][budget][
                            "valid"
                        ],
                        "independent_functionally_accurate": (
                            independent is not None
                            and independent <= FUNCTIONAL_ACCURACY_THRESHOLD
                        ),
                        "rank": transfer["rank"],
                        "condition_number": transfer["condition_number"],
                        "amplitude_alignment": transfer["amplitude_alignment"],
                        "input_alignment": transfer["input_alignment"],
                        "linear_parameter_count": budget,
                        "alignment_parameter_count": (
                            2 if scenario == "anchor_aligned" else 0
                        ),
                        "total_continuous_parameter_count": (
                            budget + (2 if scenario == "anchor_aligned" else 0)
                        ),
                    }
                    for descriptor in DESCRIPTOR_NAMES:
                        source_result = feature_map[source.target_id][descriptor]
                        target_result = feature_map[target.target_id][descriptor]
                        standardizer = standardizers[descriptor]
                        distance = None
                        if (
                            source_result.values is not None
                            and target_result.values is not None
                            and standardizer is not None
                        ):
                            source_vector = standardizer.transform(source_result.values)
                            target_vector = standardizer.transform(target_result.values)
                            distance = float(
                                np.linalg.norm(source_vector - target_vector)
                            )
                        row[f"distance_{descriptor}"] = distance
                    rows.append(row)
    return rows


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p90": None,
            "p99": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.9)),
        "p99": float(np.quantile(array, 0.99)),
    }


def summarize_transfer(
    transfer_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pair_correlations = []
    selection_rows = []
    for scenario in ("original_coordinates", "anchor_aligned"):
        for budget in (1, 2, 3):
            subset = [
                row
                for row in transfer_rows
                if row["scenario"] == scenario and row["atom_budget"] == budget
            ]
            for descriptor in DESCRIPTOR_NAMES:
                paired = [
                    row
                    for row in subset
                    if row[f"distance_{descriptor}"] is not None
                    and row["transfer_penalty"] is not None
                    and row["transfer_valid"]
                ]
                correlation = _spearman_correlation(
                    [float(row[f"distance_{descriptor}"]) for row in paired],
                    [float(row["transfer_penalty"]) for row in paired],
                )
                pair_correlations.append(
                    {
                        "scenario": scenario,
                        "atom_budget": budget,
                        "descriptor": descriptor,
                        "pair_count": len(paired),
                        "spearman_distance_penalty": correlation,
                    }
                )

            target_ids = sorted({row["target_id"] for row in subset})
            independent_by_target = {
                row["target_id"]: row["independent_relative_error"] for row in subset
            }
            oracle_errors = []
            oracle_accuracies = []
            independent_errors = []
            independent_accuracies = []
            for target_id in target_ids:
                edges = [
                    row
                    for row in subset
                    if row["target_id"] == target_id
                    and row["transfer_relative_error"] is not None
                    and row["transfer_valid"]
                ]
                if edges:
                    best = min(
                        edges, key=lambda row: float(row["transfer_relative_error"])
                    )
                    oracle_errors.append(float(best["transfer_relative_error"]))
                    oracle_accuracies.append(
                        bool(best["transfer_functionally_accurate"])
                    )
                independent = independent_by_target[target_id]
                target_basis = next(
                    (
                        row
                        for row in subset
                        if row["target_id"] == target_id
                        and row["independent_relative_error"] is not None
                    ),
                    None,
                )
                if (
                    independent is not None
                    and target_basis is not None
                    and target_basis["independent_valid"]
                ):
                    independent_errors.append(float(independent))
                    independent_accuracies.append(
                        bool(target_basis["independent_functionally_accurate"])
                    )

            for method in ("D0", "D1", "D2", "D3", "D4", "D5"):
                for neighbor_count in (1, 3, 5):
                    target_means = []
                    target_penalties = []
                    target_ratios = []
                    selected_pair_accuracies = []
                    for target_id in target_ids:
                        candidates = [
                            row
                            for row in subset
                            if row["target_id"] == target_id
                            and row[f"distance_{method}"] is not None
                            and row["transfer_relative_error"] is not None
                            and row["transfer_valid"]
                        ]
                        candidates.sort(
                            key=lambda row: (
                                float(row[f"distance_{method}"]),
                                row["source_id"],
                            )
                        )
                        selected = candidates[:neighbor_count]
                        if not selected:
                            continue
                        selected_pair_accuracies.extend(
                            bool(row["transfer_functionally_accurate"])
                            for row in selected
                        )
                        mean_error = float(
                            np.mean(
                                [row["transfer_relative_error"] for row in selected]
                            )
                        )
                        target_means.append(mean_error)
                        independent = independent_by_target[target_id]
                        if independent is not None:
                            target_penalties.append(mean_error - float(independent))
                            if abs(float(independent)) > TRANSFER_RATIO_TOLERANCE:
                                target_ratios.append(mean_error / float(independent))
                    error_summary = _distribution(target_means)
                    penalty_summary = _distribution(target_penalties)
                    ratio_summary = _distribution(target_ratios)
                    selection_rows.append(
                        {
                            "scenario": scenario,
                            "atom_budget": budget,
                            "method": method,
                            "neighbor_count": neighbor_count,
                            "target_count": len(target_means),
                            "mean_transfer_error": error_summary["mean"],
                            "median_transfer_error": error_summary["median"],
                            "p90_transfer_error": error_summary["p90"],
                            "p99_transfer_error": error_summary["p99"],
                            "mean_transfer_penalty": penalty_summary["mean"],
                            "median_transfer_penalty": penalty_summary["median"],
                            "mean_transfer_error_ratio": ratio_summary["mean"],
                            "median_transfer_error_ratio": ratio_summary["median"],
                            "p90_transfer_error_ratio": ratio_summary["p90"],
                            "valid_transfer_pair_count": sum(
                                row["transfer_valid"] for row in subset
                            ),
                            "invalid_transfer_pair_count": sum(
                                not row["transfer_valid"] for row in subset
                            ),
                            "selection_parameter_count": (
                                budget + (2 if scenario == "anchor_aligned" else 0)
                            ),
                            "valid_target_fraction": (
                                len(target_means) / len(target_ids)
                                if target_ids
                                else None
                            ),
                            "selected_pair_count": len(selected_pair_accuracies),
                            "functionally_accurate_pair_count": sum(
                                selected_pair_accuracies
                            ),
                            "functionally_accurate_pair_fraction": (
                                float(np.mean(selected_pair_accuracies))
                                if selected_pair_accuracies
                                else None
                            ),
                            "functionally_accurate_target_count": sum(
                                value <= FUNCTIONAL_ACCURACY_THRESHOLD
                                for value in target_means
                            ),
                            "functionally_accurate_target_fraction": (
                                sum(
                                    value <= FUNCTIONAL_ACCURACY_THRESHOLD
                                    for value in target_means
                                )
                                / len(target_means)
                                if target_means
                                else None
                            ),
                        }
                    )

            for neighbor_count in (1, 3, 5):
                samples = []
                random_accuracies = []
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [RANDOM_NEIGHBOR_SEED, budget, neighbor_count]
                    )
                )
                for _ in range(RANDOM_NEIGHBOR_DRAWS):
                    for target_id in target_ids:
                        candidates = [
                            row
                            for row in subset
                            if row["target_id"] == target_id
                            and row["transfer_relative_error"] is not None
                            and row["transfer_valid"]
                        ]
                        if not candidates:
                            continue
                        choice_count = min(neighbor_count, len(candidates))
                        selected_indices = rng.choice(
                            len(candidates), size=choice_count, replace=False
                        )
                        chosen_rows = [
                            candidates[int(index)] for index in selected_indices
                        ]
                        samples.append(
                            float(
                                np.mean(
                                    [
                                        row["transfer_relative_error"]
                                        for row in chosen_rows
                                    ]
                                )
                            )
                        )
                        random_accuracies.extend(
                            bool(row["transfer_functionally_accurate"])
                            for row in chosen_rows
                        )
                random_summary = _distribution(samples)
                selection_rows.append(
                    {
                        "scenario": scenario,
                        "atom_budget": budget,
                        "method": "RANDOM",
                        "neighbor_count": neighbor_count,
                        "target_count": len(target_ids),
                        "mean_transfer_error": random_summary["mean"],
                        "median_transfer_error": random_summary["median"],
                        "p90_transfer_error": random_summary["p90"],
                        "p99_transfer_error": random_summary["p99"],
                        "mean_transfer_penalty": None,
                        "median_transfer_penalty": None,
                        "mean_transfer_error_ratio": None,
                        "median_transfer_error_ratio": None,
                        "p90_transfer_error_ratio": None,
                        "valid_transfer_pair_count": sum(
                            row["transfer_valid"] for row in subset
                        ),
                        "invalid_transfer_pair_count": sum(
                            not row["transfer_valid"] for row in subset
                        ),
                        "selection_parameter_count": (
                            budget + (2 if scenario == "anchor_aligned" else 0)
                        ),
                        "valid_target_fraction": (
                            len(oracle_errors) / len(target_ids) if target_ids else None
                        ),
                        "selected_pair_count": len(random_accuracies),
                        "functionally_accurate_pair_count": sum(random_accuracies),
                        "functionally_accurate_pair_fraction": (
                            float(np.mean(random_accuracies))
                            if random_accuracies
                            else None
                        ),
                        "functionally_accurate_target_count": None,
                        "functionally_accurate_target_fraction": None,
                    }
                )
            for method, values, accuracies in (
                ("INDEPENDENT", independent_errors, independent_accuracies),
                ("ORACLE", oracle_errors, oracle_accuracies),
            ):
                summary = _distribution(values)
                selection_rows.append(
                    {
                        "scenario": scenario,
                        "atom_budget": budget,
                        "method": method,
                        "neighbor_count": 0,
                        "target_count": len(values),
                        "mean_transfer_error": summary["mean"],
                        "median_transfer_error": summary["median"],
                        "p90_transfer_error": summary["p90"],
                        "p99_transfer_error": summary["p99"],
                        "mean_transfer_penalty": None,
                        "median_transfer_penalty": None,
                        "mean_transfer_error_ratio": None,
                        "median_transfer_error_ratio": None,
                        "p90_transfer_error_ratio": None,
                        "valid_transfer_pair_count": sum(
                            row["transfer_valid"] for row in subset
                        ),
                        "invalid_transfer_pair_count": sum(
                            not row["transfer_valid"] for row in subset
                        ),
                        "selection_parameter_count": (
                            budget + (2 if scenario == "anchor_aligned" else 0)
                        ),
                        "valid_target_fraction": (
                            len(values) / len(target_ids) if target_ids else None
                        ),
                        "selected_pair_count": len(values),
                        "functionally_accurate_pair_count": sum(accuracies),
                        "functionally_accurate_pair_fraction": (
                            float(np.mean(accuracies)) if accuracies else None
                        ),
                        "functionally_accurate_target_count": sum(accuracies),
                        "functionally_accurate_target_fraction": (
                            float(np.mean(accuracies)) if accuracies else None
                        ),
                    }
                )
    return pair_correlations, selection_rows


def _paired_descriptor_distances(
    base: dict[str, DescriptorResult],
    changed: dict[str, DescriptorResult],
    standardizers: dict[str, FeatureStandardizer | None],
) -> dict[str, float | None]:
    distances = {}
    for descriptor in DESCRIPTOR_NAMES:
        base_result = base[descriptor]
        changed_result = changed[descriptor]
        standardizer = standardizers[descriptor]
        if (
            base_result.values is None
            or changed_result.values is None
            or standardizer is None
        ):
            distances[descriptor] = None
        else:
            distances[descriptor] = float(
                np.linalg.norm(
                    standardizer.transform(base_result.values)
                    - standardizer.transform(changed_result.values)
                )
            )
    return distances


def evaluate_transforms_and_noise(
    targets: list[FunctionSpec],
    split_by_id: dict[str, str],
    feature_map: dict[str, dict[str, DescriptorResult]],
    standardizers: dict[str, FeatureStandardizer | None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    test_targets = [
        target for target in targets if split_by_id[target.target_id] == "test"
    ]
    train_ids = sorted(
        target_id for target_id, split in split_by_id.items() if split == "train"
    )
    target_families = _family_map(targets)
    transform_rows = []
    noise_rows = []
    transform_rng = np.random.default_rng(TRANSFORM_SEED)

    target_ids = sorted(target.target_id for target in test_targets)
    transformation_parameters = {
        "output_amplitude": {
            target_id: {
                "output_scale": float(transform_rng.uniform(0.5, 2.0)),
                "input_scale": 1.0,
                "expansion_point": 0.0,
                "output_offset": 0.0,
            }
            for target_id in target_ids
        },
        "input_rescaling": {
            target_id: {
                "output_scale": 1.0,
                "input_scale": float(transform_rng.uniform(0.75, 1.25)),
                "expansion_point": 0.0,
                "output_offset": 0.0,
            }
            for target_id in target_ids
        },
        "expansion_point": {
            target_id: {
                "output_scale": 1.0,
                "input_scale": 1.0,
                "expansion_point": float(transform_rng.uniform(-0.2, 0.2)),
                "output_offset": 0.0,
            }
            for target_id in target_ids
        },
        "additive_offset": {
            target_id: {
                "output_scale": 1.0,
                "input_scale": 1.0,
                "expansion_point": 0.0,
                "output_offset": float(transform_rng.uniform(-0.5, 0.5)),
            }
            for target_id in target_ids
        },
    }
    targets_by_id = {target.target_id: target for target in targets}
    for transformation, parameters_by_id in transformation_parameters.items():
        modified = {key: value.copy() for key, value in feature_map.items()}
        for transformed_id, values in parameters_by_id.items():
            target = targets_by_id[transformed_id]
            descriptors, metadata = compute_descriptors(
                target,
                expansion_point=values["expansion_point"],
                output_scale=values["output_scale"],
                input_scale=values["input_scale"],
                output_offset=values["output_offset"],
            )
            modified[transformed_id] = descriptors
            distances = _paired_descriptor_distances(
                feature_map[transformed_id], descriptors, standardizers
            )
            transform_rows.append(
                {
                    "transformation": transformation,
                    "target_id": transformed_id,
                    "parameters_json": json.dumps(values, allow_nan=False),
                    "d4_nfev": metadata["nfev"],
                    **{
                        f"valid_{name}": descriptors[name].values is not None
                        for name in DESCRIPTOR_NAMES
                    },
                    **{
                        f"distance_{name}": distance
                        for name, distance in distances.items()
                    },
                }
            )
        classification_by_name = {}
        for descriptor in DESCRIPTOR_NAMES:
            classification_by_name[descriptor] = _classification(
                descriptor,
                target_ids,
                target_families,
                train_ids,
                modified,
                standardizers[descriptor],
                transformation,
            )
        for descriptor, classification in classification_by_name.items():
            transform_rows.append(
                {
                    "transformation": transformation,
                    "target_id": "__classification_summary__",
                    "descriptor": descriptor,
                    "accuracy": classification["accuracy"],
                    "balanced_accuracy": classification["balanced_accuracy"],
                    "macro_f1": classification["macro_f1"],
                    "valid_descriptor_fraction": classification[
                        "valid_descriptor_fraction"
                    ],
                    "invalid_descriptor_count": classification[
                        "invalid_descriptor_count"
                    ],
                    "invalid_descriptor_fraction": classification[
                        "invalid_descriptor_fraction"
                    ],
                    "confusion_matrix_json": classification["confusion_matrix_json"],
                }
            )

    for seed in NOISE_SEEDS:
        for sigma in NOISE_SIGMAS:
            for noise_model in NOISE_MODELS:
                modified = {key: value.copy() for key, value in feature_map.items()}
                for target in test_targets:
                    if sigma == 0.0:
                        descriptors = feature_map[target.target_id]
                    else:
                        clean_jet = target.raw_derivatives(0.0)
                        jet_scale = float(np.max(np.abs(clean_jet)))
                        target_seed = int(
                            hashlib.sha256(target.target_id.encode()).hexdigest()[:8],
                            16,
                        )
                        perturbation = np.random.default_rng(
                            np.random.SeedSequence([seed, target_seed])
                        ).standard_normal(N_DERIVATIVES)
                        if noise_model == "relative_derivative":
                            noisy_jet = clean_jet * (1.0 + sigma * perturbation)
                        else:
                            noisy_jet = clean_jet + sigma * jet_scale * perturbation
                        descriptors, metadata = compute_descriptors(
                            target, noisy_derivatives=noisy_jet
                        )
                        modified[target.target_id] = descriptors
                    distances = _paired_descriptor_distances(
                        feature_map[target.target_id],
                        descriptors,
                        standardizers,
                    )
                    noise_rows.append(
                        {
                            "target_id": target.target_id,
                            "family": target.family,
                            "seed": seed,
                            "sigma": sigma,
                            "noise_model": noise_model,
                            "d4_nfev": (metadata["nfev"] if sigma > 0.0 else 0),
                            **{
                                f"valid_{name}": descriptors[name].values is not None
                                for name in DESCRIPTOR_NAMES
                            },
                            **{
                                f"distance_{name}": distance
                                for name, distance in distances.items()
                            },
                        }
                    )
                for descriptor in DESCRIPTOR_NAMES:
                    classification = _classification(
                        descriptor,
                        sorted(
                            target_id
                            for target_id, split in split_by_id.items()
                            if split == "test"
                        ),
                        target_families,
                        train_ids,
                        modified,
                        standardizers[descriptor],
                        "test",
                    )
                    noise_rows.append(
                        {
                            "target_id": "__classification_summary__",
                            "descriptor": descriptor,
                            "seed": seed,
                            "sigma": sigma,
                            "noise_model": noise_model,
                            "accuracy": classification["accuracy"],
                            "balanced_accuracy": classification["balanced_accuracy"],
                            "macro_f1": classification["macro_f1"],
                            "valid_descriptor_fraction": classification[
                                "valid_descriptor_fraction"
                            ],
                            "invalid_descriptor_count": classification[
                                "invalid_descriptor_count"
                            ],
                            "invalid_descriptor_fraction": classification[
                                "invalid_descriptor_fraction"
                            ],
                            "confusion_matrix_json": classification[
                                "confusion_matrix_json"
                            ],
                        }
                    )
    return transform_rows, noise_rows


def build_stress_targets() -> list[FunctionSpec]:
    cases = []
    for offset in (0.0, 1e-14, 1e-8, 1e-4):
        cases.append(
            FunctionSpec(
                f"stress_exponential_cancellation_{offset:.0e}",
                "exponential_cancellation",
                {
                    "amplitude_1": 1.0,
                    "rate_1": 0.8,
                    "amplitude_2": 1.0 - offset,
                    "rate_2": 0.3,
                    "offset": 0.0,
                },
            )
        )
    for name, family, phase in (
        ("sine_exact_s0", "sine", 0.0),
        ("sine_near_s0", "sine", 1e-14),
        ("sine_near_s1", "sine", math.pi / 2.0),
        ("cosine_exact_s1", "cosine", 0.0),
        ("cosine_near_s0", "cosine", math.pi / 2.0),
        ("cosine_near_s1", "cosine", math.pi / 2.0 - 1e-14),
    ):
        cases.append(
            FunctionSpec(
                f"stress_{name}",
                family,
                {
                    "amplitude": 1.0,
                    "frequency": 1.0,
                    "phase": phase,
                    "offset": 0.0,
                },
            )
        )
    return cases


def stress_test_rows() -> list[dict[str, Any]]:
    rows = []
    for target in build_stress_targets():
        descriptors, d4_metadata = compute_descriptors(target)
        raw = target.raw_derivatives(0.0)
        for descriptor in DESCRIPTOR_NAMES:
            result = descriptors[descriptor]
            rows.append(
                {
                    "target_id": target.target_id,
                    "family": target.family,
                    "parameters_json": json.dumps(
                        target.parameters, sort_keys=True, allow_nan=False
                    ),
                    "raw_derivatives_json": json.dumps(raw.tolist(), allow_nan=False),
                    "descriptor": descriptor,
                    "valid": result.values is not None,
                    "status": result.status,
                    "values_json": (
                        json.dumps(result.values.tolist(), allow_nan=False)
                        if result.values is not None
                        else None
                    ),
                    "d4_nfev": d4_metadata["nfev"] if descriptor == "D4" else None,
                }
            )
    return rows


def identical_signature_demo() -> dict[str, Any]:
    first = FunctionSpec(
        "exponential_rate_0_4",
        "single_exponential",
        {"amplitude": 1.0, "rate": 0.4},
    )
    second = FunctionSpec(
        "exponential_rate_1_3",
        "single_exponential",
        {"amplitude": 1.0, "rate": 1.3},
    )
    first_descriptors, _ = compute_descriptors(first)
    second_descriptors, _ = compute_descriptors(second)
    first_values = normalized_function_values(first.evaluate(VALUE_DESCRIPTOR_GRID))
    second_values = normalized_function_values(second.evaluate(VALUE_DESCRIPTOR_GRID))
    if first_values.values is None or second_values.values is None:
        functional_distance = None
    else:
        functional_distance = float(
            np.linalg.norm(first_values.values - second_values.values)
        )
    if (
        first_descriptors["D3"].values is None
        or second_descriptors["D3"].values is None
    ):
        signature_distance = None
    else:
        signature_distance = float(
            np.linalg.norm(
                first_descriptors["D3"].values - second_descriptors["D3"].values
            )
        )
    return {
        "first_rate": 0.4,
        "second_rate": 1.3,
        "signature_first_status": first_descriptors["D3"].status,
        "signature_second_status": second_descriptors["D3"].status,
        "signature_distance": signature_distance,
        "normalized_function_value_distance": functional_distance,
    }


def positive_control_rows(
    atoms: list[DictionaryAtom],
) -> list[dict[str, Any]]:
    controls = build_positive_controls()
    _, basis_rows = select_independent_bases(controls, atoms)
    result = []
    for row in basis_rows:
        result.append(
            {
                **row,
                "is_positive_control": True,
                "exact_atom_in_dictionary": True,
                "control_scope": "known dictionary match; not main evidence",
            }
        )
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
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
        return str(value.relative_to(ROOT))
    return value


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _save_plots(
    output_dir: Path,
    classification_rows: list[dict[str, Any]],
    distance_rows: list[dict[str, Any]],
    transform_rows: list[dict[str, Any]],
    noise_rows: list[dict[str, Any]],
    transfer_rows: list[dict[str, Any]],
    pair_correlations: list[dict[str, Any]],
    selection_rows: list[dict[str, Any]],
    feature_map: dict[str, dict[str, DescriptorResult]],
    targets: list[FunctionSpec],
    split_by_id: dict[str, str],
    standardizers: dict[str, FeatureStandardizer | None],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    written = []

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for axis, row in zip(axes.flat, distance_rows):
        distributions = []
        labels = []
        for key in ("intra_distances_json", "inter_distances_json"):
            distributions.append(json.loads(row[key]))
            labels.append(key.replace("_distances_json", ""))
        axis.boxplot(distributions, tick_labels=labels, showfliers=False)
        axis.set_title(row["descriptor"])
        axis.set_ylabel("Standardized Euclidean distance")
        axis.tick_params(axis="x", labelrotation=15)
    fig.suptitle("Test-set intra-family and inter-family distances")
    path = figure_dir / "e03b_intra_inter_distances.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path.relative_to(ROOT).as_posix())

    test_classification = {
        row["descriptor"]: row for row in classification_rows if row["split"] == "test"
    }
    x = np.arange(len(DESCRIPTOR_NAMES))
    width = 0.25
    fig, axis = plt.subplots(figsize=(12, 5), constrained_layout=True)
    for offset, metric in enumerate(("accuracy", "balanced_accuracy", "macro_f1")):
        axis.bar(
            x + (offset - 1) * width,
            [test_classification[name][metric] for name in DESCRIPTOR_NAMES],
            width,
            label=metric.replace("_", " "),
        )
    axis.set_xticks(x, DESCRIPTOR_NAMES)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.legend()
    axis.set_title("Held-out family classification")
    path = figure_dir / "e03b_classification_performance.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path.relative_to(ROOT).as_posix())

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    for axis, descriptor in zip(axes.flat, DESCRIPTOR_NAMES):
        row = test_classification[descriptor]
        confusion = np.asarray(json.loads(row["confusion_matrix_json"]))
        image = axis.imshow(confusion, cmap="Blues", vmin=0)
        axis.set_title(descriptor)
        axis.set_xticks(
            np.arange(len(FAMILY_LABELS) + 1),
            [*range(1, len(FAMILY_LABELS) + 1), "invalid"],
            rotation=90,
            fontsize=7,
        )
        axis.set_yticks(
            np.arange(len(FAMILY_LABELS)),
            [str(index) for index in range(1, len(FAMILY_LABELS) + 1)],
            fontsize=7,
        )
        axis.set_xlabel("Predicted family index")
        axis.set_ylabel("True family index")
        fig.colorbar(image, ax=axis, shrink=0.7)
    fig.suptitle("Test confusion matrices (family indices 1–10)")
    path = figure_dir / "e03b_confusion_matrices.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path.relative_to(ROOT).as_posix())

    classification_noise = [
        row for row in noise_rows if row["target_id"] == "__classification_summary__"
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for axis, noise_model in zip(axes, NOISE_MODELS):
        model_rows = [
            row for row in classification_noise if row["noise_model"] == noise_model
        ]
        for descriptor in DESCRIPTOR_NAMES:
            means = []
            for sigma in NOISE_SIGMAS:
                scores = [
                    row["balanced_accuracy"]
                    for row in model_rows
                    if row["descriptor"] == descriptor and row["sigma"] == sigma
                ]
                means.append(float(np.mean(scores)) if scores else np.nan)
            axis.plot(NOISE_SIGMAS, means, marker="o", label=descriptor)
        axis.set_xscale("symlog", linthresh=1e-10)
        axis.set_ylim(0, 1)
        axis.set_title(noise_model.replace("_", " "))
        axis.set_xlabel("Derivative noise sigma")
        axis.set_ylabel("Mean test balanced accuracy")
        axis.legend(ncol=2, fontsize=8)
    fig.suptitle("Classification versus derivative noise")
    path = figure_dir / "e03b_classification_vs_noise.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path.relative_to(ROOT).as_posix())

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    rng = np.random.default_rng(RANDOM_NEIGHBOR_SEED)
    for axis, descriptor in zip(axes.flat, DESCRIPTOR_NAMES):
        candidates = [
            row
            for row in transfer_rows
            if row["scenario"] == "original_coordinates"
            and row["transfer_valid"]
            and row[f"distance_{descriptor}"] is not None
            and row["transfer_penalty"] is not None
        ]
        if len(candidates) > 4000:
            selected = rng.choice(len(candidates), size=4000, replace=False)
            candidates = [candidates[int(index)] for index in selected]
        axis.scatter(
            [row[f"distance_{descriptor}"] for row in candidates],
            [row["transfer_penalty"] for row in candidates],
            c=[row["atom_budget"] for row in candidates],
            cmap="viridis",
            norm=Normalize(vmin=1, vmax=3),
            s=8,
            alpha=0.4,
        )
        axis.axhline(0.0, color="black", linewidth=0.7)
        axis.set_xlabel("Descriptor distance")
        axis.set_ylabel("Transfer penalty")
        axis.set_title(descriptor)
    fig.colorbar(
        ScalarMappable(norm=Normalize(vmin=1, vmax=3), cmap="viridis"),
        ax=axes,
        label="Atom budget",
    )
    fig.suptitle("Descriptor distance versus basis-transfer penalty")
    path = figure_dir / "e03b_distance_vs_transfer_penalty.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path.relative_to(ROOT).as_posix())

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    methods = [*DESCRIPTOR_NAMES, "RANDOM", "INDEPENDENT", "ORACLE"]
    colors = plt.get_cmap("tab10").colors
    for axis, scenario in zip(axes, ("original_coordinates", "anchor_aligned")):
        for strategy in ("top-1", "top-3", "top-5", "baseline"):
            means = []
            for method in methods:
                relevant = [
                    row
                    for row in selection_rows
                    if row["scenario"] == scenario
                    and row["method"] == method
                    and (
                        (strategy == "baseline" and row["neighbor_count"] == 0)
                        or (
                            strategy.startswith("top-")
                            and row["neighbor_count"] == int(strategy[-1])
                        )
                    )
                ]
                means.append(
                    float(np.mean([row["mean_transfer_error"] for row in relevant]))
                    if relevant and relevant[0]["mean_transfer_error"] is not None
                    else np.nan
                )
            axis.plot(
                methods,
                means,
                marker="o",
                label=strategy,
                color=colors[("top-1", "top-3", "top-5", "baseline").index(strategy)],
            )
        axis.set_yscale("log")
        axis.set_ylabel("Mean held-out relative error")
        axis.set_title(scenario.replace("_", " "))
        axis.tick_params(axis="x", labelrotation=45)
    axes[0].legend()
    fig.suptitle("Transfer errors by neighbor-selection strategy")
    path = figure_dir / "e03b_transfer_error_by_neighbor.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path.relative_to(ROOT).as_posix())

    baseline_coverage = {
        row["descriptor"]: row["test_coverage"] for row in distance_rows
    }
    noisy_coverage = {}
    for descriptor in DESCRIPTOR_NAMES:
        rows = [
            row
            for row in noise_rows
            if row.get("target_id") != "__classification_summary__"
            and row.get("sigma") == max(NOISE_SIGMAS)
        ]
        noisy_coverage[descriptor] = (
            float(np.mean([row[f"valid_{descriptor}"] for row in rows]))
            if rows
            else 0.0
        )
    fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    axis.bar(
        x - 0.2,
        [baseline_coverage[name] for name in DESCRIPTOR_NAMES],
        width=0.4,
        label="clean test",
    )
    axis.bar(
        x + 0.2,
        [noisy_coverage[name] for name in DESCRIPTOR_NAMES],
        width=0.4,
        label="noise sigma=1e-2",
    )
    axis.set_xticks(x, DESCRIPTOR_NAMES)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Valid descriptor fraction")
    axis.legend()
    axis.set_title("Descriptor coverage and numerical failures")
    path = figure_dir / "e03b_descriptor_validity.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path.relative_to(ROOT).as_posix())

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    family_color = {
        family: plt.get_cmap("tab10")(index)
        for index, family in enumerate(FAMILY_LABELS)
    }
    for axis, descriptor in zip(axes.flat, DESCRIPTOR_NAMES):
        standardizer = standardizers[descriptor]
        train_ids = sorted(
            target_id
            for target_id, split in split_by_id.items()
            if split == "train"
            and feature_map[target_id][descriptor].values is not None
        )
        test_ids = sorted(
            target_id
            for target_id, split in split_by_id.items()
            if split == "test" and feature_map[target_id][descriptor].values is not None
        )
        if standardizer is None or len(train_ids) < 2 or not test_ids:
            axis.set_title(f"{descriptor}: insufficient valid training data")
            continue
        train_values = np.stack(
            [
                standardizer.transform(feature_map[target_id][descriptor].values)
                for target_id in train_ids
            ]
        )
        pca_mean = np.mean(train_values, axis=0)
        _, singular_values, right_vectors = np.linalg.svd(
            train_values - pca_mean, full_matrices=False
        )
        components = right_vectors[:2]
        variance = singular_values**2
        total_variance = float(np.sum(variance))
        explained_variance = (
            variance[:2] / total_variance
            if total_variance > 0.0
            else np.zeros(2, dtype=np.float64)
        )
        train_projection = (train_values - pca_mean) @ components.T
        test_values = np.stack(
            [
                standardizer.transform(feature_map[target_id][descriptor].values)
                for target_id in test_ids
            ]
        )
        test_projection = (test_values - pca_mean) @ components.T
        for index, target_id in enumerate(train_ids):
            family = next(t.family for t in targets if t.target_id == target_id)
            axis.scatter(
                train_projection[index, 0],
                train_projection[index, 1],
                color=family_color[family],
                alpha=0.25,
                marker="o",
                s=12,
            )
        for index, target_id in enumerate(test_ids):
            family = next(t.family for t in targets if t.target_id == target_id)
            axis.scatter(
                test_projection[index, 0],
                test_projection[index, 1],
                color=family_color[family],
                edgecolor="black",
                linewidth=0.4,
                marker="^",
                s=28,
            )
        axis.set_title(
            f"{descriptor} (train-fit PCA; var={sum(explained_variance):.2f})"
        )
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")
    fig.suptitle("Training-only PCA projections (interpretation only)")
    path = figure_dir / "e03b_descriptor_pca.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path.relative_to(ROOT).as_posix())
    return written


def smoke_test() -> dict[str, Any]:
    targets = build_dataset()
    split_by_id = split_dataset(targets)
    split_counts = {
        split: sum(value == split for value in split_by_id.values())
        for split in ("train", "validation", "test")
    }
    if len(targets) != 240 or split_counts != {
        "train": 140,
        "validation": 50,
        "test": 50,
    }:
        raise AssertionError(f"Unexpected dataset/split counts: {split_counts}")
    if not all(
        np.isfinite(target.evaluate(EVALUATION_GRID)).all()
        and np.isfinite(target.raw_derivatives(0.0)).all()
        for target in targets
    ):
        raise AssertionError("Main data contains non-finite target values")

    atoms = build_dictionary()
    if len(atoms) != 19:
        raise AssertionError(f"Expected 19 dictionary atoms, got {len(atoms)}")
    controls = build_positive_controls()
    control_bases, control_rows = select_independent_bases(controls, atoms)
    one_atom_errors = [
        control_bases[target.target_id][1]["evaluation_relative_error"]
        for target in controls
    ]
    if any(error is None or error > 1e-10 for error in one_atom_errors):
        raise AssertionError(f"Positive controls failed: {one_atom_errors}")
    if len(control_rows) != 15:
        raise AssertionError("Positive controls should include all three budgets")

    first = FunctionSpec(
        "smoke_exp_0_4",
        "single_exponential",
        {"amplitude": 1.0, "rate": 0.4},
    )
    transformed = transformed_jet(first, output_scale=2.0, input_scale=1.5)
    original_descriptor = derivative_descriptors(first.raw_derivatives(0.0))["D3"]
    transformed_descriptor = derivative_descriptors(transformed)["D3"]
    if (
        original_descriptor.values is None
        or transformed_descriptor.values is None
        or not np.allclose(
            original_descriptor.values,
            transformed_descriptor.values,
            atol=1e-12,
            rtol=0.0,
        )
    ):
        raise AssertionError("Signature amplitude/input-scale invariance failed")

    stress = build_stress_targets()
    exact_cancellation = stress[0].raw_derivatives(0.0)
    exact_descriptors = derivative_descriptors(exact_cancellation)
    if exact_cancellation[0] != 0.0 or exact_descriptors["D1"].values is not None:
        raise AssertionError("Exact zero anchor was not explicitly invalidated")
    if exact_descriptors["D5"].status != "exact_zero_s0":
        raise AssertionError("D5 did not report its exact zero anchor")

    transfer = _transfer_for_pair(
        controls[0],
        controls[1],
        control_bases[controls[0].target_id][1],
        atoms,
        "original_coordinates",
    )
    if transfer["error"] is None or transfer["status"] != "ok":
        raise AssertionError(f"Smoke transfer fit failed: {transfer}")
    return {
        "status": "passed",
        "target_count": len(targets),
        "split_counts": split_counts,
        "dictionary_atom_count": len(atoms),
        "positive_control_one_atom_errors": one_atom_errors,
        "positive_control_basis_rows": len(control_rows),
        "signature_invariance_max_abs_error": float(
            np.max(np.abs(original_descriptor.values - transformed_descriptor.values))
        ),
        "exact_zero_anchor_status": exact_descriptors["D5"].status,
        "smoke_transfer_status": transfer["status"],
    }


def run_experiment(output_dir: Path = RESULTS) -> dict[str, Any]:
    started = time.perf_counter()
    targets = build_dataset()
    split_by_id = split_dataset(targets)
    atoms = build_dictionary()
    descriptor_table, feature_map, d4_metadata = descriptor_rows(targets, split_by_id)
    classification_rows, distance_rows, standardizers = (
        classification_and_distance_results(targets, split_by_id, feature_map)
    )
    basis_map, independent_basis_rows = select_independent_bases(targets, atoms)
    train_targets = [
        target for target in targets if split_by_id[target.target_id] == "train"
    ]
    test_targets = [
        target for target in targets if split_by_id[target.target_id] == "test"
    ]
    transfer_rows = compute_transfer_pairs(
        train_targets, test_targets, basis_map, atoms, feature_map, standardizers
    )
    pair_correlations, selection_rows = summarize_transfer(transfer_rows)
    transform_rows, noise_rows = evaluate_transforms_and_noise(
        targets, split_by_id, feature_map, standardizers
    )
    stress_rows = stress_test_rows()
    positive_rows = positive_control_rows(atoms)
    identical_signatures = identical_signature_demo()
    figures = _save_plots(
        output_dir,
        classification_rows,
        distance_rows,
        transform_rows,
        noise_rows,
        transfer_rows,
        pair_correlations,
        selection_rows,
        feature_map,
        targets,
        split_by_id,
        standardizers,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "descriptors": ("e03b_descriptors.csv", descriptor_table),
        "classification": ("e03b_classification.csv", classification_rows),
        "family_distances": ("e03b_family_distances.csv", distance_rows),
        "independent_bases": ("e03b_independent_bases.csv", independent_basis_rows),
        "transfer_pairs": ("e03b_transfer_pairs.csv", transfer_rows),
        "transfer_correlations": (
            "e03b_transfer_correlations.csv",
            pair_correlations,
        ),
        "transfer_summary": ("e03b_transfer_summary.csv", selection_rows),
        "transform_robustness": (
            "e03b_transform_robustness.csv",
            transform_rows,
        ),
        "noise_robustness": ("e03b_noise_robustness.csv", noise_rows),
        "stress_tests": ("e03b_stress_tests.csv", stress_rows),
        "positive_controls": ("e03b_positive_controls.csv", positive_rows),
    }
    output_paths = {}
    for label, (filename, rows) in files.items():
        path = output_dir / filename
        _write_csv(path, rows)
        output_paths[label] = path.relative_to(ROOT).as_posix()
    duration = time.perf_counter() - started

    test_classification = [
        {key: value for key, value in row.items() if key != "confusion_matrix_json"}
        for row in classification_rows
        if row["split"] == "test"
    ]
    valid_transfer_counts = {
        f"{scenario}_k{budget}": {
            "valid": sum(
                row["transfer_valid"]
                for row in transfer_rows
                if row["scenario"] == scenario and row["atom_budget"] == budget
            ),
            "invalid": sum(
                not row["transfer_valid"]
                for row in transfer_rows
                if row["scenario"] == scenario and row["atom_budget"] == budget
            ),
            "finite_error": sum(
                row["transfer_relative_error"] is not None
                for row in transfer_rows
                if row["scenario"] == scenario and row["atom_budget"] == budget
            ),
            "functionally_accurate": sum(
                row["transfer_functionally_accurate"]
                for row in transfer_rows
                if row["scenario"] == scenario and row["atom_budget"] == budget
            ),
            "valid_and_functionally_accurate": sum(
                row["transfer_valid"] and row["transfer_functionally_accurate"]
                for row in transfer_rows
                if row["scenario"] == scenario and row["atom_budget"] == budget
            ),
        }
        for scenario in ("original_coordinates", "anchor_aligned")
        for budget in (1, 2, 3)
    }
    summary = {
        "experiment": "E03-B",
        "runtime_seconds": duration,
        "dataset_counts": {
            split: sum(value == split for value in split_by_id.values())
            for split in ("train", "validation", "test")
        },
        "target_count": len(targets),
        "class_count": len(FAMILY_LABELS),
        "targets_per_class": 24,
        "dictionary_atom_count": len(atoms),
        "classification_test": test_classification,
        "family_distance_summary": distance_rows,
        "transfer_distance_correlations": pair_correlations,
        "transfer_selection_summary": selection_rows,
        "transfer_validity": valid_transfer_counts,
        "identical_signature_demo": identical_signatures,
        "stress_descriptor_status_counts": _status_counts(stress_rows),
        "positive_control_accuracy": [
            row for row in positive_rows if row["atom_budget"] == 1
        ],
        "output_files": output_paths,
        "figures": figures,
    }
    metadata = {
        "experiment": "E03-B",
        "dtype": "float64",
        "cpu_only": True,
        "runtime_environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": importlib.metadata.version("numpy"),
            "scipy": importlib.metadata.version("scipy"),
            "matplotlib": importlib.metadata.version("matplotlib"),
        },
        "reproduction_command": (
            "python experiments/synthetic/e03b_structural_similarity.py --smoke && "
            "python experiments/synthetic/e03b_structural_similarity.py"
        ),
        "generation_seed": GENERATION_SEED,
        "split_seed": SPLIT_SEED,
        "transform_seed": TRANSFORM_SEED,
        "noise_seeds": list(NOISE_SEEDS),
        "noise_sigmas": list(NOISE_SIGMAS),
        "noise_models": list(NOISE_MODELS),
        "noise_model_definitions": {
            "relative_derivative": "s_n * (1 + sigma*z_n)",
            "additive_normalized_derivative": ("s_n + sigma*max(abs(s_0..s_11))*z_n"),
        },
        "class_labels": list(FAMILY_LABELS),
        "function_value_descriptor_grid": VALUE_DESCRIPTOR_GRID.tolist(),
        "calibration_grid": {
            "lower": float(CALIBRATION_GRID[0]),
            "upper": float(CALIBRATION_GRID[-1]),
            "point_count": int(CALIBRATION_GRID.size),
        },
        "evaluation_grid": {
            "lower": float(np.min(EVALUATION_GRID)),
            "upper": float(np.max(EVALUATION_GRID)),
            "point_count": int(EVALUATION_GRID.size),
        },
        "class_counts": {
            family: sum(target.family == family for target in targets)
            for family in FAMILY_LABELS
        },
        "split_counts": summary["dataset_counts"],
        "descriptor_observation_budgets": {
            "D0": {
                "observations": 12,
                "type": (
                    "function values sampled from the 41-point calibration "
                    "grid on [-0.5,0.5]"
                ),
                "continuous_fitted_parameters": 0,
            },
            "D1": {
                "observations": 12,
                "type": "raw derivatives",
                "continuous_fitted_parameters": 0,
            },
            "D2": {
                "observations": 12,
                "type": "raw derivatives",
                "continuous_fitted_parameters": 0,
            },
            "D3": {
                "observations": 12,
                "type": "raw derivatives",
                "continuous_fitted_parameters": 0,
            },
            "D4": {
                "observations": 12,
                "type": "raw derivatives",
                "continuous_fitted_parameters": 9,
                "optimizer": "E03 mixed k=3 deterministic multi-start",
            },
            "D5": {
                "observations": 12,
                "type": "raw derivatives",
                "continuous_fitted_parameters": 0,
            },
        },
        "dictionary": [
            {
                "atom_id": atom.atom_id,
                "family": atom.family,
                "parameters": list(atom.parameters),
            }
            for atom in atoms
        ],
        "calibration_points": int(CALIBRATION_GRID.size),
        "evaluation_points": int(EVALUATION_GRID.size),
        "atom_budgets": [1, 2, 3],
        "transfer_parameter_count": (
            "k fitted linear coefficients in original coordinates; "
            "k coefficients plus two anchor-alignment scalars when aligned"
        ),
        "condition_number_validity_limit": DICTIONARY_CONDITION_LIMIT,
        "functional_accuracy_threshold": FUNCTIONAL_ACCURACY_THRESHOLD,
        "relative_error_ratio_tolerance": TRANSFER_RATIO_TOLERANCE,
        "random_neighbor_draws": RANDOM_NEIGHBOR_DRAWS,
        "preliminary_e03_audit": "experiments/synthetic/e03b_preliminary_audit.md",
        "preregistered_protocol": "experiments/synthetic/e03b_protocol.md",
        "runtime_seconds": duration,
        "d4_fit_metadata": {
            target_id: {
                "nfev": metadata["nfev"],
                "optimizer_status": metadata["optimizer_status"],
                "objective_rmse": metadata["objective_rmse"],
            }
            for target_id, metadata in d4_metadata.items()
        },
        "output_files": output_paths,
        "figures": figures,
    }
    _save_json(output_dir / "e03b_results.json", summary)
    _save_json(output_dir / "e03b_metadata.json", metadata)
    return summary


def _status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = f"{row['descriptor']}:{row['status']}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run bounded smoke checks")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS,
        help="directory for CSV, JSON, and figure outputs",
    )
    arguments = parser.parse_args()
    if arguments.smoke:
        print(json.dumps(smoke_test(), indent=2, allow_nan=False))
        return
    try:
        output_dir = resolve_output_dir(arguments.output_dir)
    except ValueError as error:
        parser.error(str(error))
    summary = run_experiment(output_dir)
    print(
        json.dumps(
            {
                "experiment": summary["experiment"],
                "runtime_seconds": summary["runtime_seconds"],
                "target_count": summary["target_count"],
                "transfer_pair_count": (
                    2 * 3 * TRAIN_PER_CLASS * TEST_PER_CLASS * len(FAMILY_LABELS) ** 2
                ),
                "outputs": summary["output_files"],
                "figures": summary["figures"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
