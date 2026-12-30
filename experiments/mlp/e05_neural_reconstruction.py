"""Reproduce E05: shared functional reconstruction of a small GELU layer."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from differential_neural_compression.activations import gelu
from differential_neural_compression.models import TeacherMLP

RESULTS = ROOT / "results"


def resolve_output_dir(output_dir: Path) -> Path:
    candidate = output_dir if output_dir.is_absolute() else ROOT / output_dir
    candidate = candidate.resolve()
    if candidate != ROOT and ROOT not in candidate.parents:
        raise ValueError("output directory must be inside the repository")
    if candidate.exists() and not candidate.is_dir():
        raise ValueError("output directory exists but is not a directory")
    return candidate


INPUT_DIM = 4
HIDDEN_DIM = 24
OUTPUT_DIM = 3
SEEDS = (0, 1, 2, 3, 4)
TEACHER_REGIMES = ("T1_random", "T2_clustered", "T3_trained")
CALIBRATION_SIZES = (128, 512, 2048)
KEEP_COUNTS = (6, 12, 18, 24)
INDEPENDENT_KEEP_COUNTS = tuple(range(1, HIDDEN_DIM + 1))
MATCHED_NEURON_CAPS = KEEP_COUNTS
MATCHED_COST_QUANTILES = (("Q25", 0.25), ("Q50", 0.50), ("Q75", 0.75))
MATCHED_TOLERANCES = (0.01, 0.05, 0.10)
VALIDATION_SIZE = 512
TEST_SIZE = 1024
OOD_SCALE = 2.0
TRAINING_SIZE = 2048
TRAINING_STEPS = 240
TRAINING_LEARNING_RATE = 0.01
WEIGHT_CLUSTER_NOISE = 0.015
BENCHMARK_WARMUPS = 5
BENCHMARK_REPEATS = 20
FLOAT_BYTES = 8
INDEX_BYTES = 4
MODEL_HEADER_BYTES = 16
RANK_RELATIVE_TOLERANCE = 1e-10
ZERO_OUTPUT_RELATIVE_TOLERANCE = 1e-12


class CompactMLP(nn.Module):
    def __init__(
        self,
        first_weight: np.ndarray | torch.Tensor,
        first_bias: np.ndarray | torch.Tensor,
        output_weight: np.ndarray | torch.Tensor,
        output_bias: np.ndarray | torch.Tensor,
    ):
        super().__init__()
        self.register_buffer(
            "first_weight", torch.as_tensor(first_weight, dtype=torch.float64).clone()
        )
        self.register_buffer(
            "first_bias", torch.as_tensor(first_bias, dtype=torch.float64).clone()
        )
        self.register_buffer(
            "output_weight", torch.as_tensor(output_weight, dtype=torch.float64).clone()
        )
        self.register_buffer(
            "output_bias", torch.as_tensor(output_bias, dtype=torch.float64).clone()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = gelu(x @ self.first_weight.T + self.first_bias)
        return hidden @ self.output_weight.T + self.output_bias

    def export_arrays(self) -> dict[str, np.ndarray]:
        return {
            "first_weight": self.first_weight.detach().cpu().numpy().copy(),
            "first_bias": self.first_bias.detach().cpu().numpy().copy(),
            "output_weight": self.output_weight.detach().cpu().numpy().copy(),
            "output_bias": self.output_bias.detach().cpu().numpy().copy(),
        }


@dataclass
class Candidate:
    method: str
    option_id: str
    requested_keep_count: int
    supports: tuple[tuple[int, ...], ...]
    model: nn.Module
    fit_seconds: float


def compact_from_arrays(arrays: dict[str, np.ndarray]) -> CompactMLP:
    return CompactMLP(
        arrays["first_weight"],
        arrays["first_bias"],
        arrays["output_weight"],
        arrays["output_bias"],
    )


def _derived_seed(*values: int) -> int:
    return int(np.random.SeedSequence(values).generate_state(1)[0])


def synthetic_task(x: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            torch.sin(x[:, 0]) + 0.25 * x[:, 1] * x[:, 2],
            torch.tanh(x[:, 1] - 0.5 * x[:, 3]) + 0.1 * x[:, 0] * x[:, 2],
            torch.cos(x[:, 2] + x[:, 3]) + 0.2 * x[:, 0] * x[:, 1],
        ),
        dim=1,
    )


def build_teacher(regime: str, seed: int) -> tuple[TeacherMLP, float | None]:
    if regime not in TEACHER_REGIMES:
        raise ValueError(f"Unknown teacher regime: {regime}")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        teacher = TeacherMLP(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM).double()
        training_mse: float | None = None

        if regime == "T2_clustered":
            generator = torch.Generator(device="cpu").manual_seed(
                _derived_seed(seed, 205, 0)
            )
            base_weight = teacher.l1.weight[:6].detach().clone()
            base_bias = teacher.l1.bias[:6].detach().clone()
            with torch.no_grad():
                for neuron in range(HIDDEN_DIM):
                    source = neuron % 6
                    weight_noise = torch.randn(
                        INPUT_DIM, generator=generator, dtype=torch.float64
                    )
                    bias_noise = torch.randn(
                        (), generator=generator, dtype=torch.float64
                    )
                    teacher.l1.weight[neuron].copy_(
                        base_weight[source] + WEIGHT_CLUSTER_NOISE * weight_noise
                    )
                    teacher.l1.bias[neuron].copy_(
                        base_bias[source] + WEIGHT_CLUSTER_NOISE * bias_noise
                    )

        if regime == "T3_trained":
            generator = torch.Generator(device="cpu").manual_seed(2025)
            train_x = (
                2.0
                * torch.rand(
                    TRAINING_SIZE, INPUT_DIM, generator=generator, dtype=torch.float64
                )
                - 1.0
            )
            train_y = synthetic_task(train_x)
            optimizer = torch.optim.Adam(
                teacher.parameters(), lr=TRAINING_LEARNING_RATE
            )
            teacher.train()
            for _ in range(TRAINING_STEPS):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.mean((teacher(train_x) - train_y) ** 2)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                training_mse = float(torch.mean((teacher(train_x) - train_y) ** 2))

    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher, training_mse


def make_input_splits(seed: int) -> dict[str, np.ndarray]:
    calibration_rng = np.random.default_rng(_derived_seed(seed, 501))
    calibration_max = calibration_rng.uniform(
        -1.0, 1.0, size=(max(CALIBRATION_SIZES), INPUT_DIM)
    )
    validation_rng = np.random.default_rng(_derived_seed(seed, 502))
    test_rng = np.random.default_rng(_derived_seed(seed, 503))
    ood_rng = np.random.default_rng(_derived_seed(seed, 504))
    return {
        "calibration": np.asarray(calibration_max, dtype=np.float64),
        "validation": validation_rng.uniform(
            -1.0, 1.0, size=(VALIDATION_SIZE, INPUT_DIM)
        ).astype(np.float64),
        "id_test": test_rng.uniform(-1.0, 1.0, size=(TEST_SIZE, INPUT_DIM)).astype(
            np.float64
        ),
        "ood_test": ood_rng.uniform(
            -OOD_SCALE, OOD_SCALE, size=(TEST_SIZE, INPUT_DIM)
        ).astype(np.float64),
    }


def teacher_arrays(
    teacher: TeacherMLP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arrays = tuple(
        tensor.detach().cpu().numpy().astype(np.float64, copy=True)
        for tensor in (
            teacher.l1.weight,
            teacher.l1.bias,
            teacher.l2.weight,
            teacher.l2.bias,
        )
    )
    return arrays[0], arrays[1], arrays[2], arrays[3]


def _teacher_values(
    teacher: TeacherMLP, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    tensor_x = torch.as_tensor(x, dtype=torch.float64)
    with torch.no_grad():
        hidden = gelu(teacher.l1(tensor_x))
        outputs = teacher.l2(hidden)
    return (
        hidden.detach().cpu().numpy().astype(np.float64, copy=True),
        outputs.detach().cpu().numpy().astype(np.float64, copy=True),
    )


def _least_squares_coefficients(
    activations: np.ndarray, centered_targets: np.ndarray, support: tuple[int, ...]
) -> np.ndarray:
    if not support:
        return np.empty((0, centered_targets.shape[1]), dtype=np.float64)
    fitted, _, _, _ = np.linalg.lstsq(
        activations[:, list(support)], centered_targets, rcond=None
    )
    if not np.isfinite(fitted).all():
        raise FloatingPointError("Least-squares output coefficients are nonfinite")
    return np.asarray(fitted, dtype=np.float64)


def _omp_path(
    activations: np.ndarray, target: np.ndarray, max_atoms: int
) -> list[tuple[tuple[int, ...], np.ndarray]]:
    norms = np.linalg.norm(activations, axis=0)
    safe_norms = np.where(norms > np.finfo(np.float64).tiny, norms, 1.0)
    normalized = activations / safe_norms[None, :]
    residual = np.asarray(target, dtype=np.float64).copy()
    support: list[int] = []
    path: list[tuple[tuple[int, ...], np.ndarray]] = []
    for _ in range(min(max_atoms, activations.shape[1])):
        scores = np.abs(normalized.T @ residual)
        if support:
            scores[support] = -np.inf
        chosen = int(np.argmax(scores))
        support.append(chosen)
        indices = tuple(support)
        coefficients, _, _, _ = np.linalg.lstsq(
            activations[:, list(indices)], target, rcond=None
        )
        residual = target - activations[:, list(indices)] @ coefficients
        path.append((indices, np.asarray(coefficients, dtype=np.float64)))
    return path


def _somp_path(
    activations: np.ndarray, centered_targets: np.ndarray, max_atoms: int
) -> list[tuple[tuple[int, ...], np.ndarray]]:
    norms = np.linalg.norm(activations, axis=0)
    safe_norms = np.where(norms > np.finfo(np.float64).tiny, norms, 1.0)
    normalized = activations / safe_norms[None, :]
    output_rms = np.sqrt(np.mean(np.square(centered_targets), axis=0))
    output_rms = np.where(output_rms > np.finfo(np.float64).tiny, output_rms, 1.0)
    normalized_targets = centered_targets / output_rms[None, :]
    residual = normalized_targets.copy()
    support: list[int] = []
    path: list[tuple[tuple[int, ...], np.ndarray]] = []
    for _ in range(min(max_atoms, activations.shape[1])):
        correlations = normalized.T @ residual
        scores = np.sum(np.square(correlations), axis=1)
        if support:
            scores[support] = -np.inf
        support.append(int(np.argmax(scores)))
        indices = tuple(support)
        coefficients, _, _, _ = np.linalg.lstsq(
            activations[:, list(indices)], normalized_targets, rcond=None
        )
        residual = normalized_targets - activations[:, list(indices)] @ coefficients
        path.append(
            (
                indices,
                _least_squares_coefficients(activations, centered_targets, indices),
            )
        )
    return path


def _compact_shared(
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    support: tuple[int, ...],
    coefficients: np.ndarray,
) -> CompactMLP:
    first_weight, first_bias, _, output_bias = arrays
    selected = list(support)
    if coefficients.shape != (len(selected), OUTPUT_DIM):
        raise ValueError("Shared coefficient matrix has an unexpected shape")
    return CompactMLP(
        first_weight[selected],
        first_bias[selected],
        coefficients.T,
        output_bias,
    )


def _compact_independent(
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    supports: tuple[tuple[int, ...], ...],
    coefficients: tuple[np.ndarray, ...],
) -> CompactMLP:
    first_weight, first_bias, _, output_bias = arrays
    physical_indices: list[int] = []
    output_weight = np.zeros(
        (OUTPUT_DIM, sum(len(row) for row in supports)), dtype=np.float64
    )
    cursor = 0
    for output, support in enumerate(supports):
        fitted = coefficients[output]
        if fitted.shape != (len(support),):
            raise ValueError("Independent coefficient vector has an unexpected shape")
        for atom_position, original_index in enumerate(support):
            physical_indices.append(original_index)
            output_weight[output, cursor] = fitted[atom_position]
            cursor += 1
    return CompactMLP(
        first_weight[physical_indices],
        first_bias[physical_indices],
        output_weight,
        output_bias,
    )


def _compact_deduplicated(
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    supports: tuple[tuple[int, ...], ...],
    coefficients: tuple[np.ndarray, ...],
) -> CompactMLP:
    first_weight, first_bias, _, output_bias = arrays
    pool = tuple(sorted({index for row in supports for index in row}))
    pool_index = {original: index for index, original in enumerate(pool)}
    output_weight = np.zeros((OUTPUT_DIM, len(pool)), dtype=np.float64)
    for output, support in enumerate(supports):
        for atom_position, original_index in enumerate(support):
            output_weight[output, pool_index[original_index]] = coefficients[output][
                atom_position
            ]
    return CompactMLP(
        first_weight[list(pool)],
        first_bias[list(pool)],
        output_weight,
        output_bias,
    )


def _metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if reference.shape != prediction.shape:
        raise ValueError("Prediction and reference shapes do not match")
    if not np.isfinite(prediction).all():
        return {
            "global_relative_l2": None,
            "mean_output_relative_l2": None,
            "worst_output_relative_l2": None,
            "undefined_output_count": OUTPUT_DIM,
            "status": "nonfinite_prediction",
        }
    ref_norm = np.linalg.norm(reference, axis=0)
    threshold = ZERO_OUTPUT_RELATIVE_TOLERANCE * max(
        float(np.max(ref_norm)), np.finfo(np.float64).tiny
    )
    valid = ref_norm > threshold
    relative = np.full(OUTPUT_DIM, np.nan, dtype=np.float64)
    relative[valid] = (
        np.linalg.norm(prediction[:, valid] - reference[:, valid], axis=0)
        / ref_norm[valid]
    )
    total_norm = float(np.linalg.norm(reference))
    global_error = (
        float(np.linalg.norm(prediction - reference) / total_norm)
        if total_norm > np.finfo(np.float64).tiny
        else None
    )
    finite_relative = relative[valid]
    return {
        "global_relative_l2": global_error,
        "mean_output_relative_l2": (
            float(np.mean(finite_relative)) if finite_relative.size else None
        ),
        "worst_output_relative_l2": (
            float(np.max(finite_relative)) if finite_relative.size else None
        ),
        "undefined_output_count": int(np.count_nonzero(~valid)),
        "status": "ok" if finite_relative.size == OUTPUT_DIM else "undefined_output",
    }


def _rank_diagnostic(activations: np.ndarray) -> dict[str, Any]:
    singular = np.linalg.svd(activations, compute_uv=False)
    if not singular.size or singular[0] == 0.0:
        return {
            "singular_values_json": json.dumps([]),
            "numerical_rank": 0,
            "effective_rank": 0.0,
            "condition_number": None,
        }
    retained = singular[singular > RANK_RELATIVE_TOLERANCE * singular[0]]
    energy = np.square(singular)
    probabilities = energy / float(np.sum(energy))
    effective_rank = float(
        np.exp(
            -np.sum(
                probabilities[probabilities > 0]
                * np.log(probabilities[probabilities > 0])
            )
        )
    )
    return {
        "singular_values_json": json.dumps(singular.tolist()),
        "numerical_rank": int(retained.size),
        "effective_rank": effective_rank,
        "condition_number": (
            float(singular[0] / retained[-1]) if retained.size else None
        ),
    }


def _candidate_complexity(candidate: Candidate) -> dict[str, Any]:
    if isinstance(candidate.model, CompactMLP):
        first_units = int(candidate.model.first_weight.shape[0])
        first_parameters = int(
            candidate.model.first_weight.numel() + candidate.model.first_bias.numel()
        )
        output_dense_parameters = int(candidate.model.output_weight.numel())
        output_nonzero = int(torch.count_nonzero(candidate.model.output_weight).item())
        output_bias_parameters = int(candidate.model.output_bias.numel())
    elif isinstance(candidate.model, TeacherMLP):
        first_units = HIDDEN_DIM
        first_parameters = int(
            candidate.model.l1.weight.numel() + candidate.model.l1.bias.numel()
        )
        output_dense_parameters = int(candidate.model.l2.weight.numel())
        output_nonzero = int(torch.count_nonzero(candidate.model.l2.weight).item())
        output_bias_parameters = int(candidate.model.l2.bias.numel())
    else:
        raise TypeError("Unsupported model type for cost accounting")

    unique_indices = {index for row in candidate.supports for index in row}
    unique_neurons = len(unique_indices)
    dense_parameters = (
        first_parameters + output_dense_parameters + output_bias_parameters
    )
    sparse_parameters = first_parameters + output_nonzero + output_bias_parameters
    support_index_bytes = (
        2 * INDEX_BYTES * output_nonzero if candidate.method != "M0" else 0
    )
    dense_bytes = MODEL_HEADER_BYTES + FLOAT_BYTES * dense_parameters
    sparse_bytes = (
        dense_bytes
        if candidate.method == "M0"
        else MODEL_HEADER_BYTES + FLOAT_BYTES * sparse_parameters + support_index_bytes
    )
    dense_macs = first_units * (INPUT_DIM + OUTPUT_DIM)
    sparse_macs = first_units * INPUT_DIM + output_nonzero
    return {
        "unique_retained_neurons": unique_neurons,
        "physical_neuron_copies": first_units,
        "first_layer_float64_parameters": first_parameters,
        "output_layer_dense_float64_parameters": output_dense_parameters,
        "output_layer_nonzero_float64_parameters": output_nonzero,
        "output_bias_float64_parameters": output_bias_parameters,
        "dense_float64_parameter_count": dense_parameters,
        "sparse_float64_parameter_count": sparse_parameters,
        "support_index_bytes": support_index_bytes,
        "dense_serialized_bytes": dense_bytes,
        "sparse_serialized_bytes": sparse_bytes,
        "serialized_model_bytes": min(dense_bytes, sparse_bytes),
        "serialized_encoding": "dense" if dense_bytes <= sparse_bytes else "sparse",
        "activation_evaluations_per_input": first_units,
        "dense_macs_per_input": dense_macs,
        "sparse_macs_per_input": sparse_macs,
        "estimated_sparse_work_per_input": first_units + sparse_macs,
    }


def _predict_numpy(model: nn.Module, x: np.ndarray) -> np.ndarray:
    tensor_x = torch.as_tensor(x, dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        result = model(tensor_x)
    return result.detach().cpu().numpy().astype(np.float64, copy=True)


def _measure_inference(
    model: nn.Module, test_tensor: torch.Tensor
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        for _ in range(BENCHMARK_WARMUPS):
            model(test_tensor)
        durations = []
        for _ in range(BENCHMARK_REPEATS):
            started = time.perf_counter()
            model(test_tensor)
            durations.append(time.perf_counter() - started)
    median_seconds = float(np.median(durations))
    return (
        median_seconds,
        median_seconds * 1e6 / test_tensor.shape[0],
    )


def _candidate_record(
    case_id: str,
    regime: str,
    seed: int,
    calibration_size: int,
    candidate: Candidate,
    targets: dict[str, np.ndarray],
    inputs: dict[str, np.ndarray],
    benchmark: bool,
) -> dict[str, Any]:
    validation_prediction = _predict_numpy(candidate.model, inputs["validation"])
    id_prediction = _predict_numpy(candidate.model, inputs["id_test"])
    ood_prediction = _predict_numpy(candidate.model, inputs["ood_test"])
    validation_metrics = _metrics(targets["validation"], validation_prediction)
    id_metrics = _metrics(targets["id_test"], id_prediction)
    ood_metrics = _metrics(targets["ood_test"], ood_prediction)
    all_statuses = (
        validation_metrics["status"],
        id_metrics["status"],
        ood_metrics["status"],
    )
    status = (
        "ok"
        if all(value == "ok" for value in all_statuses)
        else ";".join(sorted({value for value in all_statuses if value != "ok"}))
    )
    complexity = _candidate_complexity(candidate)
    if benchmark:
        test_tensor = torch.as_tensor(inputs["id_test"], dtype=torch.float64)
        inference_seconds, inference_microseconds_per_input = _measure_inference(
            candidate.model, test_tensor
        )
    else:
        inference_seconds = None
        inference_microseconds_per_input = None
    return {
        "case_id": case_id,
        "teacher_regime": regime,
        "seed": seed,
        "calibration_size": calibration_size,
        "method": candidate.method,
        "option_id": candidate.option_id,
        "requested_keep_count": candidate.requested_keep_count,
        "nominal_keep_fraction": candidate.requested_keep_count / HIDDEN_DIM,
        "status": status,
        "fit_seconds": candidate.fit_seconds,
        "inference_seconds_per_batch": inference_seconds,
        "inference_microseconds_per_input": inference_microseconds_per_input,
        "support_rows_json": json.dumps(candidate.supports),
        **complexity,
        **{
            f"validation_{key}": value
            for key, value in validation_metrics.items()
            if key != "status"
        },
        **{f"id_{key}": value for key, value in id_metrics.items() if key != "status"},
        **{
            f"ood_{key}": value for key, value in ood_metrics.items() if key != "status"
        },
    }


def fit_candidates(
    teacher: TeacherMLP,
    calibration_x: np.ndarray,
    regime: str,
    seed: int,
    calibration_size: int,
) -> tuple[list[Candidate], dict[str, Any]]:
    arrays = teacher_arrays(teacher)
    _, _, output_weight, output_bias = arrays
    activations, calibration_targets = _teacher_values(teacher, calibration_x)
    centered_targets = calibration_targets - output_bias[None, :]
    rank = _rank_diagnostic(activations)
    candidates: list[Candidate] = []
    case_id = f"{regime}_seed{seed}_n{calibration_size}"

    candidates.append(
        Candidate(
            method="M0",
            option_id="dense_teacher",
            requested_keep_count=HIDDEN_DIM,
            supports=(tuple(range(HIDDEN_DIM)),) * OUTPUT_DIM,
            model=teacher,
            fit_seconds=0.0,
        )
    )

    importance = np.linalg.norm(arrays[0], axis=1) * np.linalg.norm(
        output_weight, axis=0
    )
    activation_importance = np.sqrt(
        np.mean(np.square(activations), axis=0)
    ) * np.linalg.norm(output_weight, axis=0)
    for method, scores in (
        ("M1", importance),
        ("M5", activation_importance),
    ):
        order = tuple(
            int(index) for index in np.lexsort((np.arange(HIDDEN_DIM), -scores))
        )
        for keep_count in KEEP_COUNTS:
            started = time.perf_counter()
            support = order[:keep_count]
            coefficients = _least_squares_coefficients(
                activations, centered_targets, support
            )
            model = _compact_shared(arrays, support, coefficients)
            candidates.append(
                Candidate(
                    method=method,
                    option_id=f"k={keep_count}",
                    requested_keep_count=keep_count,
                    supports=(support,) * OUTPUT_DIM,
                    model=model,
                    fit_seconds=time.perf_counter() - started,
                )
            )

    independent_started = time.perf_counter()
    independent_paths = tuple(
        _omp_path(activations, centered_targets[:, output], HIDDEN_DIM)
        for output in range(OUTPUT_DIM)
    )
    independent_selection_seconds = time.perf_counter() - independent_started
    for keep_count in INDEPENDENT_KEEP_COUNTS:
        starts = time.perf_counter()
        supports = tuple(path[keep_count - 1][0] for path in independent_paths)
        coefficients = tuple(path[keep_count - 1][1] for path in independent_paths)
        independent_model = _compact_independent(arrays, supports, coefficients)
        independent_build_seconds = time.perf_counter() - starts
        candidates.append(
            Candidate(
                method="M2",
                option_id=f"per_output_k={keep_count}",
                requested_keep_count=keep_count,
                supports=supports,
                model=independent_model,
                fit_seconds=independent_selection_seconds + independent_build_seconds,
            )
        )
        dedup_started = time.perf_counter()
        dedup_model = _compact_deduplicated(arrays, supports, coefficients)
        dedup_build_seconds = time.perf_counter() - dedup_started
        candidates.append(
            Candidate(
                method="M3",
                option_id=f"per_output_k={keep_count}",
                requested_keep_count=keep_count,
                supports=supports,
                model=dedup_model,
                fit_seconds=independent_selection_seconds + dedup_build_seconds,
            )
        )

    somp_started = time.perf_counter()
    somp = _somp_path(activations, centered_targets, HIDDEN_DIM)
    somp_seconds = time.perf_counter() - somp_started
    for keep_count in KEEP_COUNTS:
        support = somp[keep_count - 1][0]
        coefficients = _least_squares_coefficients(
            activations, centered_targets, support
        )
        candidates.append(
            Candidate(
                method="M4",
                option_id=f"k={keep_count}",
                requested_keep_count=keep_count,
                supports=(support,) * OUTPUT_DIM,
                model=_compact_shared(arrays, support, coefficients),
                fit_seconds=somp_seconds,
            )
        )

    diagnostics = {
        "case_id": case_id,
        "teacher_regime": regime,
        "seed": seed,
        "calibration_size": calibration_size,
        "teacher_training_mse": None,
        **rank,
    }
    if not candidates or not np.isfinite(activations).all():
        raise FloatingPointError("Candidate generation produced invalid activations")
    return candidates, diagnostics


def _select_lowest_validation(
    rows: list[dict[str, Any]],
    method: str,
    cost_key: str,
    limit: float,
) -> dict[str, Any] | None:
    feasible = [
        row
        for row in rows
        if row["method"] == method
        and row["status"] == "ok"
        and row[cost_key] is not None
        and float(row[cost_key]) <= limit
    ]
    if not feasible:
        return None
    return min(
        feasible,
        key=lambda row: (
            float(row["validation_global_relative_l2"]),
            float(row[cost_key]),
            row["option_id"],
        ),
    )


def _matched_record(
    case_rows: list[dict[str, Any]],
    method: str,
    budget_type: str,
    budget_level: str,
    budget_limit: float,
    cost_key: str,
) -> dict[str, Any]:
    selected = _select_lowest_validation(case_rows, method, cost_key, budget_limit)
    base = {
        "case_id": case_rows[0]["case_id"],
        "teacher_regime": case_rows[0]["teacher_regime"],
        "seed": case_rows[0]["seed"],
        "calibration_size": case_rows[0]["calibration_size"],
        "budget_type": budget_type,
        "budget_level": budget_level,
        "budget_limit": budget_limit,
        "method": method,
        "status": "ok" if selected else "no_option_under_budget",
        "option_id": selected["option_id"] if selected else "",
    }
    if not selected:
        return base
    return {
        **base,
        **{
            key: selected.get(key)
            for key in (
                "unique_retained_neurons",
                "physical_neuron_copies",
                "serialized_model_bytes",
                "estimated_sparse_work_per_input",
                "validation_global_relative_l2",
                "id_global_relative_l2",
                "ood_global_relative_l2",
                "inference_microseconds_per_input",
            )
        },
    }


def build_matched_rows(model_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in model_rows:
        grouped.setdefault(row["case_id"], []).append(row)
    methods = ("M0", "M1", "M2", "M3", "M4", "M5")
    result: list[dict[str, Any]] = []
    for case_rows in grouped.values():
        for cap in MATCHED_NEURON_CAPS:
            for method in methods:
                result.append(
                    _matched_record(
                        case_rows,
                        method,
                        "distinct_neurons",
                        f"cap_{cap}",
                        float(cap),
                        "unique_retained_neurons",
                    )
                )
        for cost_key, budget_type in (
            ("serialized_model_bytes", "serialized_bytes"),
            ("estimated_sparse_work_per_input", "estimated_work"),
        ):
            for level, quantile in MATCHED_COST_QUANTILES:
                method_quantiles = []
                for method in ("M0", "M1", "M2", "M3", "M4", "M5"):
                    costs = [
                        float(row[cost_key])
                        for row in case_rows
                        if row["method"] == method
                        and row["status"] == "ok"
                        and row[cost_key] is not None
                    ]
                    if costs:
                        method_quantiles.append(float(np.quantile(costs, quantile)))
                limit = float(np.median(method_quantiles))
                for method in methods:
                    result.append(
                        _matched_record(
                            case_rows,
                            method,
                            budget_type,
                            level,
                            limit,
                            cost_key,
                        )
                    )
        for tolerance in MATCHED_TOLERANCES:
            level = f"tol_{tolerance:g}"
            for method in methods:
                feasible = [
                    row
                    for row in case_rows
                    if row["method"] == method
                    and row["status"] == "ok"
                    and float(row["validation_global_relative_l2"]) <= tolerance
                ]
                selected = (
                    min(
                        feasible,
                        key=lambda row: (
                            float(row["serialized_model_bytes"]),
                            float(row["estimated_sparse_work_per_input"]),
                            float(row["validation_global_relative_l2"]),
                        ),
                    )
                    if feasible
                    else None
                )
                record = {
                    "case_id": case_rows[0]["case_id"],
                    "teacher_regime": case_rows[0]["teacher_regime"],
                    "seed": case_rows[0]["seed"],
                    "calibration_size": case_rows[0]["calibration_size"],
                    "budget_type": "validation_tolerance",
                    "budget_level": level,
                    "budget_limit": tolerance,
                    "method": method,
                    "status": "ok" if selected else "no_option_under_tolerance",
                    "option_id": selected["option_id"] if selected else "",
                }
                if selected:
                    record.update(
                        {
                            key: selected.get(key)
                            for key in (
                                "unique_retained_neurons",
                                "physical_neuron_copies",
                                "serialized_model_bytes",
                                "estimated_sparse_work_per_input",
                                "validation_global_relative_l2",
                                "id_global_relative_l2",
                                "ood_global_relative_l2",
                                "inference_microseconds_per_input",
                            )
                        }
                    )
                result.append(record)
    return result


def paired_comparisons(matched_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for row in matched_rows:
        if row["status"] != "ok":
            continue
        key = (row["case_id"], row["budget_type"], row["budget_level"])
        grouped.setdefault(key, {})[row["method"]] = row
    outcomes: dict[tuple[str, str, str, str, str, str], list[int]] = {}
    for (_, budget_type, budget_level), methods in grouped.items():
        if len(methods) < 2:
            continue
        regime = next(iter(methods.values()))["teacher_regime"]
        for left_index, left_method in enumerate(sorted(methods)):
            for right_method in sorted(methods)[left_index + 1 :]:
                for distribution, metric_key in (
                    ("in_distribution", "id_global_relative_l2"),
                    ("out_of_distribution", "ood_global_relative_l2"),
                ):
                    left_error = float(methods[left_method][metric_key])
                    right_error = float(methods[right_method][metric_key])
                    if math.isclose(
                        left_error, right_error, rel_tol=1e-12, abs_tol=1e-15
                    ):
                        outcome = 0
                    else:
                        outcome = 1 if left_error < right_error else -1
                    key = (
                        regime,
                        budget_type,
                        budget_level,
                        distribution,
                        left_method,
                        right_method,
                    )
                    outcomes.setdefault(key, []).append(outcome)
    summary = []
    for key, values in sorted(outcomes.items()):
        wins = values.count(1)
        ties = values.count(0)
        losses = values.count(-1)
        summary.append(
            {
                "teacher_regime": key[0],
                "budget_type": key[1],
                "budget_level": key[2],
                "distribution": key[3],
                "method": key[4],
                "baseline": key[5],
                "paired_count": len(values),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "win_rate": wins / len(values) if values else None,
            }
        )
    return summary


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    x_rank = _average_ranks(np.asarray(x, dtype=np.float64))
    y_rank = _average_ranks(np.asarray(y, dtype=np.float64))
    if np.std(x_rank) == 0.0 or np.std(y_rank) == 0.0:
        return None
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def rank_difficulty_correlations(
    diagnostics: list[dict[str, Any]], model_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    ranks = {row["case_id"]: float(row["effective_rank"]) for row in diagnostics}
    errors = {
        row["case_id"]: float(row["id_global_relative_l2"])
        for row in model_rows
        if row["method"] == "M4"
        and row["requested_keep_count"] == 12
        and row["status"] == "ok"
    }
    result = []
    for regime in (*TEACHER_REGIMES, "all"):
        ids = [
            key
            for key in ranks
            if key in errors and (regime == "all" or key.startswith(f"{regime}_"))
        ]
        result.append(
            {
                "teacher_regime": regime,
                "n_cases": len(ids),
                "activation_effective_rank_vs_m4_50pct_id_error_spearman": _spearman(
                    [ranks[key] for key in ids], [errors[key] for key in ids]
                ),
            }
        )
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows available for {path.name}")
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def _model_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for regime in TEACHER_REGIMES:
        for method in ("M0", "M1", "M2", "M3", "M4", "M5"):
            subset = [
                row
                for row in rows
                if row["teacher_regime"] == regime
                and row["method"] == method
                and row["status"] == "ok"
            ]
            if not subset:
                continue
            result.append(
                {
                    "teacher_regime": regime,
                    "method": method,
                    "candidate_count": len(subset),
                    "median_id_global_relative_l2": float(
                        np.median([row["id_global_relative_l2"] for row in subset])
                    ),
                    "median_ood_global_relative_l2": float(
                        np.median([row["ood_global_relative_l2"] for row in subset])
                    ),
                    "median_sparse_serialized_bytes": float(
                        np.median([row["sparse_serialized_bytes"] for row in subset])
                    ),
                    "median_inference_microseconds_per_input": float(
                        np.median(
                            [row["inference_microseconds_per_input"] for row in subset]
                        )
                    ),
                }
            )
    return result


def _save_plots(
    output_dir: Path,
    model_rows: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    colors = {
        "M0": "#222222",
        "M1": "#1f77b4",
        "M2": "#ff7f0e",
        "M3": "#2ca02c",
        "M4": "#d62728",
        "M5": "#9467bd",
    }
    valid = [row for row in model_rows if row["status"] == "ok"]

    def save(fig: Any, name: str) -> None:
        path = figure_dir / name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(path.relative_to(ROOT).as_posix())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, regime in zip(axes, TEACHER_REGIMES, strict=True):
        for method in ("M0", "M1", "M2", "M3", "M4", "M5"):
            subset = [
                row
                for row in valid
                if row["teacher_regime"] == regime and row["method"] == method
            ]
            grouped: dict[int, list[dict[str, Any]]] = {}
            for row in subset:
                grouped.setdefault(row["requested_keep_count"], []).append(row)
            points = []
            for group in grouped.values():
                points.append(
                    (
                        float(np.median([r["unique_retained_neurons"] for r in group])),
                        float(np.median([r["id_global_relative_l2"] for r in group])),
                    )
                )
            points.sort()
            if points:
                axis.plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="o",
                    color=colors[method],
                    label=method,
                )
        axis.set_yscale("log")
        axis.set_title(regime.replace("_", " "))
        axis.set_xlabel("Distinct original neurons retained (median)")
        axis.set_ylabel("In-distribution relative L2 error (median)")
    axes[-1].legend()
    fig.suptitle("Reconstruction error versus retained neurons")
    save(fig, "e05_error_vs_retained_neurons.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, regime in zip(axes, TEACHER_REGIMES, strict=True):
        for method in ("M0", "M1", "M2", "M3", "M4", "M5"):
            subset = [
                row
                for row in valid
                if row["teacher_regime"] == regime and row["method"] == method
            ]
            axis.scatter(
                [row["serialized_model_bytes"] for row in subset],
                [row["id_global_relative_l2"] for row in subset],
                s=12,
                alpha=0.35,
                color=colors[method],
                label=method,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(regime.replace("_", " "))
        axis.set_xlabel("Deployable serialized bytes")
        axis.set_ylabel("In-distribution relative L2 error")
    axes[-1].legend()
    fig.suptitle("Reconstruction error versus serialized model size")
    save(fig, "e05_error_vs_serialized_size.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, regime in zip(axes, TEACHER_REGIMES, strict=True):
        for method in ("M0", "M1", "M2", "M3", "M4", "M5"):
            subset = [
                row
                for row in valid
                if row["teacher_regime"] == regime and row["method"] == method
            ]
            axis.scatter(
                [row["estimated_sparse_work_per_input"] for row in subset],
                [row["id_global_relative_l2"] for row in subset],
                s=12,
                alpha=0.35,
                color=colors[method],
                label=method,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(regime.replace("_", " "))
        axis.set_xlabel("Activation + estimated sparse MACs / input")
        axis.set_ylabel("In-distribution relative L2 error")
    axes[-1].legend()
    fig.suptitle("Reconstruction error versus estimated arithmetic")
    save(fig, "e05_error_vs_estimated_arithmetic.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, regime in zip(axes, TEACHER_REGIMES, strict=True):
        for method in ("M0", "M1", "M2", "M3", "M4", "M5"):
            subset = [
                row
                for row in valid
                if row["teacher_regime"] == regime and row["method"] == method
            ]
            grouped = {}
            for row in subset:
                grouped.setdefault(row["option_id"], []).append(row)
            points = []
            for group in grouped.values():
                points.append(
                    (
                        float(np.median([r["serialized_model_bytes"] for r in group])),
                        float(np.median([r["id_global_relative_l2"] for r in group])),
                    )
                )
            points.sort()
            frontier = []
            best_error = math.inf
            for x_value, y_value in points:
                if y_value < best_error:
                    frontier.append((x_value, y_value))
                    best_error = y_value
            if frontier:
                axis.plot(
                    [point[0] for point in frontier],
                    [point[1] for point in frontier],
                    marker="o",
                    color=colors[method],
                    label=method,
                )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(regime.replace("_", " "))
        axis.set_xlabel("Deployable serialized bytes")
        axis.set_ylabel("In-distribution relative L2 error")
    axes[-1].legend()
    fig.suptitle("Empirical Pareto frontiers by teacher regime")
    save(fig, "e05_pareto_frontiers.png")

    fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for regime in TEACHER_REGIMES:
        spectra = [
            np.asarray(json.loads(row["singular_values_json"]), dtype=np.float64)
            for row in diagnostics
            if row["teacher_regime"] == regime
            and row["calibration_size"] == max(CALIBRATION_SIZES)
        ]
        if spectra:
            normalized = np.stack([values / values[0] for values in spectra], axis=0)
            axis.plot(
                np.arange(1, HIDDEN_DIM + 1),
                np.median(normalized, axis=0),
                marker="o",
                label=regime.replace("_", " "),
            )
    axis.set_yscale("log")
    axis.set_xlabel("Singular-value index")
    axis.set_ylabel("Median singular value / leading singular value")
    axis.set_title("Calibration activation spectra (N=2048)")
    axis.legend()
    save(fig, "e05_activation_singular_spectra.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, regime in zip(axes, TEACHER_REGIMES, strict=True):
        for method in ("M0", "M1", "M2", "M3", "M4", "M5"):
            subset = [
                row
                for row in valid
                if row["teacher_regime"] == regime and row["method"] == method
            ]
            grouped = {}
            for row in subset:
                grouped.setdefault(row["option_id"], []).append(row)
            points = [
                (
                    float(np.median([r["id_global_relative_l2"] for r in group])),
                    float(np.median([r["ood_global_relative_l2"] for r in group])),
                )
                for group in grouped.values()
            ]
            if points:
                axis.scatter(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    color=colors[method],
                    label=method,
                )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(regime.replace("_", " "))
        axis.set_xlabel("In-distribution relative L2 error")
        axis.set_ylabel("OOD relative L2 error")
    axes[-1].legend()
    fig.suptitle("In-distribution versus out-of-distribution reconstruction")
    save(fig, "e05_id_vs_ood.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, regime in zip(axes, TEACHER_REGIMES, strict=True):
        for method in ("M0", "M1", "M2", "M3", "M4", "M5"):
            subset = [
                row
                for row in valid
                if row["teacher_regime"] == regime and row["method"] == method
            ]
            grouped: dict[str, list[dict[str, Any]]] = {}
            for row in subset:
                grouped.setdefault(row["option_id"], []).append(row)
            points = []
            for group in grouped.values():
                points.append(
                    (
                        float(np.median([r["physical_neuron_copies"] for r in group])),
                        float(
                            np.median(
                                [r["inference_microseconds_per_input"] for r in group]
                            )
                        ),
                    )
                )
            points.sort()
            if points:
                axis.plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="o",
                    color=colors[method],
                    label=method,
                )
        axis.set_xlabel("Physical hidden units in dense execution graph (median)")
        axis.set_ylabel("Dense PyTorch CPU microseconds / input (median)")
        axis.set_title(regime.replace("_", " "))
    axes[-1].legend()
    fig.suptitle("Measured CPU inference time versus retained neuron count")
    save(fig, "e05_inference_time_vs_neurons.png")
    return written


def smoke_test() -> dict[str, Any]:
    torch.set_num_threads(1)
    inputs = make_input_splits(seed=0)
    calibration = inputs["calibration"][:128]
    total_candidates = 0
    diagnostic: dict[str, Any] | None = None
    teacher_prediction: np.ndarray | None = None
    candidate_by_key: dict[tuple[str, int], Candidate] = {}
    for regime in TEACHER_REGIMES:
        teacher, _ = build_teacher(regime, seed=0)
        candidates, current_diagnostic = fit_candidates(
            teacher, calibration, regime, 0, 128
        )
        total_candidates += len(candidates)
        for candidate in candidates:
            prediction = _predict_numpy(candidate.model, inputs["ood_test"][:64])
            if not np.isfinite(prediction).all():
                raise AssertionError(
                    f"Nonfinite smoke prediction for {regime}/{candidate.method}"
                )
        if regime == "T1_random":
            diagnostic = current_diagnostic
            candidate_by_key = {
                (row.method, row.requested_keep_count): row for row in candidates
            }
            all_neurons = _compact_shared(
                teacher_arrays(teacher),
                tuple(range(HIDDEN_DIM)),
                teacher.l2.weight.detach().cpu().numpy().T.copy(),
            )
            teacher_prediction = _predict_numpy(teacher, inputs["id_test"][:32])
            compact_prediction = _predict_numpy(all_neurons, inputs["id_test"][:32])
            np.testing.assert_allclose(
                compact_prediction, teacher_prediction, rtol=1e-12, atol=1e-12
            )
            for keep_count in KEEP_COUNTS:
                independent = candidate_by_key[("M2", keep_count)]
                deduplicated = candidate_by_key[("M3", keep_count)]
                np.testing.assert_allclose(
                    _predict_numpy(independent.model, inputs["id_test"][:32]),
                    _predict_numpy(deduplicated.model, inputs["id_test"][:32]),
                    rtol=1e-12,
                    atol=1e-12,
                )
        del teacher
    if diagnostic is None or teacher_prediction is None:
        raise AssertionError("T1 smoke controls did not execute")
    exported = candidate_by_key[("M4", 12)].model.export_arrays()
    reloaded = compact_from_arrays(exported)
    np.testing.assert_allclose(
        _predict_numpy(reloaded, inputs["id_test"][:32]),
        _predict_numpy(candidate_by_key[("M4", 12)].model, inputs["id_test"][:32]),
        rtol=1e-14,
        atol=1e-14,
    )
    return {
        "status": "passed",
        "teacher_output_shape": list(teacher_prediction.shape),
        "teacher_regimes_tested": list(TEACHER_REGIMES),
        "candidate_count": total_candidates,
        "effective_activation_rank": diagnostic["effective_rank"],
        "all_hidden_exact": True,
        "m2_m3_equivalent": True,
        "compact_export_round_trip": True,
    }


def run_experiment(output_dir: Path = RESULTS) -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(1)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    export_arrays: dict[str, np.ndarray] = {}
    export_index: list[dict[str, Any]] = []
    training_losses: dict[str, float | None] = {}

    for regime_index, regime in enumerate(TEACHER_REGIMES):
        for seed in SEEDS:
            teacher, training_mse = build_teacher(regime, seed)
            training_losses[f"{regime}_seed{seed}"] = training_mse
            input_splits = make_input_splits(seed)
            target_splits = {
                key: _predict_numpy(teacher, values)
                for key, values in input_splits.items()
                if key != "calibration"
            }
            for calibration_size in CALIBRATION_SIZES:
                calibration_x = input_splits["calibration"][:calibration_size]
                candidates, diagnostic = fit_candidates(
                    teacher, calibration_x, regime, seed, calibration_size
                )
                diagnostic["teacher_training_mse"] = training_mse
                diagnostics.append(diagnostic)
                case_id = f"{regime}_seed{seed}_n{calibration_size}"
                calibration_targets = _predict_numpy(teacher, calibration_x)
                diagnostic["calibration_target_rms"] = float(
                    np.sqrt(np.mean(np.square(calibration_targets)))
                )
                for candidate in candidates:
                    row = _candidate_record(
                        case_id,
                        regime,
                        seed,
                        calibration_size,
                        candidate,
                        target_splits,
                        input_splits,
                        benchmark=True,
                    )
                    if row["status"] != "ok":
                        raise FloatingPointError(
                            f"Invalid E05 prediction for {case_id}/{candidate.method}/"
                            f"{candidate.option_id}: {row['status']}"
                        )
                    model_rows.append(row)
                    if candidate.method != "M0":
                        prefix = f"{case_id}__{candidate.method}__{candidate.option_id}"
                        for (
                            array_name,
                            array,
                        ) in candidate.model.export_arrays().items():
                            export_arrays[f"{prefix}__{array_name}"] = array
                        export_index.append(
                            {
                                "case_id": case_id,
                                "teacher_regime": regime,
                                "seed": seed,
                                "calibration_size": calibration_size,
                                "method": candidate.method,
                                "option_id": candidate.option_id,
                                "array_prefix": prefix,
                                "unique_retained_neurons": row[
                                    "unique_retained_neurons"
                                ],
                                "physical_neuron_copies": row["physical_neuron_copies"],
                                "serialized_model_bytes": row["serialized_model_bytes"],
                            }
                        )
            del teacher

    matched_rows = build_matched_rows(model_rows)
    paired_rows = paired_comparisons(matched_rows)
    rank_correlations = rank_difficulty_correlations(diagnostics, model_rows)
    figures = _save_plots(output_dir, model_rows, diagnostics)
    _write_csv(output_dir / "e05_model_results.csv", model_rows)
    _write_csv(output_dir / "e05_matched_budgets.csv", matched_rows)
    _write_csv(output_dir / "e05_paired_comparisons.csv", paired_rows)
    _write_csv(output_dir / "e05_teacher_diagnostics.csv", diagnostics)
    _write_csv(output_dir / "e05_compact_model_index.csv", export_index)
    np.savez_compressed(output_dir / "e05_compact_models.npz", **export_arrays)

    runtime = time.perf_counter() - started
    summary = {
        "experiment": "E05",
        "runtime_seconds": runtime,
        "teacher_count": len(TEACHER_REGIMES) * len(SEEDS),
        "case_count": len(TEACHER_REGIMES) * len(SEEDS) * len(CALIBRATION_SIZES),
        "model_option_count": len(model_rows),
        "matched_budget_record_count": len(matched_rows),
        "paired_comparison_summary_count": len(paired_rows),
        "diagnostic_record_count": len(diagnostics),
        "model_summary": _model_summary(model_rows),
        "activation_rank_difficulty_spearman": rank_correlations,
        "teacher_training_mse": training_losses,
        "figure_files": figures,
    }
    _write_json(output_dir / "e05_results.json", summary)
    metadata = {
        "experiment": "E05",
        "dtype": "float64",
        "device": "cpu",
        "runtime_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "input_dim": INPUT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "output_dim": OUTPUT_DIM,
        "activation": "repository exact GELU: x * (1 + erf(x / sqrt(2))) / 2",
        "teacher_regimes": list(TEACHER_REGIMES),
        "seeds": list(SEEDS),
        "calibration_sizes": list(CALIBRATION_SIZES),
        "target_keep_counts": list(KEEP_COUNTS),
        "independent_omp_keep_counts": list(INDEPENDENT_KEEP_COUNTS),
        "matched_neuron_caps": list(MATCHED_NEURON_CAPS),
        "matched_cost_quantiles": {
            level: quantile for level, quantile in MATCHED_COST_QUANTILES
        },
        "matched_tolerances": list(MATCHED_TOLERANCES),
        "input_distributions": {
            "calibration_validation_interpolation_test": "Uniform([-1,1]^4)",
            "ood_test": f"Uniform([{-OOD_SCALE:g},{OOD_SCALE:g}]^4)",
            "validation_size": VALIDATION_SIZE,
            "test_size": TEST_SIZE,
        },
        "training": {
            "fixed_sample_size": TRAINING_SIZE,
            "steps": TRAINING_STEPS,
            "optimizer": "Adam",
            "learning_rate": TRAINING_LEARNING_RATE,
            "task": "three fixed analytic multivariate outputs; protocol specifies formulas",
        },
        "clustered_teacher_perturbation_std": WEIGHT_CLUSTER_NOISE,
        "rank_relative_tolerance": RANK_RELATIVE_TOLERANCE,
        "zero_output_relative_tolerance": ZERO_OUTPUT_RELATIVE_TOLERANCE,
        "benchmark": {
            "warmups": BENCHMARK_WARMUPS,
            "repeats": BENCHMARK_REPEATS,
            "batch_size": TEST_SIZE,
            "torch_cpu_threads": 1,
            "sparse_execution": "dense PyTorch ops; sparse costs are theoretical",
        },
        "serialization": {
            "float64_bytes": FLOAT_BYTES,
            "int32_index_bytes": INDEX_BYTES,
            "header_bytes": MODEL_HEADER_BYTES,
            "selected_size": "minimum of explicitly counted dense and COO sparse encodings",
        },
        "counts": {
            "case_count": summary["case_count"],
            "model_option_count": len(model_rows),
            "matched_budget_record_count": len(matched_rows),
            "paired_comparison_summary_count": len(paired_rows),
            "diagnostic_record_count": len(diagnostics),
        },
        "runtime_seconds": runtime,
        "figure_files": figures,
    }
    _write_json(output_dir / "e05_metadata.json", metadata)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run bounded checks")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS,
        help="directory under the repository for output artifacts",
    )
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(smoke_test(), indent=2, allow_nan=False))
    else:
        try:
            output_dir = resolve_output_dir(args.output_dir)
        except ValueError as error:
            parser.error(str(error))
        summary = run_experiment(output_dir)
        print(
            json.dumps(
                {
                    "experiment": summary["experiment"],
                    "runtime_seconds": summary["runtime_seconds"],
                    "case_count": summary["case_count"],
                    "model_option_count": summary["model_option_count"],
                    "figure_files": summary["figure_files"],
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
