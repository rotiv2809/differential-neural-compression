"""Recompute independent E04 paired comparisons from the original matched-budget CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "results" / "e04_matched_budgets.csv"
PAIR_KEYS = ("case_id", "noise_sigma", "budget_type", "budget_level")
REL_TOL = 1e-12
ABS_TOL = 1e-15


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pair_rows(
    rows: Iterable[dict[str, str]],
) -> dict[tuple[str, ...], dict[str, dict[str, str]]]:
    grouped: dict[tuple[str, ...], dict[str, dict[str, str]]] = defaultdict(dict)
    duplicates: list[tuple[str, ...]] = []
    for row in rows:
        key = tuple(row[name] for name in PAIR_KEYS)
        method = row["method"]
        if method in grouped[key]:
            duplicates.append(key + (method,))
        grouped[key][method] = row
    if duplicates:
        raise ValueError(f"duplicate method rows: {duplicates[:10]}")
    return dict(grouped)


def compare(
    paired: dict[tuple[str, ...], dict[str, dict[str, str]]],
    method_a: str,
    method_b: str,
) -> dict[str, int]:
    wins = losses = ties = invalid = 0
    for method_rows in paired.values():
        row_a = method_rows.get(method_a)
        row_b = method_rows.get(method_b)
        if row_a is None or row_b is None:
            invalid += 1
            continue
        if row_a["status"] != "ok" or row_b["status"] != "ok":
            invalid += 1
            continue
        try:
            value_a = float(row_a["test_global_relative_l2"])
            value_b = float(row_b["test_global_relative_l2"])
        except (TypeError, ValueError):
            invalid += 1
            continue
        if not math.isfinite(value_a) or not math.isfinite(value_b):
            invalid += 1
            continue
        if math.isclose(value_a, value_b, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            ties += 1
        elif value_a < value_b:
            wins += 1
        else:
            losses += 1
    return {"wins": wins, "losses": losses, "ties": ties, "invalid": invalid}


def audit(csv_path: Path) -> dict[str, object]:
    rows = read_rows(csv_path)
    paired = pair_rows(rows)

    budget_counts: dict[tuple[str, str], int] = defaultdict(int)
    limit_errors: list[tuple[str, str, str, str]] = []
    for row in rows:
        if row["budget_type"] not in ("serialized_bytes", "evaluation_work"):
            continue
        if row["budget_level"] not in ("Q25", "Q50", "Q75"):
            continue
        budget_counts[(row["budget_type"], row["budget_level"])] += 1
        if row["status"] == "ok":
            limit = float(row["budget_limit"])
            actual = float(row["actual_cost"])
            if actual > limit + 1e-12:
                limit_errors.append(
                    (
                        row["budget_type"],
                        row["budget_level"],
                        row["method"],
                        row["case_id"],
                    )
                )

    if limit_errors:
        raise ValueError(f"matched-budget limit violations: {limit_errors[:10]}")

    pair_results: dict[str, dict[str, object]] = {}
    for budget_type in ("serialized_bytes", "evaluation_work"):
        for level in ("Q25", "Q50", "Q75"):
            filtered = {
                key: method_rows
                for key, method_rows in paired.items()
                if key[2] == budget_type and key[3] == level
            }
            pair_results[f"{budget_type}/{level}"] = {
                "B2_vs_B0": compare(filtered, "B2", "B0"),
                "B2_vs_B1": compare(filtered, "B2", "B1"),
                "B3_vs_B0": compare(filtered, "B3", "B0"),
                "B3_vs_B1": compare(filtered, "B3", "B1"),
            }

    q50 = {
        key: method_rows
        for key, method_rows in paired.items()
        if key[2] == "serialized_bytes" and key[3] == "Q50"
    }
    strata: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    for regime in ("A1_complete", "A2_partial", "A3_none", "A4_similar"):
        strata[regime] = {}
        for condition in ("in_dictionary", "off_grid"):
            selected = {
                key: method_rows
                for key, method_rows in q50.items()
                if method_rows.get("B2", {}).get("regime") == regime
                and method_rows.get("B2", {}).get("dictionary_condition") == condition
            }
            strata[regime][condition] = {
                "B2_vs_B0": compare(selected, "B2", "B0"),
                "B2_vs_B1": compare(selected, "B2", "B1"),
                "B3_vs_B0": compare(selected, "B3", "B0"),
                "B3_vs_B1": compare(selected, "B3", "B1"),
            }

    return {
        "source": str(csv_path),
        "row_count": len(rows),
        "pair_count": len(paired),
        "rel_tol": REL_TOL,
        "abs_tol": ABS_TOL,
        "budget_counts": {
            f"{key[0]}/{key[1]}": value for key, value in sorted(budget_counts.items())
        },
        "pairs": pair_results,
        "q50_serialized_strata": strata,
        "q50_serialized_B1_a1_a3": sum(
            strata[name][condition]["B2_vs_B1"]["wins"]
            for name in ("A1_complete", "A2_partial", "A3_none")
            for condition in ("in_dictionary", "off_grid")
        ),
        "q50_serialized_B1_a4": sum(
            strata["A4_similar"][condition]["B2_vs_B1"]["wins"]
            for condition in ("in_dictionary", "off_grid")
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    csv_path = args.csv.resolve()
    print(json.dumps(audit(csv_path), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
