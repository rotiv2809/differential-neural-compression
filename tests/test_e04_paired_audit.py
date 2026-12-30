import csv
from pathlib import Path

import pytest

from experiments.synthetic.e04_paired_audit import audit, compare, pair_rows

ROOT = Path(__file__).resolve().parents[1]


def test_original_e04_csv_paired_counts():
    result = audit(ROOT / "results" / "e04_matched_budgets.csv")
    pairs = result["pairs"]
    expected = {
        "serialized_bytes/Q25": (84, 227),
        "serialized_bytes/Q50": (152, 206),
        "serialized_bytes/Q75": (168, 187),
        "evaluation_work/Q25": (234, 96),
        "evaluation_work/Q50": (259, 227),
        "evaluation_work/Q75": (309, 223),
    }
    for budget, (b2_b0, b2_b1) in expected.items():
        assert pairs[budget]["B2_vs_B0"]["wins"] == b2_b0
        assert pairs[budget]["B2_vs_B1"]["wins"] == b2_b1

    q50 = pairs["serialized_bytes/Q50"]["B2_vs_B1"]
    assert q50 == {"wins": 206, "losses": 334, "ties": 0, "invalid": 0}
    assert result["q50_serialized_B1_a1_a3"] == 178
    assert result["q50_serialized_B1_a4"] == 28


def test_e04_audit_rejects_duplicate_method_rows(tmp_path):
    csv_path = tmp_path / "matched.csv"
    fieldnames = [
        "case_id",
        "noise_sigma",
        "budget_type",
        "budget_level",
        "method",
        "status",
        "test_global_relative_l2",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for method in ("B0", "B0"):
            writer.writerow(
                {
                    "case_id": "case",
                    "noise_sigma": "0",
                    "budget_type": "serialized_bytes",
                    "budget_level": "Q50",
                    "method": method,
                    "status": "ok",
                    "test_global_relative_l2": "0.1",
                }
            )
    with (
        csv_path.open(newline="", encoding="utf-8") as handle,
        pytest.raises(ValueError, match="duplicate method rows"),
    ):
        pair_rows(list(csv.DictReader(handle)))


def test_e04_audit_ties_and_invalid_rows():
    paired = {
        ("a", "0", "serialized_bytes", "Q50"): {
            "B2": {
                "status": "ok",
                "test_global_relative_l2": "1.0000000000001",
            },
            "B1": {
                "status": "ok",
                "test_global_relative_l2": "1.0",
            },
            "B0": {
                "status": "no_option",
                "test_global_relative_l2": "",
            },
        }
    }
    assert compare(paired, "B2", "B1")["ties"] == 1
    invalid = compare(paired, "B2", "B0")
    assert invalid["invalid"] == 1
