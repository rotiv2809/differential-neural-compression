# Experiments

Use separate config files for each run. Record baseline, budget, seed, data split, hardware and output path in results/manifest.csv. Initial directories are placeholders, not executed results.

## E01: analytical signatures and numerical stability

From the repository root, run:

```bash
python -m pytest tests/test_e01_analytical_signatures.py
python experiments/synthetic/e01_analytical_signatures.py
```

The deterministic float64 CPU sweep records every `(q, B/A, noise model, sigma,
seed, n)` result in `results/tables/e01_results.csv`, writes run metadata to
`results/e01_metadata.json`, and generates figures under `results/figures/`.
The report is `experiments/synthetic/e01_report.md`. No neural compression or
later experiment is part of E01.
