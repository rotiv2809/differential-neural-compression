# Experiments

For each run, record the baseline, budget, seed, data split, hardware and
output path in `results/manifest.csv`. E01 and E02 below are completed scalar
experiments with saved runs; other experiment directories may remain
placeholders.

## E01: analytical signatures and numerical stability

From the repository root, run:

```bash
python -m pytest tests/test_e01_analytical_signatures.py
python experiments/synthetic/e01_analytical_signatures.py
```

The deterministic float64 CPU sweep records every `(q, B/A, noise model, sigma,
seed, n)` result in `results/tables/e01_results.csv`, writes run metadata to
`results/e01_metadata.json`, and generates figures under `results/figures/`.
The [technical report](synthetic/e01_report.md) remains the execution record;
the [scientific analysis](synthetic/e01_scientific_analysis.md) gives its
verdict and limitations. No neural compression or later experiment is part of
E01.

## E02: spectral versus signature identification

From the repository root, run:

```bash
python -m pytest tests/test_e02_spectral_identification.py
python experiments/synthetic/e02_spectral_identification.py
```

The runner reuses E01's deterministic noise generation. It writes all
method/configuration records and grouped summaries to
`results/tables/e02_results.csv` and `results/tables/e02_summary.csv`, run
metadata to `results/e02_metadata.json`, and comparative plots under
`results/figures/e02_*.png`. See the [technical
report](synthetic/e02_report.md), [diagnostic audit](synthetic/e02_audit_report.md),
and [scientific analysis](synthetic/e02_scientific_analysis.md) for the
protocol, results, audit and final verdict. To regenerate figures after plot-only
changes without re-running estimators, use:

```bash
python experiments/synthetic/e02_spectral_identification.py --plots-only
```
