# Reproducibility

## Milestone 1 smoke checks

From the repository root, activate the environment already created for the project (or create one if needed):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

Do not replace an already configured environment unnecessarily. Check Python identity, Git revision and the device environment:

```bash
which python
python --version
git rev-parse --short HEAD
nvidia-smi
nvcc --version
g++ --version
```

After installing a PyTorch build suitable for this machine:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The version of the installed CUDA toolkit and the CUDA runtime shipped with a PyTorch build need not be identical. Record actual results; do not assume that a working nvcc guarantees a GPU-enabled PyTorch install.

## Record per run

- Git commit, config path, seed(s), model and dataset revision.
- OS, Python, package versions, PyTorch build, CPU/GPU and driver/toolkit.
- Evaluation/calibration split, context length, dtype.
- Wall-clock timing definition, warmup, repeats, memory and synchronization.
- Expected output path; retain raw metrics and clear run status.

Store deliberately curated small tables/figures in Git; keep large checkpoints, datasets, local credentials and full execution logs outside it. Give checksums or revision identifiers where permitted.

## Test discipline

Start with known analytic controls; compare reference/autograd implementations and numerical tolerances; add edge cases, shape, dtype and device coverage. Use appropriate finite-difference step sizes and monitor cancellation. Optimize after correctness is established.

## E01 analytical signatures

The isolated E01 experiment is run from the repository root with:

```bash
python -m pytest tests/test_e01_analytical_signatures.py
python experiments/synthetic/e01_analytical_signatures.py
```

It uses deterministic seeds 0 through 4 and CPU `torch.float64`. The sweep
table, metadata and generated figures are stored in the repository's `results/`
tree; protocol, interpretation and limitations are documented in
the [E01 technical report](../experiments/synthetic/e01_report.md) and
[scientific analysis](../experiments/synthetic/e01_scientific_analysis.md).

## E02 spectral identification and diagnostic audit

From the repository root, run:

```bash
python -m pytest -q tests/test_e02_spectral_identification.py
python -m experiments.synthetic.e02_spectral_identification
python -m experiments.synthetic.e02_diagnostic_audit
```

The method results, audit tables, metadata and figures are stored under
`results/`. The [E02 technical report](../experiments/synthetic/e02_report.md),
[diagnostic audit](../experiments/synthetic/e02_audit_report.md), and
[scientific analysis](../experiments/synthetic/e02_scientific_analysis.md)
retain the fixed protocol, numerical findings and limitations. These CPU
scalar experiments do not constitute a GPU or neural-compression reproduction.
