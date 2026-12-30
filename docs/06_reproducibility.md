# Reproducibility

## Package and environment

Python 3.10 or newer is required. Base package installation does not download
the research stack:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,research]'
```

The research extra declares NumPy, SciPy, Matplotlib, and PyTorch. It does not
install Transformers or datasets; the current E01-E05 synthetic CPU experiments
do not require them. CUDA is optional and not needed for reproduction.

## Reference environment

The recorded E05 run used Python 3.12.3, NumPy 2.5.5,
Matplotlib 3.11.2, and PyTorch 2.13.0+cu126 on CPU. These values are
reference-environment observations, not a lockfile or a reproducibility
guarantee across operating systems and hardware. Record the actual
`python --version`, package versions, and CPU platform for subsequent runs.

Serialized-byte reports use explicit float, integer-index, and header accounting
from each experiment. They are not measured on-disk sparse files. Sparse
arithmetic counts are theoretical; dense CPU timing is hardware-specific and
does not establish sparse or GPU acceleration.

## Quick CPU reproduction

The smallest publication check is the focused E05 test and smoke run:

```bash
python -m pytest -q tests/test_e05_neural_reconstruction.py
python experiments/mlp/e05_neural_reconstruction.py --smoke
```

The full E05 sweep is also CPU-only and is intended to finish in minutes:

```bash
python experiments/mlp/e05_neural_reconstruction.py
```

It writes existing E05 filenames under `results/` and `results/figures/` rather
than modifying E01-E04 numerical artifacts.

## Full repository reproduction

From the repository root:

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python experiments/synthetic/e01_analytical_signatures.py
python experiments/synthetic/e02_spectral_identification.py
python experiments/synthetic/e03_heterogeneous_signatures.py
python experiments/synthetic/e03b_structural_similarity.py
python experiments/synthetic/e04_joint_functional_reconstruction.py
python experiments/mlp/e05_neural_reconstruction.py
```

Some runners include `--smoke` and `--plots-only` modes documented in their
protocol or report. The full procedure preserves prior result filenames and
should be reviewed for data/configuration diffs rather than used to silently
replace existing numerical records.

## Milestone 1 smoke checks

From the repository root, activate the environment already created for the project (or create one if needed):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,research]'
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

## E03 heterogeneous signatures and reconstruction

Install the project's research dependencies, then run from the repository root:

```bash
python -m pytest -q tests/test_e03_signature_families.py
python experiments/synthetic/e03_heterogeneous_signatures.py --smoke
python experiments/synthetic/e03_heterogeneous_signatures.py
python experiments/synthetic/e03_heterogeneous_signatures.py --plots-only
```

The experiment uses float64 arithmetic, fixed family bounds, observation
budgets, deterministic noise seeds and matched observations for all methods.
Full results include raw CSV, summary/complexity/marginal CSV, JSON metadata
and figures under `results/`. See the [E03 report](../experiments/synthetic/e03_report.md)
for exact measured run time, analysis and limits.

## E03-B structural descriptors and basis transfer

From the repository root, install the `research` dependencies and run:

```bash
python -m pytest -q tests/test_e03b_structural_descriptors.py
python -m ruff check experiments/synthetic/e03b_structural_similarity.py tests/test_e03b_structural_descriptors.py
python experiments/synthetic/e03b_structural_similarity.py --smoke
python experiments/synthetic/e03b_structural_similarity.py
```

The runner is deterministic, CPU-only, and float64. It writes E03-B-specific
CSV/JSON files and figures under `results/`; it does not overwrite E01, E02,
or E03 outputs. The first D0 grid, which overlapped the functional evaluation
interval, was discarded; the final D0 observations are selected from the
calibration grid. The [E03-B protocol](../experiments/synthetic/e03b_protocol.md)
records this correction, the unchanged support thresholds, and the final
interpretation. The [report](../experiments/synthetic/e03b_report.md) gives
the recorded runtime, result tables and limitations.

## E04 joint functional reconstruction

From the repository root, install the `research` dependencies and run:

```bash
python -m pytest -q tests/test_e04_joint_functional_reconstruction.py
python -m ruff check experiments/synthetic/e04_joint_functional_reconstruction.py tests/test_e04_joint_functional_reconstruction.py
python experiments/synthetic/e04_joint_functional_reconstruction.py --smoke
python experiments/synthetic/e04_joint_functional_reconstruction.py
python -m pytest -q tests/test_e04_paired_audit.py
python experiments/synthetic/e04_paired_audit.py results/e04_matched_budgets.csv
```

The reproducible CPU/float64 sweep writes E04-specific CSV/JSON results and
ten figures under `results/`, preserving the earlier experiment artifacts.
The [E04 protocol](../experiments/synthetic/e04_protocol.md) defines the
target collections, fixed dictionary, data splits, validation selection,
methods, and explicit storage/work accounting. The
[mathematical formulation](../experiments/synthetic/e04_mathematical_formulation.md)
gives the shared-complexity bounds and rank/error distinctions. Measured
results and limits are in the [E04 report](../experiments/synthetic/e04_report.md).

## E05 shared neural-layer reconstruction

With the project's `research` dependencies installed, run from the repository
root:

```bash
python -m pytest -q tests/test_e05_neural_reconstruction.py
python -m ruff check experiments/mlp/e05_neural_reconstruction.py tests/test_e05_neural_reconstruction.py
python experiments/mlp/e05_neural_reconstruction.py --smoke
python experiments/mlp/e05_neural_reconstruction.py
```

The E05 runner uses the repository's exact GELU and `TeacherMLP`, deterministic
CPU/float64 teacher/data generation, and dense PyTorch inference timing. It
writes E05-specific model/matched-budget/paired-comparison CSVs, rank
diagnostics, compact-model NPZ exports, JSON metadata, and seven figures under
`results/`; prior E01-E04 outputs are not overwritten. The
[E05 protocol](../experiments/mlp/e05_protocol.md) specifies teacher
construction, data splits, matching rules, cost accounting, and timing. The
[mathematical formulation](../experiments/mlp/e05_mathematical_formulation.md)
defines the fitted output layer, effective-rank diagnostic, and representation
costs. See the [E05 report](../experiments/mlp/e05_report.md) for measured
results and limits.
