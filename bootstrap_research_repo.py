#!/usr/bin/env python3
"""Scaffold a research repository. No existing file is overwritten."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

PACKAGE = "differential_neural_compression"
ROOT = Path.cwd().resolve()
FILES = {
    "README.md": """# Differential Neural Compression — Research Log

An exploratory study of derivative-aware function approximation, structured neural-network compression and recovery.

## Research question
When do local derivatives provide useful information beyond function values, regularization and conventional reconstruction?

## Status
Research archive and reproducibility project — not a claim of a novel or state-of-the-art method.
The original experiments must be imported and audited before their results are treated as independently reproducible.

## Start here
- [Research trajectory](docs/01_research_trajectory.md)
- [Mathematical foundations](docs/02_mathematical_foundations.md)
- [Methods](docs/03_methods.md)
- [Experimental protocol](docs/04_experimental_protocol.md)
- [Findings and limitations](docs/05_results_and_limitations.md)
- [Reproducibility](docs/06_reproducibility.md)
- [References](docs/references.md)

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

PyTorch, CPU/GPU support and CUDA experiments should be configured and documented separately.
No GPU is required for the initial scaffold.

## Authorship and provenance
This project distinguishes personally implemented reference code from AI-assisted historical experiments.
See [provenance](docs/provenance.md). The reference modules are intentionally incomplete.

## Citation and licensing
See CITATION.cff. A distribution license has not yet been selected.
""",
    ".gitignore": """__pycache__/
*.py[cod]
.venv/
venv/
.env
.env.*
!.env.example
.pytest_cache/
.ruff_cache/
.mypy_cache/
*.egg-info/
build/
dist/
.ipynb_checkpoints/
.DS_Store
checkpoints/
wandb/
runs/
data/raw/
*.pt
*.pth
*.safetensors
*.pkl
*.ckpt
*.log
""",
    "pyproject.toml": """[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "differential-neural-compression"
version = "0.1.0"
description = "Exploratory research on derivative-aware neural compression"
readme = "README.md"
requires-python = ">=3.10"
dependencies = []

[project.optional-dependencies]
dev = ["pytest>=7", "ruff"]
research = ["numpy", "scipy", "matplotlib", "torch", "transformers", "datasets"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
""",
    "CITATION.cff": """cff-version: 1.2.0
message: "If you use this research repository, please cite it and its underlying references."
title: "Differential Neural Compression: An Exploratory Research Log"
type: software
authors:
  - given-names: "Vítor Prata"
    family-names: "Zielinski"
version: 0.1.0
""",
    "docs/01_research_trajectory.md": """# Research trajectory

Document the chronological path, including changes in hypothesis:

1. Exponential fitting for line search; comparison with Armijo and Wolfe.
2. Derivative ratios, signatures, interactions and asymptotic families.
3. Structural dictionaries, kernels and multidimensional tensor extensions.
4. Neural compression and analytic recovery; GPT-2 pilot results.
5. Controlled comparisons, prior-art review and falsification of confounded claims.
6. Final derivative-isolation experiment and lessons for future research.

For each phase, record the hypothesis, implementation, experiment ID, results, limitations and what motivated the next phase. Link to evidence rather than relying on recollection.
""",
    "docs/02_mathematical_foundations.md": """# Mathematical foundations

## Local derivatives and Taylor expansions
TODO: assumptions, remainder, convergence radius, and distinction between local and global reconstruction.

## Derivative signatures
TODO: define s_n, R_n, M_n and J_n with consistent indexing; conditions for zero denominators and the complex logarithm; recurrence and stability.

## Interaction terms and kernels
TODO: distinguish nonlinear interactions in transformed signatures from linearity of the underlying function sum. State and verify any PSD kernel claims.

## Tensor and neural-layer extensions
TODO: derive directional derivatives and symmetric tensors for GELU MLPs; separate exact identities from empirical hypotheses.

## Established theory
TODO: identify prior art and provide references for mathematical objects, reconstruction and derivative-based training.
""",
    "docs/03_methods.md": """# Methods

For each method, include its objective, derivation, pseudocode, complexity, assumptions, implementation link and prior art.

- Exponential line search (historical).
- Signature families and spectral identification (historical).
- Neuron selection and structured pruning.
- Least-squares and proximal Ridge reconstruction (0-Jet).
- First-order derivative matching (1-Jet).
- Higher-order derivative matching (2/3/4-Jet).
- Analytic recovery and hybrid AdamW recovery (historical).

Distinguish a mathematical jet from the particular objective or solver used here. Do not equate every reconstruction with a new optimizer.
""",
    "docs/04_experimental_protocol.md": """# Experimental protocol

## Questions and controls
- Does the derivative objective improve over fairly tuned 0-Jet proximal Ridge?
- Is any improvement attributable to genuine tangent structure rather than Gram conditioning?
- Does an advantage survive equal parameters, calibration tokens and wall-clock budget?

## Required controls
Matched initialization, masks, data and preprocessing; separately tuned regularization; randomized derivative controls; identical model parameters; equal-time comparison; multiple seeds.

## Splits
Record document-level train/calibration, validation and final test splits. Select all hyperparameters on validation only. Never select checkpoints against the final test.

## Metrics
Report relative reconstruction error, PPL, teacher KL, parameter count, wall-clock time, hardware, precision, seeds, and variability. Distinguish locally compressed layers from complete-model compression.

## Historical experiments
Label exploratory runs separately. Do not merge metrics collected under incompatible protocols into a leaderboard.
""",
    "docs/05_results_and_limitations.md": """# Findings and limitations

## Preliminary findings to verify against original artifacts
The reported derivative-isolation study indicates that tuned 0-Jet proximal Ridge explained most of the historical Jet-Dense advantage; 1-Jet showed modest gains in the boundary layers tested, while higher orders did not consistently improve the tested setting. On the tested middle layer, equal wall-clock comparisons favored 0-Jet with additional calibration tokens.

These are provisional summaries of supplied reports, not a reproduction in this repository. Import the original configurations, results and scripts before adding quantitative conclusions.

## Negative results to document
- Independent and shared signature families under matched degrees of freedom.
- Cluster-merging compared with global selection and reconstruction.
- Derivative-order ablations and regularization controls.
- Sensitivity of earlier headline results to protocol and test selection.

## Evidence table
| Claim | Experiment/config | Baseline | Status | Limitations |
|---|---|---|---|---|
| TODO | TODO | TODO | Not yet reproduced | TODO |
""",
    "docs/06_reproducibility.md": """# Reproducibility

## Environment
Record Python, PyTorch, CUDA runtime, driver, GPU, CPU, OS, package freeze and commit hash for each run.

## Run instructions
TODO: provide one minimal CPU reproduction, then a GPU benchmark. Use deterministic seeds when possible and document exceptions.

## Artifacts
Use results/manifest.csv. Keep raw large checkpoints and corpora outside Git, with model identifiers, dataset revisions, checksums and download instructions.

## Verification
Unit tests should cover analytical derivatives vs autograd/finite differences, shape and dtype handling, objective equivalence, baseline parity and numerical stability.
Benchmark timings with warmup and device synchronization where relevant.
""",
    "docs/references.md": """# References and prior-art review

For each reference, record authors, title, year, persistent link, method, and relationship to this work.

Prioritize line search, Taylor/jet theory, Prony and Matrix Pencil, derivative-aware/Sobolev training, structured pruning, least-squares recovery, curvature-aware optimization and model compression.

TODO: Import and verify primary-source citations from the prior-art audit. Do not infer originality from naming differences.
""",
    "docs/provenance.md": """# Authorship and provenance

- `src/`: reference implementation to be developed and understood by the author.
- `experiments/`: experiment runners; record whether personally implemented, adapted or AI-assisted.
- `archive/`: historical exploratory material and audits, preserved separately from controlled evaluation.
- `results/`: artifacts linked to exact run configurations and code revisions.

Record source, date, modifications, and verification checks for imported code. Cite external algorithms and respect original licenses. Do not describe AI-generated experiments as personally coded.
""",
    "src/differential_neural_compression/__init__.py": '"""Reference implementations for the research project."""\n\n__version__ = "0.1.0"\n',
    "tests/test_import.py": '''def test_package_import():
    import differential_neural_compression

    assert differential_neural_compression.__version__
''',
    "results/manifest.csv": "run_id,commit,config_path,seed,hardware,split,metric,value,artifact_path,status\n",
    "experiments/README.md": """# Experiments

Use separate config files for each run. Record baseline, budget, seed, data split, hardware and output path in results/manifest.csv. Initial directories are placeholders, not executed results.
""",
    "archive/README.md": """# Archive

Store the original exploratory scripts and audit reports here with source and licensing information. Historical results may have confounds and are not the current validated benchmark. Avoid adding large weights, datasets and sensitive environment files.
""",
    ".github/workflows/ci.yml": """name: CPU smoke tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: python -m pip install -e '.[dev]'
      - run: python -m pytest
""",
}

for module, purpose in {
    "activations": "Activation functions and their analytic derivatives.",
    "jets": "Local values, directional derivatives and jet representations.",
    "signatures": "Signature definitions and numerically stable reconstruction.",
    "pruning": "Structured pruning and mask selection.",
    "reconstruction": "Ridge and derivative-aware reconstruction objectives.",
    "metrics": "Evaluation metrics and held-out comparisons.",
    "profiling": "CPU/GPU timing and profiling helpers.",
}.items():
    FILES[f"src/{PACKAGE}/{module}.py"] = f'"""{purpose}\n\nTODO: implement and test the reference version.\n"""\n'

for folder in (
    "experiments/synthetic", "experiments/mlp", "experiments/gpt2",
    "experiments/ablations", "experiments/configs",
    "results/tables", "results/figures", "archive/exploratory",
    "archive/audits", "cuda",
):
    FILES[f"{folder}/.gitkeep"] = ""

for name, title in (
    ("01_line_search", "Exponential line search and classical baselines"),
    ("02_signatures", "Derivative signatures and synthetic reconstruction"),
    ("03_neural_compression", "Structured compression and recovery"),
    ("04_jet_isolation", "Fair derivative-order ablation"),
):
    nb = {
        "cells": [
            {"cell_type": "markdown", "id": "intro", "metadata": {},
             "source": [f"# {title}\n", "TODO: state the hypothesis, link the protocol, implement and validate."]},
            {"cell_type": "code", "id": "code", "metadata": {},
             "execution_count": None, "outputs": [], "source": []},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    FILES[f"notebooks/{name}.ipynb"] = json.dumps(nb, indent=2) + "\n"

def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=ROOT, check=check, text=True, capture_output=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true", help="Initialize Git if this directory is not in a repository.")
    parser.add_argument("--commit", action="store_true", help="Commit only newly created scaffold files.")
    parser.add_argument("--dry-run", action="store_true", help="List planned additions, without writing or committing.")
    args = parser.parse_args()
    repo = git("rev-parse", "--show-toplevel", check=False)
    if repo.returncode == 0:
        if Path(repo.stdout.strip()).resolve() != ROOT:
            parser.error("Run from the root of the intended Git repository, not a subdirectory.")
    elif not args.init:
        parser.error("No Git repository here. Use --init only if this is the intended new repository directory.")
    print(f"Target: {ROOT}")
    # Prevent writes through symlinks, including symlinked parent directories.
    pending = []
    for name in sorted(FILES):
        dest = ROOT / name
        if any(p.is_symlink() for p in (dest, *dest.parents) if p != ROOT):
            parser.error(f"Refusing to follow symlink: {name}")
        if dest.exists():
            print(f"KEEP   {name}")
        else:
            print(f"CREATE {name}")
            pending.append(name)
    if args.dry_run:
        return
    if repo.returncode != 0:
        print(git("init").stdout.strip())
    created = []
    for name in pending:
        dest = ROOT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with dest.open("x", encoding="utf-8") as f:
                f.write(FILES[name])
            created.append(name)
        except FileExistsError:
            print(f"KEEP (created concurrently) {name}")
    if args.commit and created:
        try:
            git("add", "--", *created)
            # Path-specific commit excludes unrelated changes already staged.
            result = git("commit", "--only", "-m", "Initialize differential neural compression research repository", "--", *created)
            print(result.stdout.strip())
            print("Commit:", git("rev-parse", "--short", "HEAD").stdout.strip())
        except subprocess.CalledProcessError as e:
            print(e.stderr or e.stdout, file=sys.stderr)
            print("Files were created; Git commit failed. Review git status.", file=sys.stderr)
            sys.exit(e.returncode)
    elif args.commit:
        print("No new files to commit.")
    print(f"Created {len(created)} files. No push performed.")

if __name__ == "__main__":
    main()
