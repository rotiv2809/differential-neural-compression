# Differential Neural Compression — Research Log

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
