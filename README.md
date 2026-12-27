# Differential Neural Compression

**A reproducible investigation of derivative-aware neural network compression, numerical reconstruction and CPU/GPU performance.**

This repository is both a scientific research record and a reference implementation developed to understand what local derivative information can (and cannot) contribute to neural compression. It is not a claim of a novel or state-of-the-art compression method.

## Start here

1. [Development roadmap](docs/00_roadmap.md) — the working plan and acceptance criteria for each milestone.
2. [Research trajectory](docs/01_research_trajectory.md) — from exponential line search to neural compression and falsification experiments.
3. [Mathematical foundations](docs/02_mathematical_foundations.md) — notation, jets, signatures and reconstruction.
4. [Methods](docs/03_methods.md) — implementation responsibilities and mathematical objectives.
5. [Experimental protocol](docs/04_experimental_protocol.md) — fair comparison, calibration, validation and test.
6. [Results and limitations](docs/05_results_and_limitations.md) — reported historical findings, not new reproductions.
7. [Reproducibility](docs/06_reproducibility.md), [references](docs/references.md) and [provenance](docs/provenance.md).

## Research question

At a fixed model size, data budget and compute budget, can genuine derivative information improve the reconstruction of a structurally compressed neural layer beyond fairly tuned value-only methods?

Secondary questions:
- Can derivative signatures characterize and approximate functions efficiently?
- Which benefits survive matched regularization, optimizer settings and compute?
- Which operations are worth optimizing at the CPU/GPU kernel level?

## Development progress

The project begins with a repository scaffold. The environment is reported as configured by the author; dependency and GPU checks still need to be recorded. Algorithm modules are intentionally incomplete.

| Milestone | Status |
| --- | --- |
| 1. Environment and repository | Setup reported; smoke-test evidence pending |
| 2. Analytic activation derivatives | Next |
| 3. Automatic differentiation and tests | Planned |
| 4. Scalar signatures and reconstruction | Planned |
| 5. Small MLP compression | Planned |
| 6. 0-Jet and derivative-aware recovery | Planned |
| 7. CPU/GPU profiling | Planned |
| 8. CUDA kernel and numerical parity | Planned |
| 9. GPT-2 controlled reproduction | Planned |
| 10. Scientific report and release | Planned |

## Repository map

| Path | Responsibility |
| --- | --- |
| `src/differential_neural_compression/` | Reusable reference algorithms |
| `cuda/` | GPU kernels and bindings, after profiling |
| `tests/` | Numerical correctness and regression tests |
| `notebooks/` | Interactive mathematical demonstrations |
| `experiments/` | Repeatable experiment entry points and configurations |
| `results/` | Curated figures, tables and provenance manifest |
| `docs/` | Theory, protocol, roadmap and conclusions |
| `archive/` | Historical experiments and independent audits |
| `.github/workflows/` | CPU continuous integration |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

Install PyTorch in the existing environment with the build appropriate for the actual machine and driver, then verify CUDA support before GPU experiments. Record the chosen dependency versions in each run. See [reproducibility](docs/06_reproducibility.md). No GPU is required for the initial import test.

## Workflow

Define the hypothesis and success criterion; implement the reference version; test numerical correctness; run an experiment; register the configuration and results; interpret limitations; then optimize the measured bottleneck. A notebook is a demonstration, not the canonical implementation.

## Historical evidence and limitations

Previous AI-assisted exploratory reports suggest that the regularized value-only baseline explained much of the apparent Jet-Dense advantage. First-order derivatives showed modest benefits at some tested boundary layers, while orders two and three did not show consistent incremental gains after controls. These findings remain historical, unverified in this repository, and motivate the reproduction rather than establish novelty.

## Authorship and citation

The goal is to distinguish personally written and understood reference implementations from AI-assisted experiments and documentation. See [provenance](docs/provenance.md) and `CITATION.cff`. A distribution license has not yet been selected.
