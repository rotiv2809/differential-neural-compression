# Differential Neural Compression

**A reproducible investigation of differential signatures, shared functional reconstruction, numerical limitations, and derivative-aware neural compression.**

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

## Current scientific status: E01 and E02

The completed E01 and E02 experiments are controlled scalar-model studies;
they do not benchmark neural-network compression, CUDA performance, or GPT-2.

| Experiment | Verdict |
| --- | --- |
| [E01: analytical signatures and numerical stability](experiments/synthetic/e01_scientific_analysis.md) | Analytical identities and nonsingular finite-jet reconstruction agree with the controls. Signal loss and ill-conditioning near coincident modes are confirmed. No signature-based reconstruction advantage was tested or established. |
| [E02: spectral versus signature identification](experiments/synthetic/e02_scientific_analysis.md) | Some noisy regimes favor signature NLS on selected metrics, but matched anchor-based derivative fitting is stronger in aggregate and classical spectral methods are faster. No consistent signature advantage is established. |
| E03 | Not started. |

The original [E01 report](experiments/synthetic/e01_report.md), [E02 report](experiments/synthetic/e02_report.md), [E02 diagnostic audit](experiments/synthetic/e02_audit_report.md), raw tables, metadata and figures remain the execution records. See the [consolidated results and limitations](docs/05_results_and_limitations.md) for what is and is not supported.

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

E01/E02 analyses and experiment implementations were AI-assisted. Their
scientific claims are scoped to the supplied reports, metadata and stored
results; this evidence does not establish compression superiority or scientific
novelty. See [authorship and provenance](docs/provenance.md).

## Authorship and citation

The goal is to distinguish personally written and understood reference implementations from AI-assisted experiments and documentation. See [provenance](docs/provenance.md) and `CITATION.cff`. A distribution license has not yet been selected.
