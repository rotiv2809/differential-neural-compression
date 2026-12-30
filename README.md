# Differential Signatures and Shared Functional Reconstruction: A Controlled Experimental Study

This repository is a reproducible Machine Learning research and engineering
portfolio project about local derivative representations, functional
approximation, shared dictionaries, and reconstruction of a small GELU
one-hidden-layer network.

It evaluates whether differential signatures provide information not already
available in conventional derivatives or function values. The work does not
introduce or claim a novel compression algorithm, state-of-the-art performance,
theoretical novelty, or demonstrated applicability to large language models.

## Research motivation

A derivative sequence contains more than a pointwise value: ratios and
cross-derivative combinations can expose scale-related and structural patterns.
The central question is whether these patterns are useful beyond description
and identification. In particular, can structural similarity predict whether
two functions can share the same sparse functional basis?

The repository treats three concepts separately:

- **Structural similarity**: similarity of derivative-derived descriptors.
- **Functional redundancy**: similarity of the functions or of their
  representations in a fixed atom dictionary.
- **Computational efficiency**: storage, activation evaluations, arithmetic,
  and measured execution time of a reconstructed model.

Similarity in one sense does not imply equivalence or efficiency in another.

## Central mathematical definitions

For a scalar analytic function with derivatives measured at $x_0$:

$$
s_n=f^{(n)}(x_0),\qquad c_n=s_n/n!,\qquad R_n=s_{n+1}/s_n.
$$

The raw structural signature used in this study is

$$
M_n=\frac{s_ns_{n+2}}{s_{n+1}^2}
    =\frac{R_{n+1}}{R_n},
$$
whenever the denominators are defined. The normalized family descriptor in
E03-B is $M_n-1$. A derivative sequence satisfying
$s_n\mapsto A\lambda^n s_n$ has invariant $M_n$, preserving structural
information up to amplitude and input scale. It does not preserve functional
identity: exponential functions with distinct rates have distinct functions
even though some share the same structural signature.

For E03-B, scale-canonicalized Taylor coefficients provide a control:

$$
\widehat c_n=\frac{c_n}{s_0R_0^n},
$$
when the anchors are nonzero. This removes amplitude and input-scale
degrees of freedom with less adjacent nonlinear ratio arithmetic.

For two scalar or vector target functions and a shared atom pool $S$, fitting
the output coefficients is a linear least-squares problem. Joint selection
over $m$ output functions has the complexity bounds
$\max_i k_i(\epsilon)\le |S|\le\sum_i k_i(\epsilon)$, where $k_i(\epsilon)$
is the optimal minimum cardinality for output $i$ under the same fixed
dictionary and approximation tolerance. Greedy OMP implementations do not
certify or realize these optimal minima.

## Experimental trajectory

| Experiment | Purpose | Result |
| --- | --- | --- |
| [E01](experiments/synthetic/e01_report.md) | Verify analytical derivative identities and finite-precision behavior | Exact controls agree; zeros, near-zero denominators, and coincident modes expose conditioning limits. No reconstruction advantage is claimed. |
| [E02](experiments/synthetic/e02_scientific_analysis.md) | Compare spectral, signature-NLS, and derivative-based identification | No consistent signature advantage survives aggregate matching and controls. The classical spectral result is faster in the tested implementation. |
| [E03](experiments/synthetic/e03_report.md) | Test richer signature families on heterogeneous targets | Selected family/target combinations improve interpolation, while coefficient-space fitting has modest aggregate gains. No general superiority over Padé reconstruction is established. |
| [E03-B](experiments/synthetic/e03b_report.md) | Test descriptors for family classification and basis sharing | D3 structural signatures reach 0.76 held-out nearest-neighbor accuracy. Signature-neighbor selection does not consistently reduce basis-transfer error relative to conventional value or derivative descriptors or independent selection. |
| [E04](experiments/synthetic/e04_report.md) | Compare independent and joint sparse reconstruction under storage and work budgets | Joint reconstruction has useful budget-dependent wins, especially at Q50 serialized size, but no universal advantage over deduplicated baselines. |
| [E05](experiments/mlp/e05_report.md) | Select frozen hidden atoms in a controlled 4-24-3 exact-GELU MLP | Joint selection beats weight pruning in several matched settings, particularly clustered teachers, but no method dominates every regime and budget. Dense CPU timing shows no proportional speedup guarantee. |

The E03-B experiment is central to the negative structural-similarity
hypothesis: stronger family classification did not imply better functional
basis transfer. E04 and E05 then test the distinction between shared
functional atoms and actual reconstruction benefit.

## Selected quantitative findings

- **E03-B:** D3 (raw structural signatures, $M_n-1$) achieves **0.76**
  held-out nearest-neighbor family accuracy. It is not the strongest
  validated basis-transfer selector.
- **E04:** at Q50 serialized bytes, B2 wins
  **206 of 540** paired comparisons against B1, with 334 losses and no ties.
  B2's marginal median error is 0.002448 versus 0.003748 for B1. A lower
  marginal median does not require a paired-win majority. At the same budget,
  B2 wins 178/270 A1-A3 comparisons and 28/270 A4 comparisons. The result
  remains budget-, sharing-regime-, and grid-condition-dependent.
- **E05:** 15 teachers are constructed: three regimes with five deterministic
  seeds each. Calibration-size variation produces **45 teacher/seed/calibration
  configurations**, not 45 independently generated teachers.
- **E05, matched 12-neuron cap:** M4 beat M1 in 39/45 in-distribution and
  38/45 out-of-distribution paired cases; it beat M5 in 31/45 and 29/45
  respectively.
- **E05, full 24-neuron reconstruction:** all selection methods agree with the
  teacher to approximately float64 least-squares precision.
- **E05 effective rank:** pooled Spearman correlation is 0.806, but
  within-regime values are 0.389 (T1), 0.850 (T2), and -0.229 (T3), so it is
  not a robust predictor.

Representative figures:

| E03-B | E04 | E05 |
| --- | --- | --- |
| [Classification performance](results/figures/e03b_classification_performance.png) | [Matched cost Pareto fronts](results/figures/e04_pareto_frontiers.png) | [Retained-neuron error](results/figures/e05_error_vs_retained_neurons.png) |
| [Distance versus transfer penalty](results/figures/e03b_distance_vs_transfer_penalty.png) | [Serialized-size error](results/figures/e04_error_vs_serialized_size.png) | [ID/OOD error](results/figures/e05_id_vs_ood.png) |

## Hypothesis and verdict table

| Hypothesis | Verdict | Evidence boundary |
| --- | --- | --- |
| Signatures are invariant to amplitude/input-scale transformations | Supported when derivatives are nonsingular | $M_n$ undefined or unstable at zero/small derivatives |
| Signatures uniquely identify arbitrary functions | Falsified | Distinct-rate exponentials can be structurally identical but functionally distinct |
| Scale-canonicalized Taylor coefficients recover descriptor invariances | Supported as a numerical control | It shares invariances but may still require Taylor/derivative information |
| Signature distance predicts basis-sharing suitability | Not supported | E03-B correlation and neighbor-selection experiments do not show a consistent advantage |
| Joint reconstruction can help in controlled shared-dictionary tasks | Supported within budgets | E04 and E05 show regime/budget-dependent benefits, not universal dominance |
| Joint selection always beats weight/activation baselines | Falsified | M3/M5 or M1 win in specific budgets and regimes |
| Fewer neurons imply proportional inference acceleration | Falsified | Dense CPU implementation and sparse support proxies are distinct |
| Effective activation rank predicts compression difficulty | Weakly/conditionally supported | Pooled association is confounded by teacher regime |
| An experiment establishes general neural or LLM compression | Not established | Synthetic 4-24-3 and 129-atom studies only |

## Repository structure

```text
src/differential_neural_compression/  Reference activation, jet, mask and model code
experiments/synthetic/                E01-E04 experiment runners and reports
experiments/mlp/                      E05 formulation, protocol and runner
tests/                                Numerical, export, determinism and reconstruction tests
results/                              CSV/JSON/NPZ manifests and generated figures
docs/                                 Scientific narrative and reproducibility documentation
.github/workflows/                    CPU CI
```

Historical exploratory code is not a fair benchmark. [E01--E05 reports and
limitations](docs/05_results_and_limitations.md), the
[project conclusion](docs/07_project_conclusion.md), and
[provenance](docs/provenance.md) identify verified controls and excluded claims.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,research]'
```

CPU-only research execution is sufficient for E01-E05.

## Quick reproduction

Run the focused test and the publication smoke/full E05 sweep:

```bash
python -m pytest -q tests/test_e05_neural_reconstruction.py
python experiments/mlp/e05_neural_reconstruction.py --smoke
python experiments/mlp/e05_neural_reconstruction.py
```

The full E05 sweep takes approximately 21 seconds on the reference machine,
but elapsed time is hardware-dependent.

## Full reproduction

See [the reproducibility guide](docs/06_reproducibility.md). From the
repository root:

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

Each runner has a `--smoke` option where implemented. Do not rerun historical
experiments to replace existing numerical artifacts; the deliverable is to
preserve and audit them.

## Testing

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Tests cover analytical identities, derivative ratios and signatures,
E03/E03-B/E04 reconstruction paths, exact 24-neuron E05 reconstruction,
M2/M3 export equivalence, compact serialization, parameter/byte accounting,
determinism and nonfinite-output controls.

## Limitations

- The results are float64 CPU demonstrations on synthetic or small fixed
  dictionaries.
- E05 uses 15 deterministic teachers and 45 teacher/calibration configurations;
  it is not a 45-teacher independently trained population.
- Sparse model costs are explicit theoretical operation counts. E05 timing uses
  dense PyTorch matrix multiplication and is implementation/hardware-specific.
- Serialized bytes use each experiment's explicit float/index/header storage
  model; they are not measured on-disk sparse files or hardware memory probes.
- Matched physical width, serialized size, estimated work, and tolerance are
  separate constraints.
- OOD distributions test sensitivity only within the stated protocol.
- Historical exploratory reports are not evidence unless reflected in a
  controlled experiment and surviving audit.
- No claim is made about real Transformers, GPT-2, perplexity, CUDA kernels,
  state-of-the-art compression, or generalization to large models.

## Scientific documentation

- [Mathematical foundations](docs/02_mathematical_foundations.md)
- [Methods](docs/03_methods.md)
- [Experimental protocol](docs/04_experimental_protocol.md)
- [Results and limitations](docs/05_results_and_limitations.md)
- [Reproducibility](docs/06_reproducibility.md)
- [Project conclusion](docs/07_project_conclusion.md)
- [References](docs/references.md)
- [Provenance](docs/provenance.md)

## References

See [docs/references.md](docs/references.md) for the established approximation,
spectral identification, sparse reconstruction, and pruning methods used by
the experiments. The repository distinguishes these established methods from
the author's controlled implementation and measured conclusions.
