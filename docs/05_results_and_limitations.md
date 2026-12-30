# Results and limitations

## Evidence status

E01 and E02 are completed, reproducible **synthetic scalar-model** experiments
with saved runners, tests, metadata, tables, reports and figures. Their results
do not establish neural-network compression, CUDA, or language-model
performance. Historical neural-compression reports below remain unverified
summaries, not results from these experiments.

## E01 and E02 verdicts

| Experiment | Analytical validation | Empirical evidence in the tested regime | Not established |
| --- | --- | --- | --- |
| [E01: analytical signatures and numerical stability](../experiments/synthetic/e01_scientific_analysis.md) | The determinant identity, positive exponential-mixture predictions, rational/logarithmic controls, and nonsingular signature-to-jet reconstruction agree with the analytical controls to float64 precision. The first-order perturbation model agrees at sufficiently small tested noise. | The `M_n-1` mode-separation signal vanishes as `q` approaches 1 while Hankel conditioning worsens. Taylor values reconstructed from signatures agree with direct evaluation of the same perturbed finite jet. | Additional information, universal noise amplification, or better functional reconstruction from signatures. The Taylor result is a round-trip consistency check, not an estimator comparison. |
| [E02: spectral versus signature identification](../experiments/synthetic/e02_scientific_analysis.md) | Minimal Prony recovers clean, nondegenerate mixtures up to finite precision; near-coincident modes expose conditioning limits. The signature-plus-anchor map is algebraically invertible on its nonsingular domain. | Signature NLS shows a localized validity/median-error benefit in the `N=32`, `sigma=0.01` multiplicative-noise slice. Matrix Pencil has better median mode error in the corresponding additive-noise slice. The matched anchor-based derivative fit has higher aggregate validity and more favorable phase cells; spectral methods are faster in this implementation. | A consistent signature advantage, a universal ranking, superior compression, or generalization beyond the positive two-exponential model and tested grid. |

### Interpretation boundaries

- **Analytical validation** checks identities and expected behavior for the
  specified functions and nonsingular cases; it is not evidence of broad
  model-class coverage.
- **Localized empirical benefits** are grid-specific observations. E02
  medians aggregate over other grid dimensions and can include finite
  estimates that are not valid; validity and functional accuracy must be
  considered separately. Extreme finite and non-finite outcomes are retained
  in the [audit quantiles](../results/tables/e02_audit_quantiles.csv) and
  [outlier inventory](../results/tables/e02_audit_outliers.csv).
- **Claims not established:** scientific novelty; universal stability or
  exponential noise amplification; signature superiority to matched
  derivative or spectral methods; neural-network compression gains; CUDA
  speedups; and GPT-2 results.

The original [E01 execution report](../experiments/synthetic/e01_report.md),
[E02 technical report](../experiments/synthetic/e02_report.md), and
[E02 diagnostic audit](../experiments/synthetic/e02_audit_report.md) remain
the detailed protocol and run records. The supplied [E01
results](../results/tables/e01_results.csv) and [E02
results](../results/tables/e02_results.csv), metadata, summaries, and figures
are preserved. The scientific interpretations are stored alongside them under
`experiments/synthetic/`.

## Historical derivative-isolation report

| Question | Reported finding | Interpretation to test |
| --- | --- | --- |
| Does tuned 0-Jet Ridge recover the older gain? | Most at boundary layers, all or more at tested middle layers | Regularization was a major confound |
| Do genuine derivatives add value? | Modest 1-Jet PPL improvements of 0.207 (L0) and 0.100 (L11); no consistent m=2,3 gain in tested layers | Limited potential for first-order information |
| Do randomized features reproduce the gains? | Partial conditioning effects before fair lambda tuning, not comparable gains afterwards | Genuine directional information differs from conditioning |
| Does the method win at matched time? | At L6, reported 0-Jet with 8192 calibration tokens beat 3-Jet with 2048 tokens by 0.180 PPL at similar CPU cost | Higher-order cost can outweigh any per-token signal |

These numbers were supplied in a report summary and have not been independently checked here. They are not universal results about derivative-based training.

## Other historical findings to verify

- Complex and shared signature families often lost to simpler exponential components under matched real degrees of freedom.
- Group-level correlations did not ensure independent downstream subnetworks.
- Stronger global selection and least-squares baselines outperformed several cluster-merging variants.
- A GPT-2 structured pruning/hybrid recovery experiment reported PPL near 39.9 in one exploratory sequence. It is not a matched, untouched-test state-of-the-art claim and must not be used as evidence of superiority before an independent rerun.

## Limitations

Finite local jets do not guarantee global equivalence. Ratios may be unstable near zeros. Taylor evaluation has convergence/truncation limitations. Richer signatures increase parameter, solver and selection cost. Local neuron alignment does not imply independent training. Prior-art and benchmark comparability require a separate audit.

E01 is restricted to its finite positive-mixture grid, five deterministic
seeds, and selected Taylor points; its quantitative noise sweep does not cover
arbitrary analytic functions or general derivative-error covariance. E02
covers two positive real exponential modes, a fixed finite parameter/noise
grid, and bounded nonlinear optimization. Its high-noise comparisons and
phase-cell counts are not universal rankings. Neither experiment benchmarks
neural compression or demonstrates that a finite signature can overcome
ill-conditioning near singular denominators or coincident modes.

## Reproduced experiment index

| Run ID | Claim | Evidence | Control | Status |
| --- | --- | --- | --- | --- |
| E01 | Analytical signature identities and numerical limitations in the tested scalar cases | [Report](../experiments/synthetic/e01_report.md), [analysis](../experiments/synthetic/e01_scientific_analysis.md), [table](../results/tables/e01_results.csv), [metadata](../results/e01_metadata.json), [figures](../results/figures/) | Analytical identities, cancellation/zero controls, direct-derivative Taylor evaluation | Completed; scope-limited |
| E02 | Two-mode spectral versus signature identification | [Report](../experiments/synthetic/e02_report.md), [analysis](../experiments/synthetic/e02_scientific_analysis.md), [audit](../experiments/synthetic/e02_audit_report.md), [tables](../results/tables/) | Minimal/overdetermined Prony, Matrix Pencil, direct and matched anchor-based derivative fitting | Completed; no consistent signature advantage |

See [experimental protocol](04_experimental_protocol.md) and
[authorship and provenance](provenance.md).
