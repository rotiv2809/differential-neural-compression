# Results and limitations

## Evidence status

E01 through E03-B are completed, reproducible **synthetic scalar-model**
experiments; E04 is a vector-valued functional-sharing study; E05 is a small
controlled neural-layer engineering demonstration. They have runners, tests,
metadata, tables, reports and figures. The experiments do not establish
state-of-the-art neural compression, CUDA acceleration, or language-model
performance. Historical neural-compression reports below remain unverified
summaries, not results from these experiments.

## Publication scope and historical boundary

The primary evidence in this repository is the retained E01-E05 runner, test,
report, CSV/JSON/NPZ, and figure set. Earlier exploratory experiments and
product-style reports are excluded from scientific claims unless they were
reproduced or explicitly audited. They must not be presented as peer-reviewed
prior art, fair benchmarks, or evidence of neural/compression benefits.

Structural similarity is not the same as functional redundancy, and neither
implies computational efficiency. E03-B separates descriptor proximity from
basis transfer. E04 separates sparse support from serialized size and estimated
work. E05 separates distinct original atoms, physical dense width, sparse
operation counts, and hardware timing.

## E01 and E02 verdicts

| Experiment | Analytical validation | Empirical evidence in the tested regime | Not established |
| --- | --- | --- | --- |
| [E01: analytical signatures and numerical stability](../experiments/synthetic/e01_scientific_analysis.md) | The determinant identity, positive exponential-mixture predictions, rational/logarithmic controls, and nonsingular signature-to-jet reconstruction agree with the analytical controls to float64 precision. The first-order perturbation model agrees at sufficiently small tested noise. | The `M_n-1` mode-separation signal vanishes as `q` approaches 1 while Hankel conditioning worsens. Taylor values reconstructed from signatures agree with direct evaluation of the same perturbed finite jet. | Additional information, universal noise amplification, or better functional reconstruction from signatures. The Taylor result is a round-trip consistency check, not an estimator comparison. |
| [E02: spectral versus signature identification](../experiments/synthetic/e02_scientific_analysis.md) | Minimal Prony recovers clean, nondegenerate mixtures up to finite precision; near-coincident modes expose conditioning limits. The signature-plus-anchor map is algebraically invertible on its nonsingular domain. | Signature NLS shows a localized validity/median-error benefit in the `N=32`, `sigma=0.01` multiplicative-noise slice. Matrix Pencil has better median mode error in the corresponding additive-noise slice. The matched anchor-based derivative fit has higher aggregate validity and more favorable phase cells; spectral methods are faster in this implementation. | A consistent signature advantage, a universal ranking, superior compression, or generalization beyond the positive two-exponential model and tested grid. |
| [E03: heterogeneous signature families](../experiments/synthetic/e03_report.md) | The coefficient/raw-derivative identity and analytical signatures for exponential, rational, fractional-power and logarithmic controls pass tests. Exact-compatible selected synthetic targets reconstruct accurately; the zero-anchor logarithm remains explicitly unreconstructible by the anchored recurrence. | More atoms and shifted mixed families often lower fixed-interval interpolation error. Coefficient-space fits have modestly lower aggregate interpolation/generalization medians than signature-space fits. Clean Padé approximates the reciprocal rational to float64 precision, but its prescribed high-degree solve is rank deficient. | General approximation capability, stable high-order coefficient extrapolation, a consistent signature-space advantage, superiority across analytic classes, scientific novelty, or benefits for neural compression. |
| [E03-B: structural similarity and shared-basis transfer](../experiments/synthetic/e03b_report.md) | The scale invariance of $M_n$ and the matching D5 canonical-coefficient invariance are verified algebraically and numerically. Distinct-rate exponentials demonstrate that identical signatures do not imply functional identity. | D3 reaches 0.76 test family-classification accuracy, but its top-1 shared-basis transfer errors are worse than function-value/derivative baselines and independent selection in the tested budgets. Anchor-derived input scales can produce extreme finite transfer errors; all outliers remain recorded. | A practical signature-based measure for selecting shared function bases, uniquely identifying functions, or generalizing to other dictionaries, classes, or neural compression. |
| [E04: joint functional reconstruction and shared bases](../experiments/synthetic/e04_report.md) | Shared-complexity bounds, rank controls, exact-support oracle fits, B0/B1 prediction identity, domain validity, and finite outputs are tested. | Across 540 cases, B2 has the lowest selected-model median held-out error (0.00242), but larger median serialized size than B0/B1; B2 is not better at every matched storage/work budget. | Globally minimal supports, universal joint-sharing advantage, generalization beyond the fixed synthetic dictionary, or any differential-signature advantage (signatures are not tested in E04). |
| [E05: shared functional reconstruction of a neural layer](../experiments/mlp/e05_report.md) | Exact GELU teacher/compact-model agreement at full width, M2/M3 equivalence, deterministic teachers, finite outputs, serialization accounting, and compact exports are tested. | M4 beat M1 in 39/45 paired ID cases under a 12-neuron cap and was especially effective on clustered teachers. M4 did not dominate M5/M3 across all size, work, tolerance, or OOD comparisons; M2/M3 matched predictions while deduplication reduced copies and timing. | General neural-network or Transformer compression, proportional inference speedups, universal rank-based difficulty prediction, state-of-the-art performance, or scientific novelty. |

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

E03's interpolation gains from additional atoms are localized to the fixed
target/noise grid and come with a larger representation budget. Its median
held-out relative coefficient errors remain near one, despite generally
smaller function errors on the evaluation interval. Padé's clean rational
control also illustrates why function error, solver validity, and
identification success must be reported separately.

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

E03 is restricted to its registered targets, family bounds, two Taylor
observation budgets, degree-32 evaluation, and five noise seeds. The
coefficient-space comparison is matched for family, anchors, starts, bounds,
optimizer budget and reconstruction, but its residuals use the preregistered
RMS scaling. The Padé degrees are fixed by observation count and can become
rank deficient on simple rational targets. The sampled interpolation and
generalization errors do not establish global convergence or behavior outside
the stated analytic domain.

E03-B is restricted to 240 deterministic scalar targets, ten registered
families, 12 derivative observations, a fixed 19-atom dictionary, atom
budgets one through three, and five derivative-noise seeds. D0 uses
function-valued calibration observations and is not an equal-information
derivative descriptor. The optional anchor-aligned scenario can be unstable
near small anchors; large finite errors and invalid/rank-deficient fits are
preserved and reported separately. One protocol correction moved D0 off the
held-out evaluation grid before the final results were retained. No
neural-network, vector-valued, or language-model experiments were run.

E04 is restricted to 180 deterministic vector-valued collections,
$p\in\{4,8,16\}$, a fixed 129-atom analytic dictionary, three calibration-noise
levels, greedy sparse-selection procedures, and a degree-12 polynomial
factorization. B0-B4 use the same calibration observations; validation
selects model size and the held-out interpolation/extrapolation grids score
the selected models. B5 is a known-support oracle, excluded from competitive
ranking. The byte convention and operation counts are explicit proxies, not
hardware benchmarks. The study does not evaluate differential signatures,
neural networks, CUDA, or language models.

E05 covers 15 deterministic 4-24-3 teachers, three synthetic teacher
regimes, five seeds per regime, three calibration sizes, and a single CPU
implementation of dense PyTorch inference. T3 is trained on a fixed analytic
synthetic task; it is not pretrained. The matched comparisons, sparsity
criteria, and OOD distribution are fixed in the
[E05 protocol](../experiments/mlp/e05_protocol.md). Sparse operation counts
are theoretical while measured inference uses dense matrix multiplication.
The results do not generalize to real Transformers or support GPU-acceleration
claims.

## Reproduced experiment index

| Run ID | Claim | Evidence | Control | Status |
| --- | --- | --- | --- | --- |
| E01 | Analytical signature identities and numerical limitations in the tested scalar cases | [Report](../experiments/synthetic/e01_report.md), [analysis](../experiments/synthetic/e01_scientific_analysis.md), [table](../results/tables/e01_results.csv), [metadata](../results/e01_metadata.json), [figures](../results/figures/) | Analytical identities, cancellation/zero controls, direct-derivative Taylor evaluation | Completed; scope-limited |
| E02 | Two-mode spectral versus signature identification | [Report](../experiments/synthetic/e02_report.md), [analysis](../experiments/synthetic/e02_scientific_analysis.md), [audit](../experiments/synthetic/e02_audit_report.md), [tables](../results/tables/) | Minimal/overdetermined Prony, Matrix Pencil, direct and matched anchor-based derivative fitting | Completed; no consistent signature advantage |
| E03 | Heterogeneous analytic targets and compact signature families | [Report](../experiments/synthetic/e03_report.md), [preregistered protocol](../experiments/synthetic/e03_preregistered_protocol.md), [raw results](../results/tables/e03_results.csv), [JSON](../results/e03_results.json) | Exact analytical controls, matched signature/coefficient fitting, Taylor, Padé, exact-compatible synthetic targets | Completed; localized interpolation benefits; no general advantage established |
| E03-B | Structural descriptors for functional-family identification and shared-basis transfer | [Report](../experiments/synthetic/e03b_report.md), [protocol](../experiments/synthetic/e03b_protocol.md), [results JSON](../results/e03b_results.json), [transfer pairs](../results/e03b_transfer_pairs.csv) | D0-D5 descriptors, train-only 1-NN scaling, fixed dictionary, independent/random/oracle transfer comparisons, transformation/noise/stress controls | Completed; classification benefit did not transfer to practical basis selection |
| E04 | Joint functional reconstruction under shared atom, storage, and work budgets | [Report](../experiments/synthetic/e04_report.md), [protocol](../experiments/synthetic/e04_protocol.md), [metadata](../results/e04_metadata.json), [summary](../results/e04_results.json), [raw model table](../results/e04_model_results.csv) | B0-B5, in-dictionary/off-grid targets, validation-only selection, held-out interpolation/extrapolation, matched serialized-byte/work budgets | Completed; paired Q50 serialized-byte wins are 206/540 B2-versus-B1, but not uniformly |
| E05 | Shared functional reconstruction of a frozen neural layer | [Report](../experiments/mlp/e05_report.md), [protocol](../experiments/mlp/e05_protocol.md), [metadata](../results/e05_metadata.json), [summary](../results/e05_results.json), [model results](../results/e05_model_results.csv), [paired comparisons](../results/e05_paired_comparisons.csv) | M0-M5, random/clustered/trained teachers, ID/OOD sets, equal hidden-atom candidates, matched count/size/work/tolerance and compact exports | Completed; joint selection helps selected regimes, but no universal method or acceleration claim |

See [experimental protocol](04_experimental_protocol.md) and
[authorship and provenance](provenance.md). The final
[project conclusion](07_project_conclusion.md) closes the experimental series.
