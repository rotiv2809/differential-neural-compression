# E05: Shared functional reconstruction of a neural layer

## Verdict

E05 is a controlled CPU demonstration on a one-hidden-layer GELU MLP, not a
new compression method and not evidence about Transformers or large language
models. Joint simultaneous OMP (M4) improved over weight-only pruning (M1)
and activation-aware pruning (M5) in several matched settings, especially
for clustered teachers. That benefit was not universal across criteria:
M4 lost to deduplicated independent selection (M3) at the Q50 estimated-work
budget and at some other matched budgets. Independent selection and
deduplication (M2/M3) produced numerically equivalent outputs; deduplication
reduced physical width, size, and measured CPU time.

The original teacher already computes each hidden activation once and shares
it across its outputs. The engineering result is about selecting a reduced
subset of those existing atoms, not introducing sharing as a novel mechanism.

## Mathematical formulation

The frozen teacher is

$$
F(x)=V\,\phi(Wx+b)+c,\qquad
\phi(z)=z\frac{1+\operatorname{erf}(z/\sqrt2)}{2}.
$$

Each row of $W$ and its bias defines one hidden functional atom
$\psi_j(x)=\phi(w_j^Tx+b_j)$. For a retained set $S$, the output coefficients
are refit from calibration values:

$$
\widehat V_S^T=\arg\min_B
\|\phi(X_{\rm cal}W_S^T+b_S)B-(F(X_{\rm cal})-c)\|_F^2,\qquad
\widehat F_S(x)=\widehat V_S\phi(W_Sx+b_S)+c.
$$

The original output bias $c$ is retained unchanged. First-layer weights and
biases are frozen; there are no derivatives, signatures, regularizers, or
nonlinear fine-tuning. The complete definitions and accounting formulas are
in the [mathematical formulation](./e05_mathematical_formulation.md).

## Protocol and implementation

The [protocol](./e05_protocol.md) preregistered T1 random, T2 clustered, and
T3 trained teachers, with five deterministic seeds per regime. Each teacher
has dimensions 4-24-3. Calibration sizes are 128, 512, and 2,048; validation
and in-distribution test inputs are independent samples from
`Uniform([-1,1]^4)`, and OOD inputs come from `Uniform([-2,2]^4)`. The T3
teachers were trained on the fixed analytic multivariate task using full-batch
Adam; the median final training MSE was 0.00140.

M0 is the dense teacher; M1 is weight-norm/outgoing-weight structured
pruning; M2 is output-wise OMP; M3 deduplicates M2's selected original
neurons; M4 is output-RMS-normalized simultaneous OMP; and M5 is
calibration-activation/outgoing-weight pruning. All use identical calibration
observations and retain the same output bias. Candidate supports remain
within the teacher's 24 original neurons.

The sweep ran in **21.2 seconds** on CPU with float64 arithmetic and one
Torch CPU thread. It produced 45 teacher/seed/calibration cases and 2,745
candidate rows. The artifacts include 3,510 matched-budget rows, 900 paired
comparison summaries, 45 activation diagnostics, 2,700 compact non-M0
exports in a 5.74 MB NPZ, and seven figures. All 2,745 candidate results
have `status=ok`; no nonfinite predictions or undefined output errors were
observed. Some matched-budget cells have no feasible option, recorded
explicitly rather than filled with a fallback.

## Results

### Accuracy and compression

At nominal 50% per-output support (12 per output), medians across the five
seeds and three calibration sizes were:

| Teacher | Method | ID global relative L2 | OOD global relative L2 | Distinct original neurons | Physical hidden units |
| --- | --- | ---: | ---: | ---: | ---: |
| T1 random | M1 | 0.06102 | 0.13550 | 12 | 12 |
| T1 random | M2 / M3 | 0.02899 | 0.10701 | 19 | 36 / 19 |
| T1 random | M4 | 0.03845 | 0.10798 | 12 | 12 |
| T1 random | M5 | 0.04188 | 0.11392 | 12 | 12 |
| T2 clustered | M1 | 0.02377 | 0.08069 | 12 | 12 |
| T2 clustered | M2 / M3 | 0.00230 | 0.00854 | 17 | 36 / 17 |
| T2 clustered | M4 | 0.00287 | 0.01137 | 12 | 12 |
| T2 clustered | M5 | 0.03854 | 0.17329 | 12 | 12 |
| T3 trained | M1 | 0.08301 | 0.19121 | 12 | 12 |
| T3 trained | M2 / M3 | 0.03031 | 0.09955 | 18 | 36 / 18 |
| T3 trained | M4 | 0.05034 | 0.16216 | 12 | 12 |
| T3 trained | M5 | 0.04329 | 0.12023 | 12 | 12 |

M2/M3 use 12 atoms **per output**, so their union can exceed 12. Their
per-output options are not a matched-count comparison to M1/M4/M5; the
separate cap-matched analysis below accounts for the union. At 24 retained
neurons, each selection method reconstructs the teacher to float64
least-squares precision: the largest measured relative error over all seeds
and both test distributions was below $7.4\times10^{-15}$. M0 is identical
to the teacher by construction.

At a matched cap of 12 distinct original neurons, M4 beat M1 in 39/45 paired
ID cases (38/45 OOD) and M5 in 31/45 (29/45 OOD). Against M3 it won 45/45
paired cases in both distributions at that cap. These counts use validation
to select the feasible option and held-out predictions only to score it.

Across all 45 cases, matched-budget paired wins for M4 were:

| Matched selection | Distribution | vs M1 | vs M3 | vs M5 |
| --- | --- | ---: | ---: | ---: |
| 12-neuron cap | ID | 39/45 | 45/45 | 31/45 |
| 12-neuron cap | OOD | 38/45 | 45/45 | 29/45 |
| Q50 serialized bytes | ID | 41/45 | 35/45 | 33/45 |
| Q50 serialized bytes | OOD | 39/45 | 30/45 | 31/45 |
| Q50 estimated work | ID | 39/45 | 12/45 | 31/45 |
| Q50 estimated work | OOD | 38/45 | 16/45 | 29/45 |
| Validation tolerance 0.05 | ID | 17/45 | 38/45 | 22/45 |
| Validation tolerance 0.05 | OOD | 16/45 | 39/45 | 23/45 |

M2 and M3 tied in paired comparisons within numerical tolerance; their
largest difference across validation, ID, and OOD error fields in the raw CSV
was $5.6\times10^{-17}$.
M3's deduplication reduced the median physical width at the nominal
12-per-output point from 36 to 18, median deployable bytes from 2,056 to
1,192, and measured CPU latency from 0.191 to 0.123 microseconds per input.
This is the expected benefit of removing repeated atoms, not an accuracy
improvement.

### Teacher regimes, rank, and latency

T2 was substantially easier to approximate at 50% width than T1 for M4:
median ID error 0.00287 versus 0.03845, with lower median calibration
activation effective rank (2.79 versus 4.33). T3 had median effective rank
5.15 and M4 median ID error 0.05034. The Spearman association between
calibration effective rank and M4's 50%-width ID error was 0.81 over all 45
cases, but stratifying by teacher gave 0.39 for T1, 0.85 for T2, and -0.23
for T3 (15 cases each). The pooled association is confounded by teacher
regime and is not a dependable within-regime predictor.

At nominal k=12, median measured CPU latency was 0.132 microseconds/input for
M0, 0.087 for M1, 0.191 for M2, 0.123 for M3, 0.086 for M4, and 0.087 for
M5. This is a small, single-machine dense-PyTorch measurement. M2 illustrates
why theoretical selected support and physical execution width must be
separated: its independent output supports duplicate hidden units in the
exported dense graph. Sparse MAC counts are reported as theoretical only;
the timing implementation uses dense matrix multiplication for every
compact method.

### Required figures and artifacts

1. [Error versus retained neurons](../../results/figures/e05_error_vs_retained_neurons.png)
2. [Error versus serialized size](../../results/figures/e05_error_vs_serialized_size.png)
3. [Error versus estimated arithmetic](../../results/figures/e05_error_vs_estimated_arithmetic.png)
4. [Pareto frontiers](../../results/figures/e05_pareto_frontiers.png)
5. [Activation singular spectra](../../results/figures/e05_activation_singular_spectra.png)
6. [In-distribution versus OOD](../../results/figures/e05_id_vs_ood.png)
7. [Measured inference time versus neurons](../../results/figures/e05_inference_time_vs_neurons.png)

The raw records are [model results](../../results/e05_model_results.csv),
[matched budgets](../../results/e05_matched_budgets.csv),
[paired comparisons](../../results/e05_paired_comparisons.csv),
[teacher diagnostics](../../results/e05_teacher_diagnostics.csv),
[compact model index](../../results/e05_compact_model_index.csv),
[compact exported arrays](../../results/e05_compact_models.npz),
[summary JSON](../../results/e05_results.json), and
[run metadata](../../results/e05_metadata.json).

## Hypothesis outcomes and limitations

- **H1, clustered models compress better:** supported in this constructed
  setup; T2 had lower 50%-width error and lower activation effective rank
  than T1 for M4. This is not a general statement about trained networks.
- **H2, joint selection can beat weight pruning:** supported for M4 versus
  M1 in the paired 12-neuron-cap ID and OOD comparisons.
- **H3, gains may disappear against stronger baselines:** supported in part.
  M4 did not dominate M5 across paired cases and lost to M3 at Q50 estimated
  work; the ranking depends on the matched constraint.
- **H4, fewer neurons need not mean proportional speedup:** supported as an
  engineering caution. Dense CPU timings differ from the sparse operation
  proxy, and the un-deduplicated M2 path can be slower than M0.
- **H5, effective rank predicts difficulty:** only weakly supported as a
  pooled association; the within-regime correlations are inconsistent.
- **H6, no method dominates every regime and budget:** supported by the
  changing paired outcomes and by M5/M3 wins in some comparisons.

Limitations include the small 4-24-3 architecture, three synthetic teacher
regimes, five seeds, one CPU implementation, and a single increase in input
variance for OOD tests. T3 is a small fit to a known synthetic target, not a
pretrained model. Weight importance, OMP, and activation importance are
specific practical baselines, not exhaustive pruning algorithms.
Validation-based choices are assessed on finite synthetic samples. No result
implies generalization to real Transformers, a GPU speedup, a state-of-the-art
compression result, or a new mathematical technique.
