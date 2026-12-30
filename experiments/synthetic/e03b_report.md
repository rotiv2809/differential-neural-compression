# E03-B: Differential signatures as structural similarity descriptors

## Verdict

**No.** In this registered synthetic study, differential signatures did not
provide a practically useful measure for selecting shared functional bases
beyond the tested derivative and function-value representations. D3 achieved
the best held-out family-classification accuracy (0.76), but its top-1
original-coordinate transfer error was substantially worse than D0, D1, D5,
and independent basis selection at every atom budget. D4 was less accurate
for classification, had 90% descriptor coverage, and also failed to select
bases with lower transfer error. The optional anchor-aligned scenario was
unstable for some targets and retained extreme finite errors.

This conclusion is restricted to the registered target families, fixed
19-atom dictionary, 240 deterministic targets, calibration/evaluation grids,
and optimization procedure. It is not a claim about all analytic functions
or learned dictionaries.

## Preliminary E03 diagnostic

The required audit of the earlier E03 study is in the
[preliminary audit](./e03b_preliminary_audit.md). Briefly, the earlier
geometric and mixed families produced almost identical clean heterogeneous
functional-error summaries even though their signature curves were not
identical. Mixed-family alpha estimates were usually at the lower bound,
and theta/rho frequently saturated bounds. M1 and M2 minimized distinct,
RMS-scaled residuals, but many selected fits converged to similar bounds.
This points to limited representation capacity as the main observed error
floor; local non-global solutions cannot be ruled out.

## Mathematical basis

Raw derivatives and Taylor coefficients are distinct:

$$
s_n=f^{(n)}(x_0),\qquad c_n=\frac{s_n}{n!},\qquad
R_n=\frac{s_{n+1}}{s_n},\qquad
M_n=\frac{s_ns_{n+2}}{s_{n+1}^2}
=\frac{n+2}{n+1}\frac{c_nc_{n+2}}{c_{n+1}^2}.
$$

For a nonzero amplitude $A$ and input scale $\lambda$,

$$
s'_n=A\lambda^n s_n
\quad\Longrightarrow\quad
M'_n=M_n,\qquad R'_n=\lambda R_n,\qquad
c'_n=A\lambda^n c_n.
$$

Thus D3, the sequence $M_n-1$, discards output-amplitude and input-scale
information. For nonzero anchors, D5,

$$
\widetilde c_n=\frac{c_n}{s_0R_0^n},
$$

removes the same two degrees of freedom without forming adjacent nonlinear
ratios. Neither representation uniquely identifies a function. For example,
the signatures of $e^{0.4x}$ and $e^{1.3x}$ differ by only
$8.23\times10^{-16}$ in this float64 calculation, while their normalized
sampled function-value vectors differ by $0.888$ in Euclidean norm.

The recurrence and descriptors are implemented in
[structural_descriptors.py](../../src/differential_neural_compression/structural_descriptors.py);
the experiment runner, including analytic targets, fixed atom dictionary,
classification, transfer, noise, and plot generation, is
[e03b_structural_similarity.py](./e03b_structural_similarity.py).

## Protocol and implementation

The [preregistered protocol](./e03b_protocol.md) defines the targets,
descriptor budgets, dictionary, noise models, splitting, and support
criterion. The final run used 240 analytic targets (24 each in 10 families),
split by family into 140 train, 50 validation, and 50 test targets. Targets
are finite on $[-1,1]$. D1-D5 share the exact analytic jet
$s_0,\ldots,s_{11}$. D0 uses 12 fixed function-value samples selected from
the common 41-point calibration grid on $[-0.5,0.5]$; these do not overlap
the held-out evaluation points. Descriptor means and scales are fit on
training targets only.

The descriptors have these parameter and observation budgets:

| Descriptor | Observations | Continuous fitted descriptor parameters | Information source |
| --- | ---: | ---: | --- |
| D0 | 12 | 0 | Function values |
| D1 | 12 | 0 | Raw derivatives, normalized Taylor coefficients |
| D2 | 12 | 0 | Raw derivatives, ten adjacent ratios |
| D3 | 12 | 0 | Raw derivatives, ten values of $M_n-1$ |
| D4 | 12 | 9 | Raw derivatives, E03 mixed $k=3$ fit |
| D5 | 12 | 0 | Raw derivatives, ten scale-canonical Taylor coefficients |

The shared functional dictionary has 19 fixed atoms: a constant, four
exponentials, four rational atoms, four powers, two logarithms, and four
trigonometric atoms. For each target, greedy forward selection chooses
one, two, or three atoms from 41 calibration values; coefficients are then
fit by linear least squares. Errors are evaluated at 101 disjoint points in
$[-1,-0.5)\cup(0.5,1]$. Original-coordinate transfer uses $k$ continuous
linear coefficients. Anchor-aligned transfer uses the same $k$ coefficients
plus two deterministic scalars $a=s_0^g/s_0^f$ and $b=R_0^g/R_0^f$; it
applies $a\phi_j(bx)$ and does not tune these scalars.
The output multiplier $a$ is redundant after refitting free linear
coefficients because it does not change their span; only the input rescaling
$b$ can change which functions the frozen atoms span. Both scalars are
nevertheless counted in the aligned parameter budget.

Each of the three atom budgets has 140 training sources and 50 held-out
targets in both coordinate scenarios, totaling 42,000 directed source/target
fits. Noise experiments use five seeds and
$\sigma\in\{0,10^{-8},10^{-6},10^{-4},10^{-2}\}$ with both multiplicative
relative derivative noise and additive noise scaled by the maximum absolute
clean derivative. The additive model is not additive raw-derivative noise
from E01/E02.

### Transparent protocol corrections

The first successful result generation used a D0 grid on $[-1,1]$, which
overlapped the held-out functional evaluation interval. Those D0 results
were discarded. The final runner samples D0 only from the calibration grid;
the train/test split, model comparisons, error metrics, and primary support
threshold were not changed. Details are recorded in the protocol.

The initial protocol also required negative Spearman correlation between
descriptor distance and transfer penalty. That sign is inconsistent with
the verbal prediction that smaller distance should accompany smaller
penalty; positive correlation is the direction corresponding to that
relationship. The raw correlations are preserved below and in the CSV. This
sign discrepancy is disclosed rather than used as post-hoc supporting
evidence. The direct neighbor-error comparison is decisive regardless.

## Results

### Family identification

Test-set 1-nearest-neighbor results, with balanced class support, were:

| Descriptor | Accuracy | Balanced accuracy | Macro F1 | Valid coverage | Failure rate | Test silhouette |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 0.32 | 0.32 | 0.316 | 1.00 | 0.00 | -0.278 |
| D1 | 0.48 | 0.48 | 0.441 | 1.00 | 0.00 | -0.304 |
| D2 | 0.62 | 0.62 | 0.597 | 1.00 | 0.00 | -0.322 |
| D3 | **0.76** | **0.76** | **0.738** | 1.00 | 0.00 | 0.003 |
| D4 | 0.54 | 0.54 | 0.529 | 0.90 | 0.10 | 0.030 |
| D5 | 0.58 | 0.58 | 0.579 | 1.00 | 0.00 | -0.151 |

D3 distinguished some families better than the other descriptors, but its
near-zero silhouette score indicates substantial overlap in the standardized
test-set geometry. The confusion matrices are in
[e03b_confusion_matrices.png](../../results/figures/e03b_confusion_matrices.png).
The full classification table includes validation and test confusion
matrices, and counts invalid descriptors as a separate prediction class.

### Basis selection and transfer

The primary comparison is the mean held-out relative $L_2$ transfer error
for the top-1 source selected by each descriptor. `Independent` selects a
separate basis for the target; `Oracle` is the best observed valid source
basis after the fact and is not deployable.

**Original input coordinates**

| Atoms | D0 | D1 | D2 | D3 | D4 | D5 | Random | Independent | Oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.194 | 0.208 | 0.286 | 0.377 | 0.447 | 0.405 | 0.599 | 0.165 | 0.129 |
| 2 | 0.107 | 0.136 | 0.150 | 0.211 | 0.288 | 0.248 | 0.342 | 0.075 | 0.022 |
| 3 | 0.038 | 0.038 | 0.064 | 0.061 | 0.090 | 0.064 | 0.113 | 0.025 | 0.005 |

**Anchor-aligned coordinates**

| Atoms | D0 | D1 | D2 | D3 | D4 | D5 | Random | Independent | Oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | $1.54\cdot10^{16}$ | 0.225 | 3.890 | $3.38\cdot10^{31}$ | $1.54\cdot10^{28}$ | 0.624 | $7.74\cdot10^{52}$ | 0.165 | 0.102 |
| 2 | 0.144 | 0.179 | 0.705 | 0.165 | 17.468 | 0.174 | $2.82\cdot10^{27}$ | 0.075 | 0.041 |
| 3 | 0.082 | 0.158 | 1.308 | 0.337 | 11.490 | 0.298 | $4.39\cdot10^8$ | 0.025 | 0.015 |

These are means, not trimmed means. The extreme aligned errors are retained
in the tables. For example, the D3 one-atom aligned top-1 mean is
$3.38\times10^{31}$ although its median is 0.128, P90 is 0.549, and P99 is
$8.61\times10^{32}$. This skew is important to interpreting the mean.
Original-coordinate D3 one-atom top-1 has mean 0.377, median 0.264, P90
0.942, and P99 1.277.

D3 distance/penalty Spearman correlations were positive but modest:
0.295, 0.291, and 0.230 for one, two, and three atoms in original
coordinates; 0.385, 0.326, and 0.256 after alignment. D4 correlations were
near zero (about 0.04–0.08). Irrespective of sign, the signature descriptors
did not yield lower top-k transfer errors than the stronger tested
derivative/value baselines, and did not approach the independent selection
baseline. Full top-1/3/5 means, medians, P90/P99, error ratios, and pair
correlations are in
[e03b_transfer_summary.csv](../../results/e03b_transfer_summary.csv) and
[e03b_transfer_correlations.csv](../../results/e03b_transfer_correlations.csv).

The independent basis-selection fits were valid for all 240 targets at each
budget. Their functional accuracy threshold was relative error $\le10^{-3}$:
0/240 targets at one atom, 11/240 at two atoms, and 46/240 at three atoms.
Median independent errors were 0.0874, 0.0213, and 0.00579, respectively;
P90/P99 values are retained in the independent-basis table. Of the 7,000
original-coordinate transfers per budget, all were valid; 0, 19, and 103
were functionally accurate for one, two, and three atoms. Anchor-aligned
transfers had 6,635/7,000, 6,159/7,000, and 6,020/7,000 valid solutions.
Their valid-and-accurate counts were 2, 57, and 793. Failures are retained
with explicit alignment-domain, rank-deficiency, or ill-conditioning
statuses.

The full pair table preserves every attempted source/target fit. Its largest
finite error was $1.09\times10^{152}$ for a rank-deficient aligned
three-atom fit (source `three_family_mixture_13`, target `sine_06`, input
scale about 705). A valid one-atom aligned fit reached
$5.41\times10^{56}$ for source `single_exponential_00` and target
`sine_06`, with input scale about 267. These large values arise from the
anchor-derived input-scale ratio near small trigonometric anchors; they are
not removed from the CSV or silently clipped. The accuracy and validity
columns separate them from useful solutions.

### Invariance, noise, and controls

Median standardized descriptor distances under output-amplitude changes
were at or below $2.4\times10^{-13}$ for D1-D5 and at float64 roundoff for
D0. Under input rescaling, D3 and D5 distances were about
$4\times10^{-17}$ and zero, respectively, while D0 changed by 0.134 and D1
by 0.0483. This agrees with the proven scale invariances of D3/D5. Expansion
point changes and additive offsets were not generally invariant; for example,
the median D3 distances were $1.73\times10^{-4}$ and 0.00114. These
measurements do not imply functional equivalence.

At $\sigma=10^{-2}$, mean test balanced accuracy across five seeds was:

| Noise model | D0 | D1 | D2 | D3 | D4 | D5 | D4 failure rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Relative derivative noise | 0.320 | 0.472 | 0.640 | 0.692 | 0.552 | 0.584 | 0.016 |
| Additive normalized-derivative noise | 0.320 | 0.424 | 0.404 | 0.328 | 0.240 | 0.404 | 0.072 |

D0 is unchanged by derivative noise because it is acquired from function
values. D4 failure rates in this table are the mean invalid fractions across
five seeds at $\sigma=10^{-2}$; the other descriptors had zero invalid
fractions at this level. Noise results at every registered level and seed are in
[e03b_noise_robustness.csv](../../results/e03b_noise_robustness.csv).
Cancellation and sine/cosine stress tests explicitly distinguish exact-zero,
near-zero, and ill-conditioned descriptors in
[e03b_stress_tests.csv](../../results/e03b_stress_tests.csv); no denominator
is replaced with an epsilon.

All five labeled positive controls, each exactly represented by a dictionary
atom, were reconstructed with one atom to relative errors below
$3.6\times10^{-16}$. These controls verify the sparse-selection path only;
they are not evidence of general approximation capability.

## Prediction-by-prediction assessment

| Preregistered prediction | Observation |
| --- | --- |
| Signature is invariant to output amplitude and input scale on nonsingular functions. | Confirmed algebraically and to float64 tolerance in the transformation checks. |
| Signatures distinguish some families but do not uniquely identify functions. | Supported: D3 test accuracy was 0.76, yet different-rate exponentials have practically identical signatures and distinct sampled values. |
| D5 can recover signature invariances without adjacent nonlinear ratios. | Confirmed algebraically and empirically for amplitude/input rescaling. A broad numerical-stability advantage was not established. |
| Signature distance may poorly predict basis-transfer suitability. | Supported for practical selection: D3/D4 top-k errors were worse than derivative/value baselines and independent selection; D4 correlations were near zero. |
| Strong classification need not imply useful basis sharing. | Confirmed in this dataset: D3 led family classification but not basis transfer. |

## Limitations and unresolved questions

- The family set, random parameter ranges, 19-atom dictionary, atom budgets,
  calibration grid, and evaluation domain are fixed and finite.
- The anchor-aligned scenario can produce enormous but finite errors when
  $R_0$ ratios are large. The optional transforms are deterministic and add
  two counted scalars; they are not a free or universally stable operation.
- The family classifier is 1-nearest-neighbor with train-only feature
  standardization. Different metrics or classifiers could change accuracy,
  but would not repair the observed transfer errors already measured.
- The 5-seed noise sweep is a small diagnostic; it does not estimate
  population-level uncertainty.
- D4 is a fitted nine-parameter compression of D3, not additional
  information. Its optimizer can converge while the resulting parameters
  remain poor descriptors for transfer.
- No learned or adaptive dictionary, neural compression, vector-valued
  reconstruction, GPT-2 evaluation, or external analytic-function corpus
  was tested.

## Reproduction and verification

From the repository root, with the research dependencies installed:

```bash
python -m pytest -q tests/test_e03b_structural_descriptors.py
python -m ruff check experiments/synthetic/e03b_structural_similarity.py tests/test_e03b_structural_descriptors.py
python experiments/synthetic/e03b_structural_similarity.py --smoke
python experiments/synthetic/e03b_structural_similarity.py
python -m pytest -q
```

The final E03-B runner took 47.48 seconds in the recorded environment
(Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2; CPU, float64).
The focused test file passed 17 tests, Ruff passed, the smoke test passed,
and the full repository suite passed all 82 tests.

Results and raw records:

- [Results JSON](../../results/e03b_results.json) and
  [metadata JSON](../../results/e03b_metadata.json)
- [Descriptors](../../results/e03b_descriptors.csv),
  [classification](../../results/e03b_classification.csv), and
  [family distances](../../results/e03b_family_distances.csv)
- [Independent bases](../../results/e03b_independent_bases.csv),
  [all transfer pairs](../../results/e03b_transfer_pairs.csv), and
  [transfer summaries](../../results/e03b_transfer_summary.csv)
- [Transform robustness](../../results/e03b_transform_robustness.csv),
  [noise robustness](../../results/e03b_noise_robustness.csv), and
  [stress tests](../../results/e03b_stress_tests.csv)
- [All generated figures](../../results/figures/)
