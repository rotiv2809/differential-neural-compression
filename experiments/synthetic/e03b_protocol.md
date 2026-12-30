# E03-B preregistered protocol

This protocol and the preliminary E03 audit are written before the E03-B
smoke test and before any E03-B output is generated. The prior E03 artifacts
are read-only inputs and will not be overwritten.

## Question and predictions

E03-B asks whether differential signatures are useful for **selecting a
shared functional basis**, not merely whether they reconstruct a function.
The following predictions are fixed:

1. $M_n$ is invariant under $s_n\mapsto A\lambda^n s_n$ wherever all
   required denominators are defined.
2. Signatures can group some structural families but cannot uniquely
   identify arbitrary functions. In particular, pure exponentials with
   different rates have identical $M_n=1$ and can have different values on
   the evaluation interval.
3. Scale-canonical Taylor coefficients can recover the same amplitude/input
   rescaling invariance without forming adjacent nonlinear ratios.
4. Signature distance may poorly predict functional basis transfer because
   the signature removes scale information.
5. Good family classification need not imply good cross-function basis
   transfer.

Practical support requires signature-based neighbor selection (D3 or D4) to
beat **each** derivative/value baseline by at least 5% in mean held-out
transfer error for all three sparse budgets in both original-coordinate and
anchor-aligned scenarios. It must also have negative descriptor-distance vs
transfer-penalty rank correlation for at least two of the three budgets in
each scenario. Otherwise the practical hypothesis is not supported. This
criterion is not changed after observing results.

## Mathematical identities and descriptor definitions

Raw derivatives and Taylor coefficients are distinct:

$$
s_n=f^{(n)}(x_0),\qquad c_n=\frac{s_n}{n!},\qquad
R_n=\frac{s_{n+1}}{s_n},\qquad
M_n=\frac{s_ns_{n+2}}{s_{n+1}^2}
=\frac{n+2}{n+1}\frac{c_nc_{n+2}}{c_{n+1}^2}.
$$

Under $s'_n=A\lambda^n s_n$,

$$
M'_n=\frac{A\lambda^n s_n\,A\lambda^{n+2}s_{n+2}}
{(A\lambda^{n+1}s_{n+1})^2}=M_n,\quad
R'_n=\lambda R_n,\quad c'_n=A\lambda^n c_n.
$$

For nonzero $s_0,R_0$, D5 uses the specified canonical coefficient

$$
\tilde c_n=\frac{c_n}{s_0R_0^n}.
$$

This is invariant to the same output-amplitude and input-scale transform:
its numerator and denominator both acquire the factor $A\lambda^n$.
Neither this identity nor signature invariance implies functional equality.
For example, $e^{0.4x}$ and $e^{1.3x}$ both have $M_n-1=0$, but their
normalized values differ on nonzero $x$.

All derivative descriptors use the same analytic raw jet $s_0,\ldots,s_{11}$:

| ID | Descriptor | Fixed definition |
| --- | --- | --- |
| D0 | Normalized function values | 12 values selected by a fixed index rule from the 41-point calibration grid in $[-0.5,0.5]$, divided by their vector RMS. |
| D1 | Normalized Taylor coefficients | $c_n/c_0,\ n=0,\ldots,11$. |
| D2 | Derivative ratios | $R_n=s_{n+1}/s_n,\ n=0,\ldots,9$. |
| D3 | Raw structural signature | $M_n-1,\ n=0,\ldots,9$. |
| D4 | Fitted signature parameters | The fixed E03 mixed $k=3$ signature-space fit; nine atom parameters, sorted by $(\rho,\alpha,\theta)$. |
| D5 | Scale-canonical Taylor coefficients | $\tilde c_n,\ n=2,\ldots,11$; the constant first two canonical entries are omitted. |

D0 uses 12 function-value observations, not the derivative jet; these are
a subset of the separately declared 41 calibration observations and do not
include functional-evaluation points. D1-D5 all use the same 12 derivative
observations. D4 has nine fitted parameters and the
existing E03 bounds, deterministic starts, tolerance and per-start
optimization budget. No fitted ground-truth parameter is given to a
descriptor or classifier.

Exact zeros, local near-zero denominators, non-finite quantities, undefined
anchors, unidentifiable all-zero signature signals, and failed optimizations
receive explicit statuses. No descriptor is repaired with an epsilon.
Near-zero tests use a preregistered relative threshold $10^{-12}$ against
the relevant local derivative/coefficient neighborhood. Descriptor
standardization and PCA are fit on training data only.

## A. Function-family identification

The primary dataset contains 240 deterministic targets: 24 targets in each
of ten classes:

1. single exponential;
2. two positive exponentials with distinct ordered rates;
3. shifted simple rational;
4. shifted real fractional power;
5. shifted logarithm;
6. sine;
7. cosine;
8. exponential plus rational;
9. exponential plus logarithm;
10. exponential, rational and logarithm mixture.

There are ten classes with 24 targets each. The split is fixed per class at
14 train, 5 validation and 5 test targets using split
seed 2026. Generation uses seed 303. Parameters vary amplitudes, rates,
exponents, phases, centers and mixture weights. Exponential rates are sampled
from $[0.3,1.4]$; the two-exponential rates are ordered in
$[0.15,0.7]$ and $[0.8,1.6]$; shifted rational/fractional/log rates have
magnitude in $[0.1,0.35]$ and centers in $[-0.2,0.2]$; fractional
exponents are in $[0.4,2.1]$; trigonometric frequencies are in
$[0.4,2.0]$ with phases in $[-\pi,\pi]$. Positive amplitudes are in
$[0.5,2]$; mixture weights are in $[0.2,1.2]$; applicable offsets are
in $[-0.5,0.5]$. The complete generation rule and sampled parameters are
written to the result tables. All main targets are finite on $[-1,1]$.

Family labels do not enter descriptor construction. A standardized 1-nearest
neighbor classifier uses Euclidean distance, with feature means/scales fit on
the 140 training descriptors only. Ties are resolved by stable target ID.
Validation scores are reported but do not select descriptor parameters.
Test accuracy, balanced accuracy, macro F1, confusion matrices, test-set
silhouette, and valid-descriptor coverage are reported separately. PCA is
fit on training descriptors and shown only as an interpretation plot.

## B. Invariance and robustness

The held-out test targets are separately transformed by:

- output amplitude $A\in[0.5,2]$;
- input rescaling $x\mapsto\lambda x$, $\lambda\in[0.75,1.25]$;
- expansion-point changes $x_0\in[-0.2,0.2]$;
- additive output offsets in $[-0.5,0.5]$.

Transform draws use seed 314. For noisy derivative descriptors, the five
seeds are `{0,1,2,3,4}` and
$\sigma\in\{0,10^{-8},10^{-6},10^{-4},10^{-2}\}$. Relative noise is
$s_n(1+\sigma z_n)$. Additive noise is
$s_n+\sigma d z_n$, where $d=\max_{0\le n\le11}|s_n|$ for the clean
jet. If the clean jet is identically zero, the descriptor is marked
undefined rather than assigned a fallback scale. The same seeded
perturbation vector is shared by D1-D5 within a configuration. D0 is
unaffected by derivative noise. No invariance is assumed for additive
offsets or a changed expansion point in general; any limited invariance is
reported as measured.

Each target's perturbation generator is initialized from the noise seed and
the first 32 bits of SHA-256 of its stable target ID. Thus the same
configuration reuses the same $z_n$ vector across descriptors, and repeated
runs do not depend on process-randomized hash values.

For classification-versus-noise, clean training descriptors and the
training-only scaler are held fixed; noisy test derivatives are transformed
and evaluated against that same training set. Coverage and error rates are
reported together. Separate cancellation/near-zero stress cases include
analytic exponential cancellations and sine/cosine expansion points with
zero or near-zero anchors/denominators; these do not enter the main
classification scores.

## C. Functional-basis transfer

The fixed dictionary is generated independently of the random target
parameters and contains 19 atoms:

- constant $1$;
- exponentials $e^{rx}$, $r\in\{-1,-0.5,0.5,1\}$;
- rationals $(1-rx)^{-1}$, $r\in\{-0.35,-0.2,0.2,0.35\}$;
- powers $(1+rx)^p$, $r\in\{-0.3,0.3\}$,
  $p\in\{0.6,1.5\}$;
- logarithms $\log(1+rx)$, $r\in\{-0.3,0.3\}$;
- sine and cosine atoms at frequencies $0.8$ and $1.6$.

All dictionary atoms are analytic on $[-1,1]$. Random target parameters
are continuous and are not inserted into this dictionary. Explicit,
labeled positive controls may equal a dictionary atom; they are not mixed
into the main random-target test set.

For every target, sparse bases of sizes one, two and three are selected by
the same deterministic greedy forward-selection procedure, minimizing
relative least-squares error on 41 calibration points in $[-0.5,0.5]$.
The selected coefficients are refit by linear least squares on those same
calibration points. Reconstruction is evaluated on a disjoint grid covering
$[-1,-0.5)\cup(0.5,1]$. The calibration function values are identical
across descriptors and target pairs; descriptor normalization uses only
training targets.

D0 uses 12 fixed values from each target's calibration grid, so its
information source is function-valued calibration data, not the held-out
evaluation grid. The 41 calibration values remain available to the common
sparse-basis selector in every descriptor comparison.

In the original-coordinate scenario, a source target's selected atom IDs
are frozen and only linear coefficients are fitted to the destination's
calibration values. For each test target $g$, transfer is evaluated from
every training source $f$, giving 140-by-50 directed source/test pairs per
budget. The basis-transfer penalty is
$\mathrm{err}(g\mid B_f)-\mathrm{err}(g\mid B_g)$. Relative error ratios
are undefined with status `near_zero_independent_error` when the independent
error is at most $10^{-12}$; no epsilon ratio is used.

An optional anchor-aligned scenario estimates two deterministic transforms
from the shared derivative jet:
$a=s_0^g/s_0^f$ and $b=R_0^g/R_0^f$, applying
$a\phi_j(bx)$ to each frozen source atom. These two anchor-derived
transformation scalars are explicitly counted in addition to the $k$
linear coefficients; they are not optimizer-tuned. Zero/near-zero anchors,
non-finite scales and transformed dictionary domain violations are recorded
as alignment failures. Because the $k$ linear coefficients are refit freely,
the common output multiplier $a$ is algebraically absorbed into those
coefficients and does not change the selected span; only the input rescaling
$b$ can change the basis span. Both scalars are still reported and counted as
requested, while this redundancy is kept explicit when interpreting aligned
results.

For each descriptor and atom budget, report Spearman correlation between
descriptor distance and transfer penalty; mean transfer error for top-1,
top-3 and top-5 descriptor neighbors; a seeded 50-draw random-neighbor
baseline; an independent-basis baseline; and the best empirical source
transfer as a retrospective oracle. The oracle is not a deployable method.
Absolute penalties and valid-denominator ratios are reported. The
anchor-aligned scenario is separate from zero-cost sharing in original
coordinates.

An independent or transfer fit is `valid` only when inputs and fitted
coefficients are finite, the selected design matrix has full column rank,
and its 2-norm condition number is at most $10^{12}$. Finite errors from
invalid/rank-deficient fits remain in the pair table but are excluded from
neighbor rankings, correlations, random baselines, and the oracle. An
evaluation is labeled `functionally accurate` when its held-out relative
$L_2$ error is at most $10^{-3}$; this descriptive threshold does not alter
the preregistered support criterion above. Relative transfer-error ratios
are undefined when the independent held-out error is at most $10^{-12}$.

### Transparent protocol correction

After the first successful result generation, inspection found that the
initial D0 implementation sampled its 12 values on $[-1,1]$, overlapping
the held-out evaluation interval used in Experiment C. That could leak
evaluation information into D0-based neighbor selection. The final run
therefore replaces only D0's sampling grid with 12 fixed points from the
41-point calibration grid. The training/test split, atom dictionary,
reconstruction procedure, sample counts, metrics, and preregistered support
threshold are unchanged. The earlier D0 numbers are discarded and must not
be cited. This is a documented information-leakage correction, not a change
to the hypothesis or success criterion.

After the final run, we also noticed that the initial protocol required
negative Spearman correlation between
descriptor distance and transfer penalty. That sign is inconsistent with
the stated prediction that *smaller* distances should accompany *smaller*
penalties; for those definitions, a positive correlation has the expected
direction. The correlation sign is reported without recoding it. The
preregistered correlation condition is not used as evidence in favor of the
hypothesis, and the unchanged primary mean-transfer-error requirement is
reported separately.

## Runtime and outputs

The smoke test checks identities, descriptor coverage/statuses, deterministic
splits and a small transfer matrix before the full sweep. The full runner
must remain CPU-only and use float64. Pairwise transfer matrices are cached
once per target/budget/scenario and reused for all descriptor rankings to
avoid redundant basis fits. The experiment writes E03-B-prefixed CSV/JSON
files and figures; no E01/E02/E03 output is overwritten.

Required figures: intra/inter descriptor distances; classification metrics;
confusion matrices; classification versus noise; descriptor distance versus
transfer penalty; basis-transfer error by neighbor strategy; and descriptor
validity/failure rates. Reproduction commands and measured runtime are added
to the final report after the full run.
