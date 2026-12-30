# E04 protocol: joint functional reconstruction and shared bases

## Question and predictions

E04 tests when a collection of scalar analytic functions can share a smaller
functional atom pool than independent reconstructions. The eight predictions
H1-H8 in this protocol are fixed before the smoke test and full run. They are
hypotheses, not acceptance criteria or assumed outcomes.

## Target construction

Inputs are float64 scalars. Each collection has $p\in\{4,8,16\}$ outputs,
each generated from exactly three active atoms. All collections use five
deterministic generation seeds `{0,1,2,3,4}` and signed coefficients in
`[-1.5,-0.5] U [0.5,1.5]`. Atom and coefficient generation are seeded
separately. The following regimes are generated:

| Regime | Ground-truth support pattern |
| --- | --- |
| A1 complete sharing | Three atoms are used by every output, with output-specific signed coefficients. |
| A2 partial sharing | Two atoms are common and each output has one additional atom. |
| A3 no sharing | Three distinct atoms per output, sampled without replacement. |
| A4 structural similarity | Three nearby exponential rates per output; output-center spacing is 0.025, 0.05, or 0.1. Rates become distinct across outputs as spacing increases. |

For A1-A3, families are sampled from exponentials, simple rationals,
fractional powers, logarithms, sine, and cosine. Target atom functions in the
in-dictionary condition are drawn without replacement from the fixed
candidate dictionary. If a requested family has no unused candidate left,
another unused family is drawn so every support remains unique. In the
off-grid condition, continuous parameter values strictly between candidate
grid points are used: exponential rates are sampled within 0.025-wide
candidate intervals; rational and logarithmic rates within 0.1-wide
intervals; power rates within those same intervals with exponents 0.75 or
1.25; and trigonometric frequencies within 0.5-wide intervals. No target
atom is inserted into the candidate dictionary. A4 uses exponential atoms
and is repeated at all three spacing levels in both dictionary conditions.
For output index $i$ and
output count $p$, its center rate is
$\lambda_i=(i-\lfloor p/2\rfloor)\,\Delta$, with support rates
$\{\lambda_i-0.025,\lambda_i,\lambda_i+0.025\}$. Its in-dictionary rates lie
on the exponential candidate grid; off-grid rates are shifted by 0.0125,
halfway between grid points.

The fixed candidate dictionary consists of exponentials with rates from -1
to 1 in increments of 0.025 (including the zero-rate constant exponential);
rational atoms
$(1-rx)^{-1}$ for $r\in\{\pm0.1,\pm0.2,\pm0.3,\pm0.4\}$; powers
$(1+rx)^q$ for those signed rates and $q\in\{0.5,1,1.5\}$; logarithms
$\log(1+rx)$ for those signed rates; and sine/cosine atoms at frequencies
0.5, 1, 1.5, and 2. The dictionary is fixed before generation, shared by
B0-B4, and finite on every input used.

Every target output uses three distinct atoms within that output. Supports
may overlap across outputs in A1/A2/A4. Signed coefficients are generated
for every collection. The runner records output cancellation ratios and the
numerical rank/condition spectrum of each generating atom matrix; it does not
assume random atoms are independent.

## Data splits, noise, and model selection

The calibration grid has 25 points on `[-0.5,0.5]`. Validation points are
disjoint and lie in `[-0.75,-0.70] U [0.70,0.75]`. The held-out test grid is
reported in two disjoint portions: interpolation on `[-0.5,0.5]` excluding
calibration points, and extrapolation on `[-0.68,-0.52] U [0.52,0.68]`.
All targets are analytic on the full `[-0.75,0.75]` domain. No test points
are used for support, degree, rank, or tolerance selection.

Calibration observations are clean or receive independent additive
Gaussian noise with $\sigma\in\{10^{-4},10^{-2}\}$ times each output's
calibration RMS. Each noise draw is shared across methods for the same
collection, using the five deterministic seeds. Validation and test function
values are noiseless synthetic measurements and are used only for model
selection and final evaluation, respectively.

The validation selector uses a fixed worst-output relative-error target of
0.05. Within each method, select the least stored-byte option meeting that
target; if none does, select the option with lowest validation worst-output
error, breaking ties by lower bytes. Model-size curves retain every tested
option in addition to this selected result. Separate matched-budget curves
choose among candidate options using validation error under common serialized
byte and estimated evaluation-work limits. These limits are derived from
the pooled candidate options, not test errors.

## Methods

- **B0 independent sparse OMP:** per-output OMP paths of sizes 1 through 6;
  supports and coefficients are selected/fitted independently.
- **B1 deduplicated B0:** pool identical selected dictionary atoms; preserve
  B0 supports' coefficients and exactly the same predictions.
- **B2 S-OMP:** normalized-output simultaneous OMP, with one common pool of
  1 through at most $\min(3p,25)$ atoms and least-squares coefficient refits.
- **B3 partial sharing:** S-OMP common prefixes of size 0, 1, or 2, then up
  to three output-specific OMP atoms per output; final coefficients are
  refit on each output's combined support.
- **B4 low-rank functional model:** calibration-fitted degree-12 Chebyshev
  basis with every rank from 1 through $\min(p,13)$ evaluated.
- **B5 ground-truth oracle:** refit known generating supports. It is
  explicitly labeled as an oracle, excluded from competitive rankings, and
  included only to establish attainable error/support controls.

The OMP candidate columns are normalized by calibration-grid Euclidean norm.
S-OMP additionally normalizes every output by its calibration RMS, so
cross-output atom selection has equalized output scales. All methods use the
same noisy calibration matrix and are evaluated on the same validation and
test grids.

## Complexity convention

All representation byte counts use this explicit compact binary convention:
float64 values occupy 8 bytes, dictionary/pool indices 4 bytes, family codes
and parameter-count fields 1 byte each, and a model header occupies 8 bytes.
The fixed dictionary definition is counted once separately and excluded
from per-model bytes for B0-B4. B0 stores per-output fixed-dictionary indices
and coefficients. B1 stores unique dictionary indices once, then per-output
pool indices and coefficients. B2/B3 report both dense coefficient matrices
and sparse coefficient/index encodings. B4 stores the fitted polynomial
factorization. B5 off-grid atom definitions include family and continuous
parameter values. The outputs report dense and sparse coefficient counts,
support/index bytes, per-model bytes, and fixed dictionary bytes separately.

Estimated evaluation work reports unique nonlinear atom evaluations and
coefficient multiply-adds separately. The sum is an explicit operation
proxy, not an assumed wall-clock ratio. B4 reports Chebyshev recurrence
work and output factor multiply-adds. CPU fitting and evaluation times are
measured separately; timing is descriptive and may be noisy.

The sampled functional matrix is computed from calibration values only.
Report numerical/effective rank and the 90%, 95%, and 99% energy ranks, plus
the verified rank of the generating atom matrix. Held-out target matrices
are never used for SVD-based model selection or rank claims. A low
calibration functional rank is evidence about sampled output dependence,
not a certificate of minimum atom count in the restricted dictionary.

Near-zero output norms use the threshold defined in the mathematical
formulation. Undefined per-output relative errors, rank-deficient fits, and
nonfinite results receive explicit statuses and counts; none are silently
clipped or replaced.

## Fixed hypotheses

1. Exact common generating atoms can reduce distinct nonlinear evaluations
   and may reduce storage.
2. Deduplicating independent supports may explain much of that gain.
3. Partial sharing can reduce work without forcing all outputs to use a
   dense shared coefficient matrix.
4. Sufficiently separated independent functions should resist exact sharing
   at strict tolerances.
5. Nearly coincident atoms may be approximately compressible despite exact
   functional independence.
6. Calibration functional rank is informative but need not equal restricted
   dictionary complexity.
7. The maximum individual minimum is a lower bound and is not generally
   attained.
8. Joint selection must beat deduplication at matched storage and compute
   budgets to support a practical advantage.

## Outputs and reproduction

The runner writes `e04_model_results.csv`, `e04_selected_models.csv`,
`e04_matched_budgets.csv`, `e04_rank_results.csv`, `e04_supports.csv`,
`e04_metadata.json`, and figures named `e04_*.png` under `results/`.
The smoke test checks identities, exact B0/B1 prediction equivalence,
support/rank controls, in/off-grid domain validity, and finite fit behavior.
Run from the repository root after installing the `research` extras:

```bash
python -m pytest -q tests/test_e04_joint_functional_reconstruction.py
python -m ruff check experiments/synthetic/e04_joint_functional_reconstruction.py tests/test_e04_joint_functional_reconstruction.py
python experiments/synthetic/e04_joint_functional_reconstruction.py --smoke
python experiments/synthetic/e04_joint_functional_reconstruction.py
```

E01 through E03-B artifacts are inputs for context only and are not modified.
No neural-network, E05, or language-model experiment is part of E04.
