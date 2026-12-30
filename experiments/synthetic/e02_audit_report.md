# E02 diagnostic audit

This is a diagnostic addendum to E02, not a replacement for its report or
conclusions. The original E02 result tables and figures were left unchanged.
The audit retains extreme finite errors and separately records non-finite
metrics and invalid fits.

## Clean nonlinear fit failures

Both derivative-space optimizers use least-squares residuals divided by the
maximum absolute observed derivative. This makes the objective scale-free, but
does not give each derivative order equal weight: when the rate is large,
higher-order raw derivatives dominate. Neither the successful termination flag
nor a small change in the objective proves that the global, exact two-mode
solution was recovered.

The direct fit starts at `q=0.5`, with equal amplitudes inferred from `s0`,
`lambda` initialized from `1.5*s1/s0`, and optimizes `[log(A), log(B),
log(lambda), q]`. Its bounds are `log(A),log(B) in [-20,20]`,
`log(lambda) in [-12,4]`, and `q in [1e-8,1-1e-8]`. It has a budget of 80
function evaluations and `ftol=xtol=gtol=1e-9`. With clean `q=0.999`,
`B/A=1`, `lambda=2`, and `N=32`, the direct fit reports convergence after 19
evaluations, but returns `mu=0.2515` and `B=55.95` instead of `mu=1.998` and
`B=1`; its interpolation relative error is 10.79. Near-coincident modes make
the parameterization poorly identifiable, while the initial `q=0.5` is far
from the solution.

Variable projection uses the same initial rate and `q=0.5`, the same bounds
for rate and `q`, and the same stopping budget. In a clean `q=0.1`,
`B/A=10`, `lambda=2`, `N=32` case, the optimizer terminates in one evaluation
with `B=0` on the nonnegative-amplitude boundary. It reports convergence, but
the result is not physically valid and its interpolation relative error is
10.25. An active zero-amplitude solution can make the projected objective
locally uninformative about the missing mode.

The signature and anchored derivative NLS comparisons have matching
optimization budgets and bounds: both start at `q=0.5, log(t)=0`, use
`q in [1e-8,1-1e-8]`, `log(t) in [-20,20]`, `max_nfev=80`, and all three
tolerances at `1e-9`. This verifies comparable parameter bounds and budgets;
the two objectives still use different observations and residual definitions.

## Extreme errors and validity categories

There are **338 finite metric entries above `1e100`** in the outlier inventory.
These are not 338 distinct fits: a fit may contribute more than one metric.
The most frequent affected metrics are extrapolation maximum absolute error
(118), interpolation maximum absolute error (80), interpolation absolute RMSE
(46), interpolation relative error (30), and extrapolation absolute RMSE and
relative error (25 each). Fourteen held-out-derivative relative errors also
exceed `1e100`. The inventory includes configuration, estimate, status,
convergence, physical validity, and metric value for each entry.

Representative causes:

* With additive normalized noise `sigma=0.01`, `q=0.5`, `B/A=0.1`,
  `lambda=2`, `N=4`, seed 0, minimal Prony estimates
  `lambda=299.51`, `mu=1.9504`, `A=5.13e-9`, and `B=1.0746`. The returned
  solution is finite, physically valid, and marked converged, yet its
  interpolation relative error is `2.20e120`; extrapolation evaluation
  overflows. Additive noise can overwhelm the small higher derivatives that
  determine the recurrence.
* For the same noise level with `q=0.7`, `B/A=10`, `lambda=2`, `N=4`, seed
  0, signature NLS returns rates `358.55` and `1.4851` with amplitudes
  `2.21e-8` and `10.7459`. It is marked converged and physically valid, but
  interpolation relative error is `5.78e145`. With only four derivatives,
  this fit uses two signatures for two fitted parameters and has no residual
  degrees of freedom.
* At `q=0.999`, `B/A=0.1`, `lambda=0.5`, additive `sigma=0.01`, `N=4`,
  seed 0, signature NLS estimates `lambda=186.17`, `mu=0.50796`, and
  amplitudes `3.72e-9` and `1.0746`. Its extrapolation relative error is
  `2.86e150`; it is finite and physically valid, but did **not** converge
  within 80 evaluations.

Thus a finite estimate, a convergence status, physical validity, and
functional accuracy are different criteria. For example, on clean `N=32`
data (630 cases per method, including both zero-noise model labels), direct
NLS has 630 finite parameter sets, all 630 physically valid, 365 converged
(and therefore valid) fits, and 440 fits meeting interpolation relative error
`<=0.01`; variable projection has 630 finite sets, 540 converged, 510
physically valid/valid, and 510 meeting the threshold. The complete grouped
tables report finite-parameter,
converged, physically valid, valid, and function-accurate counts separately.

## Error distribution and scaling

`e02_audit_quantiles.csv` reports mean, median, 90th and 99th percentile for
each error metric, method, observation count, noise level, and noise model.
Non-finite metric counts and fit-status counts are separate columns; the
finite quantiles retain all finite outliers. Means can be dominated by sparse
explosive errors: across all configurations, minimal explicit Prony has
interpolation-relative-error mean `6.98e116`, median `6.35e-7`, P90
`6.55e-3`, and P99 `7.31e-2`. Its mean is therefore not representative of a
typical run.

The scaling audit divides each exact baseline observation vector by its
maximum absolute value, applies each estimator to that same normalized vector,
and restores estimated amplitudes by the same factor. Every regenerated
observation vector matched its original E02 SHA-256 digest before fitting.
The audit covers 12,600 configurations and 63,000 method/configuration rows;
the original results remain the baseline.

* Minimal and overdetermined Prony and Matrix Pencil are effectively unchanged:
  the respective valid counts remain 10,436, 10,252, and 10,610 out of 12,600.
  Their aggregate interpolation-error median/P90/P99 remain unchanged to the
  displayed precision. These methods are homogeneous in a global observation
  scale; normalization does not repair information lost to noise or
  ill-conditioning.
* Matrix Pencil's rank-two Hankel condition number is also essentially
  invariant: relative change median `5.9e-15`, P99 `2.1e-9`, and maximum
  `1.1e-7`. Full condition numbers can vary more when numerically null
  singular values dominate their denominator.
* The direct nonlinear fit shows small changes, not a general improvement:
  valid fits decrease from 8,163 to 8,054; aggregate interpolation relative
  error median changes from `3.7146e-5` to `3.7141e-5`, and P90 from
  `2.0867e-2` to `2.0535e-2`. The mean changes from 1.735 to 1.163 because
  the extreme tail is sensitive to small optimizer/rounding changes.
* Variable projection is likewise nearly unchanged: valid fits increase from
  9,710 to 9,717; interpolation relative error median changes from
  `1.0904e-5` to `1.0903e-5`, with P90 `2.0457e-2` to `2.0438e-2`.

The nonlinear objectives already normalize residuals by maximum observation
magnitude. For the direct audit, amplitude initialization and bounds were
shifted by `-log(scale)` so they represent the same original amplitude bounds;
returned amplitudes are restored before scoring. The scaled direct fit is
therefore a numerically equivalent formulation, not a different statistical
weighting. The small differences above are optimizer and floating-point
effects, not evidence that global scaling generally improves identification.

## Shared phase scales and retained baseline

The two audit phase diagrams use a shared `LogNorm` from `1e-12` to `1e2`
across all method panels in each comparable plot. Values above `1e2` remain in
the data and appear saturated red; black crosses identify cells with less
than 80% valid solutions. The original E02 phase diagram, report, result CSV,
and summary CSV were not edited.

## Reproduction and audit artifacts

From the repository root, run:

```bash
/home/rotiv2809/.venvs/ml/bin/python -m pytest -q tests/test_e02_spectral_identification.py
/usr/bin/time -p /home/rotiv2809/.venvs/ml/bin/python -m pytest -q
/usr/bin/time -p /home/rotiv2809/.venvs/ml/bin/python -m experiments.synthetic.e02_diagnostic_audit
```

The focused tests passed: **10 passed**; the full suite passed: **51 passed
in 4.21 seconds**. The audit command completed in
**276.34 seconds** and verified all 12,600 observation hashes. It generated:

* [`e02_audit_quantiles.csv`](../../results/tables/e02_audit_quantiles.csv)
* [`e02_audit_outliers.csv`](../../results/tables/e02_audit_outliers.csv)
* [`e02_scaling_audit.csv`](../../results/tables/e02_scaling_audit.csv)
* [`e02_scaling_summary.csv`](../../results/tables/e02_scaling_summary.csv) (200 groups)
* [`e02_audit_metadata.json`](../../results/e02_audit_metadata.json)
* [`e02_audit_scaling_comparison.png`](../../results/figures/e02_audit_scaling_comparison.png)
* [`e02_audit_phase_function.png`](../../results/figures/e02_audit_phase_function.png)
* [`e02_audit_phase_modes.png`](../../results/figures/e02_audit_phase_modes.png)

No E03 work was started.
