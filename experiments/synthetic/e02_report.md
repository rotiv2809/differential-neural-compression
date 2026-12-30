# E02 — Spectral Identification versus Differential Signature Identification

## Scope and pre-registered predictions

E02 compares identification of two positive real exponential modes using
minimal and overdetermined Prony, a rank-two matrix pencil, direct nonlinear
fitting, variable projection, and differential signatures with a matched
anchor-based derivative-space control. No neural-network compression is
included. The predictions below are fixed before executing the sweep:

1. Minimal Prony recovers nondegenerate noiseless mixtures exactly up to
   floating-point error.
2. Parameter identifiability deteriorates as `q=mu/lambda` approaches 1.
3. Redundant observations and SVD may improve numerical behavior, especially
   with noise; this is a hypothesis, not a guaranteed ranking.
4. The `M_n-1` signal weakens as `q` approaches 1.
5. Functional reconstruction can remain accurate while individual
   amplitudes or modes are inaccurate.
6. Deterministic signatures are transformations of the same observed
   derivative information; they do not add independent information. Their
   practical value depends on whether the transformed representation makes
   fitting or structural comparison easier.

The favorable-region thresholds are also fixed before execution:
relative interpolation function error `<= 1e-2`; relative mode error
`<= 1e-1` with at least 80% valid solutions. The phase diagram reports both
criteria separately; it does not choose a winning method.

## Mathematical and numerical protocol

At `x0=0`, use raw derivatives
`s_n=A*lambda^n+B*mu^n`; Taylor coefficients `s_n/n!` are not used in
identification. The grid fixes `A=1`, varies `B/A` over `{0.1,1,10}`,
`q` over `{0.1,0.3,0.5,0.7,0.9,0.99,0.999}`, and `lambda` over
`{0.5,1,2}` with `mu=q*lambda`. Each seed/configuration draws the length-40
analytic derivative sequence and applies the same deterministic noise draw
before the sequence is truncated to each observation budget `N` in
`{4,8,16,32}`. The noise models and additive normalization are reused from
E01: multiplicative `s_n*(1+sigma*z_n)` and additive noise in `s_n/s_0`,
rescaled by `s_0`. `sigma` is `{0,1e-8,1e-6,1e-4,1e-2}` and seeds are
`{0,1,2,3,4}`. Every method at the same `N` receives the identical noisy
sequence; a SHA-256 digest of those observations is recorded.

This yields 12,600 noisy observation configurations before the estimator
dimension. Minimal Prony always uses only the first four values and is
labelled with an information budget of four, even when `N` is larger.
Overdetermined Prony uses the recurrence rows supported by all `N` values.
The matrix pencil uses balanced shifted Hankel matrices and rank-two
truncated SVD. The reported Hankel diagnostics include the singular values,
the retained rank-two condition number, and the full condition number.

Direct nonlinear fitting estimates positive amplitudes and ordered positive
modes using log-amplitude, log-rate and bounded `q` parameters. Bounds are
`A,B in [exp(-20),exp(20)]`, `lambda in [exp(-12),exp(4)]`, and
`q in [1e-8,1-1e-8]`. Its fixed initialization is based on `s_0,s_1`, not
the true parameters: `A=B=clip(|s_0|/2,exp(-19),exp(19))`,
`lambda=clip(1.5*s_1/s_0,2*exp(-12),20)`, and `q=0.5`. Variable projection
uses the same initial rate and q, then solves for nonnegative amplitudes by
least squares at each objective evaluation. The signature method fits
`q,t=B/A` to defined `M_n` values from initial `q=0.5,t=1`, with
`t in [exp(-20),exp(20)]`. The matched
anchor control uses the same q/t initialization, bounds and optimizer
budget, but fits the derivatives reconstructed from the observed anchors:

```text
lambda = (s_1/s_0) * (1+t)/(1+t*q)
mu = q*lambda
A = s_0/(1+t)
B = t*A
```

The explicit minimal-Prony control uses
`D=s_0*s_2-s_1^2`,
`S=(s_0*s_3-s_1*s_2)/D`, and
`P=(s_1*s_3-s_2^2)/D`. Its second implementation solves the equivalent
two-row recurrence system for `(S,P)`; both then solve the quadratic and
recover amplitudes by a linear least-squares solve.

All four nonlinear methods use at most 80 function evaluations and
`ftol=xtol=gtol=1e-9`. Direct, variable-projection and anchor-derivative
residuals are divided by the maximum absolute observed derivative (a common
scale, not a per-order reweighting); signature residuals are divided by the
maximum absolute observed `M_n-1` signal. Failures,
nonphysical estimates, negative discriminants, complex pencil roots and
optimizer termination states remain in the output; configurations are not
removed.

For each real estimate, mode errors use the ordering `lambda>=mu` and mean
absolute/relative error across the two modes; amplitude errors follow that
mode pairing. Functional errors include absolute RMSE, relative L2 error and
maximum absolute error on 101 interpolation points in `[-1,1]`, plus
separate metrics on 50 points in each extrapolation interval
`[-2,-1)` and `(1,2)`. Held-out derivative errors use orders `N..39`.
Estimation validity and function approximation are reported separately.
Runtime is wall time around one method call, including its optimization.

The information-equivalence control reconstructs `s_2,s_3` from observed
`s_0,s_1,M_0,M_1`, then runs minimal Prony on those four reconstructed
values. It is a consistency check against Prony on the original first four
observations, not a competing method.

## Implementation walkthrough

The runner is `e02_spectral_identification.py`; reusable estimators and
evaluation helpers live in that module. Torch CPU `float64` tensors hold the
analytic derivative sequence, recurrence matrices, Hankel matrices,
singular values, and observed signatures. A length-`N` sequence creates a
recurrence design of shape `(N-2,2)`. The matrix pencil uses `H0,H1` with
matching shape `(L,K)`, where the balanced dimensions satisfy `L+K=N`; the
first two left/right singular vectors reduce the pencil to `(2,2)`. SciPy's
bounded least-squares driver operates on float64 arrays converted from those
tensors. Each fitted model returns a common result record, from which
parameter, function and held-derivative metrics are computed.

## Results

The fixed sweep completed in **394.56 s**: 12,600 observation configurations,
113,400 method/configuration rows (nine estimators/controls each), and 2,520
grouped summary rows. Each result row includes the shared-observation digest.
No configuration was dropped. The focused command
`python -m pytest -q tests/test_e02_spectral_identification.py` passed **9
tests in 1.84 s**; the full command `python -m pytest -q` passed **50 tests
in 3.46 s**.

On clean `N=4` observations, all 630 minimal-Prony records per formula
representation (the two zero-noise models and five seeds duplicate the same
clean data) were valid. For the explicit formulas, mean relative mode error
was `6.80e-8`, mean relative amplitude error `3.36e-4`, and mean relative
interpolation error `3.98e-11`; the worst relative amplitude error was
`7.06e-3`. The linear-system form was similarly accurate (mean relative
mode/amplitude errors `1.62e-10` / `3.23e-7`). Explicit and linear-system
estimates agreed to a maximum absolute coordinate difference of
`3.96e-11` for `q<=0.9`, but that maximum rose to `1.26e-6` at `q=0.99` and
`1.28e-2` at `q=0.999` (the worst case had `B/A=10`). This is direct evidence
of finite-precision deterioration in the minimal equations near mode
coalescence, not a discrepancy in their algebraic derivation.

On clean `N=32` data, overdetermined Prony and the matrix pencil recovered
parameters with mean relative mode errors `9.94e-8` and `8.21e-11`, and
absolute interpolation RMSEs `6.05e-8` and `2.64e-8`; their relative
interpolation errors were `1.51e-8` and `7.53e-9`. Mean absolute
extrapolation RMSEs were `9.58e-8` and `4.64e-8`, with relative
extrapolation errors `3.83e-9` and `2.26e-9`. At `q=0.999`, retained
rank-two Hankel condition numbers averaged `1.42e7`; at `q=0.99` they
averaged `1.43e5`, and at `q=0.9` `5.43e3`. The full Hankel condition number
can be around `1e24` or larger in noiseless data because the exact matrix
has rank two; the retained rank-two condition is the informative diagnostic
for this pencil.

Parameter and functional errors did not always move together. For signature
NLS at `q=0.999`, clean `N=32`, the mean relative amplitude error was `1.61`
while interpolation RMSE was `6.60e-9` and relative interpolation error was
`2.89e-10`. This is a concrete case of poor parameter identification
alongside accurate function approximation. The matched-anchor derivative
fit also had mean relative amplitude error `2.34`, interpolation RMSE
`2.47e-6`, and relative interpolation error `3.56e-7` in that slice.

For `N=32`, `sigma=1e-2`, each noise-model/method cell has 315 cases. Median
relative mode and interpolation errors, with valid-solution counts, were:

| Method | Noise model | Valid / 315 | Median mode relative error | Median interpolation relative error |
| --- | --- | ---: | ---: | ---: |
| Minimal Prony | Multiplicative | 168 | 0.531 | 0.00704 |
| Minimal Prony | Additive normalized | 152 | 0.635 | 0.00601 |
| Overdetermined Prony | Multiplicative | 113 | 0.663 | 0.0132 |
| Overdetermined Prony | Additive normalized | 155 | 0.600 | 0.00643 |
| Matrix pencil | Multiplicative | 140 | 0.399 | 0.00918 |
| Matrix pencil | Additive normalized | 203 | 0.0695 | 0.00552 |
| Signature NLS | Multiplicative | 315 | 0.107 | 0.00680 |
| Signature NLS | Additive normalized | 265 | 0.281 | 0.00586 |

These are grid-specific medians over all `q`, amplitude ratios, rates and
seeds; they do not establish a method ranking. Some methods also produced
very large tail errors, particularly in extrapolation, which means the
median alone understates worst-case behavior. Metrics are retained for all
finite real estimates, including nonconverged or nonphysical fits; the
valid-solution column is reported separately.

Across all 12,600 cases per method, valid/failed solution counts were:
minimal Prony explicit `10,436/2,164`; minimal Prony linear
`10,436/2,164`; overdetermined Prony `10,252/2,348`; matrix pencil
`10,610/1,990`; direct nonlinear fit `8,163/4,437`; variable projection
`9,710/2,890`; signature NLS `11,273/1,327`; anchor derivative NLS
`11,470/1,130`; and the signature-Prony equivalence control
`10,436/2,164`. “Valid” requires convergence and positive, distinct ordered
modes and positive amplitudes. Finite estimates from nonvalid fits remain in
the result table and can still have function-error metrics.

There was one negative-discriminant failure in overdetermined Prony and
seven complex-root failures in the matrix pencil; minimal Prony encountered
no exactly singular denominator in this grid. The `s_0,s_1,M_0,M_1`
reconstruction test passed. On clean data, its Prony estimates agreed
closely with direct minimal Prony at ordinary separations, while the
maximum coordinate difference reached `1.28e-2` in the most ill-conditioned
case, consistent with cancellation during signature evaluation.

The truncated-SVD matrix-pencil construction follows Hua and Sarkar,
“Matrix Pencil Method for Estimating Parameters of Exponentially
Damped/Undamped Sinusoids in Noise” (1990).

The per-method mean wall time across configurations ranged from `0.14 ms`
for explicit minimal Prony and `0.45 ms` for the matrix pencil to `9.89 ms`
for direct nonlinear fitting; signature and anchor fits averaged about
`4.55–4.59 ms`. These are CPU timings in this run and include Python/SciPy
overhead.

Under the pre-fixed phase thresholds and requiring at least 80% valid
solutions within a `(q,sigma)` cell, the numbers of favorable cells out of
35 were: minimal Prony, 26 function / 22 mode; overdetermined Prony,
15 / 20; matrix pencil, 16 / 22; direct nonlinear, 2 / 4; signature NLS,
22 / 19; anchor derivative NLS, 25 / 20. These aggregates average across
the other grid dimensions and both noise models. The phase diagram shows
mean function error, mean mode error and valid-solution fraction separately.
See the phase diagram and full rows before drawing conclusions from these
aggregated cells.

The method rows are in `../../results/tables/e02_results.csv`; grouped
counts and averages are in `../../results/tables/e02_summary.csv`.
Automatically generated parameter, function, noise, mode-separation,
runtime, information-budget and phase-diagram plots are under
`../../results/figures/`.

The full runner command was
`/usr/bin/time -f 'elapsed_seconds=%e' /home/rotiv2809/.venvs/ml/bin/python experiments/synthetic/e02_spectral_identification.py`
(`394.56 s`). After the phase diagram was expanded to include the validity
fraction panel, plots were regenerated from the saved CSV; the estimator
results and fixed criteria were unchanged. The plot-only command is
`/usr/bin/time -f 'elapsed_seconds=%e' /home/rotiv2809/.venvs/ml/bin/python experiments/synthetic/e02_spectral_identification.py --plots-only`
and completed in **14.11 s**.

## Agreement with predictions

Prediction 1 was supported for clean, nondegenerate cases, with measurable
finite-precision error near `q=1`. Prediction 2 was supported by the
increasing Prony-form disagreement and retained Hankel conditioning as the
modes approached one another. Prediction 3 was conditional: redundancy and
SVD performed very well on clean data, but the noisy results varied by noise
model and did not uniformly improve valid counts or errors. Prediction 4 was
supported by the analytical `M_n-1` signal decline (the mode-separation plot).
Prediction 5 was observed in the high-`q` signature and anchor examples
above. Prediction 6 is supported by the exact recurrence test and the
close—but not bit-identical—Prony equivalence results; the transformation
adds no mathematical information, though finite precision changes its
numerical path.

## Limitations and unresolved questions

The finite grid and five seeds do not establish general performance.
Prony and pencil methods are sensitive to cancellation and finite precision;
the nonlinear methods depend on bounds, initialization and stopping rules.
Relative errors for near-coincident modes can be large while their sum
approximates the measured function. Extrapolation is more sensitive to rate
errors than interpolation. The selected grid, Gaussian perturbations and
fixed optimization budget do not cover correlated errors, model mismatch,
complex modes or more than two exponentials. Further work should test
confidence intervals, other noise spectra, and principled choices of
truncation rank and derivative weighting.
