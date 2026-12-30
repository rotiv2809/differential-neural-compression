# E01 — Analytical Properties and Numerical Stability of Differential Signatures

## Status and scope

This report covers E01 only: analytic controls, deterministic perturbation of
scalar derivative sequences, Hankel conditioning and finite Taylor
reconstruction. It does not evaluate compression, dictionary methods or
language models. The experiment is CPU-only and uses PyTorch `float64`.

## Mathematical predictions (fixed before the sweep)

Write the **raw, unscaled derivatives** as `s_n = f^(n)(x0)`. Signatures use
those derivatives:

```text
R_n = s_(n+1) / s_n
M_n = s_n s_(n+2) / s_(n+1)^2
H_n = [[s_n, s_(n+1)], [s_(n+1), s_(n+2)]]
```

For every defined signature,
`M_n - 1 = det(H_n) / s_(n+1)^2`. Taylor evaluation is a separate operation:
its coefficients are `s_n/n!`, not `s_n`.

Predictions to check:

1. For `A exp(lambda*x)`, `M_n = 1`.
2. For `A exp(lambda*x) + B exp(mu*x)` at `x0=0`, with
   `q=mu/lambda` and `t_n=(B/A)q^n`,
   `M_n-1=(1-q)^2 t_n/(1+q t_n)^2` and
   `det(H_n)=AB(lambda*mu)^n(lambda-mu)^2`.
3. For `(1-lambda*x)^(-1)`, `M_n=1+1/(n+1)`.
4. For `log(1+lambda*x)`, `M_n=1+1/n` for `n>=1`.
5. A vanishing `s_(n+1)` makes `M_n` undefined. Opposite-sign amplitudes
   can create exact zeros and sign changes; sine/cosine expansion points
   can place zeros in either a numerator or denominator. Non-finite
   derivatives are reported as overflow, not repaired.
6. To first order under relative derivative perturbations `s_i(1+epsilon_i)`,
   `delta M_n/M_n ~= epsilon_n + epsilon_(n+2) - 2 epsilon_(n+1)`.
   This local relation predicts sensitivity to the perturbations at the three
   participating orders; it does not predict universal amplification.
7. As `q` approaches 1, the mixture signature's mode-separation signal tends
   to zero. Reconstruction becomes poorly informative even when `M_n` itself
   remains close to 1.

The denominator diagnostic is fixed at
`abs(s_(n+1)) <= 1e-12 * max_i(abs(s_i))` for a near-zero classification.
An exact zero is classified separately. Neither category receives an epsilon
substitution; signatures whose denominator is classified near-zero are
reported as unavailable.

## Method

The runner is `e01_analytical_signatures.py`. It computes the positive
exponential-mixture reference sequence analytically as
`s_n = 1 + (B/A)q^n`, storing 33 raw derivatives (`n=0..32`) so all 31
signatures (`n=0..30`) can use `s_(n+2)`. The fixed grid is:

- `q = {0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999}`; `B/A = {0.1, 1, 10}`.
- `sigma = {0, 1e-8, 1e-6, 1e-4, 1e-2}`; seeds `{0,1,2,3,4}`.
- Multiplicative relative noise: `s_n*(1 + sigma*z_n)`.
- Additive normalized noise: add `sigma*z_n` to `s_n/s_0`, then multiply
  back by `s_0`. `z_n` is standard normal; the same seed's normal vector is
  used in both noise models.

The full factorial sweep has 1,050 seed/configuration combinations and
32,550 order-level records. For each noisy sequence, direct noisy Taylor
evaluation and recurrence reconstruction from that same noisy sequence's
signatures use the same truncation orders `2,4,...,32` and points
`{0.1,0.25,0.5}`. The exact analytic function supplies the evaluation target.
These points are inside the mixture's entire-function domain. Taylor terms
are explicitly evaluated as `s_n*x^n/n!`.

The CSV records absolute and relative signature errors, errors in `M_n-1`,
the determinant identity residual, determinant error/conditioning, Hankel
matrix condition and relative perturbation, derivative-reconstruction error,
functional errors, and the residual of the first-order noise prediction.
Undefined quantities are blank and carry a status; no denominator is
silently floored. The five deterministic seeds are reproducibility controls,
not a claim of broad statistical coverage.

### Tensor and array walkthrough

`exponential_mixture` builds `n=[0,...,32]` as a length-33 float64 tensor and
uses elementwise powers for all analytic derivatives at once. Each signature
uses the adjacent three-element slice `[s_n,s_(n+1),s_(n+2)]`; each Hankel
matrix has shape `(2,2)`. A sampled noise vector and every representation
derived from it share shape `(33,)`. The recurrence emits raw derivatives
from the noisy `s_0,s_1` and 31 noisy signatures. Taylor evaluation divides
each raw derivative by its scalar factorial only at evaluation time.
Perturbation vectors are CPU `float64` tensors generated with a local
seeded `torch.Generator`, so runs do not depend on global random state.

## Automated tests

`tests/test_e01_analytical_signatures.py` checks the determinant identity,
the exponential-mixture determinant and signature formulas, rational and
logarithmic predictions, exact/near-zero classification, cancellation,
sine/cosine expansion-point cases and non-finite-input classification.

## Experimental results

The runner completed in **9.32 seconds** and wrote all 32,550 expected
order-level rows. All 32,550 positive-mixture signatures were classified
`defined`; the zero-noise maximum absolute signature error was
`4.44e-16`, and the maximum determinant-identity residual in the sweep was
`4.44e-16`.

The analytical signal decreased strongly toward equal rates. Averaged over
the three amplitude ratios and 31 orders, mean `|M_n-1|` was `3.90e-2` at
`q=0.1`, `1.33e-3` at `q=0.9`, `1.40e-5` at `q=0.99`, and `1.39e-7` at
`q=0.999`. The condition number of `H_0` likewise increased: across
amplitude ratios it ranged from `9.08–52.48` at `q=0.1`,
`1.45e3–4.75e3` at `q=0.9`, and `1.60e7–4.84e7` at `q=0.999`.

At `sigma=1e-2`, mean absolute `M_n` error across all configurations/orders
was `1.92e-2` for multiplicative relative noise and `6.25e-2` for additive
normalized noise. The mean absolute residual of the first-order noise
relation at that level was `3.19e-4` and `7.54e-3`, respectively. At
`sigma=1e-4`, those residual means were `3.18e-8` and `7.05e-7`; their
decrease at smaller perturbations is consistent with the leading omitted
terms being higher order for this setup. These aggregates do not establish a
general noise-amplification law.

At Taylor order 32 and `sigma=1e-2`, the mean maximum absolute functional
error over the three evaluation points was `4.67e-2` (multiplicative) and
`4.85e-2` (additive) for signature reconstruction. The matching direct
Taylor errors from the same perturbed derivative sequences agreed with
signature-reconstructed Taylor errors to floating-point precision. This is
expected from the recurrence when all derivatives are defined; it does not
demonstrate an advantage of either representation. Per-order values,
including signature and derivative errors, are in
`../../results/tables/e01_results.csv`.

The cancellation controls distinguish the cases explicitly: the opposite
sign sequence `1-4*(0.5)^n` has `s_2=0` and changes sign from `s_2` to
`s_3`, so `M_1` is undefined. A denominator `1e-14` against sequence scale
2 is classified near-zero under the stated threshold. For `sin` at `x0=0`,
`M_0=0` is defined while `M_1` is undefined; for `cos` at `x0=0` and
`sin` at `x0=pi/2`, `M_0` is undefined; for `cos` at `x0=pi/2`, `M_0=0`
is defined. A non-finite derivative input is classified as overflow. These
are diagnostic controls, not rows in the positive-mixture sweep.

The focused test command
`/home/rotiv2809/.venvs/ml/bin/python -m pytest -q tests/test_e01_analytical_signatures.py`
reported **27 passed in 1.51s**. The full command
`/home/rotiv2809/.venvs/ml/bin/python -m pytest -q` reported
**41 passed in 3.08s**.

## Agreement with predictions

The automated identities and controls passed. Results agree with the
predicted mixture signal and determinant, the determinant identity, the
zero-noise limit, and the first-order perturbation relation at small noise.
The deterioration of Hankel conditioning and loss of `M_n-1` signal toward
`q=1` also agree with the predictions. At the largest tested noise level,
the first-order relation has visible residual, as expected from truncating
the perturbation expansion. No tested positive-mixture sweep denominator
was singular or classified near-zero; cancellation and non-finite behavior
were checked separately by the analytical-control tests.

## Numerical limitations

Signatures use a squared derivative denominator, so their relative errors
can be large when the exact `M_n-1` signal is small even if absolute error in
`M_n` is small. A small determinant can also be lost to subtraction in
`s_n*s_(n+2)-s_(n+1)^2`; the determinant's conditioning metric and the
matrix condition number are reported separately. Finite-order Taylor
agreement is local evidence only. The finite sweep and five seeds do not
establish behavior for arbitrary functions, perturbation distributions or
orders.

## Unresolved questions

- How should a data-dependent near-zero threshold be chosen for other
  derivative scales and measurement models?
- How do correlated or non-Gaussian derivative errors change the
  first-order relation and its useful range?
- Which scaling or higher-precision strategies preserve determinant
  information near rank-one Hankel matrices without masking true
  singularities?
- How should local signature conditioning be translated into useful
  finite-interval function-reconstruction guarantees?
