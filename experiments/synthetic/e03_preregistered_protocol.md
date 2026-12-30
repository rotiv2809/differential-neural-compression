# E03 preregistered protocol

This protocol is fixed before the E03 smoke or full experiment is run. The
smoke run checks implementation and does not change the full-sweep criteria.

## Mathematical representation

The measured quantity remains the raw-derivative signature

$$
M_n=\frac{s_ns_{n+2}}{s_{n+1}^2}
=\frac{n+2}{n+1}\frac{c_nc_{n+2}}{c_{n+1}^2},
\qquad c_n=\frac{s_n}{n!}.
$$

All iterative reconstructions use Taylor coefficients and

$$
\frac{c_{n+2}}{c_{n+1}}
=\frac{n+1}{n+2}M_n\frac{c_{n+1}}{c_n}\quad(n\geq0),
$$

so no factorially growing raw-derivative sequence is formed in the main
fitting path. Exact zero anchors, exact-zero denominators, locally
ill-conditioned denominators, sign changes and non-finite quantities receive
explicit statuses. A denominator's condition is measured relative to its
own three-coefficient neighborhood; the E01/E02 global raw-derivative
threshold is not reused.

## Signature candidates and fixed bounds

The fitted model is `M_n = 1 + sum(atom_i(n))`, with `k in {1,2,3}`:

| Family | Atom | Independent real parameters per atom |
|---|---|---:|
| Algebraic | `theta/(n+1)^alpha` | 2: `theta, alpha` |
| Geometric | `theta*rho^n` | 2: `theta, rho` |
| Mixed | `theta*rho^n/(n+1)^alpha` | 3: `theta, rho, alpha` |
| Shifted mixed | `theta*rho^n/(n+gamma)^alpha` | 4: `theta, rho, alpha, gamma` |

Bounds are `theta in [-0.04,0.04]`, `rho in [-0.8,0.8]`,
`alpha in [0.25,2]`, and `gamma in [0.5,4]`. Thus all atom coefficients
are real, signed amplitudes and signed geometric factors are allowed, and the
bounded `k<=3` shifted model keeps `M_n > 0`. `rho=0` is defined as one at
`n=0` and zero for `n>0`; restricted families do not carry inactive
parameters. For each model, two observed anchors are additional stored real
parameters: total representation sizes are `2 + k*(2,2,3,4)` for the four
families. The corresponding totals are 4/6/8, 4/6/8, 5/8/11, and 6/10/14.

M1 and M2 use the same family, `k`, bounds, two deterministic initial
parameter vectors, trust-region-reflective least squares, and at most 60
function evaluations per start (120 total). Tolerances are
`ftol=xtol=gtol=1e-9`, with Jacobian-based variable scaling. The starts are
specified in the runner and are independent of target identity and ground
truth. The same candidate fits are used for both objectives.

M1 minimizes RMS-normalized residuals in `M_n-1`; M2 minimizes
RMS-normalized residuals in `c_2..c_(N-1)` generated from the same fitted
signature and the observed `c_0,c_1`. Each objective uses a single global RMS
scale over its residual vector, not per-order weighting. A zero residual
scale uses the documented unit fallback. Optimizer starts and failed fits
remain in result statuses.

## Targets

Six analytical controls are included: a pure exponential with amplitude
`1.3` and rate `0.7`; `1/(1-0.4x)`; `(1-0.4x)^(-0.7)`;
`(1+0.4x)^(1.7)`; `2+log(1+0.4x)`; and the diagnostic
`log(1+0.4x)` with its zero initial anchor.

Heterogeneous targets include the three requested two-family sums, each at
two fixed amplitude settings, plus the exponential/rational/logarithmic
three-family sum at three fixed amplitude triplets. The complete definitions
and coefficients are in the runner. Three additional targets are generated
from known algebraic (`k=1`), mixed (`k=2`) and shifted-mixed (`k=3`)
signature parameters and known anchors. Those generating parameters are not
passed to any estimator. The synthetic-series reference is checked at orders
96 and 128 on the complete evaluation grid.

All primary function targets are evaluated only on `[-1,1]`, inside their
analyticity domains. Interpolation uses 101 points on `[-0.5,0.5]`.
Generalization uses 51 points in `[-1,-0.5)` and 50 points in `(0.5,1]`.

## Observation and method budgets

The observation counts are `N=8` and `N=16` Taylor coefficients, including
`c_0,c_1`. Every method for a configuration receives the same coefficient
vector, identified by SHA-256. Clean observations are run once per target and
budget. Noisy observations use five seeds `{0,1,2,3,4}`, sigmas
`{1e-8,1e-6,1e-4,1e-2}`, and two models:

1. Relative coefficient noise: `c_i*(1+sigma*z_i)`.
2. Additive coefficient noise: `c_i + sigma*max(abs(c_0..c_(N-1)))*z_i`.

The same seeded Gaussian vector is used for both noise models and shared by
all methods for that configuration. This additive Taylor-coefficient noise
model is distinct from the additive raw-derivative noise in E01/E02.

M3 evaluates the observed Taylor polynomial, zero-padded to the common
degree-32 reconstruction vector. For signature candidates with total
representation size no larger than `N`, a separate direct Taylor polynomial
using that same number of observed coefficients supplies the
representation-budget-matched comparison. The exact target Taylor polynomial
through degree 32 is also evaluated to separate fit error from truncation
error.

M4 uses the diagonal-near Padé rule fixed by `N`: for `N=8`, degree `[3/4]`;
for `N=16`, degree `[7/8]`. The denominator constant is one. The free
numerator plus denominator coefficients total `N` real parameters. No degree
is selected using evaluation errors. Rank/condition diagnostics, failed
solves, and real poles on `[-1,1]` are retained explicitly.

## Metrics and decision thresholds

Results report signature absolute/relative errors, observed and held-out
coefficient errors, interpolation and generalization absolute/relative
function errors, solution finiteness/validity/function accuracy, independent
parameter counts, observations, iterations and runtime. Finite error
distributions include mean, median, P90 and P99. Function accuracy is
predefined as relative interpolation L2 error `<=0.01`; invalid,
non-finite, unstable and failed results are counted rather than removed.
Marginal gains from increasing `k` and enabling `gamma` are computed within
matching target/configuration groups and reported without selecting the
best family after seeing the held-out errors.

## Expectations fixed before execution

1. Exact-compatible families should recover clean compatible targets.
2. Shifted algebraic atoms may help functions with shifted derivative-order
   decay.
3. Richer families may overfit observed orders.
4. Signatures plus anchors do not add information to the same finite jet.
5. Padé should be a strong rational-target control.
6. Low signature loss need not imply accurate function reconstruction.
7. No consistent advantage for signature-space fitting is assumed.
