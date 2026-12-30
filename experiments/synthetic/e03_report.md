# E03 — Heterogeneous differential-signature families and reconstruction

## Executive result

E03 tested whether bounded, compact models of

$$
M_n=\frac{s_ns_{n+2}}{s_{n+1}^2}
=\frac{n+2}{n+1}\frac{c_nc_{n+2}}{c_{n+1}^2},
\qquad c_n=\frac{s_n}{n!},
$$

reconstruct heterogeneous analytic functions more effectively than matched
Taylor-coefficient fitting, direct truncated Taylor evaluation, and Padé
approximants. The clean signature-generated controls were reconstructed with
small in-interval errors, as expected for targets generated from the candidate
families. For heterogeneous targets, coefficient-space fitting had slightly
lower aggregate interpolation errors than signature-space fitting; neither
learned representation matched the direct Taylor baseline's in-interval
errors over this particular observation grid. Additional atoms and the shift
parameter often reduced interpolation error, but higher-order coefficient
recovery remained weak. These are scoped empirical results, not evidence of
general superiority or novelty.

The Padé control reproduced the clean reciprocal-rational target to roughly
`1e-16` relative error on both evaluation regions, but its overparameterized
denominator equations were rank deficient. Thus accurate function values did
not imply a valid or well-conditioned Padé solution.

## Predictions fixed before execution

The preregistered predictions are preserved in
[the protocol](e03_preregistered_protocol.md):

1. Exact-compatible signature families should recover clean compatible targets.
2. Shifted algebraic atoms may help functions with shifted derivative-order decay.
3. Richer families may overfit observed orders.
4. Signatures and anchors do not add information to the same finite jet.
5. Padé should be a strong rational-target control.
6. Low signature-fitting loss need not imply accurate functional reconstruction.
7. No consistent advantage for signature-space fitting is assumed.

No criteria or bounds were changed after execution.

## Analytical controls

Raw derivatives and Taylor coefficients were kept distinct:

$$
s_n=f^{(n)}(0),\qquad c_n=s_n/n!.
$$

The coefficient representation gave the following analytical controls:

| Target | Raw derivatives | Signature prediction |
| --- | --- | --- |
| $A e^{\lambda x}$ | $s_n=A\lambda^n$ | $M_n=1$ |
| $(1-\lambda x)^{-1}$ | $s_n=n!\lambda^n$ | $M_n=1+1/(n+1)$ |
| $(1-\lambda x)^{-p}$ | $s_n=\lambda^n(p)_n$ | $M_n=1+1/(p+n)$ |
| $(1+\lambda x)^p$ | $s_n=\lambda^n p^{\underline n}$ | $M_n=(p-n-1)/(p-n)$ |
| $C+\log(1+\lambda x)$, $n\ge1$ | $s_n=(-1)^{n-1}(n-1)!\lambda^n$ | $M_n=1+1/n$ for $n\ge1$ |

For the shifted logarithm, the constant anchor changes $M_0$; with the
specified $C=2,\lambda=0.4$, $M_0=-2$. The unshifted logarithm has
$c_0=0$ and $M_0=0$, but an anchor-based recurrence cannot reconstruct it
from $c_0,c_1$; it was retained as a zero-anchor diagnostic, not counted as
a successful reconstruction.

Focused tests check these derivative and signature identities, all four atom
families (including signed and zero $\rho$), exact-zero/ill-conditioned
denominators, sign changes, the coefficient recurrence, and synthetic-series
reference convergence. The E03 test file contains 14 passing tests.

## Experimental design and budgets

The run used NumPy `float64`, 18 targets (five nonsingular analytical
controls, one unshifted-log diagnostic, nine heterogeneous amplitude
configurations, and three signature-generated controls), $N\in\{8,16\}$
observed Taylor coefficients, and reconstruction through degree 32. The
primary interpolation interval was $[-0.5,0.5]$; generalization was
evaluated on $[-1,-0.5)\cup(0.5,1]$, inside the target analyticity domains.
There were 1,476 observation configurations: one clean case and two noise
models at four levels and five deterministic seeds. Both methods received the
same coefficient vector for every configuration, checked by observation
SHA-256.

Noise models were relative coefficient noise
$c_i(1+\sigma z_i)$ and additive coefficient noise
$c_i+\sigma\max_j|c_j|z_i$. Additive coefficient noise is distinct from the
raw-derivative additive noise in E01/E02.

| Representation | Independent parameters, including anchors | NFEV budget |
| --- | ---: | ---: |
| Algebraic $k=1,2,3$ | 4, 6, 8 | 120 per fit |
| Geometric $k=1,2,3$ | 4, 6, 8 | 120 per fit |
| Mixed $k=1,2,3$ | 5, 8, 11 | 120 per fit |
| Shifted mixed $k=1,2,3$ | 6, 10, 14 | 120 per fit |
| Direct observed Taylor polynomial | 8 or 16 | not optimized |
| Padé $[3/4]$ at $N=8$, $[7/8]$ at $N=16$ | 8 or 16 | linear least squares |
| Exact target Taylor degree 32 | 33 | oracle truncation reference |

M1 (signature space) and M2 (coefficient space) used the same two starts,
parameter bounds, trust-region-reflective least squares, tolerance
$10^{-9}$, and maximum 60 function evaluations per start. For M2, the
signature-generated coefficient residuals and observed higher coefficients
were each scaled by their vector RMS. Both objectives included observed
$c_0,c_1$ as fixed anchors; the anchors were not supplied from ground truth.
The [complexity table](../../results/tables/e03_model_complexity.csv) gives
observation and parameter budgets explicitly.

### Implementation walkthrough

The family evaluator receives an order vector of shape `(n_signatures,)` and
flattened atom parameters of shape `(k * parameters_per_atom,)`. It reshapes
the latter to `(k, parameters_per_atom)`, evaluates each atom into a
`(k, n_signatures)` float64 array, and sums over `k` to produce the predicted
signature vector. The Taylor recurrence keeps `c0` and `c1` fixed and
recursively computes `c[n+2]` from `M_n` without forming factorials.

M1 residuals have shape `(N-2,)`. M2 reconstructs the observed coefficient
prefix from the same predicted signature vector and returns a residual of
shape `(N-2,)`. The Padé solve fixes the denominator constant to one; its
linear system has one row per coefficient equation and one column per
remaining denominator coefficient. Diagnostics retain rank, condition,
solver status and poles. Local signature denominator ratios are measured
relative to each adjacent coefficient triple, not to one global threshold.
Exact zero, local ill-conditioning, sign change, non-finite value, optimizer
convergence, finite output, validity and grid accuracy are tracked separately.

## Results

The full run emitted 39,852 rows: 17,712 rows for each learned objective,
1,476 each for direct Taylor, Padé and the exact degree-32 reference. The
following error percentiles use finite interpolation evaluations; the count
of finite/converged/valid/accurate rows is shown separately so invalid fits
are not silently removed.

| Method | Finite / total | Converged / total | Valid / total | Function-accurate / total | Interpolation relative L2 median / P90 / P99 | Generalization relative L2 median / P90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Signature-space fit | 16,728 / 17,712 | 16,079 / 17,712 | 16,079 / 17,712 | 11,427 / 17,712 | 0.00651 / 0.0400 / 0.0807 | 0.0378 / 0.184 |
| Coefficient-space fit | 16,728 / 17,712 | 16,479 / 17,712 | 16,479 / 17,712 | 11,866 / 17,712 | 0.00621 / 0.0353 / 0.0696 | 0.0330 / 0.163 |
| Direct observed Taylor | 1,476 / 1,476 | 1,476 / 1,476 | 1,476 / 1,476 | 1,398 / 1,476 | $2.16\cdot10^{-6}$ / 0.00524 / 0.0218 | $7.19\cdot10^{-5}$ / 0.00824 |
| Padé | 1,476 / 1,476 | 1,402 / 1,476 | 932 / 1,476 | 876 / 1,476 | $2.17\cdot10^{-6}$ / 0.00527 / 0.0218 | $1.90\cdot10^{-5}$ / 0.0114 |
| Exact degree-32 Taylor reference | 1,476 / 1,476 | 1,476 / 1,476 | 1,476 / 1,476 | 1,476 / 1,476 | $9.40\cdot10^{-17}$ / $1.23\cdot10^{-16}$ / $1.46\cdot10^{-16}$ | $1.73\cdot10^{-15}$ / $1.08\cdot10^{-14}$ |

Absolute functional-error distributions for the non-learned comparisons were:

| Method | Interpolation absolute RMSE median / P90 / P99 | Generalization absolute RMSE median / P90 / P99 |
| --- | ---: | ---: |
| Direct observed Taylor | $4.13\cdot10^{-6}$ / 0.00645 / 0.0432 | 0.000106 / 0.0132 / 0.0492 |
| Padé | $4.17\cdot10^{-6}$ / 0.00668 / 0.0432 | $3.39\cdot10^{-5}$ / 0.0149 / 0.261 |
| Exact degree-32 Taylor reference | $1.05\cdot10^{-16}$ / $2.29\cdot10^{-16}$ / $3.07\cdot10^{-16}$ | $2.27\cdot10^{-15}$ / $2.41\cdot10^{-14}$ / $2.57\cdot10^{-14}$ |

“Function-accurate” means interpolation relative L2 error at most $0.01$
and no recorded evaluation-invalidating status; optimizer convergence and
solution validity are reported separately. It is not a
parameter-identification measure.
For example, the clean reciprocal-rational Padé approximants have relative
errors around $10^{-16}$ on both grids at $N=8$ and $N=16$, but both
systems are rank 1 with condition numbers approximately $2.15\cdot10^{34}$
and $3.05\cdot10^{21}$. They are therefore reported as finite but invalid,
not as successful well-conditioned Padé solves, despite meeting the raw
interpolation error threshold. Over the complete sweep,
Padé status counts were 932 `ok`, 391 with an in-interval real pole, 79
ill-conditioned, and 74 rank-deficient.

End-to-end per-row runtime includes fitting/reconstruction and evaluation as
applicable. The learned methods' optimizer-only times are also recorded
separately. These local CPU timings are descriptive and hardware-dependent.

| Method | End-to-end runtime median / P90 / P99 (ms) | Optimizer-only median / P90 / P99 (ms) |
| --- | ---: | ---: |
| Signature-space fit | 5.37 / 20.60 / 54.62 | 4.37 / 19.78 / 53.80 |
| Coefficient-space fit | 7.86 / 21.45 / 74.59 | 6.96 / 20.76 / 73.70 |
| Direct observed Taylor | 0.520 / 0.871 / 1.041 | not applicable |
| Padé | 0.798 / 1.081 / 1.343 | not applicable |
| Exact degree-32 Taylor reference | 0.514 / 0.861 / 1.031 | not applicable |

For exact-compatible clean controls, the matching algebraic $k=1$ fits
converged and were valid at both observation budgets for M1 and M2, with
interpolation errors below $5\cdot10^{-12}$. The matching mixed $k=2$
fits also converged and were valid, with errors below $1.7\cdot10^{-6}$
(M1) and $1.2\cdot10^{-7}$ (M2). Matching shifted-mixed $k=3$ fits
achieved errors below $1.5\cdot10^{-8}$ (M1) and $2.1\cdot10^{-10}$
(M2), although not every optimizer run met the convergence criterion.
These synthetic controls establish recoverability only for these selected
targets, not general approximation capability.

### Model complexity and held-out orders

The following finite-value error quantiles retain extreme finite outcomes;
missing/non-finite values are separately visible in the raw and summary
tables. These are aggregate distributions over targets, noise levels,
budgets, and model families, not confidence intervals.

| Metric (median / P90 / P99) | Signature-space fit | Coefficient-space fit |
| --- | ---: | ---: |
| Signature absolute RMSE | 1.334 / 58.58 / 2,167.88 | 1.343 / 58.59 / 2,167.90 |
| Signature relative L2 | 0.672 / 0.998 / 1.046 | 0.678 / 0.998 / 1.048 |
| Observed coefficient absolute RMSE | 0.0291 / 0.1133 / 0.1893 | 0.0265 / 0.0922 / 0.1771 |
| Observed coefficient relative L2 | 0.0568 / 0.2570 / 0.5025 | 0.0523 / 0.2299 / 0.4237 |
| Held-out coefficient absolute RMSE | $1.14\cdot10^{-7}$ / 0.000143 / 0.000193 | $1.14\cdot10^{-7}$ / 0.000143 / 0.000193 |
| Held-out coefficient relative L2 | 1.000 / 1.158 / 170.19 | 1.000 / 1.000 / 1.492 |
| Interpolation absolute RMSE | 0.0101 / 0.0444 / 0.0687 | 0.00956 / 0.0394 / 0.0593 |
| Generalization absolute RMSE | 0.0674 / 0.2457 / 0.4367 | 0.0605 / 0.2158 / 0.3562 |

Observed and held-out relative coefficient-error quantiles for the principal
methods were:

| Method | Observed coefficient relative L2 median / P90 / P99 | Held-out coefficient relative L2 median / P90 / P99 |
| --- | ---: | ---: |
| Signature-space fit | 0.0568 / 0.257 / 0.502 | 1.000 / 1.158 / 170.19 |
| Coefficient-space fit | 0.0523 / 0.230 / 0.424 | 1.000 / 1.000 / 1.492 |
| Direct observed Taylor | 0 / 0 / 0 | 1 / 1 / 1 |
| Padé | $1.09\cdot10^{-16}$ / $2.82\cdot10^{-13}$ / 0.00276 | 0.324 / $8.60\cdot10^{11}$ / $1.74\cdot10^{31}$ |

The large P99 absolute signature error and M1 held-out relative error are
retained rather than clipped. A relative error near one on the held-out
Taylor vector means that, in aggregate, the reconstructed high-order
coefficient tail is not close in relative L2; small absolute tail errors
can coexist with this result because the reference coefficients are tiny.
Padé's held-out relative-error outliers are also preserved even though its
median held-out coefficient fit is good.

Adding atoms often reduced **interpolation** error in the paired finite fits:
the fraction of pairs improved ranged from 71% to 84%, with median
higher/lower error ratios around 0.94–0.96. Adding the shift parameter
improved interpolation in 84% (M1) and 86% (M2) of paired finite
comparisons; median ratios were 0.970 (M1) and 0.763 (M2). These are
localized observations aggregated across the preregistered grid, not a
universal benefit of model complexity.

This interpolation improvement did not translate into reliable recovery of
held-out coefficient sequences. Across atom-count comparisons, higher-order
models had larger held-out relative coefficient error in 38% (M1) and 33%
(M2) of finite pairs; the median error ratios were approximately one.
Aggregate held-out relative coefficient-error medians were near one for both
learned methods. This metric is sensitive to the very small magnitudes of
higher Taylor coefficients and should not be confused with the function
error on the fixed interval. It does show that accurate local function
reconstruction does not imply accurate high-order coefficient extrapolation.

The common degree-32 exact target polynomial provides a truncation reference.
The direct Taylor method uses the observed coefficients and is not an
optimized competitor; representation-budget-matched direct Taylor results
are also recorded in the raw table. All methods use the same observed
coefficients per configuration.

### Predictions versus observations

| Preregistered prediction | Outcome |
| --- | --- |
| Exact-compatible families recover clean targets | Supported for the three chosen synthetic controls, with optimizer non-convergence retained for some very accurate fits. |
| Shifted atoms may help shifted order-decay behavior | Localized support: adding $\gamma$ often reduced in-interval error, especially for M2; not universal or independent of model size. |
| Richer families may overfit observed orders | Not a blanket result: interpolation often improved. However, the held-out coefficient sequence did not improve reliably, so order extrapolation remains unsupported. |
| Signatures and anchors add no finite-jet information | Algebraically verified by the recurrence and by the matched finite-jet construction; this is not an empirical superiority claim. |
| Padé is strong on rational targets | Function values were highly accurate for the clean reciprocal rational, while the declared high-degree solves were rank deficient. Functional accuracy and solver validity disagree here. |
| Low signature loss need not imply accurate function reconstruction | In a supplementary post-run diagnostic using normalized objective RMSE below $10^{-3}$, no M1 example exceeded 1% interpolation error; M2 had noisy examples that did. This cutoff was not a registered decision threshold, and the expectation is not established uniformly by the run. |
| No consistent signature-space advantage | Supported: M2 had modestly lower aggregate interpolation and generalization medians and more converged fits. The differences are specific to this grid and budget. |

## Figures and data

- [Clean heterogeneous errors](../../results/figures/e03_clean_heterogeneous_errors.png)
- [Marginal complexity comparisons](../../results/figures/e03_marginal_complexity.png)
- [Method comparison](../../results/figures/e03_method_comparison.png)
- [Noise sensitivity](../../results/figures/e03_noise_sensitivity.png)
- [Raw results CSV](../../results/tables/e03_results.csv)
- [Summary CSV](../../results/tables/e03_summary.csv)
- [Model complexity CSV](../../results/tables/e03_model_complexity.csv)
- [Marginal comparisons CSV](../../results/tables/e03_marginal_comparisons.csv)
- [Machine-readable JSON](../../results/e03_results.json)
- [Run metadata](../../results/e03_metadata.json)

The complete target/noise/family grid and per-fit failure statuses are in the
raw CSV. Summary means and percentiles are descriptive aggregates, not
uncertainty intervals or independent-sample confidence bounds.

## Reproduction and provenance

From the repository root, with the `research` dependencies installed:

```bash
python -m pytest -q tests/test_e03_signature_families.py
python experiments/synthetic/e03_heterogeneous_signatures.py --smoke
python experiments/synthetic/e03_heterogeneous_signatures.py
python experiments/synthetic/e03_heterogeneous_signatures.py --plots-only
python -m pytest -q
```

The final full-run wall time was 391.24 seconds on the recorded local
environment; the runner's timed sweep portion was 375.33 seconds. An initial
run exposed a Matplotlib `boxplot` keyword incompatibility. After correcting
the plotting call and adding per-method end-to-end timing, the full sweep was
rerun; the final run completed and generated all four figures. The focused E03
tests passed (14 tests), and the full repository suite passed (65 tests).
Tests and plots are reproducible with the commands above, subject to package
and hardware/runtime versions.

The E03 code, tests, report and interpretation were produced with AI
assistance, consistent with the repository's [provenance
record](../../docs/provenance.md). This work does not start E04 and makes no
claim of scientific novelty, neural compression benefit, or superiority to
methods not benchmarked here.
