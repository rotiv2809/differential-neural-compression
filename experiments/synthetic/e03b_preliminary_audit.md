# E03-B preliminary audit of E03 evidence

This diagnostic was completed before implementing or running E03-B. It reads
the existing E03 source, CSV/JSON outputs and figures only; no E03 results or
artifacts were modified.

## Why the geometric and mixed curves look alike

The [E03 clean heterogeneous figure](../../results/figures/e03_clean_heterogeneous_errors.png)
does not plot fitted signature sequences. It plots median **functional
interpolation errors** by atom count, aggregating nine heterogeneous targets
and two observation budgets. The figure therefore cannot establish that the
fitted signature sequences themselves are equal.

In the clean heterogeneous rows, the geometric versus mixed median relative
interpolation errors were:

| Objective | k | Geometric | Mixed | Absolute difference |
| --- | ---: | ---: | ---: | ---: |
| Signature-space | 1 | 0.0071655 | 0.0071680 | 0.0000024 |
| Signature-space | 2 | 0.0065897 | 0.0065952 | 0.0000055 |
| Signature-space | 3 | 0.0060091 | 0.0060185 | 0.0000094 |
| Coefficient-space | 1 | 0.0071655 | 0.0071680 | 0.0000024 |
| Coefficient-space | 2 | 0.0065897 | 0.0065952 | 0.0000055 |
| Coefficient-space | 3 | 0.0060091 | 0.0060185 | 0.0000094 |

This close functional-error result is consistent with the mixed fit repeatedly
choosing its smallest allowed algebraic exponent. The E03 bound is
$\alpha\in[0.25,2]$, not a bound containing zero: every one of the 108
signature-space mixed-atom estimates in these clean rows had
$\alpha\le0.250001$. In coefficient space, all `k=1` and `k=3` exponents
were at the lower bound; 32 of 36 `k=2` atom exponents were at the lower
bound. Thus alpha was available but was generally pushed to the boundary,
rather than estimated as a stable interior shape parameter.

The fitted amplitudes/geometric factors also reached their bounds
frequently: theta was at its upper bound for 44% of the clean heterogeneous
atom estimates. Rho reached its upper bound in 44% of signature-space fits
and roughly 67–78% of coefficient-space fits, depending on family and k.
Bound saturation further limits how much the two parameterizations can
separate under the registered E03 bounds.

The fitted sequences are not mathematically identical. For one clean
exponential/rational target at `N=8`, `k=1`, both objectives chose
approximately `theta=0.04`, `rho=0.8`, and the mixed fit chose
`alpha=0.25`. The resulting mixed and geometric signature curves had an
L2 gap of `0.01231` (about 19% of the geometric `M_n-1` norm). The near
overlap in the figure is therefore an overlap in **function error**, not
proof that the signatures are interchangeable or exactly equal.

## Are the two objectives genuinely different?

Yes. The [E03 runner](e03_heterogeneous_signatures.py) uses different
residual vectors:

- Signature-space fitting minimizes predicted minus observed $M_n$, scaled
  by the RMS of observed $M_n-1$.
- Coefficient-space fitting reconstructs coefficients from predicted
  signatures and the observed $c_0,c_1$, then minimizes the residual in
  $c_2,\ldots,c_{N-1}$, scaled by the RMS of those observed coefficients.

Both vectors have length $N-2$, and both use the same bounds, starts and
optimizer budget. Equal vector length and the invertible finite recurrence do
not make the nonlinear least-squares objectives identical: the residual
coordinates and scaling differ. In the clean heterogeneous slice, many
solutions are nevertheless numerically close or land on shared parameter
bounds. For the example above, the normalized objective RMSEs were 0.9234
versus 0.9378 for geometric/mixed signature fits and 0.2635 versus 0.2639
for coefficient fits. These normalized objective values are not comparable
across the two objectives.

## Is the observed error floor optimization failure?

The clean heterogeneous comparison contains 216 fitted rows per objective
(nine targets, two observation budgets, four families and three atom counts).
All selected signature-space fits converged; all selected coefficient-space
fits converged, with one row marked `converged_with_other_start_failures`
because the other start failed. The fit rows were valid. This does not prove
global optimality, but recorded optimizer non-convergence does not explain the
observed floor in this slice.

The fitted signature families have only one to three bounded atoms and often
saturate those bounds. Their clean heterogeneous interpolation-error medians
are about `0.0060–0.0072` for geometric and mixed fits. By comparison, the
direct observed Taylor polynomial has a median relative interpolation error
of `1.91e-7` at `N=8` and `4.23e-13` at `N=16`. This points to a restricted
signature family/bound mismatch as the primary observed limitation, rather
than a logged failure to converge. A local solver can still stop at a
non-global stationary point; this audit did not add multistarts or retune
bounds, so representation limits cannot be cleanly separated from every
possible optimization limitation.

## Scope

These are descriptive facts about the registered E03 clean heterogeneous
slice. They do not establish which signature family is generally preferable,
whether a wider alpha range would improve reconstruction, or whether E03-B's
structural-similarity hypothesis is true. E03 remains unchanged.
