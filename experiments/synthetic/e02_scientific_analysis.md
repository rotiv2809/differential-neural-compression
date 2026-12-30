# E02 — Spectral Identification versus Differential Signature Identification

**Scientific analysis, including diagnostic audit | Status:** no consistent practical advantage established for signature identification of two positive real exponential modes; localized benefits observed under some noise settings.

**Provenance:** This AI-assisted analysis interprets the original E02
execution report, diagnostic audit, and repository outputs; it does not
replace them. See the repository's [provenance record](../../docs/provenance.md).

## 1. Research question

Does identifying a two-exponential mixture through its normalized differential signature improve parameter recovery, functional accuracy, robustness or computational efficiency compared with established spectral methods and an otherwise matched derivative-space estimator?

E02 follows the E01 numerical characterization. The aim is controlled comparison, not a claim of architectural novelty or neural-network compression.

## 2. Related work and mathematical formulation

Prony-type methods identify exponential sequences through homogeneous linear recurrences. Matrix Pencil methods recover modes through shifted Hankel matrices and an eigenvalue problem, with SVD commonly used to exploit redundancy and obtain a low-rank representation. These are established approaches to exponential-sum identification, including under noise.

For the known model class

$$
s_n=A\lambda^n+B\mu^n,\qquad A,B>0,\quad\lambda>\mu>0,
$$

define $S=\lambda+\mu$ and $P=\lambda\mu$. Then

$$
s_{n+2}=Ss_{n+1}-Ps_n.
$$

Four consecutive observations are sufficient for algebraic recovery in the nondegenerate noiseless case. With $D=s_0s_2-s_1^2$,

$$
S=\frac{s_0s_3-s_1s_2}{D},\qquad
P=\frac{s_1s_3-s_2^2}{D},\qquad
\{\lambda,\mu\}=\left\{\frac{S\pm\sqrt{S^2-4P}}{2}\right\}.
$$

The amplitudes are then found through a linear system. The determinant $D=AB(\lambda-\mu)^2$ explains the loss of numerical separation when the rates approach one another. A closed-form solution is therefore not a conditioning guarantee.

For the signature-based estimator,

$$
q=\frac{\mu}{\lambda},\qquad t=\frac BA,
$$

$$
M_n-1=\frac{(1-q)^2tq^n}{(1+tq^{n+1})^2}.
$$

After fitting $q,t$, reconstruct

$$
\lambda=\frac{s_1}{s_0}\frac{1+t}{1+tq},\quad
\mu=q\lambda,\quad A=\frac{s_0}{1+t},\quad B=tA.
$$

This changes the nonlinear parameterization using two observed anchors; it neither reduces total degrees of freedom in the original model nor adds derivative information. In particular, $s_0,s_1,M_0,M_1$ reconstruct $s_2,s_3$ on the nonsingular domain. The matched anchored derivative-space control uses the same $q,t$ parameterization, initial values and optimization budget, making it essential to distinguish the signature objective from the parameterization itself.

## 3. Protocol and predictions fixed before the sweep

The supplied technical report records these predictions: exact noiseless recovery by minimal Prony for nondegenerate modes; deteriorating identifiability as $q\to1$; conditional benefits of redundant observations and SVD; shrinking signature separation signal; potentially different parameter and functional errors; and no additional information from the signature transformation.

The fixed grid uses $A=1$, three amplitude ratios $B/A\in\{0.1,1,10\}$, three rates $\lambda\in\{0.5,1,2\}$, seven ratios $q\in\{0.1,0.3,0.5,0.7,0.9,0.99,0.999\}$, four observation budgets $N\in\{4,8,16,32\}$, five noise scales from zero to $10^{-2}$, two E01 noise models and five seeds. The length-40 derivative vector is generated before truncation to $N$. Methods at the same $N$ share the identical noisy observations.

- **12,600 observation configurations and 113,400 estimator/control rows**, across nine methods or controls. Clean rows repeat the same deterministic observations across noise-model labels and seeds.
- Minimal Prony uses exactly four values, irrespective of how many observations are available. Other estimators can use additional values.
- Functional metrics cover interpolation on $[-1,1]$ and extrapolation on $[-2,-1)$ and $(1,2]$; derivatives of orders $N$–39 are held out.
- The four nonlinear estimators use at most 80 function evaluations and tolerances $10^{-9}$. The signature and anchored derivative fits share their $q,t$ initialization and bounds. Derivative-space objectives scale residuals by maximum observation magnitude, whereas the signature objective scales by maximum $|M_n-1|$; these are different residual weightings.
- Validity requires convergence and positive, distinct ordered rates with positive amplitudes. Functional accuracy is a separate quantity. Finite estimates from nonvalid fits are retained in error summaries.
- Before execution, favorable thresholds were fixed at relative interpolation error at most $10^{-2}$ and relative mode error at most $10^{-1}$, with at least 80% valid solutions.

No ground-truth parameter values were passed to the estimators. This comparison studies a known two-mode positive-real model class, not unsupervised family discovery.

## 4. Results

### 4.1 Clean-data identification

On clean $N=4$ data, all 630 records per minimal Prony implementation were valid (63 unique parameter configurations repeated across the two zero-noise labels and five seeds). Explicit minimal Prony achieved mean relative mode error $6.80\times10^{-8}$, mean relative amplitude error $3.36\times10^{-4}$ and mean interpolation relative error $3.98\times10^{-11}$. The linear-system implementation achieved mean mode and amplitude errors of $1.62\times10^{-10}$ and $3.23\times10^{-7}$ respectively.

The maximum coordinate difference between the algebraically equivalent minimal Prony implementations grew from $3.96\times10^{-11}$ for $q\leq0.9$ to $1.28\times10^{-2}$ at $q=0.999$, showing floating-point sensitivity in nearly degenerate regimes.

| Method (clean $N=32$) | Mean relative mode error | Mean relative interpolation error | Mean relative extrapolation error |
|---|---:|---:|---:|
| Overdetermined Prony | $9.94\times10^{-8}$ | $1.51\times10^{-8}$ | $3.83\times10^{-9}$ |
| Matrix Pencil | $8.21\times10^{-11}$ | $7.53\times10^{-9}$ | $2.26\times10^{-9}$ |

The retained rank-two Hankel condition number averaged $5.43\times10^3$ at $q=0.9$, $1.43\times10^5$ at $q=0.99$, and $1.42\times10^7$ at $q=0.999$. Full condition numbers can be much larger because the exact noiseless larger Hankel matrix has rank two; the retained rank-two condition number is the pertinent diagnostic for the pencil.

### 4.2 Identifiability is not approximability

At $q=0.999$ on clean $N=32$ observations:

| Estimator | Mean relative amplitude error | Interpolation RMSE | Relative interpolation error |
|---|---:|---:|---:|
| Signature NLS | 1.61 | $6.60\times10^{-9}$ | $2.89\times10^{-10}$ |
| Anchored derivative NLS | 2.34 | $2.47\times10^{-6}$ | $3.56\times10^{-7}$ |

Nearly coincident modes can give a highly accurate function approximation despite large individual amplitude errors. Consequently, parameter recovery and function approximation must remain separate evaluation objectives. These aggregate error measures do not imply that every configuration in the slice produced a valid converged fit.

### 4.3 High-noise regime: a localized signature benefit

For $N=32$, $\sigma=10^{-2}$, and 315 records per method/noise-model cell, the report gives:

| Method | Noise model | Valid / 315 | Median relative mode error | Median relative interpolation error |
|---|---|---:|---:|---:|
| Minimal Prony | Multiplicative | 168 | 0.531 | 0.00704 |
| Minimal Prony | Additive | 152 | 0.635 | 0.00601 |
| Overdetermined Prony | Multiplicative | 113 | 0.663 | 0.0132 |
| Overdetermined Prony | Additive | 155 | 0.600 | 0.00643 |
| Matrix Pencil | Multiplicative | 140 | 0.399 | 0.00918 |
| Matrix Pencil | Additive | 203 | 0.0695 | 0.00552 |
| Signature NLS | Multiplicative | **315** | **0.107** | **0.00680** |
| Signature NLS | Additive | **265** | 0.281 | 0.00586 |

The signature estimator reports higher validity than the three displayed spectral estimators in both high-noise cells. It also has lower median mode error than those estimators in multiplicative noise, and competitive median interpolation errors. Matrix Pencil has better median mode and interpolation errors in the additive-noise cell than signature NLS. These are grid-specific medians; they do not capture extreme tails, and the reported medians include finite nonvalid estimates. They should not be read as a comparison restricted to mutually valid paired runs.

Minimal Prony uses four observations even in this $N=32$ table, so its lower information budget must accompany any comparison.

### 4.4 Aggregate validity, favorable regions and cost

| Estimator | Valid / 12,600 | Valid fraction | Favorable function cells / 35 | Favorable mode cells / 35 |
|---|---:|---:|---:|---:|
| Minimal explicit Prony | 10,436 | 82.8% | **26** | **22** |
| Overdetermined Prony | 10,252 | 81.4% | 15 | 20 |
| Matrix Pencil | 10,610 | 84.2% | 16 | **22** |
| Direct nonlinear fit | 8,163 | 64.8% | 2 | 4 |
| Variable projection | 9,710 | 77.1% | Not quoted | Not quoted |
| Signature NLS | 11,273 | 89.5% | 22 | 19 |
| Anchored derivative NLS | **11,470** | **91.0%** | 25 | 20 |

The linear minimal-Prony implementation and signature-Prony equivalence control also had 10,436 valid configurations. The phase counts use the pre-fixed thresholds and aggregate across other grid dimensions and both noise models. No universal method ranking follows from those aggregations.

The report gives mean wall times of 0.14 ms for minimal explicit Prony, 0.45 ms for Matrix Pencil, 9.89 ms for direct nonlinear fitting, and 4.55–4.59 ms for the two anchored nonlinear fits. The latter therefore cost about 32–33 times minimal Prony and about 10 times Matrix Pencil under this implementation and timing protocol. Timings are method-call runtimes, not end-to-end derivative-acquisition costs.

**Crucial matched-control result:** applying the same anchor-based $q,t$ parameterization directly to derivative residuals produced more valid fits and more favorable function and mode cells than fitting the signature. The transformation itself therefore has no demonstrated consistent aggregate advantage over its closest comparator, even though its noiseless and some high-noise results can be strong.

## 5. Diagnostic audit

### 5.1 Optimization failures are not impossibility results

The direct and variable-projection estimators normalize residuals with a single global scale, leaving high-magnitude derivative orders disproportionately influential. Their fixed initialization and 80-evaluation budget also limit the search. Exact reconstruction exists for clean targets in the model class; failed fits therefore do not establish inferior representational capacity.

The audit documents a clean direct fit with $q=0.999$, $B/A=1$, $\lambda=2$, $N=32$ that reports convergence but estimates $\mu=0.2515$ and $B=55.95$ rather than $\mu=1.998$ and $B=1$, with interpolation relative error 10.79. A clean variable-projection case terminates at the zero-amplitude boundary and produces relative error 10.25. These are algorithm/configuration-specific failures, not evidence against variable projection in general.

### 5.2 Extreme functional tails

The audit retained **338 finite metric entries above $10^{100}$**. These entries are not 338 distinct fits. In one additive-noise signature NLS example ($N=4$, $q=0.7$, $B/A=10$, $\lambda=2$, $\sigma=0.01$, seed 0), the estimator returns rates 358.55 and 1.4851, with a tiny amplitude on the large-rate mode; interpolation relative error reaches $5.78\times10^{145}$. The minimal Prony estimator also exhibited explosive cases.

This is consistent with exponential sensitivity to rate errors away from the expansion point, and with an underinformative noisy four-observation system. A finite, converged and positive estimate can still have catastrophic functional error. The same bounds on $q,t$ do not by themselves guarantee a bound on the reconstructed rate $\lambda$.

Across all configurations, for minimal explicit Prony the finite interpolation-error mean was $6.98\times10^{116}$, while median, P90 and P99 were $6.35\times10^{-7}$, $6.55\times10^{-3}$ and $7.31\times10^{-2}$. The mean alone is therefore unsuitable as an indicator of typical behavior; the tails and non-finite metrics must nevertheless remain visible.

### 5.3 Global scaling audit

The audit repeated five conventional estimators with the same observations divided by their global maximum absolute value, restoring amplitudes after estimation. All 12,600 observation hashes matched; 63,000 audit rows retained their comparison to the original results.

- Minimal Prony, overdetermined Prony and Matrix Pencil retained the same valid counts and displayed error quantiles.
- Direct nonlinear validity changed from 8,163 to 8,054; variable-projection validity changed from 9,710 to 9,717.
- The retained rank-two Matrix Pencil condition number changed by a median relative $5.9\times10^{-15}$.
- The derivative-space objectives already used a global residual normalization, so the scaled fit is essentially an equivalent numerical formulation.

This is a negative result for **global max-normalization as a remedy** in this setup. It does not rule out per-order weighting, covariance-aware whitening, or more suitable nonlinear initialization. The differential signature is invariant under a geometric rescaling of the derivative sequence, not merely a common scalar factor, so the scaling audit does not reproduce the signature transformation.

The audited shared-color phase diagrams retain errors above $10^2$ as saturated red and mark cells below 80% validity. This enables visual comparison without changing the original results or deleting extreme failures.

## 6. Scientific verdict

| Prediction / hypothesis | Assessment |
|---|---|
| Noiseless algebraic recovery in nondegenerate exponential mixtures | Supported, with measurable finite-precision deterioration near coalescence |
| Mode separation becomes harder as $q\to1$ | Supported |
| Redundant observations or SVD uniformly improve performance | Not supported as a uniform statement; observed benefits are conditional |
| Accurate functions can coexist with poor parameter recovery | Supported |
| Signatures and anchors introduce new information | Not supported; nonsingular transformation is algebraically invertible |
| A consistent practical benefit of the signature objective over conventional and matched controls | Not demonstrated |

**Conclusion:** differential-signature identification is capable of high clean-data accuracy and exhibits a localized validity and median-error benefit in certain noisy configurations. However, the matched anchored derivative-space estimator achieved stronger aggregate validity and favorable-cell counts, spectral methods were substantially faster, and all relevant estimators can encounter severe numerical failures. These results do not justify replacing classical spectral identification for this known two-exponential model on the tested grid. They also do not prove that the signature representation is useless for other model classes.

The practical decision is to close E02 as a controlled negative result for the
**claim of consistent signature advantage**, retaining the observed positive
regimes and the audit. Any future claim of advantage must distinguish
model-class expressiveness, parameterization, observation weighting, and
computational cost. This integration does not start E03.

## 7. Limitations

This analysis is based on supplied reports and metadata, not on independent reruns or direct inspection of all raw CSV rows. The comparison uses a fixed positive-real two-mode model, finite grid, Gaussian noise, five deterministic seeds and limited optimizer budgets. Other rate/amplitude ranges, signed or complex modes, model mismatch, additional modes, improved weighting, multi-start or regularized fitting are outside the evaluated scope. The four-observation minimum and full-jet methods do not receive equal effective information. Aggregate validity is not a functional-accuracy guarantee, and favorable-cell counts weight grid cells rather than an application-specific data distribution.

The original evidence includes 10 focused tests passed after the audit, 51 total tests passed, a 394.56-second E02 sweep, and a 276.34-second audit. These reported runtimes and test results have not been independently repeated here.

## 8. Evidence, reproduction and reference

Sources: supplied E02 technical report, E02 diagnostic audit, experiment metadata, and the original/audited plots. Values are transcribed from the reports; percentages and runtime ratios are calculated from the reported totals and timings. The original reports and results should remain unchanged.

Repository artifacts:

- [E02 experiment runner](e02_spectral_identification.py), [diagnostic audit runner](e02_diagnostic_audit.py), and [automated tests](../../tests/test_e02_spectral_identification.py).
- Original [method results](../../results/tables/e02_results.csv), [grouped summary](../../results/tables/e02_summary.csv), [audit quantiles](../../results/tables/e02_audit_quantiles.csv), [outlier inventory](../../results/tables/e02_audit_outliers.csv), [paired scaling results](../../results/tables/e02_scaling_audit.csv), and [scaling summary](../../results/tables/e02_scaling_summary.csv).
- [E02 metadata](../../results/e02_metadata.json), [audit metadata](../../results/e02_audit_metadata.json), and original/audit figures under [`results/figures/`](../../results/figures/).

The original [E02 technical report](e02_report.md) and
[diagnostic audit](e02_audit_report.md) remain the execution records. This
analysis is their interpretation; no original report, data, metadata, audit
output, or figure is replaced.

Portable commands from the repository root in the configured Python environment:

```bash
python -m pytest -q tests/test_e02_spectral_identification.py
python -m pytest -q
python -m experiments.synthetic.e02_spectral_identification
python -m experiments.synthetic.e02_spectral_identification --plots-only
python -m experiments.synthetic.e02_diagnostic_audit
```

**References for methodological context**

- Hua, Y. and Sarkar, T. K. (1990). *Matrix Pencil Method for Estimating Parameters of Exponentially Damped/Undamped Sinusoids in Noise*. IEEE Transactions on Acoustics, Speech, and Signal Processing, 38(5). [Article](https://intra.ece.ucr.edu/~yhua/MPM.pdf).
- Peter, T. and Plonka, G. (2013). *A generalized Prony method for reconstruction of sparse sums of eigenfunctions of linear operators*. Inverse Problems, 29, 025001. [DOI](https://doi.org/10.1088/0266-5611/29/2/025001).
- Golub, G. and Pereyra, V. (2003). *Separable nonlinear least squares: the variable projection method and its applications*. Inverse Problems, 19, R1. [DOI](https://doi.org/10.1088/0266-5611/19/2/201).
